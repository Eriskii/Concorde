//! Global lowering state: layouts, the instance table and worklist, rodata, vtables, lang items.

use crate::R;
use crate::inst::Key;
use crate::ty::TL;
use concorde_check::facts::Facts;
use concorde_check::session::{Provider, Session};
use concorde_check::typed::TypedBody;
use concorde_codegen::ir::{FuncId, ModuleBuf};
use concorde_layout::{HeaderCx, LayoutCx};
use concorde_resolve::consts::dk;
use concorde_ty::solve_cpu::World;
use concorde_ty::solve_cpu::tcx::FxMap;
use std::rc::Rc;

/// A hash map with an optional frozen `Arc`-shared base and a local overlay (`shards.rs`). Small starting maps
/// (`<= 64` entries, the common cold-build case) stay in `own` with `has_base = false` so hot lookups (`fids`, `strs`,
/// `locs`) probe a single `FxMap`; larger bases (e.g., `prior` shared-world `statics`) share one `Arc` with zero clones.
#[derive(Clone)]
pub struct BaseMap<K, V> {
    base: Option<std::sync::Arc<FxMap<K, V>>>,
    own: FxMap<K, V>,
    has_base: bool,
}

impl<K, V> Default for BaseMap<K, V> {
    fn default() -> Self {
        Self { base: None, own: FxMap::default(), has_base: false }
    }
}

impl<K: Eq + std::hash::Hash, V> BaseMap<K, V> {
    /// Freezes entries into a shared `Arc` base only when total entries exceed 64; tiny maps stay inline in `own`
    /// (`has_base = false`) so hot shard lookups avoid a second map probe.
    pub fn freeze(&mut self) {
        let total = self.base.as_deref().map_or(0, FxMap::len) + self.own.len();
        if total <= 64 || self.own.is_empty() {
            return;
        }
        if let Some(b) = &mut self.base {
            if let Some(m) = std::sync::Arc::get_mut(b) {
                m.extend(self.own.drain());
            }
            self.has_base = true;
            return;
        }
        self.base = Some(std::sync::Arc::new(std::mem::take(&mut self.own)));
        self.has_base = true;
    }

    /// Cheap share for a lowering shard: clones the `Arc` handle when `has_base` is set, or copies tiny `<= 64`-entry
    /// maps directly into `own` with `has_base = false`.
    pub fn share(&self) -> Self
    where
        K: Clone,
        V: Clone,
    {
        if !self.has_base {
            return Self { base: None, own: self.own.clone(), has_base: false };
        }
        Self { base: self.base.clone(), own: self.own.clone(), has_base: true }
    }

    #[inline(always)]
    pub fn get<Q: ?Sized + std::hash::Hash + Eq>(&self, k: &Q) -> Option<&V>
    where
        K: std::borrow::Borrow<Q>,
    {
        if !self.has_base {
            return self.own.get(k);
        }
        self.own.get(k).or_else(|| self.base.as_deref().and_then(|b| b.get(k)))
    }

    #[inline(always)]
    pub fn contains_key<Q: ?Sized + std::hash::Hash + Eq>(&self, k: &Q) -> bool
    where
        K: std::borrow::Borrow<Q>,
    {
        if !self.has_base {
            return self.own.contains_key(k);
        }
        self.own.contains_key(k) || self.base.as_deref().is_some_and(|b| b.contains_key(k))
    }

    #[inline]
    pub fn insert(&mut self, k: K, v: V) -> Option<V> {
        self.own.insert(k, v)
    }

    pub fn extend(&mut self, iter: impl IntoIterator<Item = (K, V)>) {
        self.own.extend(iter);
    }

    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.base.iter().flat_map(|b| b.iter()).chain(self.own.iter())
    }

    pub fn take_own(&mut self) -> FxMap<K, V> {
        std::mem::take(&mut self.own)
    }

    pub fn keys(&self) -> impl Iterator<Item = &K> {
        self.base.iter().flat_map(|b| b.keys()).chain(self.own.keys())
    }
}

impl<K, Q, V> std::ops::Index<&Q> for BaseMap<K, V>
where
    K: Eq + std::hash::Hash + std::borrow::Borrow<Q>,
    Q: ?Sized + Eq + std::hash::Hash,
{
    type Output = V;
    #[inline]
    fn index(&self, k: &Q) -> &V {
        self.get(k).expect("no entry found for key")
    }
}

pub struct Cx<'a> {
    pub f: &'a Facts,
    pub w: &'a World,
    pub sess: Session<'a>,
    pub prov: Option<Provider<'a>>,
    pub lc: LayoutCx<HeaderCx<'a>>,
    pub tls: FxMap<u32, Rc<TL>>,
    pub prim_tls: [Option<Rc<TL>>; concorde_ty::consts::ty::UNIT as usize + 1],
    /// Shard-local bit-packed type query cache (`bits 0..2`: `needs_drop`, `bits 2..4`: `is_copy`,
    /// `bits 4..6`: `freeze`, `bits 6..8`: `has_uneval`, matching `Shared::needs_drop`).
    pub nd: FxMap<u32, u8>,
    pub nad: FxMap<u32, bool>,
    /// Per-def cached bitmask of non-escaping parameters eligible for selective `ArgAbi::{W24, W32}` (`fast_arg_mask`).
    pub fast_arg_masks: FxMap<u32, u16>,
    pub fids: BaseMap<Key, FuncId>,
    pub queue: Vec<Key>,
    pub strs: BaseMap<Vec<u8>, u32>,
    pub vtables: BaseMap<(u32, u32), u32>,
    pub statics: BaseMap<u32, u32>,
    /// Statics in discovery order: `(def, data offset, type)`.
    pub static_list: Vec<(u32, u32, u32)>,
    /// Statics initialized as compile-time data (`None` in scratch modules).
    pub static_vals: Option<BaseMap<u32, ()>>,
    /// Base-data byte ranges `(start_off, end_off)` for grouped custom `#[link_section]` statics.
    pub link_sections: std::sync::Arc<FxMap<String, (u32, u32)>>,
    /// 16-byte-aligned base-data anchor offset returned for empty custom sections (`u32::MAX` if uninitialized).
    pub empty_section_off: u32,
    pub user_krate: u32,
    pub libs: std::sync::Arc<[crate::inst::LibKrate]>,
    /// Precomputed O(1) per-crate flags (`is_user_crate`, `user_crate_ovf`, `optimize`), avoiding O(libs) linear scans
    /// across `worklist::scan_range`, `eii_build`, `opt_policy()`, `func_id`, and `lower_key_kind`.
    pub krate_table: Option<std::sync::Arc<KrateTable>>,
    pub small_reserve: u32,
    /// Stashed exact `(fid, fn_start, objs)` from `Fx::finish` when `b.needs_far() == true` so `with_far_retry`
    /// installs `func_frame_objs` on `ModuleBuf` right after `b.finish()` runs `far::legalize`.
    pub did_far_frame_objs: Option<(u32, usize, Vec<(u32, u32)>)>,
    pub target: concorde_load::TargetSpec,
    pub user_file: String,
    pub panic_abort: bool,
    pub user_ovf: bool,
    pub is_pm_host: bool,
    pub opt_mode: u8,
    /// Overflow checks active for the current function (`Cx::overflow_checks`).
    pub ovf: bool,
    pub inh_ctx: bool,
    pub exported: Option<FxMap<String, u32>>,
    pub panic_handler: Option<u32>,
    pub impl_trait: FxMap<u32, u32>,
    pub fixed_defs: FxMap<(&'static str, &'static str), Option<u32>>,
    pub loc_ref: Option<u32>,
    pub sh: std::sync::Arc<crate::shared::Shared>,
    pub locs: BaseMap<(u32, u32, u32), u32>,
    pub const_vals: FxMap<(u32, u32, Vec<u32>), Rc<crate::ceval::CVal>>,
    pub const_active: Vec<(u32, u32, Vec<u32>)>,
    pub evald: FxMap<(u32, u32), u32>,
    pub shapes_seen: concorde_cpu::FxSet<u32>,
    pub shapes_fixed: concorde_cpu::FxSet<u32>,
    pub canon_buf: Vec<u32>,
    pub canon_again: FxMap<u32, u32>,
    pub bodies: usize,
    pub check_ms: f64,
    pub global_alloc: Option<Option<u32>>,
    pub zeroed_def: Option<Option<u32>>,
    pub raw_vec_grow_one: Option<Option<u32>>,
    pub raw_vec_reserve: Option<Option<u32>>,
    pub rdl_alloc_def: Option<Option<u32>>,
    pub rdl_alloc_zeroed_def: Option<Option<u32>>,
    pub rust_oom_def: Option<Option<u32>>,
    pub colour_retry: bool,
    pub far_peak: u32,
    pub nounwind: FxMap<u32, bool>,
    /// Phase-B shard `(root_index, shard_index)`; `None` unsharded / during const eval.
    pub owners: Option<(&'a RootIndex, u32)>,
    pub ext_funcs: Vec<FuncId>,
    pub deferred: Option<Vec<(FuncId, Key)>>,
    pub refs: Option<Box<crate::refs::Refs>>,
    pub ceval: crate::ceval::Scratch,
    pub items: Vec<crate::merge::Item>,
    pub cur_fn: u32,
    pub cur_key_tag: (u8, u32, u64),
    pub cur_has_infer: bool,
    pub static_refs: Vec<(u32, u32)>,
    pub coro: crate::coro::CoroCx,
    pub mangle: crate::mangle::Cache,
    pub inst_cache_1: FxMap<u64, concorde_ty::solve_cpu::Instance>,
    pub inst_cache_2: FxMap<(u32, u32, u32), concorde_ty::solve_cpu::Instance>,
    pub inst_cache_n: FxMap<Box<[u32]>, concorde_ty::solve_cpu::Instance>,
    pub fx_scratch: Option<crate::fx::FxScratch>,
    pub prior: Option<&'a crate::prior::OnPrior>,
    /// Resident `base_mod.rodata` length during incremental `lower_dirty_fns` (`0` on all normal builds).
    pub dirty_base_rodata: usize,
    /// Resident `Location<'static>` offsets reconstructed from `base_mod.data` during `lower_dirty_fns` (`None` normally).
    pub dirty_locs: Option<Box<DirtyLocs>>,
    /// Per-shard memoization of per-field 8-byte word-freeze masks (`0..512B`) for `!Freeze` pointee types (`ty.rs`).
    pub word_freeze_cache: FxMap<u32, u64>,
}

/// The attribute of std's functions and closures that take the overflow checks of the crate that instantiates them.
pub(crate) const INHERIT_OVF: &str = "rustc_inherit_overflow_checks";

/// Precomputed O(1) per-crate table built once per build from `(user_krate, user_ovf, libs)`.
pub struct KrateTable {
    /// `0` = external/std crate; `1` = user/lib crate with `overflow_checks = false`;
    /// `2` = user/lib crate with `overflow_checks = true`.
    flags: Box<[u8]>,
    user_optimize: bool,
}

impl KrateTable {
    pub fn build(user_krate: u32, user_ovf: bool, libs: &[crate::inst::LibKrate]) -> Self {
        let mut max_k = if user_krate == u32::MAX { 0 } else { user_krate as usize + 1 };
        for l in libs {
            if l.krate != u32::MAX {
                max_k = max_k.max(l.krate as usize + 1);
            }
        }
        let mut flags = vec![0u8; max_k];
        // Fill first-matching lib entry per crate (matching `libs.iter().find(|l| l.krate == k)`).
        for l in libs {
            if let Some(slot) = flags.get_mut(l.krate as usize)
                && *slot == 0
            {
                *slot = 1 + u8::from(l.overflow_checks);
            }
        }
        // `user_krate` always uses `user_ovf` (matching `user_crate_ovf`'s leading `k == self.user_krate` check).
        if let Some(slot) = flags.get_mut(user_krate as usize) {
            *slot = 1 + u8::from(user_ovf);
        }
        let user_optimize = libs.iter().find(|l| l.krate == user_krate).is_some_and(|l| l.optimize);
        Self { flags: flags.into_boxed_slice(), user_optimize }
    }

    #[inline(always)]
    pub fn is_user(&self, k: u32) -> bool {
        self.flags.get(k as usize).copied().unwrap_or(0) != 0
    }

    #[inline(always)]
    pub fn ovf(&self, k: u32) -> Option<bool> {
        match self.flags.get(k as usize).copied().unwrap_or(0) {
            1 => Some(false),
            2 => Some(true),
            _ => None,
        }
    }

    #[inline(always)]
    pub fn user_optimize(&self) -> bool {
        self.user_optimize
    }
}

/// Pre-existing `Location<'static>` offsets in `base_mod.data` for zero-data-growth `lower_dirty_fns` patching.
pub struct DirtyLocs {
    pub exact: FxMap<(String, u32, u32), u32>,
    pub by_file: FxMap<String, u32>,
    pub any: Option<u32>,
}

/// Dense O(1) lookup table from `def_id` to its index in `opts.roots` (`u32::MAX` for non-roots).
pub struct RootIndex(Vec<u32>);

impl RootIndex {
    /// Builds the dense root table indexed by `def_id`.
    pub fn of(roots: &[u32]) -> RootIndex {
        let max = roots.iter().copied().max().map_or(0, |d| d as usize + 1);
        let mut v = vec![u32::MAX; max];
        for (i, &d) in roots.iter().enumerate() {
            v[d as usize] = i as u32;
        }
        RootIndex(v)
    }

    /// The index of the root `def`, if it is one.
    #[inline(always)]
    pub fn get(&self, def: u32) -> Option<u32> {
        self.0.get(def as usize).copied().filter(|&i| i != u32::MAX)
    }
}

/// Owned `'static` heavy fields extracted from a finished `Cx` so their deallocation runs off the critical path on a
/// `Qos::Utility` thread (`worklist.rs`, `shards/done.rs`).
#[allow(dead_code)]
pub(crate) struct CxGarbage {
    sh: std::sync::Arc<crate::shared::Shared>,
    tcx: concorde_ty::solve_cpu::Tcx,
    layout_cache: FxMap<u32, Result<concorde_layout::L, concorde_layout::LayoutError>>,
    layout_table: Option<std::sync::Arc<concorde_layout::ty::LayoutTable>>,
    nd: FxMap<u32, u8>,
    nad: FxMap<u32, bool>,
    fids: BaseMap<Key, FuncId>,
    queue: Vec<Key>,
    strs: BaseMap<Vec<u8>, u32>,
    vtables: BaseMap<(u32, u32), u32>,
    statics: BaseMap<u32, u32>,
    static_list: Vec<(u32, u32, u32)>,
    static_vals: Option<BaseMap<u32, ()>>,
    exported: Option<FxMap<String, u32>>,
    impl_trait: FxMap<u32, u32>,
    fixed_defs: FxMap<(&'static str, &'static str), Option<u32>>,
    locs: BaseMap<(u32, u32, u32), u32>,
    evald: FxMap<(u32, u32), u32>,
    shapes_seen: concorde_cpu::FxSet<u32>,
    shapes_fixed: concorde_cpu::FxSet<u32>,
    canon_buf: Vec<u32>,
    canon_again: FxMap<u32, u32>,
    nounwind: FxMap<u32, bool>,
    ext_funcs: Vec<FuncId>,
    deferred: Option<Vec<(FuncId, Key)>>,
    refs: Option<Box<crate::refs::Refs>>,
    ceval: crate::ceval::Scratch,
    items: Vec<crate::merge::Item>,
    static_refs: Vec<(u32, u32)>,
    coro: crate::coro::CoroCx,
    mangle: crate::mangle::Cache,
    inst_cache_1: FxMap<u64, concorde_ty::solve_cpu::Instance>,
    inst_cache_2: FxMap<(u32, u32, u32), concorde_ty::solve_cpu::Instance>,
    inst_cache_n: FxMap<Box<[u32]>, concorde_ty::solve_cpu::Instance>,
    fx_scratch: Option<crate::fx::FxScratch>,
    sess_lazy: Option<std::sync::Arc<concorde_check::remap::LazyBodies>>,
    sess_on_demand: Option<std::sync::Arc<concorde_check::on_demand::OnDemand>>,
    sess_typed: std::sync::Arc<FxMap<u32, std::sync::Arc<concorde_check::typed::TypedBody>>>,
    sess_closures: std::sync::Arc<FxMap<u32, (u32, u32)>>,
    tls: FxMap<u32, Rc<TL>>,
    prim_tls: [Option<Rc<TL>>; concorde_ty::consts::ty::UNIT as usize + 1],
    const_vals: FxMap<(u32, u32, Vec<u32>), Rc<crate::ceval::CVal>>,
}

// SAFETY: `CxGarbage` is only constructed at the end of a `Cx`'s lifetime (`Shard::finish`, end of `lower_all`) when
// every `Fx` is already dropped and no other reference to any `Rc<TL>` or `Rc<CVal>` exists anywhere; all other fields
// are exclusively owned `'static` allocations and `Arc`s (Metal buffers release thread-safely).
unsafe impl Send for CxGarbage {}

impl<'a> Cx<'a> {
    /// Extracts all heavy owned `'static` fields right before `self` is dropped so their deallocation can run on a
    /// `Qos::Utility` background thread without stalling the critical path.
    pub(crate) fn take_garbage(&mut self) -> CxGarbage {
        // Release `ceval.installed`'s secondary `Rc<CVal>` clones before asserting unique ownership of `const_vals`
        // (and before moving `const_vals` into `CxGarbage: Send`).
        self.ceval.clear_installed();
        debug_assert!(self.tls.values().all(|r| Rc::strong_count(r) == 1));
        debug_assert!(self.prim_tls.iter().flatten().all(|r| Rc::strong_count(r) == 1));
        debug_assert!(self.const_vals.values().all(|r| Rc::strong_count(r) == 1));
        let spare = concorde_ty::solve_cpu::Tcx::from_view(
            concorde_ty::interner::TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 },
            1,
        );
        CxGarbage {
            sh: std::mem::replace(&mut self.sh, crate::shared::Shared::empty_arc()),
            tcx: std::mem::replace(&mut self.lc.tcx.solver.tcx, spare),
            layout_cache: self.lc.take_cache(),
            layout_table: self.lc.table.take(),
            nd: std::mem::take(&mut self.nd),
            nad: std::mem::take(&mut self.nad),
            fids: std::mem::take(&mut self.fids),
            queue: std::mem::take(&mut self.queue),
            strs: std::mem::take(&mut self.strs),
            vtables: std::mem::take(&mut self.vtables),
            statics: std::mem::take(&mut self.statics),
            static_list: std::mem::take(&mut self.static_list),
            static_vals: self.static_vals.take(),
            exported: self.exported.take(),
            impl_trait: std::mem::take(&mut self.impl_trait),
            fixed_defs: std::mem::take(&mut self.fixed_defs),
            locs: std::mem::take(&mut self.locs),
            evald: std::mem::take(&mut self.evald),
            shapes_seen: std::mem::take(&mut self.shapes_seen),
            shapes_fixed: std::mem::take(&mut self.shapes_fixed),
            canon_buf: std::mem::take(&mut self.canon_buf),
            canon_again: std::mem::take(&mut self.canon_again),
            nounwind: std::mem::take(&mut self.nounwind),
            ext_funcs: std::mem::take(&mut self.ext_funcs),
            deferred: self.deferred.take(),
            refs: self.refs.take(),
            ceval: std::mem::take(&mut self.ceval),
            items: std::mem::take(&mut self.items),
            static_refs: std::mem::take(&mut self.static_refs),
            coro: std::mem::take(&mut self.coro),
            mangle: std::mem::take(&mut self.mangle),
            inst_cache_1: std::mem::take(&mut self.inst_cache_1),
            inst_cache_2: std::mem::take(&mut self.inst_cache_2),
            inst_cache_n: std::mem::take(&mut self.inst_cache_n),
            fx_scratch: self.fx_scratch.take(),
            sess_lazy: self.sess.lazy.take(),
            sess_on_demand: self.sess.on_demand.take(),
            sess_typed: std::mem::take(&mut self.sess.typed),
            sess_closures: std::mem::take(&mut self.sess.closures),
            tls: std::mem::take(&mut self.tls),
            prim_tls: std::mem::replace(&mut self.prim_tls, [const { None }; concorde_ty::consts::ty::UNIT as usize + 1]),
            const_vals: std::mem::take(&mut self.const_vals),
        }
    }

    /// A context with nothing lowered and empty caches; the user crate's settings, the copied state of a shard and the
    /// const evaluator's scratch are set by the caller.
    pub fn new(f: &'a Facts, w: &'a World, sess: Session<'a>, prov: Provider<'a>, hcx: HeaderCx<'a>) -> Cx<'a> {
        let sh = std::sync::Arc::new(crate::shared::Shared::new(w.defs.len(), prov.refs.corpus.parsed.paths.len()));
        Cx::new_with_shared(f, w, sess, prov, hcx, sh)
    }

    /// Like [`Cx::new`], reusing an existing build-wide `Arc<Shared>` instead of allocating and immediately dropping
    /// a multi-megabyte `Shared` table (used by `shards.rs` and `item.rs::thread_locals_parallel`).
    pub fn new_with_shared(
        f: &'a Facts,
        w: &'a World,
        sess: Session<'a>,
        prov: Provider<'a>,
        hcx: HeaderCx<'a>,
        sh: std::sync::Arc<crate::shared::Shared>,
    ) -> Cx<'a> {
        Self::new_inner(f, w, sess, Some(prov), hcx, sh)
    }

    /// Pack-only lowering context with no `Provider`/`Expander`/`Dump`/`Corpus` (used by zero-GPU
    /// `lower_dirty_fns_pack_only`). Any lowering feature requiring the full frontend returns a clean `Err`.
    pub(crate) fn new_pack_only(
        f: &'a Facts,
        w: &'a World,
        sess: Session<'a>,
        hcx: HeaderCx<'a>,
        sh: std::sync::Arc<crate::shared::Shared>,
    ) -> Cx<'a> {
        Self::new_inner(f, w, sess, None, hcx, sh)
    }

    #[inline]
    pub(crate) fn need_prov(&self, what: &str) -> R<&Provider<'a>> {
        self.prov
            .as_ref()
            .ok_or_else(|| format!("pack-only dirty lowering requires full Provider ({what})"))
    }

    #[inline]
    pub(crate) fn prov_ref(&self) -> &Provider<'a> {
        self.prov.as_ref().expect("full Provider required")
    }

    fn new_inner(
        f: &'a Facts,
        w: &'a World,
        sess: Session<'a>,
        prov: Option<Provider<'a>>,
        hcx: HeaderCx<'a>,
        sh: std::sync::Arc<crate::shared::Shared>,
    ) -> Cx<'a> {
        Cx {
            f,
            w,
            sess,
            prov,
            lc: LayoutCx::new(hcx),
            tls: FxMap::default(),
            prim_tls: [const { None }; concorde_ty::consts::ty::UNIT as usize + 1],
            nd: FxMap::default(),
            nad: FxMap::default(),
            fast_arg_masks: FxMap::default(),
            fids: BaseMap::default(),
            queue: vec![],
            strs: BaseMap::default(),
            vtables: BaseMap::default(),
            statics: BaseMap::default(),
            static_list: vec![],
            user_krate: 0,
            libs: Default::default(),
            krate_table: None,
            small_reserve: 0,
            did_far_frame_objs: None,
            coro: Default::default(),
            mangle: Default::default(),
            inst_cache_1: FxMap::default(),
            inst_cache_2: FxMap::default(),
            inst_cache_n: FxMap::default(),
            fx_scratch: None,
            dirty_base_rodata: 0,
            dirty_locs: None,
            word_freeze_cache: FxMap::default(),
            target: concorde_load::TargetSpec::HOST,
            user_file: String::new(),
            panic_abort: false,
            user_ovf: true,
            is_pm_host: false,
            opt_mode: crate::worklist::opt_mode::DEFAULT,
            ovf: true,
            inh_ctx: false,
            exported: None,
            panic_handler: None,
            impl_trait: FxMap::default(),
            fixed_defs: FxMap::default(),
            loc_ref: None,
            sh,
            locs: BaseMap::default(),
            const_vals: FxMap::default(),
            const_active: vec![],
            evald: FxMap::default(),
            shapes_seen: Default::default(),
            shapes_fixed: Default::default(),
            canon_buf: Vec::new(),
            canon_again: FxMap::default(),
            bodies: 0,
            check_ms: 0.0,
            global_alloc: None,
            zeroed_def: None,
            raw_vec_grow_one: None,
            raw_vec_reserve: None,
            rdl_alloc_def: None,
            rdl_alloc_zeroed_def: None,
            rust_oom_def: None,
            colour_retry: false,
            far_peak: 0,
            nounwind: FxMap::default(),
            owners: None,
            ext_funcs: vec![],
            deferred: None,
            refs: None,
            ceval: Default::default(),
            items: vec![],
            cur_fn: u32::MAX,
            cur_key_tag: (0, u32::MAX, 0),
            cur_has_infer: false,
            static_refs: vec![],
            static_vals: None,
            link_sections: Default::default(),
            empty_section_off: u32::MAX,
            prior: None,
        }
    }

    /// Freezes the starting module's maps into `Arc`-shared bases before spawning lowering shards (`shards.rs`).
    pub fn freeze_base_maps(&mut self) {
        self.fids.freeze();
        self.strs.freeze();
        self.vtables.freeze();
        self.statics.freeze();
        self.locs.freeze();
        if let Some(sv) = self.static_vals.as_mut() {
            sv.freeze();
        }
    }

    /// The function id of instance `key`, declaring it and queueing it for lowering the first time (in a shard: unless
    /// it is a root, see `owners`).
    pub fn func_id(&mut self, m: &mut ModuleBuf, mut key: Key) -> FuncId {
        // A use of an implemented EII declaration is a use of its implementation.
        if key.kind == crate::inst::kind::ITEM
            && key.args.is_empty()
            && let Some(i) = self.eii_impl(key.def)
        {
            key.def = i;
        }
        if self.inh_ctx && !key.inh && self.takes_inh_ctx(&key) {
            key.inh = true;
        }
        if self.is_pm_host || self.opt_policy().icf {
            if key.kind == crate::inst::kind::ITEM && !key.args.is_empty() {
                let mask = self.poly_param_mask(key.def);
                if mask != 0 {
                    self.canonicalize_poly_shape_args(&mut key.args, mask);
                }
            } else if key.kind == crate::inst::kind::DROP && key.def != concorde_ty::consts::ty::UNIT && !self.is_unsized(key.def) {
                if !self.needs_drop(key.def) {
                    // Every sized `!needs_drop` `drop_in_place::<T>` is an identical empty `ret` function.
                    key.def = concorde_ty::consts::ty::UNIT;
                } else {
                    // Zero-offset single-drop-field non-`Drop` wrappers (`Pin<Box<T>>`, `Wrapper(Vec<u8>, PhantomData<M>)`,
                    // `(String, usize)`) share their inner field's exact `drop_in_place` glue, even inside vtables.
                    key.def = self.peel_single_drop_wrapper(key.def, true).0;
                }
            }
        }
        if let Some(&f) = self.fids.get(&key) {
            self.log_func(f);
            return f;
        }
        if let Some(p) = self.prior
            && let Some(f) = p.find(&self.lc.tcx.solver.tcx, &key)
        {
            self.fids.insert(key, f);
            self.log_func(f);
            return f;
        }
        let id = m.declare_func();
        if self.key_has_infer(&key) && self.cur_key_tag.1 != u32::MAX {
            let tag = self.infer_tag(&key);
            let missing = !self.sh.infer_origin.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&tag);
            if missing {
                let caller = if self.cur_has_infer {
                    self.sh
                        .infer_origin
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&self.cur_key_tag)
                        .cloned()
                        .unwrap_or_else(|| self.path(self.cur_key_tag.1))
                } else {
                    self.path(self.cur_key_tag.1)
                };
                let callee = crate::worklist::describe(self, &key);
                let args: Vec<String> = key.args.iter().map(|&x| self.show(x)).collect();
                let entry = format!("{caller} -> {callee}<{}>", args.join(", "));
                self.sh.infer_origin.lock().unwrap_or_else(|e| e.into_inner()).entry(tag).or_insert(entry);
            }
        }
        let root = key.kind == crate::inst::kind::ITEM
            && key.args.is_empty()
            && !key.inh
            && self.owners.is_some_and(|(o, _)| o.get(key.def).is_some());
        self.fids.insert(key.clone(), id);
        match self.deferred.as_mut() {
            _ if root => self.ext_funcs.push(id),
            // Not a root: in a shard, it is claimed (`shards/claim.rs`; `owners` is set aside meanwhile during const
            // evaluation, which lowers what it runs itself).
            Some(d) if self.owners.is_some() => d.push((id, key)),
            _ => self.queue.push(key),
        }
        self.log_func(id);
        id
    }

    /// Whether any type argument of `key` contains an unresolved `tk::INFER`.
    pub fn key_has_infer(&self, key: &Key) -> bool {
        if key.kind == crate::inst::kind::ANON_CONST {
            return false;
        }
        let tcx = &self.lc.tcx.solver.tcx;
        let n = tcx.n_ents();
        key.args.iter().any(|&a| {
            a != 0
                && a & concorde_ty::consts::CONST_TAG == 0
                && (a as usize) < n
                && tcx.arg_flags(a) & concorde_ty::consts::tf::HAS_INFER != 0
        })
    }

    /// Cross-shard tag for an instance carrying `tk::INFER` arguments (for `Shared::infer_origin`).
    pub fn infer_tag(&self, key: &Key) -> (u8, u32, u64) {
        let tcx = &self.lc.tcx.solver.tcx;
        let n = tcx.n_ents();
        let mut h = 0xcbf29ce484222325u64;
        for &a in &key.args {
            let w = if a & concorde_ty::consts::CONST_TAG != 0 || (a as usize) >= n {
                a as u64
            } else {
                crate::canon::type_hash(tcx, a) as u64
            };
            h = (h ^ w).wrapping_mul(0x100000001b3);
        }
        (key.kind, key.def, h)
    }

    /// Returns the checked body of `def`, checking it on demand (and materializing any type delta into this shard's
    /// `Tcx`) when `Session::on_demand` is active.
    #[inline]
    pub(crate) fn body_or_check(&mut self, def: u32) -> Option<std::sync::Arc<TypedBody>> {
        match &self.prov {
            Some(p) => self.sess.body_or_check(&mut self.lc.tcx.solver.tcx, p, def),
            None => self.sess.body(def),
        }
    }

    /// The checked body of fn `def` (checking it, and parsing it first, on demand).
    pub fn body_of(&mut self, def: u32) -> R<std::sync::Arc<TypedBody>> {
        let tb = match self.sess.body(def) {
            Some(tb) => tb,
            None => {
                if self.prov.is_none() {
                    return Err(format!("pack-only dirty lowering: body for {} not in Session", self.path(def)));
                }
                let p = self.prov.as_mut().unwrap();
                let t = std::time::Instant::now();
                let tcx = &mut self.lc.tcx.solver.tcx;
                self.sess.ensure(tcx, p, &[def])?;
                self.check_ms += t.elapsed().as_secs_f64() * 1e3;
                self.bodies += 1;
                self.sess.body(def).ok_or_else(|| format!("no body for {}", self.path(def)))?
            }
        };
        if let Some(u) = &tb.unsupported {
            return Err(format!("{}: checker: {u}", self.path(def)));
        }
        Ok(tb)
    }

    pub fn path(&self, def: u32) -> String {
        self.f.paths.get(def as usize).cloned().unwrap_or_else(|| format!("def{def}"))
    }

    /// The path of `def` borrowed from the facts (empty for a def without one), for comparisons: `path` makes a copy.
    pub fn path_str(&self, def: u32) -> &'a str {
        let f: &'a Facts = self.f;
        f.paths.get(def as usize).map_or("", |s| s.as_str())
    }

    pub fn name_of(&self, def: u32) -> String {
        self.name_str(def).to_string()
    }

    /// The name of `def` borrowed from the facts, for comparisons (`name_of` makes a copy).
    pub fn name_str(&self, def: u32) -> &'a str {
        let n = self.w.defs.get(def as usize).map_or(0, |d| d.name);
        let f: &'a Facts = self.f;
        f.syms.get(n as usize).map_or("", |s| s.as_str())
    }

    /// The def at the fixed path `prefix` + `name` (`core::panicking::` and a lang item's name, say), looked up once per
    /// context: per call site, the path's hash and comparison were a noticeable part of lowering.
    pub fn def_at(&mut self, prefix: &'static str, name: &'static str) -> Option<u32> {
        if let Some(&d) = self.fixed_defs.get(&(prefix, name)) {
            return d;
        }
        let d = self.f.def(&format!("{prefix}{name}"));
        self.fixed_defs.insert((prefix, name), d);
        d
    }

    pub fn is_foreign(&self, def: u32) -> bool {
        self.w.kind(self.w.parent(def)) == dk::FOREIGN_MOD
    }

    /// Is `def` a fn of an `extern "unadjusted"` block (an LLVM intrinsic core_arch declares)?
    pub fn is_unadjusted(&mut self, def: u32) -> bool {
        self.abi_name(def) == Some("unadjusted")
    }

    /// Is `def` a foreign LLVM intrinsic declared in `core_arch` (`extern "unadjusted"`, or any foreign fn whose
    /// `#[link_name]` starts with `"llvm."` — rustc 1.100+ migrated several `core_arch` intrinsics like
    /// `llvm.aarch64.isb`, `llvm.aarch64.neon.umaxp.v16i8`, and `llvm.x86.sse2.pause` off `extern "unadjusted"`).
    pub fn is_llvm_intrinsic(&mut self, def: u32) -> bool {
        self.is_foreign(def)
            && (self.is_unadjusted(def) || self.link_name(def).is_some_and(|l| l.starts_with("llvm.")))
    }

    /// The edition of the crate that defines `def` (2024 when unknown).
    pub fn edition_of(&self, def: u32) -> u16 {
        let Some(p) = self.prov.as_ref() else { return 2024 };
        let k = self.f.krate.get(def as usize).copied().unwrap_or(u32::MAX);
        p.refs.corpus.specs.get(k as usize).map_or(2024, |s| s.edition as u16)
    }

    /// The edition of expander token `tok`'s span (rustc's `Span::edition`): the edition of the crate defining the
    /// macro whose expansion wrote it (its syntax context's latest mark), `None` for a token of the source (the root
    /// context: the body's crate) or one a macro copied from its arguments.
    pub fn edition_of_tok(&self, tok: u32) -> Option<u16> {
        let ex = self.prov.as_ref()?.ex;
        let c = *ex.toks.ctx.get(tok as usize)?;
        if c == 0 {
            return None;
        }
        let e = ex.hyg.ctx.get(c as usize)?.expn;
        let m = ex.hyg.expn.get(e as usize)?.macro_id;
        let k = ex.macros.get(m as usize)?.crate_id;
        ex.crates.get(k as usize).map(|ci| ci.edition)
    }

    /// The ABI of fn `def`'s signature (`"Rust"`, `"C"`, ..).
    pub fn abi_name(&mut self, def: u32) -> Option<&'static str> {
        let sig = self.w.ty_of[def as usize];
        if sig == 0 || self.tkind(sig) != concorde_ty::consts::tk::FN_PTR {
            return None;
        }
        let hl = self.ent(sig)[1];
        let hdr = self.list(hl)[0];
        concorde_ty::consts::ABI_NAMES.get((hdr >> concorde_ty::consts::fnh::ABI_SHIFT) as usize).copied()
    }

    /// Whether internal Rust functions return `17..=64B` aggregates in `x0..=x7` (`RetAbi::{W24..W64}`, covering
    /// `Vec`, `String`, `Option<String>`, `Result<T, E>`, 48B Nushell `Value`, and `Result<Value, ShellError>`) instead
    /// of a hidden `sret` pointer (`RetAbi::Ind`): enabled on AArch64 under `-O1+` outside `ceval.mode`.
    #[inline]
    pub fn fast_reg_ret(&self) -> bool {
        !self.ceval.mode
            && self.target.arch == concorde_load::Arch::Aarch64
            && !matches!(self.opt_mode, crate::worklist::opt_mode::DEFAULT | crate::worklist::opt_mode::FAST)
    }

    /// Explicit `CONCORDE_FAST_REG_ARG` override: `Some(true)` (`=1`, global 8-GPR mode), `Some(false)` (`=0`, off),
    /// or `None` (default: selective non-escaping per-param `ArgAbi::{W24..W48}` capped at 6 GPRs).
    #[inline]
    pub fn fast_reg_arg_override() -> Option<bool> {
        static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
        *OVERRIDE.get_or_init(|| std::env::var_os("CONCORDE_FAST_REG_ARG").map(|v| v != "0"))
    }

    /// Whether global (unconditional, indirect-inclusive) `17..=48B` register parameter passing is active
    /// (`CONCORDE_FAST_REG_ARG=1` on AArch64 `-O1+` outside `ceval.mode`). By default returns `false` so closures,
    /// coroutines, indirect calls, and escaping callees use `ArgAbi::Ind` while non-escaping direct `kind::ITEM`
    /// callees opt in per-parameter via [`Cx::fast_arg_mask`].
    #[inline]
    pub fn fast_reg_arg(&self) -> bool {
        self.fast_reg_ret() && Self::fast_reg_arg_override() == Some(true)
    }

    /// Returns `(fast_mask, max_gprs)` for direct calls to / lowering of `kind::ITEM` `def`.
    /// - Under `CONCORDE_FAST_REG_ARG=1`: `(u16::MAX, 8)` (global mode).
    /// - Under `CONCORDE_FAST_REG_ARG=0` or `!fast_reg_ret()`: `(0, 8)`.
    /// - Default (`-O1+` AArch64 outside `ceval` & incremental `prior`): `(fast_arg_mask(def), FAST_ARG_MAX_GPRS)`.
    #[inline]
    pub fn direct_item_fast_arg(&mut self, def: u32) -> (u16, u32) {
        if !self.fast_reg_ret() {
            return (0, 8);
        }
        match Self::fast_reg_arg_override() {
            Some(true) => (u16::MAX, 8),
            Some(false) => (0, 8),
            None => (self.fast_arg_mask(def), crate::abi::FAST_ARG_MAX_GPRS),
        }
    }

    /// Cached per-parameter bitmask (`0..16`) of non-escaping parameters of Rust item `def` eligible for selective
    /// `ArgAbi::{W24..W48}` direct register passing. Returns `0` for C-ABI/extern/exported/no_mangle/rust-call/naked
    /// items, closures, constructors, incremental (`prior`) builds, or when `!fast_reg_ret()`.
    pub fn fast_arg_mask(&mut self, def: u32) -> u16 {
        if !self.fast_reg_ret()
            || self.prior.is_some()
            || self.prov.is_none()
            || Self::fast_reg_arg_override().is_some()
        {
            return 0;
        }
        if let Some(&m) = self.fast_arg_masks.get(&def) {
            return m;
        }
        let mask = self.compute_fast_arg_mask(def);
        self.fast_arg_masks.insert(def, mask);
        mask
    }

    fn compute_fast_arg_mask(&mut self, def: u32) -> u16 {
        if (def as usize) >= self.w.defs.len() {
            return 0;
        }
        if !matches!(self.w.kind(def), concorde_resolve::consts::dk::FN | concorde_resolve::consts::dk::ASSOC_FN) {
            return 0;
        }
        if self.is_foreign(def)
            || self.is_c_abi_def(def)
            || matches!(self.abi_name(def), Some(a) if a != "Rust")
            || self.item_attr(def, "no_mangle")
            || self.item_attr(def, "export_name")
            || self.item_attr(def, "link_name")
            || self.item_attr(def, "linkage")
            || self.item_attr(def, "naked")
            || self.item_attr(def, "rustc_std_internal_symbol")
            || self.exported.as_ref().is_some_and(|e| e.values().any(|&d| d == def))
        {
            return 0;
        }
        let Ok(tb) = self.body_of(def) else {
            return 0;
        };
        crate::abi::non_escaping_param_mask(&tb)
    }

    /// Whether `def` uses the platform C ABI (`"C"`, `"C-unwind"`, `"system"`, `"system-unwind"`).
    /// Skipped in `ceval.mode` (closed-world scratch interpreter) and for C-variadic defs (`va_list_param`).
    pub fn is_c_abi_def(&mut self, def: u32) -> bool {
        if self.ceval.mode {
            return false;
        }
        if !matches!(self.abi_name(def), Some("C" | "C-unwind" | "system" | "system-unwind")) {
            return false;
        }
        let sig = self.w.ty_of[def as usize];
        if sig != 0 && self.tkind(sig) == concorde_ty::consts::tk::FN_PTR {
            let hl = self.ent(sig)[1];
            if self.tcx().list(hl).first().is_some_and(|&h| h & concorde_ty::consts::fnh::VARIADIC != 0) {
                return false;
            }
        }
        true
    }

    /// Whether `tk::FN_PTR` type `t` uses the platform C ABI (non-variadic, outside `ceval.mode`).
    pub fn is_c_abi_fn_ptr(&mut self, t: u32) -> bool {
        if self.ceval.mode || self.tkind(t) != concorde_ty::consts::tk::FN_PTR {
            return false;
        }
        let hl = self.ent(t)[1];
        let hdr = self.tcx().list(hl).first().copied().unwrap_or(0);
        if hdr & concorde_ty::consts::fnh::VARIADIC != 0 {
            return false;
        }
        let abi = concorde_ty::consts::ABI_NAMES.get((hdr >> concorde_ty::consts::fnh::ABI_SHIFT) as usize).copied();
        matches!(abi, Some("C" | "C-unwind" | "system" | "system-unwind"))
    }

    /// Whether a C-ABI `tk::FN_PTR` type `t` permits unwinding (`"C-unwind"` / `"system-unwind"`).
    pub fn fn_ptr_can_unwind(&mut self, t: u32) -> bool {
        if self.tkind(t) != concorde_ty::consts::tk::FN_PTR {
            return false;
        }
        let hl = self.ent(t)[1];
        let hdr = self.tcx().list(hl).first().copied().unwrap_or(0);
        let abi = concorde_ty::consts::ABI_NAMES.get((hdr >> concorde_ty::consts::fnh::ABI_SHIFT) as usize).copied();
        matches!(abi, Some("C-unwind" | "system-unwind"))
    }

    /// A fn that cannot unwind, as rustc's `fn_can_unwind` decides: an ABI without unwinding (`nounwind_abi`) or
    /// `#[rustc_nounwind]`. Cached.
    pub fn cannot_unwind(&mut self, def: u32) -> bool {
        if let Some(&x) = self.nounwind.get(&def) {
            return x;
        }
        let x = self.nounwind_abi(def) || self.item_attr(def, "rustc_nounwind");
        self.nounwind.insert(def, x);
        x
    }

    /// A fn whose ABI cannot unwind (`extern "C"` and the other foreign ABIs without `-unwind`): a panic that reaches
    /// its frame aborts (rustc's `UnwindAction::Terminate(Abi)` on every call of its body).
    pub fn nounwind_abi(&mut self, def: u32) -> bool {
        self.abi_name(def).is_some_and(|a| {
            !matches!(a, "Rust" | "rust-call" | "rust-cold" | "rust-intrinsic" | "C-unwind" | "system-unwind")
        })
    }

    /// Does the fn `def` carry the attribute `name` (looked up in the expander's arena)? The attributes lowering asks
    /// about are read once per def per build (`shared.rs`).
    pub fn has_attr(&self, def: u32, name: &str) -> bool {
        use crate::shared::ab;
        if let Some(bit) = ab::arena(name)
            && let Some(v) = self.sh.attr_bits(def, ab::ARENA, || {
                let mut v = 0;
                self.arena_attrs(def, |s| v |= ab::arena(s).unwrap_or(0));
                v
            })
        {
            return v & bit != 0;
        }
        let mut found = false;
        self.arena_attrs(def, |s| found |= s == name);
        found
    }

    /// Calls `f` with the name of every attribute of the fn `def` in the expander's arena (unwrapping active
    /// `#[cfg_attr(pred, attr, ...)]`, e.g. `eyre`'s `#[cfg_attr(track_caller, track_caller)]`).
    fn arena_attrs(&self, def: u32, mut f: impl FnMut(&str)) {
        let Some(p) = self.prov.as_ref() else { return };
        let node = self.w.defs[def as usize].node;
        let tl = p.refs.corpus.parsed.ast.tok_lo.as_slice()[node as usize];
        let Some(&fnode) = p.src.fn_by_tok.get(&tl) else { return };
        let a = &p.ex.arena;
        let mut has_cfg_attr = false;
        for c in a.children(fnode as usize) {
            if a.kind(c) == concorde_syntax::ast::ATTR
                && let Some(s) = self.f.syms.get(a.payload[c] as usize)
            {
                if s == "cfg_attr" {
                    has_cfg_attr = true;
                } else {
                    f(s);
                }
            }
        }
        if has_cfg_attr {
            for (lo, hi) in p.ex.effective_attrs(fnode as usize) {
                let mut cur = lo;
                let mut last_ident = None;
                while cur < hi {
                    let tk = p.ex.toks.kind[cur];
                    if tk == concorde_expand::tok::kind::IDENT {
                        last_ident = Some(cur);
                        cur += 1;
                    } else if tk == concorde_expand::tok::kind::PUNCT
                        && p.ex.src.text(p.ex.toks.lo[cur], p.ex.toks.hi[cur]) == b":"
                    {
                        cur += 1;
                    } else {
                        break;
                    }
                }
                if let Some(id_tok) = last_ident
                    && let Ok(name) = std::str::from_utf8(p.ex.src.text(p.ex.toks.lo[id_tok], p.ex.toks.hi[id_tok]))
                {
                    f(name);
                }
            }
        }
    }

    /// Whether instance `key` checks its arithmetic for overflow (`Cx::ovf`). rustc's MIR building checks where the
    /// crate does (`-C overflow-checks`) or the body carries `#[rustc_inherit_overflow_checks]` (std's `Add::add` of
    /// the integers, `Step::forward`, the closures of `Sum` and `Product`: the crate that generates them, the user's
    /// here, keeps or drops those checks), and always in consts and statics. Without `-C overflow-checks`, the user
    /// crate's functions and closures and std's inheriting ones wrap; std's others follow `Cx::std_ovf`.
    pub fn overflow_checks(&mut self, key: &Key) -> bool {
        use crate::inst::kind;
        // The user crate's `-C overflow-checks`, or a library's own (`Env::libs`); `None` for std's crates.
        let own = |cx: &Self, def: u32| cx.user_crate_ovf(cx.f.krate.get(def as usize).copied().unwrap_or(u32::MAX));
        // The instantiating crate's (`Key::inh`: a library whose setting is not the user crate's).
        let ctx = self.user_ovf != key.inh;
        match key.kind {
            kind::ITEM => {
                if matches!(self.w.kind(key.def), dk::CONST | dk::ASSOC_CONST | dk::STATIC | dk::FIELD) {
                    return true;
                }
                match own(self, key.def) {
                    Some(o) => o,
                    None => self.std_ovf(ctx, |cx| Some(cx.has_attr(key.def, INHERIT_OVF))),
                }
            }
            kind::CLOSURE | kind::CORO | kind::CORO_MOVE => {
                let Some((owner, node)) = self.sess.closure(key.def) else { return true };
                if let Some(o) = own(self, owner) {
                    return o;
                }
                self.std_ovf(ctx, |cx| cx.closure_inherits_ovf(owner, node))
            }
            _ => true,
        }
    }

    /// Whether a function or closure of std's crates checks its arithmetic, where the crate that instantiates it has
    /// the overflow checks `ctx`. One that carries `#[rustc_inherit_overflow_checks]` (`inherits`) follows that crate.
    /// The others wrap in an optimized build, as in the std rustc ships (built without overflow checks), and check in a
    /// debug build (where rustc's still wrap: a difference only for std code that overflows). It checks if `inherits`
    /// cannot tell.
    pub(crate) fn std_ovf(&mut self, ctx: bool, inherits: impl FnOnce(&mut Self) -> Option<bool>) -> bool {
        // The attribute matters only where the two rules differ: looked up only there.
        if ctx != self.optimize() { ctx } else { inherits(self).is_none_or(|i| i == ctx) }
    }

    /// Whether the closure expression `node` of `owner`'s body carries `#[rustc_inherit_overflow_checks]`, if known
    /// (`#[rustc_inherit_overflow_checks] |a, b| a + b`): the parser makes an expression's outer attributes the leaves
    /// right before it in its parent.
    fn closure_inherits_ovf(&mut self, owner: u32, node: u32) -> Option<bool> {
        let tb = self.body_of(owner).ok()?;
        let old = *tb.body.old.get(node as usize)?;
        let a = &self.prov.as_ref()?.ex.arena;
        let p = *a.parent.get(old as usize)?;
        if p as usize >= a.len() {
            return None;
        }
        let mut attrs = false;
        for c in a.children(p as usize) {
            if c == old as usize {
                return Some(attrs);
            }
            if a.kind(c) != concorde_syntax::ast::ATTR {
                attrs = false;
            } else if self.f.syms.get(a.payload[c] as usize).is_some_and(|s| s == INHERIT_OVF) {
                attrs = true;
            }
        }
        None
    }

    /// Whether instance `key` is lowered for a crate whose overflow checks are not the user crate's (rustc's
    /// codegen crate, whose setting `#[rustc_inherit_overflow_checks]` std code takes: tests/ui
    /// `iterators/rangefrom-overflow-2crates.rs`, where a library without them and one with them both call
    /// `RangeFromIter::next`). A non-generic fn of the user crate or a library is its own crate's; any other instance
    /// is its instantiating crate's (`Key::inh`, set by `func_id` from the requesting instance's).
    pub fn inherit_ctx(&self, key: &Key) -> bool {
        use crate::inst::kind;
        if key.kind == kind::ITEM && key.args.is_empty() {
            let k = self.f.krate.get(key.def as usize).copied().unwrap_or(u32::MAX);
            if let Some(o) = self.user_crate_ovf(k) {
                return o != self.user_ovf;
            }
        }
        key.inh
    }

    /// Whether a request for `key` from an instance of another crate's overflow checks takes that context: generic
    /// instances (the requesting crate instantiates them) and std's `#[rustc_inherit_overflow_checks]` fns (`#[inline]`:
    /// copied into it), not a non-generic fn of another crate.
    fn takes_inh_ctx(&self, key: &Key) -> bool {
        use crate::inst::kind;
        match key.kind {
            kind::ITEM if key.args.is_empty() => {
                let k = self.f.krate.get(key.def as usize).copied().unwrap_or(u32::MAX);
                self.user_crate_ovf(k).is_none() && self.has_attr(key.def, INHERIT_OVF)
            }
            kind::ITEM | kind::CLOSURE | kind::CORO | kind::CORO_MOVE | kind::CORO_SHIM | kind::CORO_MOVE_SHIM => true,
            _ => false,
        }
    }

    /// Builds the O(1) `KrateTable` from `(user_krate, user_ovf, libs)` (shared across all shards via `Arc`).
    pub fn init_krate_table(&mut self) {
        self.krate_table = Some(std::sync::Arc::new(KrateTable::build(self.user_krate, self.user_ovf, &self.libs)));
    }

    /// Whether crate `k` is the user crate or a library compiled from source with it (`Env::libs`).
    #[inline]
    pub fn is_user_crate(&self, k: u32) -> bool {
        if let Some(kt) = self.krate_table.as_deref() {
            return kt.is_user(k);
        }
        k == self.user_krate || self.libs.iter().any(|l| l.krate == k)
    }

    /// Whether def `d` is in the user crate or such a library.
    #[inline]
    pub fn in_user_crates(&self, d: u32) -> bool {
        self.f.krate.get(d as usize).is_some_and(|&k| self.is_user_crate(k))
    }

    /// Whether def `d` belongs to `core` or `alloc` (small non-generic helpers like `core::fmt::write` and
    /// `<u64 as Display>::fmt` benefit from Tier-1 inlining without touching ~37k dead `std`/`gimli`/`object` roots).
    pub fn in_core_or_alloc(&self, d: u32) -> bool {
        if let Some(p) = self.prov.as_ref() {
            return self
                .f
                .krate
                .get(d as usize)
                .and_then(|&k| p.refs.corpus.specs.get(k as usize))
                .is_some_and(|s| matches!(s.name.as_str(), "core" | "alloc"));
        }
        let path = self.path_str(d);
        path.starts_with("core::") || path.starts_with("alloc::")
    }

    /// O(1) crate gate for `special_item`: `core`, `alloc`, and `rustc_index` (`IndexVec` fast paths).
    #[inline]
    pub fn in_special_crate(&self, d: u32) -> bool {
        if let Some(p) = self.prov.as_ref() {
            return self
                .f
                .krate
                .get(d as usize)
                .and_then(|&k| p.refs.corpus.specs.get(k as usize))
                .is_some_and(|s| matches!(s.name.as_str(), "core" | "alloc" | "rustc_index"));
        }
        let path = self.path_str(d);
        path.starts_with("core::") || path.starts_with("alloc::") || path.starts_with("rustc_index::")
    }

    /// The `-C overflow-checks` of crate `k` when it is the user crate or a library compiled with it.
    #[inline]
    pub fn user_crate_ovf(&self, k: u32) -> Option<bool> {
        if let Some(kt) = self.krate_table.as_deref() {
            return kt.ovf(k);
        }
        if k == self.user_krate {
            return Some(self.user_ovf);
        }
        self.libs.iter().find(|l| l.krate == k).map(|l| l.overflow_checks)
    }

    /// The user crate is built with `-C opt-level` above 0 (`LibKrate::optimize`).
    #[inline]
    pub fn optimize(&self) -> bool {
        if let Some(kt) = self.krate_table.as_deref() {
            return kt.user_optimize();
        }
        self.libs.iter().find(|l| l.krate == self.user_krate).is_some_and(|l| l.optimize)
    }

    /// Centralized pass policy derived from `(self.opt_mode, self.is_pm_host)`, upgrading legacy `DEFAULT` callers
    /// that only toggled `LibKrate::optimize` to `O2` while always respecting explicit `FAST` / `O1..O3` / `OS` / `OZ`.
    #[inline]
    pub fn opt_policy(&self) -> crate::worklist::OptPolicy {
        let mode = if self.opt_mode == crate::worklist::opt_mode::DEFAULT && self.optimize() {
            crate::worklist::opt_mode::O2
        } else {
            self.opt_mode
        };
        let policy = crate::worklist::OptPolicy::for_mode(mode, self.is_pm_host);
        match mode {
            crate::worklist::opt_mode::DEFAULT | crate::worklist::opt_mode::FAST => policy,
            _ => policy.without_skipped(),
        }
    }

    /// The `#[link_name = ".."]` of the fn `def` (a `cfg_attr` whose predicate holds counts), if any.
    pub fn link_name(&self, def: u32) -> Option<String> {
        self.attr_str(def, "link_name")
    }

    /// The `#[linkage = ".."]` of the extern static `def`, if any.
    pub fn import_linkage(&self, def: u32) -> Option<String> {
        self.attr_str(def, "linkage")
    }

    /// The fn of the user crate exported under the symbol the foreign fn `def` imports (`#[no_mangle]` under its
    /// name, `#[export_name = ".."]`): the program defines what it imports (rustc's linker binds the import to it),
    /// so a call goes there.
    pub fn exported_fn(&mut self, def: u32) -> Option<u32> {
        self.exported_def(def).filter(|&d| matches!(self.w.kind(d), dk::FN | dk::ASSOC_FN))
    }

    /// The `compiler_builtins` implementation of a `core::num::imp::libm::*` foreign fn when `compiler_builtins`
    /// defines it for the active target: on Linux `full_availability` supplies correctly-rounded `cbrt`/`cbrtf`/`fdim`
    /// (matching `rustc` instead of glibc's 1-ULP-off `cbrt(-27.0) == -3.0000000000000004`), and on all targets
    /// supplies `fmaximum`/`fminimum`/`roundeven`/`f16`/`f128` math, `__powi*`, and complex mul/div.
    pub fn compiler_builtin_fn(&self, def: u32) -> Option<u32> {
        if !self.path_str(def).starts_with("core::num::imp::libm::") {
            return None;
        }
        let sym = self.link_name(def).unwrap_or_else(|| self.name_of(def));
        let key = sym.strip_prefix('\x01').unwrap_or(&sym);
        let module = compiler_builtin_libm_module(key);
        let path = format!("{module}::{key}");
        self.f.paths.find(&path).find(|&d| self.w.kind(d) == dk::FN)
    }

    /// The static of the program exported under the symbol the foreign static `def` imports (`extern "C" { static X:
    /// T; }` with a `#[no_mangle] static X` in the same program): it is that static.
    pub fn exported_static(&mut self, def: u32) -> Option<u32> {
        if !self.is_foreign(def) {
            return None;
        }
        self.exported_def(def).filter(|&d| self.w.kind(d) == dk::STATIC)
    }

    /// Base `m.data` offset for a synthetic Mach-O (`section$start$` / `section$end$`) or ELF (`__start_` / `__stop_`)
    /// custom-section boundary static, if `def` is such a foreign static.
    pub fn link_section_bound_offset(&self, def: u32) -> Option<u32> {
        if !self.is_foreign(def) || self.w.kind(def) != dk::STATIC {
            return None;
        }
        let raw = self.link_name(def).unwrap_or_else(|| self.name_of(def));
        let (key, is_end) = crate::item::parse_section_bound_sym(&raw, self.target.is_elf())?;
        if let Some(&(start, end)) = self.link_sections.get(&key) {
            Some(if is_end { end } else { start })
        } else if self.empty_section_off != u32::MAX {
            Some(self.empty_section_off)
        } else {
            None
        }
    }

    /// The fn or static of the user crate and its libraries exported under the symbol foreign item `def` imports.
    fn exported_def(&mut self, def: u32) -> Option<u32> {
        let sym = self.link_name(def).unwrap_or_else(|| self.name_of(def));
        let key = sym.strip_prefix('\x01').unwrap_or(&sym);
        self.exports().get(key).copied()
    }

    /// The fns and statics of the user crate and its libraries exported by symbol (`exported_def`).
    pub fn exports(&mut self) -> &FxMap<String, u32> {
        if self.exported.is_none() {
            let mut m = FxMap::default();
            for d in 0..self.w.defs.len() as u32 {
                if !self.in_user_crates(d)
                    || !matches!(self.w.kind(d), dk::FN | dk::ASSOC_FN | dk::STATIC)
                    || self.is_foreign(d)
                {
                    continue;
                }
                // (The symbol as the mangler gives it: `#[no_mangle]`, `#[export_name]`, also inside `#[unsafe(..)]`.)
                if (self.item_attr(d, "no_mangle") || self.item_attr(d, "export_name") || self.item_attr(d, "unsafe"))
                    && let Some(s) = self.fixed_symbol(d)
                {
                    let key = s.strip_prefix('_').unwrap_or(&s);
                    m.insert(key.to_string(), d);
                }
            }
            self.exported = Some(m);
        }
        self.exported.get_or_insert_default()
    }

    /// Populates `self.exported` from a pre-scanned list of candidate user/lib export defs (after `panic_handler` is
    /// set), avoiding a second full scan of `w.defs` during startup.
    pub(crate) fn init_exports(&mut self, cands: &[u32]) {
        let mut m = FxMap::default();
        for &d in cands {
            if let Some(s) = self.fixed_symbol(d) {
                let key = s.strip_prefix('_').unwrap_or(&s);
                m.insert(key.to_string(), d);
            }
        }
        self.exported = Some(m);
    }

    /// Collects `#[link(name = "..")]` libraries from the given `dk::FOREIGN_MOD` defs (`static=NAME` for
    /// `kind = "static"`).
    pub(crate) fn link_libs_of(&self, foreign_mods: &[u32]) -> Vec<String> {
        let mut v: Vec<String> = vec![];
        for &d in foreign_mods {
            for c in self.item_attr_nodes(d, "link") {
                // `link(name = "x", kind = "static", ..)`: the string after `name =`; frameworks and Windows'
                // `raw-dylib` are not libraries here.
                let text = self.attr_text(c);
                if text.contains("\"framework\"") || text.contains("\"raw-dylib\"") {
                    continue;
                }
                let Some(i) = text.find("name =") else { continue };
                let rest = &text[i + 6..];
                let Some(q0) = rest.find('"') else { continue };
                let Some(q1) = rest[q0 + 1..].find('"') else { continue };
                let mut name = rest[q0 + 1..q0 + 1 + q1].to_string();
                if text.contains("\"static\"") {
                    name.insert_str(0, "static=");
                }
                if !v.contains(&name) {
                    v.push(name);
                }
            }
        }
        v
    }

    /// The tokens of the attribute node `c` of the header AST, each followed by a space.
    fn attr_text(&self, c: usize) -> String {
        let Some(p) = self.prov.as_ref() else { return String::new() };
        let ast = &p.refs.corpus.parsed.ast;
        let (lo, hi) = (ast.tok_lo.as_slice()[c] as usize, ast.tok_hi.as_slice()[c] as usize);
        let ex = p.ex;
        let mut text = String::new();
        for t in lo..hi {
            let (Some(&a), Some(&b)) = (ex.toks.lo.get(t), ex.toks.hi.get(t)) else { break };
            text.push_str(&String::from_utf8_lossy(ex.src.text(a, b)));
            text.push(' ');
        }
        text
    }

    /// The string of the attribute `#[name = ".."]` of the item `def` (a `cfg_attr` whose predicate holds counts), also
    /// inside `#[unsafe(..)]`.
    pub fn attr_str(&self, def: u32, name: &str) -> Option<String> {
        if let Some(c) = self.item_attr_node(def, name)
            && let Some(v) = parse_attr_str(&self.attr_text(c), name)
        {
            return Some(v);
        }
        self.item_attr_nodes(def, "unsafe").find_map(|c| parse_attr_str(&self.attr_text(c), name))
    }

    /// The argument positions of `#[rustc_legacy_const_generics(i, ..)]` on the fn `def` (core_arch's intrinsics
    /// called as `vshrn_n_u16(x, 4)`: the argument at each position is the fn's next const generic argument).
    pub fn legacy_const_generics(&self, def: u32) -> Option<Vec<usize>> {
        let c = self.item_attr_node(def, "rustc_legacy_const_generics")?;
        let p = self.prov.as_ref()?;
        let ast = &p.refs.corpus.parsed.ast;
        let (lo, hi) = (ast.tok_lo.as_slice()[c] as usize, ast.tok_hi.as_slice()[c] as usize);
        let ex = p.ex;
        let mut v = vec![];
        for t in lo..hi {
            let text = String::from_utf8_lossy(ex.src.text(*ex.toks.lo.get(t)?, *ex.toks.hi.get(t)?)).into_owned();
            if let Ok(i) = text.parse::<usize>() {
                v.push(i);
            }
        }
        (!v.is_empty()).then_some(v)
    }

    /// Does the item `def` carry the outer attribute `name` (in the header AST, before expansion)?
    pub fn item_attr(&self, def: u32, name: &str) -> bool {
        match self.header_bit(def, name) {
            Some(b) => b,
            None => self.item_attr_nodes(def, name).next().is_some(),
        }
    }

    /// Whether static item `def` is declared `static mut` (conservatively `true` if AST node is unavailable).
    pub(crate) fn is_static_mut(&self, def: u32) -> bool {
        let Some(p) = self.prov.as_ref() else { return true };
        let Some(d) = self.w.defs.get(def as usize) else { return true };
        let node = d.node as usize;
        let head = p.refs.corpus.parsed.ast.head.as_slice();
        let Some(&h) = head.get(node) else { return true };
        concorde_syntax::ast::kind_of(h) != concorde_syntax::ast::STATIC
            || (concorde_syntax::ast::flags_of(h) & concorde_syntax::ast::F_MUT) != 0
    }

    /// Whether the header attribute node `c` contains a token whose source bytes equal `tok` (zero allocations).
    fn attr_has_tok(&self, c: usize, tok: &[u8]) -> bool {
        let Some(p) = self.prov.as_ref() else { return false };
        let ast = &p.refs.corpus.parsed.ast;
        let (lo, hi) = (ast.tok_lo.as_slice()[c] as usize, ast.tok_hi.as_slice()[c] as usize);
        let ex = p.ex;
        for t in lo..hi {
            let (Some(&a), Some(&b)) = (ex.toks.lo.get(t), ex.toks.hi.get(t)) else { break };
            if ex.src.text(a, b) == tok {
                return true;
            }
        }
        false
    }

    /// All cached header attribute bits (`shared::ab::H_*`) for item `def`, computed once per def per build.
    #[inline]
    pub(crate) fn header_bits(&self, def: u32) -> u32 {
        use crate::shared::ab;
        self.sh
            .attr_bits(def, ab::HEADER, || {
                let Some(p) = self.prov.as_ref() else { return 0 };
                let mut v = 0;
                let mut inline_never = false;
                for c in self.item_attr_nodes(def, "") {
                    if let Some(s) = self.f.syms.get(p.refs.corpus.parsed.ast.payload.as_slice()[c] as usize) {
                        if s == "inline" {
                            if self.attr_has_tok(c, b"never") {
                                inline_never = true;
                            } else {
                                v |= ab::H_INLINE;
                                if self.attr_has_tok(c, b"always") {
                                    v |= ab::H_INLINE_ALWAYS;
                                }
                            }
                        } else if s == "rustc_force_inline" {
                            v |= ab::H_INLINE | ab::H_INLINE_ALWAYS;
                        } else if let Some(b) = ab::header(s) {
                            v |= b;
                        }
                    }
                }
                if inline_never {
                    v &= !(ab::H_INLINE | ab::H_INLINE_ALWAYS);
                    v |= ab::H_INLINE_NEVER;
                }
                v
            })
            .unwrap_or(0)
    }

    /// Whether the item `def` carries the attribute `name` by the header's attribute bits (`shared.rs`), when `name` is
    /// one of them.
    fn header_bit(&self, def: u32, name: &str) -> Option<bool> {
        let bit = crate::shared::ab::header(name)?;
        if (def as usize) >= self.w.defs.len() {
            return None;
        }
        Some(self.header_bits(def) & bit != 0)
    }

    /// The `ATTR` node `name` of the item `def` in the spliced header AST, where `concorde-front` applied `cfg_attr`
    /// (a `cfg_attr` whose predicate holds is the attribute it stands for).
    fn item_attr_node(&self, def: u32, name: &str) -> Option<usize> {
        if self.header_bit(def, name) == Some(false) {
            return None;
        }
        self.item_attr_nodes(def, name).next()
    }

    /// Every `ATTR` node `name` of the item `def` (`item_attr_node`; every one for an empty `name`).
    fn item_attr_nodes<'s>(&'s self, def: u32, name: &'s str) -> impl Iterator<Item = usize> + 's {
        let (head, size, payload, mut c, end) = match self.prov.as_ref() {
            Some(p) => {
                let ast = &p.refs.corpus.parsed.ast;
                let (h, sz, pl) = (ast.head.as_slice(), ast.size.as_slice(), ast.payload.as_slice());
                let max_n = ast.n_nodes.min(h.len()).min(sz.len()).min(pl.len());
                if let Some(d) = self.w.defs.get(def as usize) {
                    let node = d.node as usize;
                    let e = if node < max_n { node.saturating_add(sz[node] as usize).min(max_n) } else { 0 };
                    (h, sz, pl, node.saturating_add(1), e)
                } else {
                    (&[][..], &[][..], &[][..], 0usize, 0usize)
                }
            }
            None => (&[][..], &[][..], &[][..], 0usize, 0usize),
        };
        std::iter::from_fn(move || {
            while c < end {
                let at = c;
                c += size[at].max(1) as usize;
                if concorde_syntax::ast::kind_of(head[at]) == concorde_syntax::ast::ATTR
                    && (name.is_empty() || self.f.syms.get(payload[at] as usize).is_some_and(|s| s == name))
                {
                    return Some(at);
                }
            }
            None
        })
    }

    /// The `#[global_allocator]` static of the program, if any.
    pub fn global_allocator(&mut self) -> Option<u32> {
        if let Some(g) = self.global_alloc {
            return g;
        }
        let g = (0..self.w.defs.len() as u32)
            .find(|&d| self.w.kind(d) == dk::STATIC && self.item_attr(d, "global_allocator"));
        self.global_alloc = Some(g);
        g
    }

    /// Interns a byte string in rodata (not NUL-terminated), returning its offset. (An empty one takes a byte: every
    /// item has a place of its own, `merge_data.rs`.)
    pub fn rodata(&mut self, m: &mut ModuleBuf, bytes: &[u8]) -> u32 {
        if let Some(&o) = self.strs.get(bytes) {
            return o;
        }
        let needle = if bytes.is_empty() { &[0u8][..] } else { bytes };
        if self.dirty_base_rodata > 0 {
            if let Some(pos) = m.rodata.windows(needle.len()).position(|w| w == needle) {
                let o = pos as u32;
                if pos < self.dirty_base_rodata {
                    self.strs.insert(bytes.to_vec(), o);
                }
                return o;
            }
            let o = m.add_rodata(needle, 1);
            self.log_item(o, bytes.len().max(1), 1, crate::merge::ik::RO, 0);
            return o;
        }
        let o = m.add_rodata(needle, 1);
        self.log_item(o, bytes.len().max(1), 1, crate::merge::ik::RO, 0);
        self.strs.insert(bytes.to_vec(), o);
        o
    }

    /// Interns an immutable read-only byte blob in `rodata` with alignment `align` (always `<= 16`), returning its
    /// offset in `m.rodata`. Preserves alignment in both normal builds and incremental `dirty_base_rodata` patching.
    pub fn rodata_aligned(&mut self, m: &mut ModuleBuf, bytes: &[u8], align: usize) -> u32 {
        let align = align.max(1);
        if align == 1 {
            return self.rodata(m, bytes);
        }
        let needle = if bytes.is_empty() { &[0u8][..] } else { bytes };
        if self.dirty_base_rodata > 0 {
            if needle.len() <= self.dirty_base_rodata {
                let mut pos = 0usize;
                while pos + needle.len() <= self.dirty_base_rodata {
                    if &m.rodata[pos..pos + needle.len()] == needle {
                        return pos as u32;
                    }
                    pos += align;
                }
            }
            let mut pos = self.dirty_base_rodata;
            while pos + needle.len() <= m.rodata.len() {
                if &m.rodata[pos..pos + needle.len()] == needle {
                    return pos as u32;
                }
                pos += align;
            }
            // Pad relative to `dirty_base_rodata` so `extra_rodata[o - dirty_base_rodata..]` stays aligned to `align`
            // when mapped at a 16-byte-aligned `extra_rodata_vaddr`.
            let extra_len = m.rodata.len() - self.dirty_base_rodata;
            let rem = extra_len % align;
            if rem != 0 {
                m.rodata.resize(m.rodata.len() + (align - rem), 0);
            }
            let o = m.rodata.len() as u32;
            m.rodata.extend_from_slice(needle);
            self.log_item(o, needle.len(), align, crate::merge::ik::RO, 0);
            return o;
        }
        let key = (align as u32, needle.to_vec());
        if let Some(&o) = self.ceval.ro_aligned.get(&key) {
            return o;
        }
        let o = m.add_rodata(needle, align);
        self.log_item(o, needle.len(), align, crate::merge::ik::RO, 0);
        self.ceval.ro_aligned.insert(key, o);
        o
    }

    /// Logs a data item just made (`items`).
    pub fn log_item(&mut self, off: u32, len: usize, align: usize, kind: u8, who: u32) {
        self.items.push(crate::merge::Item { off, len: len as u32, align: align as u32, kind, who });
    }

    /// Cached per-def pre-lowering `ShapeKey` erasability bitmask (`bits 0..31`, computed once per def on `Shared`).
    pub(crate) fn poly_param_mask(&mut self, def: u32) -> u32 {
        let sh = self.sh.clone();
        sh.poly_mask(def, || crate::inline::compute_poly_param_mask(self, def))
    }

    fn is_concrete_sized_pointee(&mut self, pt: u32) -> bool {
        use concorde_ty::consts::tk;
        match self.tkind(pt) {
            tk::BOOL | tk::CHAR | tk::INT | tk::UINT | tk::FLOAT | tk::PTR_CONST | tk::PTR_MUT | tk::REF
            | tk::REF_MUT | tk::FN_PTR => true,
            tk::ARRAY | tk::ADT | tk::TUPLE => self.tl(pt).is_ok_and(|x| x.l.is_sized()),
            _ => false,
        }
    }

    /// Peels up to 8 layers of sized non-`Drop`, non-`Box`, non-coroutine, non-packed single-variant struct/tuple/closure
    /// wrappers that have exactly ONE field needing drop, returning `(inner_ty, byte_offset)`.
    /// When `require_off_zero` is true (used for `func_id(kind::DROP)` / vtables), stops if the drop field's offset != 0.
    pub(crate) fn peel_single_drop_wrapper(&mut self, mut t: u32, require_off_zero: bool) -> (u32, u32) {
        use concorde_layout::data::{FieldsShape, Variants};
        use concorde_layout::tycx::Kind;
        let mut total_off = 0u32;
        for _ in 0..8 {
            if self.is_unsized(t)
                || self.has_drop_impl(t)
                || self.box_inner(t).is_some()
                || self.tcx().coro_of(t).is_some()
            {
                break;
            }
            let fs = match self.kind_of(t) {
                Kind::Adt(a) if a.variants.len() == 1 && a.repr.pack.is_none() => a.variants[0].clone(),
                Kind::Tuple(v) | Kind::Closure(v) => v,
                _ => break,
            };
            let mut single: Option<(usize, u32)> = None;
            let mut multiple = false;
            for (fi, ft) in fs.into_iter().enumerate() {
                if self.needs_drop(ft) {
                    if single.is_some() {
                        multiple = true;
                        break;
                    }
                    single = Some((fi, ft));
                }
            }
            let Some((fi, ft)) = single else { break };
            if multiple || self.is_unsized(ft) {
                break;
            }
            let Ok(tl) = self.tl(t) else { break };
            if matches!(tl.l.variants, Variants::Multiple { .. }) {
                break;
            }
            let FieldsShape::Arbitrary { offsets, .. } = &tl.l.fields else { break };
            let Some(&off64) = offsets.get(fi) else { break };
            let off = off64 as u32;
            if require_off_zero && off != 0 {
                break;
            }
            total_off = total_off.saturating_add(off);
            t = ft;
        }
        (t, total_off)
    }

    /// Maps a single concrete type argument `t` to a physically identical canonical type (exact same `size`, `align`,
    /// `BackendRepr::Scalar(prim, valid_range)` / ZST / POD, `is_sized`, and `freeze`), or returns `t` unchanged.
    /// When `allow_drop` (`POLY_DROP_FREE`) is true, `needs_drop(t)` types are eligible; when `ignore_niche`
    /// (`POLY_NICHE_FREE`) is true, `largest_niche` is unobservable and any sized `(size, align)` aggregate maps to `[uN; k]`.
    fn canonicalize_shape_ty(&mut self, t: u32, depth: u32, allow_drop: bool, ignore_niche: bool) -> u32 {
        use concorde_ty::consts::{CONST_TAG, tk, ty};
        if t == 0 || (t & CONST_TAG) != 0 || depth > 2 {
            return t;
        }
        let kd = self.tkind(t);
        match kd {
            tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => {
                let Some(pt) = self.pointee(t) else {
                    return t;
                };
                if pt != ty::UINT0 && self.is_concrete_sized_pointee(pt) {
                    return self.tcx().mk(kd, ty::UINT0, 0);
                }
                if self.tkind(pt) == tk::SLICE {
                    let elem = self.ent(pt)[1];
                    let ce = self.canonicalize_shape_ty(elem, depth + 1, allow_drop, ignore_niche);
                    if ce != elem {
                        let sl = self.tcx().mk(tk::SLICE, ce, 0);
                        return self.tcx().mk(kd, sl, 0);
                    }
                }
                t
            }
            tk::ADT | tk::TUPLE | tk::ARRAY => {
                if (!allow_drop && self.needs_drop(t)) || !self.freeze(t) {
                    return t;
                }
                let Ok(tl) = self.tl(t) else {
                    return t;
                };
                canonical_inert_layout_ty(self.tcx(), kd, t, &tl.l, tl.size, tl.align, ignore_niche)
            }
            _ => t,
        }
    }

    /// Canonicalizes erasable generic arguments (`mask` bit `i`) to physically identical canonical types (`ShapeKey`
    /// polymorphization) before `fids` lookup & shard claiming.
    fn canonicalize_poly_shape_args(&mut self, args: &mut [u32], mask: u32) {
        let allow_drop = (mask & crate::inline::POLY_DROP_FREE) != 0;
        let ignore_niche = (mask & crate::inline::POLY_NICHE_FREE) != 0;
        let param_mask = mask & crate::inline::POLY_PARAM_BITS;
        for (i, a) in args.iter_mut().enumerate() {
            if i >= 29 || (param_mask & (1u32 << i)) == 0 {
                continue;
            }
            *a = self.canonicalize_shape_ty(*a, 0, allow_drop, ignore_niche);
        }
    }
    /// Object-file leading symbol prefix (`"_"` on Mach-O, `""` on ELF).
    #[inline]
    pub(crate) fn sym_prefix(&self) -> &'static str {
        self.target.sym_prefix
    }

    /// Formats `sym` for the active target's object format (`obj_symbol`).
    #[inline]
    pub(crate) fn obj_symbol(&self, sym: &str) -> String {
        obj_symbol(self.target.sym_prefix, sym)
    }

    /// Imports an unprefixed C / runtime symbol (e.g. `"memcpy"`, `"_Unwind_Resume"`, `"__udivti3"`) using the active
    /// target's symbol prefix (`"_"` on Mach-O, `""` on ELF), without heap allocation for short names.
    #[inline]
    pub(crate) fn import_c(&self, m: &mut ModuleBuf, sym: &str) -> concorde_codegen::ir::Import {
        if let Some(raw) = sym.strip_prefix('\x01') {
            return m.import(raw);
        }
        let prefix = self.target.sym_prefix;
        if prefix.is_empty() {
            return m.import(sym);
        }
        let n = prefix.len() + sym.len();
        if n <= 64 {
            let mut buf = [0u8; 64];
            buf[..prefix.len()].copy_from_slice(prefix.as_bytes());
            buf[prefix.len()..n].copy_from_slice(sym.as_bytes());
            let s = std::str::from_utf8(&buf[..n]).unwrap();
            return m.import(s);
        }
        m.import(&format!("{prefix}{sym}"))
    }
}

/// Formats a Rust `#[export_name]` / `#[link_name]` / C symbol for `prefix` (`"_"` on Mach-O, `""` on ELF): LLVM's
/// `\x01` prefix suppresses any leading prefix for literal linker symbols (`objc2`, `std`).
pub(crate) fn obj_symbol(prefix: &str, sym: &str) -> String {
    match sym.strip_prefix('\x01') {
        Some(raw) => raw.to_string(),
        None if prefix.is_empty() => sym.to_string(),
        None => format!("{prefix}{sym}"),
    }
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn parse_escaped_char(bytes: &[u8], i: &mut usize) -> Option<char> {
    let b = *bytes.get(*i)?;
    *i += 1;
    Some(match b {
        b'n' => '\n',
        b'r' => '\r',
        b't' => '\t',
        b'0' => '\0',
        b'\\' => '\\',
        b'"' => '"',
        b'\'' => '\'',
        b'x' => {
            let hex = std::str::from_utf8(bytes.get(*i..*i + 2)?).ok()?;
            *i += 2;
            u8::from_str_radix(hex, 16).ok()? as char
        }
        b'u' => {
            if *bytes.get(*i)? != b'{' {
                return None;
            }
            *i += 1;
            let start = *i;
            while *i < bytes.len() && bytes[*i] != b'}' {
                *i += 1;
            }
            let hex = std::str::from_utf8(bytes.get(start..*i)?).ok()?;
            if *bytes.get(*i)? != b'}' {
                return None;
            }
            *i += 1;
            let clean: String = hex.chars().filter(|&c| c != '_').collect();
            char::from_u32(u32::from_str_radix(&clean, 16).ok()?)?
        }
        other => other as char,
    })
}

fn parse_rust_str(text: &str, i: &mut usize) -> Option<String> {
    let bytes = text.as_bytes();
    let b = *bytes.get(*i)?;
    if b == b'"' {
        *i += 1;
        let mut out = String::new();
        while *i < bytes.len() {
            match bytes[*i] {
                b'"' => {
                    *i += 1;
                    return Some(out);
                }
                b'\\' => {
                    *i += 1;
                    out.push(parse_escaped_char(bytes, i)?);
                }
                _ => {
                    let ch = text[*i..].chars().next()?;
                    *i += ch.len_utf8();
                    out.push(ch);
                }
            }
        }
        return None;
    }
    if b == b'r' {
        let mut j = *i + 1;
        let mut hashes = 0usize;
        while j < bytes.len() && bytes[j] == b'#' {
            hashes += 1;
            j += 1;
        }
        if j < bytes.len() && bytes[j] == b'"' {
            j += 1;
            let start = j;
            while j < bytes.len() {
                if bytes[j] == b'"' && bytes[j + 1..].starts_with(&vec![b'#'; hashes]) {
                    let s = text[start..j].to_string();
                    *i = j + 1 + hashes;
                    return Some(s);
                }
                j += 1;
            }
        }
    }
    None
}

fn parse_rust_char(text: &str, i: &mut usize) -> Option<char> {
    let bytes = text.as_bytes();
    if bytes.get(*i) != Some(&b'\'') {
        return None;
    }
    *i += 1;
    let ch = if bytes.get(*i) == Some(&b'\\') {
        *i += 1;
        parse_escaped_char(bytes, i)?
    } else {
        let c = text[*i..].chars().next()?;
        *i += c.len_utf8();
        c
    };
    if bytes.get(*i) == Some(&b'\'') {
        *i += 1;
        Some(ch)
    } else {
        None
    }
}

fn skip_ws(bytes: &[u8], i: &mut usize) {
    while *i < bytes.len() && bytes[*i].is_ascii_whitespace() {
        *i += 1;
    }
}

fn scan_attr_ident(text: &str, name: &str, want_eq: bool) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        skip_ws(bytes, &mut i);
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'"' || (bytes[i] == b'r' && bytes.get(i + 1).is_some_and(|&c| c == b'"' || c == b'#')) {
            if parse_rust_str(text, &mut i).is_none() {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'\'' {
            if parse_rust_char(text, &mut i).is_none() {
                i += 1;
            }
            continue;
        }
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && is_ident_byte(bytes[i]) {
                i += 1;
            }
            if &text[start..i] == name {
                let mut j = i;
                skip_ws(bytes, &mut j);
                let has_eq = bytes.get(j) == Some(&b'=');
                if has_eq == want_eq {
                    return Some(if want_eq { j + 1 } else { j });
                }
            }
            continue;
        }
        i += 1;
    }
    None
}

/// Whether attribute token text `text` carries bare flag `name` (outside string literals and not as `name = ...`).
pub(crate) fn parse_attr_flag(text: &str, name: &str) -> bool {
    scan_attr_ident(text, name, false).is_some()
}

/// Extracts the string value of `name = <str | concat!(...)>` from tokenized outer attribute text `text` (handles
/// multi-item `#[unsafe(a = "..", b = "..")]`, raw strings, escapes, and `concat!(...)` including commas inside
/// string literals).
pub(crate) fn parse_attr_str(text: &str, name: &str) -> Option<String> {
    let mut i = scan_attr_ident(text, name, true)?;
    skip_ws(text.as_bytes(), &mut i);
    parse_attr_value_expr(text, &mut i)
}

fn parse_attr_value_expr(text: &str, i: &mut usize) -> Option<String> {
    let bytes = text.as_bytes();
    skip_ws(bytes, i);
    if let Some(s) = parse_rust_str(text, i) {
        return Some(s);
    }
    // Optional path before `concat!` (e.g. `core::concat!(...)`, `$crate::__macro_helpers::concat!(...)`).
    let mut j = *i;
    loop {
        skip_ws(bytes, &mut j);
        if bytes.get(j) == Some(&b'$') {
            j += 1;
        }
        let start = j;
        while j < bytes.len() && is_ident_byte(bytes[j]) {
            j += 1;
        }
        let seg = &text[start..j];
        if seg.is_empty() {
            return None;
        }
        skip_ws(bytes, &mut j);
        if bytes.get(j..j + 2) == Some(b"::") {
            j += 2;
            continue;
        }
        if seg != "concat" || bytes.get(j) != Some(&b'!') {
            return None;
        }
        j += 1;
        break;
    }
    skip_ws(bytes, &mut j);
    let close = match *bytes.get(j)? {
        b'(' => b')',
        b'[' => b']',
        b'{' => b'}',
        _ => return None,
    };
    j += 1;
    let mut out = String::new();
    loop {
        skip_ws(bytes, &mut j);
        if j >= bytes.len() {
            return None;
        }
        if bytes[j] == close {
            *i = j + 1;
            return Some(out);
        }
        if bytes[j] == b',' {
            j += 1;
            continue;
        }
        if let Some(s) = parse_rust_str(text, &mut j) {
            out.push_str(&s);
        } else if let Some(ch) = parse_rust_char(text, &mut j) {
            out.push(ch);
        } else {
            let start = j;
            while j < bytes.len() && !matches!(bytes[j], b',' | b')' | b']' | b'}') && !bytes[j].is_ascii_whitespace()
            {
                j += 1;
            }
            if j == start {
                return None;
            }
            let tok = &text[start..j];
            // Strip Rust integer literal suffixes (`2usize` -> `2`).
            let cleaned = if tok.as_bytes()[0].is_ascii_digit() {
                tok.find(|c: char| matches!(c, 'i' | 'u')).map_or(tok, |k| &tok[..k]).replace('_', "")
            } else {
                tok.to_string()
            };
            out.push_str(&cleaned);
        }
    }
}

/// Pure layout-to-canonical-type mapping for `ADT | TUPLE | ARRAY` types: preserves exact `size`, `align`, `is_sized`,
/// `!uninhabited`, `BackendRepr::Scalar(prim, valid_range)`, and niche (unless `ignore_niche` certifies the caller
/// never places the param inside a multi-variant enum).
fn canonical_inert_layout_ty(
    tcx: &mut concorde_ty::solve_cpu::Tcx,
    kd: u32,
    t: u32,
    l: &concorde_layout::Layout,
    size: u32,
    align: u32,
    ignore_niche: bool,
) -> u32 {
    use concorde_layout::abi::{Float, Integer, Primitive, Scalar};
    use concorde_layout::data::BackendRepr;
    use concorde_ty::consts::{ck, tk, ty};
    if !l.is_sized() || l.uninhabited {
        return t;
    }
    if size == 0 && align == 1 {
        return ty::UNIT;
    }
    let mk_pod_array = |tcx: &mut concorde_ty::solve_cpu::Tcx| -> u32 {
        if size >= 1 && size <= 4096 && matches!(align, 1 | 2 | 4 | 8 | 16) && size.is_multiple_of(align) {
            let (elem, count) = match align {
                1 => (ty::UINT0, size),
                2 => (ty::UINT0 + 1, size / 2),
                4 => (ty::UINT0 + 2, size / 4),
                8 => (ty::UINT0 + 3, size / 8),
                _ => (ty::UINT0 + 4, size / 16),
            };
            if kd == tk::ARRAY && tcx.ent(t)[1] == elem {
                return t;
            }
            let len = tcx.intern_list(&[ck::VALUE, ty::UINT0 + 5, count, 0]);
            return tcx.mk(tk::ARRAY, elem, len);
        }
        t
    };
    let BackendRepr::Scalar(Scalar::Initialized { value, valid_range }) = l.backend_repr else {
        // Any no-niche (or niche-free) POD (`1..=4096` B, align `1/2/4/8/16`, `size % align == 0`) has identical Rust
        // ABI (`Abi::of` depends strictly on `size`) and layout to `[u8/u16/u32/u64/u128; size / align]`.
        if ignore_niche || l.largest_niche.is_none() {
            return mk_pod_array(tcx);
        }
        return t;
    };
    let psz = value.size() as u32;
    if size != psz || align != psz {
        return if ignore_niche { mk_pod_array(tcx) } else { t };
    }
    let full_max = match psz {
        1 => u8::MAX as u128,
        2 => u16::MAX as u128,
        4 => u32::MAX as u128,
        8 => u64::MAX as u128,
        16 => u128::MAX,
        _ => return t,
    };
    let full = valid_range.start == 0 && valid_range.end == full_max;
    if full || ignore_niche {
        match value {
            Primitive::Int(Integer::I8, false) => ty::UINT0,
            Primitive::Int(Integer::I16, false) => ty::UINT0 + 1,
            Primitive::Int(Integer::I32, false) => ty::UINT0 + 2,
            Primitive::Int(Integer::I64, false) => ty::UINT0 + 3,
            Primitive::Int(Integer::I128, false) => ty::UINT0 + 4,
            Primitive::Int(Integer::I8, true) => ty::INT0,
            Primitive::Int(Integer::I16, true) => ty::INT0 + 1,
            Primitive::Int(Integer::I32, true) => ty::INT0 + 2,
            Primitive::Int(Integer::I64, true) => ty::INT0 + 3,
            Primitive::Int(Integer::I128, true) => ty::INT0 + 4,
            Primitive::Float(Float::F32) => ty::FLOAT0 + 1,
            Primitive::Float(Float::F64) => ty::FLOAT0 + 2,
            Primitive::Pointer => tcx.mk(tk::PTR_CONST, ty::UINT0, 0),
            _ => t,
        }
    } else if matches!(value, Primitive::Pointer) && valid_range.start == 1 && valid_range.end == full_max {
        // Exact match for `NonNull<T>` / `Unique<T>` / `Box<T>` / `Arc<T>` / `ManuallyDrop<&T>`: 8B non-null ptr.
        tcx.mk(tk::REF, ty::UINT0, 0)
    } else {
        t
    }
}

/// Pure helper mirroring `Cx::canonicalize_poly_ptr_args` for unit testing on a standalone `Tcx`.
#[cfg(test)]
fn canonicalize_poly_ptr_arg_in(tcx: &mut concorde_ty::solve_cpu::Tcx, t: u32, is_sized_adt: impl Fn(u32) -> bool) -> u32 {
    use concorde_ty::consts::{CONST_TAG, tk, ty};
    if t == 0 || (t & CONST_TAG) != 0 {
        return t;
    }
    let e = tcx.ent(t);
    let kd = e[0];
    if !matches!(kd, tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT) {
        return t;
    }
    let pt = e[1];
    if pt == 0 || pt == ty::UINT0 {
        return t;
    }
    let pt_kd = tcx.ent(pt)[0];
    let sized = match pt_kd {
        tk::BOOL | tk::CHAR | tk::INT | tk::UINT | tk::FLOAT | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT
        | tk::FN_PTR => true,
        tk::ARRAY | tk::ADT | tk::TUPLE => is_sized_adt(pt),
        _ => false,
    };
    if sized { tcx.mk(kd, ty::UINT0, 0) } else { t }
}

/// Maps a `core::num::imp::libm::*` symbol name to its owning `compiler_builtins` module path.
fn compiler_builtin_libm_module(key: &str) -> &'static str {
    if key.starts_with("__powi") {
        "compiler_builtins::float::pow"
    } else if key.starts_with("__mul") || key.starts_with("__rust_mul") {
        "compiler_builtins::float::complex::mul"
    } else if key.starts_with("__div") || key.starts_with("__rust_div") {
        "compiler_builtins::float::complex::div"
    } else {
        "compiler_builtins::math::full_availability"
    }
}

#[cfg(test)]
mod tests {
    use super::{canonical_inert_layout_ty, canonicalize_poly_ptr_arg_in, obj_symbol, parse_attr_flag, parse_attr_str};
    use concorde_ty::consts::{CONST_TAG, tk, ty};
    use concorde_ty::interner::TyView;
    use concorde_ty::solve_cpu::Tcx;

    #[test]
    fn parse_attr_str_handles_unsafe_multi_item_concat_raw_and_escapes() {
        assert_eq!(
            parse_attr_str("# [ unsafe ( link_section = \"__DATA,__mod_init_func\" ) ] ", "link_section").as_deref(),
            Some("__DATA,__mod_init_func"),
        );
        // Multi-item `#[unsafe(...)]`: must read the value of the named key, not the first string literal.
        let multi = "# [ unsafe ( export_name = \"foo\" , link_section = \"__DATA,__mod_init_func\" ) ] ";
        assert_eq!(parse_attr_str(multi, "export_name").as_deref(), Some("foo"));
        assert_eq!(parse_attr_str(multi, "link_section").as_deref(), Some("__DATA,__mod_init_func"));
        assert!(!parse_attr_flag(multi, "no_mangle"));
        // Commas inside string literals of `concat!(...)` must not split the argument.
        assert_eq!(
            parse_attr_str("# [ unsafe ( link_section = concat ! ( \"__DATA,\" , \"__mod_init_func\" ) ) ] ", "link_section")
                .as_deref(),
            Some("__DATA,__mod_init_func"),
        );
        // `core_arch` SVE `link_name = concat!("llvm..nxv", 2, "i1")`.
        assert_eq!(
            parse_attr_str("# [ link_name = concat ! ( \"llvm..nxv\" , 2 , \"i1\" ) ] ", "link_name").as_deref(),
            Some("llvm..nxv2i1"),
        );
        // `objc2` path-qualified `concat!` with `\x01` escape.
        let objc = "# [ export_name = $crate :: __macro_helpers :: concat ! ( \"\\x01L_OBJC_IMAGE_INFO_\" , \"deadbeef\" ) ] ";
        let parsed = parse_attr_str(objc, "export_name").expect("objc export_name");
        assert_eq!(parsed, "\x01L_OBJC_IMAGE_INFO_deadbeef");
        assert_eq!(obj_symbol("_", &parsed), "L_OBJC_IMAGE_INFO_deadbeef");
        assert_eq!(obj_symbol("", &parsed), "L_OBJC_IMAGE_INFO_deadbeef");
        assert_eq!(obj_symbol("_", "regular_sym"), "_regular_sym");
        assert_eq!(obj_symbol("", "regular_sym"), "regular_sym");
        // Raw strings and `no_mangle` flag must not false-match inside string values.
        assert_eq!(
            parse_attr_str("# [ unsafe ( link_section = r#\"__DATA,__objc_selrefs,literal_pointers\"# ) ] ", "link_section")
                .as_deref(),
            Some("__DATA,__objc_selrefs,literal_pointers"),
        );
        assert!(!parse_attr_flag("# [ unsafe ( link_section = \"no_mangle\" ) ] ", "no_mangle"));
        assert!(parse_attr_flag("# [ unsafe ( no_mangle , link_section = \"__DATA,__data\" ) ] ", "no_mangle"));
    }

    #[test]
    fn poly_ptr_canonicalize_collapses_sized_thin_ptrs_and_preserves_fat_ptrs() {
        let mut ents = vec![[0u32; 4]; ty::N_PRESEEDED as usize];
        ents[ty::BOOL as usize] = [tk::BOOL, 0, 0, 0];
        ents[ty::CHAR as usize] = [tk::CHAR, 0, 0, 0];
        ents[ty::STR as usize] = [tk::STR, 0, 0, 0];
        ents[ty::INT0 as usize] = [tk::INT, 0, 0, 0];
        ents[(ty::INT0 + 3) as usize] = [tk::INT, 3, 0, 0]; // i64
        ents[ty::UINT0 as usize] = [tk::UINT, 0, 0, 0]; // u8
        ents[(ty::FLOAT0 + 2) as usize] = [tk::FLOAT, 2, 0, 0]; // f64
        let mut tcx = Tcx::from_view(TyView { ents: &ents, pool: &[0], n_types: ents.len() }, 1);

        let adt_sized = tcx.adt(100, &[]);
        let adt_unsized = tcx.adt(101, &[]);
        let slice_u8 = tcx.mk(tk::SLICE, ty::UINT0, 0);
        let is_sized = |pt: u32| pt == adt_sized;

        // Distinct sized thin pointers collapse to the exact same canonical `*const u8` / `&u8` / `*mut u8` / `&mut u8`.
        let p_i64 = tcx.mk(tk::PTR_CONST, ty::INT0 + 3, 0);
        let p_adt = tcx.mk(tk::PTR_CONST, adt_sized, 0);
        let p_u8 = tcx.mk(tk::PTR_CONST, ty::UINT0, 0);
        assert_eq!(canonicalize_poly_ptr_arg_in(&mut tcx, p_i64, is_sized), p_u8);
        assert_eq!(canonicalize_poly_ptr_arg_in(&mut tcx, p_adt, is_sized), p_u8);

        let r_f64 = tcx.mk(tk::REF, ty::FLOAT0 + 2, 0);
        let r_adt = tcx.mk(tk::REF, adt_sized, 0);
        let r_u8 = tcx.mk(tk::REF, ty::UINT0, 0);
        assert_eq!(canonicalize_poly_ptr_arg_in(&mut tcx, r_f64, is_sized), r_u8);
        assert_eq!(canonicalize_poly_ptr_arg_in(&mut tcx, r_adt, is_sized), r_u8);

        // Fat pointers (`&str`, `&[u8]`, `*const UnsizedAdt`) and const args MUST NOT collapse!
        let r_str = tcx.mk(tk::REF, ty::STR, 0);
        let r_slice = tcx.mk(tk::REF, slice_u8, 0);
        let p_unsized = tcx.mk(tk::PTR_CONST, adt_unsized, 0);
        assert_eq!(canonicalize_poly_ptr_arg_in(&mut tcx, r_str, is_sized), r_str);
        assert_eq!(canonicalize_poly_ptr_arg_in(&mut tcx, r_slice, is_sized), r_slice);
        assert_eq!(canonicalize_poly_ptr_arg_in(&mut tcx, p_unsized, is_sized), p_unsized);
        assert_eq!(canonicalize_poly_ptr_arg_in(&mut tcx, CONST_TAG | 42, is_sized), CONST_TAG | 42);
    }

    #[test]
    fn shape_key_canonicalizes_newtypes_nonnull_zst_and_pods_while_preserving_niches_and_uninhabited() {
        use concorde_layout::abi::{Integer, Niche, Primitive, Scalar, WrappingRange};
        use concorde_layout::data::{BackendRepr, Layout};
        let mut ents = vec![[0u32; 4]; ty::N_PRESEEDED as usize];
        ents[ty::UINT0 as usize] = [tk::UINT, 0, 0, 0];
        ents[(ty::UINT0 + 2) as usize] = [tk::UINT, 2, 0, 0]; // u32
        ents[(ty::UINT0 + 3) as usize] = [tk::UINT, 3, 0, 0]; // u64
        ents[(ty::UINT0 + 4) as usize] = [tk::UINT, 4, 0, 0]; // u128
        ents[(ty::UINT0 + 5) as usize] = [tk::UINT, 5, 0, 0]; // usize
        ents[ty::UNIT as usize] = [tk::TUPLE, 1, 0, 0];
        let mut tcx = Tcx::from_view(TyView { ents: &ents, pool: &[0, 0], n_types: ents.len() }, 1);
        let adt_a = tcx.adt(200, &[]);
        let adt_b = tcx.adt(201, &[]);

        // 1. Newtype `struct StateID(u32)` -> `u32`.
        let l_u32 = Layout::scalar(Scalar::unit(Primitive::Int(Integer::I32, false)));
        assert_eq!(canonical_inert_layout_ty(&mut tcx, tk::ADT, adt_a, &l_u32, 4, 4, false), ty::UINT0 + 2);
        assert_eq!(canonical_inert_layout_ty(&mut tcx, tk::ADT, adt_b, &l_u32, 4, 4, false), ty::UINT0 + 2);

        // 2. Over-aligned `#[repr(align(16))] struct Aligned(u32)` MUST NOT collapse when niche-sensitive,
        //    but collapses to `[u128; 1]` under `ignore_niche` (`size == 16, align == 16`).
        assert_eq!(canonical_inert_layout_ty(&mut tcx, tk::ADT, adt_a, &l_u32, 16, 16, false), adt_a);
        let c_al16 = canonical_inert_layout_ty(&mut tcx, tk::ADT, adt_a, &l_u32, 16, 16, true);
        assert_eq!(tcx.ent(c_al16)[0], tk::ARRAY);
        assert_eq!(tcx.ent(c_al16)[1], ty::UINT0 + 4);

        // 3. `NonNull<T>` / `Box<T>` (non-null pointer scalar `1..=u64::MAX`) -> `&u8`.
        let l_nn = Layout::scalar(Scalar::Initialized {
            value: Primitive::Pointer,
            valid_range: WrappingRange { start: 1, end: u64::MAX as u128 },
        });
        let r_u8 = tcx.mk(tk::REF, ty::UINT0, 0);
        assert_eq!(canonical_inert_layout_ty(&mut tcx, tk::ADT, adt_a, &l_nn, 8, 8, false), r_u8);

        // 4. Custom niche enum (`0..=3` in 1 byte) MUST NOT collapse when niche-sensitive, collapses to `u8` when niche-free.
        let l_enum = Layout::scalar(Scalar::Initialized {
            value: Primitive::Int(Integer::I8, false),
            valid_range: WrappingRange { start: 0, end: 3 },
        });
        assert_eq!(canonical_inert_layout_ty(&mut tcx, tk::ADT, adt_a, &l_enum, 1, 1, false), adt_a);
        assert_eq!(canonical_inert_layout_ty(&mut tcx, tk::ADT, adt_a, &l_enum, 1, 1, true), ty::UINT0);

        // 5. Align-1 inhabited ZST -> `()`, align-8 ZST & uninhabited `Void` preserved!
        let l_zst = Layout::unit(true);
        assert_eq!(canonical_inert_layout_ty(&mut tcx, tk::ADT, adt_a, &l_zst, 0, 1, false), ty::UNIT);
        assert_eq!(canonical_inert_layout_ty(&mut tcx, tk::ADT, adt_a, &l_zst, 0, 8, false), adt_a);
        let l_void = Layout::never_type();
        assert_eq!(canonical_inert_layout_ty(&mut tcx, tk::ADT, adt_a, &l_void, 0, 1, false), adt_a);

        // 6. Inert 16B align-8 POD (`Span`, no niche) -> `[u64; 2]`; 64B align-16 POD (`Mat4`) -> `[u128; 4]`.
        let mut l_pod16 = Layout::unit(true);
        l_pod16.size = 16;
        l_pod16.align = 8;
        l_pod16.backend_repr = BackendRepr::Memory { sized: true };
        let c1 = canonical_inert_layout_ty(&mut tcx, tk::ADT, adt_a, &l_pod16, 16, 8, false);
        let c2 = canonical_inert_layout_ty(&mut tcx, tk::ADT, adt_b, &l_pod16, 16, 8, false);
        assert_eq!(c1, c2);
        assert_ne!(c1, adt_a);
        assert_eq!(tcx.ent(c1)[0], tk::ARRAY);
        assert_eq!(tcx.ent(c1)[1], ty::UINT0 + 3);
        let mut l_mat4 = Layout::unit(true);
        l_mat4.size = 64;
        l_mat4.align = 16;
        l_mat4.backend_repr = BackendRepr::Memory { sized: true };
        let cm = canonical_inert_layout_ty(&mut tcx, tk::ADT, adt_a, &l_mat4, 64, 16, false);
        assert_eq!(tcx.ent(cm)[0], tk::ARRAY);
        assert_eq!(tcx.ent(cm)[1], ty::UINT0 + 4);

        // 7. 16B aggregate WITH a niche MUST NOT collapse when niche-sensitive, collapses to `[u64; 2]` when niche-free.
        let mut l_pod16_niche = l_pod16;
        l_pod16_niche.largest_niche = Some(Niche {
            offset: 0,
            value: Primitive::Pointer,
            valid_range: WrappingRange { start: 1, end: u64::MAX as u128 },
        });
        assert_eq!(canonical_inert_layout_ty(&mut tcx, tk::ADT, adt_a, &l_pod16_niche, 16, 8, false), adt_a);
        assert_eq!(canonical_inert_layout_ty(&mut tcx, tk::ADT, adt_a, &l_pod16_niche, 16, 8, true), c1);
    }

    #[test]
    fn compiler_builtin_libm_module_routes_math_powi_and_complex() {
        use super::compiler_builtin_libm_module;
        assert_eq!(compiler_builtin_libm_module("cbrt"), "compiler_builtins::math::full_availability");
        assert_eq!(compiler_builtin_libm_module("cbrtf"), "compiler_builtins::math::full_availability");
        assert_eq!(compiler_builtin_libm_module("fdim"), "compiler_builtins::math::full_availability");
        assert_eq!(compiler_builtin_libm_module("roundeven"), "compiler_builtins::math::full_availability");
        assert_eq!(compiler_builtin_libm_module("fmaximum"), "compiler_builtins::math::full_availability");
        assert_eq!(compiler_builtin_libm_module("__powidf2"), "compiler_builtins::float::pow");
        assert_eq!(compiler_builtin_libm_module("__powisf2"), "compiler_builtins::float::pow");
        assert_eq!(compiler_builtin_libm_module("__muldc3"), "compiler_builtins::float::complex::mul");
        assert_eq!(compiler_builtin_libm_module("__rust_mulhc3"), "compiler_builtins::float::complex::mul");
        assert_eq!(compiler_builtin_libm_module("__divsc3"), "compiler_builtins::float::complex::div");
        assert_eq!(compiler_builtin_libm_module("__rust_divtc3"), "compiler_builtins::float::complex::div");
    }

    #[test]
    fn krate_table_matches_linear_libs_scan_exact() {
        use super::KrateTable;
        use crate::inst::LibKrate;
        let mk = |krate, overflow_checks, optimize| LibKrate {
            krate,
            file: String::new(),
            root: std::path::PathBuf::new(),
            overflow_checks,
            disambiguator: 0,
            optimize,
        };
        let libs = vec![mk(4, true, false), mk(7, false, true), mk(4, false, true), mk(12, false, false)];
        // user_krate = 7 with user_ovf = true overrides lib[1].overflow_checks = false, while keeping optimize = true.
        let kt = KrateTable::build(7, true, &libs);
        assert!(kt.user_optimize());
        for k in [0u32, 3, 4, 7, 12, 99, u32::MAX] {
            let exp_user = k == 7 || libs.iter().any(|l| l.krate == k);
            let exp_ovf = if k == 7 { Some(true) } else { libs.iter().find(|l| l.krate == k).map(|l| l.overflow_checks) };
            assert_eq!(kt.is_user(k), exp_user, "is_user mismatch for krate {k}");
            assert_eq!(kt.ovf(k), exp_ovf, "ovf mismatch for krate {k}");
        }
        let kt_no_opt = KrateTable::build(12, false, &libs);
        assert!(!kt_no_opt.user_optimize());
        assert_eq!(kt_no_opt.ovf(12), Some(false));
    }
}
