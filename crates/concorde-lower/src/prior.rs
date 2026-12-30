//! Lowering on top of a prior lowering of the same world (docs/LOWER.md, "On the macro host's lowering").
//!
//! A program and its macro host share one world (concorde-driver `pm/share.rs`): the host's world is a prefix of the
//! program's (the same nodes and defs), but the program's interner is the host's spelled again
//! (`concorde_check::remap`), with types of its own between them. The host's lowering keeps what a later lowering needs
//! to start from its merged module (`Prior`, `Opts::keep`); the program's lowering takes that module as its base
//! (`OnPrior`): a function the host lowered is found by its key (`OnPrior::find`, in `Cx::func_id`) and not lowered
//! again. Only the program's roots and the instances the host does not have are lowered, by shards that copy none of the
//! base's ops (`merge::fork`); the merge places them after it, and the replay of what `main` reaches (`refs.rs`, over
//! the host's logs and the program's) and the strip plan run over both.
//!
//! Finding a key: the host's shards named every instance they claimed by its canonical form (`canon.rs`), relative to
//! their shared prefix of the host's interner. A key of the program is written in the same terms (`HostOlds`): a type
//! of the program that is one of the host's prefix types (the remap's inverse) by the host's id, a list by the host's
//! id when the host's prefix holds the same words, the rest spelled out, defs in the host's numbering. The form equals
//! the host's exactly when the instance is the same (a program type that is no host type is spelled out on both
//! sides, as the shard that made it spelled it). A key with no form (an anonymous const) is lowered again.

use crate::canon::{self, Lk, Olds, OldsIn, Prefix};
use crate::inst::{Key, kind};
use crate::merge::Shift;
use crate::refs::Refs;
use crate::worklist::{Stub, What, class};
use concorde_check::on_demand::ON_DEMAND_CLOSURE_BIT;
use concorde_check::remap::DefMap;
use concorde_codegen::ir::FuncId;
use concorde_ty::consts::{CONST_TAG, EMPTY_LIST, UNSET, ck};
use concorde_ty::solve_cpu::Tcx;
use concorde_ty::solve_cpu::tcx::{FxMap, dyn_parts};
use std::collections::hash_map::Entry;
use std::sync::Arc;

const OVERFLOW_CLOSURE_BIT: u32 = 1 << 29;
const CLOSURE_SHIFT: u32 = 9;
const MULTI_TAG: u32 = 0x8000_0000;

/// Flat hash -> form-index table storing single hits inline (`u32`, zero per-entry `Vec` allocations) and spilling
/// only rare 64-bit hash collisions to `multi`.
#[derive(Default)]
pub(crate) struct FormIndex {
    map: FxMap<u64, u32>,
    multi: Vec<Vec<u32>>,
}

impl FormIndex {
    pub(crate) fn with_capacity(cap: usize) -> Self {
        Self { map: FxMap::with_capacity_and_hasher(cap, Default::default()), multi: Vec::new() }
    }

    #[inline]
    pub(crate) fn reserve(&mut self, additional: usize) {
        self.map.reserve(additional);
    }

    #[inline]
    pub(crate) fn push(&mut self, h: u64, g: u32) {
        debug_assert!(g & MULTI_TAG == 0);
        match self.map.entry(h) {
            Entry::Vacant(e) => {
                e.insert(g);
            }
            Entry::Occupied(mut e) => {
                let prev = *e.get();
                if prev & MULTI_TAG != 0 {
                    self.multi[(prev & !MULTI_TAG) as usize].push(g);
                } else {
                    let bi = self.multi.len() as u32;
                    self.multi.push(vec![prev, g]);
                    *e.get_mut() = MULTI_TAG | bi;
                }
            }
        }
    }

    #[inline]
    pub(crate) fn find(&self, h: u64, pred: impl Fn(u32) -> bool) -> Option<u32> {
        let v = *self.map.get(&h)?;
        if v & MULTI_TAG == 0 {
            pred(v).then_some(v)
        } else {
            self.multi[(v & !MULTI_TAG) as usize].iter().copied().find(|&g| pred(g))
        }
    }

    /// Builds a `FormIndex` over `forms`, computing 64-bit form hashes in parallel on `shared_pool()` for large builds.
    pub(crate) fn build_parallel(forms: &[Arc<[u32]>]) -> Self {
        let n = forms.len();
        let mut idx = Self::with_capacity(n);
        let pool = concorde_cpu::shared_pool();
        if n >= 4096 && pool.threads() >= 2 {
            const CHUNK: usize = 1024;
            let mut hashes = vec![0u64; n];
            #[derive(Clone, Copy)]
            struct Out(*mut u64);
            // SAFETY: each worker writes disjoint index slices `lo..hi` of `hashes`.
            unsafe impl Send for Out {}
            unsafe impl Sync for Out {}
            impl Out {
                #[inline]
                fn p(self) -> *mut u64 {
                    self.0
                }
            }
            let out = Out(hashes.as_mut_ptr());
            let n_chunks = n.div_ceil(CHUNK);
            pool.for_each_claimed(n_chunks, 1, |ci| {
                let lo = ci * CHUNK;
                let hi = (lo + CHUNK).min(n);
                for (i, form) in forms[lo..hi].iter().enumerate() {
                    let h = crate::shards::form_hash(form);
                    // SAFETY: `lo + i < n` and disjoint across chunks.
                    unsafe { *out.p().add(lo + i) = h };
                }
            });
            for (g, h) in hashes.into_iter().enumerate() {
                idx.push(h, g as u32);
            }
        } else {
            for (g, f) in forms.iter().enumerate() {
                idx.push(crate::shards::form_hash(f), g as u32);
            }
        }
        idx
    }

    #[cfg(test)]
    pub(crate) fn contains(&self, h: u64, g: u32) -> bool {
        self.find(h, |x| x == g).is_some()
    }
}

/// What a lowering's functions depend on beyond their keys (`Cx` settings): a later lowering takes a prior one's
/// functions only when these are the same (a program with a `#[global_allocator]`, its own `#[panic_handler]`, exported
/// fns a foreign fn of std could name, `-C panic=abort` or other overflow checks lowers std as its macro host did not).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    pub target: concorde_load::TargetSpec,
    pub panic_handler: Option<u32>,
    pub global_alloc: Option<u32>,
    /// Whether the user crates export fns (`#[no_mangle]`, `#[export_name]`).
    pub exports: bool,
    pub panic_abort: bool,
    pub user_ovf: bool,
    pub opt_mode: u8,
}

/// How a merged function of a prior lowering is named by key: a def (a root, or a function of the base without
/// arguments), a canonical form (an index into `Prior::forms`), or none (an instance with no form).
#[derive(Clone, Copy, Debug)]
pub(crate) enum PKey {
    None,
    Item(u32),
    Form(u32),
}

/// What a lowering keeps for a later one of the same world (`Opts::keep`); its merged module stays with its caller.
pub struct Prior {
    /// The main context's interner at the end: the check's (append-only since: the program's remap of the host's typed
    /// bodies reads it) and what lowering added. Its first `prefix` entries are what the shards shared.
    pub tcx: Tcx,
    pub(crate) prefix: Prefix,
    /// The canonical forms of the instances the shards claimed and of the base's instances with arguments, their merged
    /// ids, and the forms by hash (`shards::form_hash`).
    pub(crate) forms: Vec<Arc<[u32]>>,
    pub(crate) by_hash: FormIndex,
    pub(crate) fid: Vec<u32>,
    /// The functions without generic arguments by def (`(def, merged id)`, sorted): the roots and the base's.
    pub(crate) items: Vec<(u32, u32)>,
    /// Per merged function: its key.
    pub(crate) keys: Vec<PKey>,
    /// Every static with a room or a thread-local variable: def -> data offset or `TLV | i`.
    pub(crate) statics: FxMap<u32, u32>,
    /// Per static: its initializer's merged id, and whether its room holds its value (`Cx::static_value`).
    pub(crate) init_of: FxMap<u32, u32>,
    pub(crate) val_of: FxMap<u32, bool>,
    /// The shards' reference logs with their function maps, and per merged function the log and range of its
    /// references (`refs::replay`).
    pub(crate) logs: Vec<(Refs, Shift)>,
    pub(crate) lowered: Vec<Option<(u32, u32, u32)>>,
    /// Its stubs, what each function is, its counts per class, its thread-locals that start zeroed.
    pub(crate) stubs: Vec<Stub>,
    pub(crate) what: Vec<What>,
    pub(crate) ok: [usize; class::N],
    pub(crate) stubbed: [usize; class::N],
    pub(crate) tls_zeroed: Vec<String>,
    /// The merge's `CallExt` ops (`Stats::missing_imports`).
    pub(crate) ext_calls: Vec<u32>,
    /// The merged module's functions (every id below is the prior's).
    pub n_funcs: usize,
    pub settings: Settings,
    /// Prebuilt `AdtTable` (with `known::apply` applied) for zero-GPU pack-only dirty lowering.
    pub adts: Option<std::sync::Arc<concorde_layout::AdtTable>>,
    /// Per-def cached attribute bits (`Shared::snapshot_attr_bits`) for zero-GPU pack-only dirty lowering.
    pub attr_bits: Vec<u32>,
    /// Checked signature anonymous consts `(owner, header_node) -> TypedBody` (`Session::sig_consts`) for zero-GPU
    /// pack-only dirty lowering (e.g. `core::any::TypeId::data` array lengths on Bevy `TypeId::of::<T>()` edits).
    pub sig_consts: Arc<FxMap<(u32, u32), Arc<concorde_check::typed::TypedBody>>>,
}

impl Prior {
    /// Retains only prefix-crate (`def < max_prefix_def`) statics, initializers, values, non-generic items, and
    /// signature const bodies so cached registry lowers (`<store>/ccs/`) never leak stale workspace defs across edits.
    pub fn prune_to_prefix(&mut self, max_prefix_def: u32) {
        self.statics.retain(|&d, _| d < max_prefix_def);
        self.init_of.retain(|&d, _| d < max_prefix_def);
        self.val_of.retain(|&d, _| d < max_prefix_def);
        self.items.retain(|&(d, _)| d < max_prefix_def);
        if self.sig_consts.keys().any(|&(owner, _)| owner >= max_prefix_def) {
            Arc::make_mut(&mut self.sig_consts).retain(|&(owner, _), _| owner < max_prefix_def);
        }
    }
}

/// A prior lowering as a later one of the same world takes it: the prior, and the maps between its interner and defs
/// and this world's (from the remap of its typed bodies, `concorde_check::remap`).
pub struct OnPrior {
    pub prior: Prior,
    /// The prior's type ids -> this world's (`Remap::types`).
    tys: Vec<u32>,
    /// This world's type ids -> the prior's (`UNSET`: not one of its types).
    inv_ty: Vec<u32>,
    defs: DefMap,
    /// This world's synthetic opaque types -> the prior's.
    synth_inv: FxMap<u32, u32>,
    /// The prior is of this same world (`same_world`): a lowering kept on it keeps the prior's too (`chain`).
    same_world: bool,
}

impl OnPrior {
    /// A prior lowering of this same world, whose interner this lowering's extends (the macro host's lowering of
    /// everything on the lowering of what its `main` reaches, concorde-driver `back.rs`): its types and defs are this
    /// world's.
    pub fn same_world(prior: Prior) -> OnPrior {
        let tys = (0..prior.tcx.n_ents() as u32).collect();
        let defs = DefMap { n_real: 0, n_defs: 0, synth: vec![], closure_base: 0 };
        let mut on = OnPrior::new(prior, tys, defs);
        on.same_world = true;
        on
    }

    /// `tys`: the remap of every type of `prior.tcx` into this world's interner (`Remap::all_types`); `defs`: the
    /// prior's defs in this world's.
    pub fn new(prior: Prior, tys: Vec<u32>, defs: DefMap) -> OnPrior {
        let n = tys.iter().copied().filter(|&t| t != UNSET).max().map_or(1, |m| m as usize + 1);
        let mut inv_ty = vec![UNSET; n];
        for (h, &t) in tys.iter().enumerate() {
            if t != UNSET && t != 0 {
                inv_ty[t as usize] = h as u32;
            }
        }
        inv_ty[0] = 0;
        let synth_inv = defs
            .synth
            .iter()
            .enumerate()
            .filter(|x| *x.1 != UNSET)
            .map(|(i, &d)| (d, defs.n_real + i as u32))
            .collect();
        OnPrior { prior, tys, inv_ty, defs, synth_inv, same_world: false }
    }

    /// The prior's def for this world's `d` (`None`: one the prior's world does not have).
    pub(crate) fn host_def(&self, d: u32) -> Option<u32> {
        if d == UNSET || d < self.defs.n_real {
            return Some(d);
        }
        if d & ON_DEMAND_CLOSURE_BIT != 0 {
            let owner = (d & !ON_DEMAND_CLOSURE_BIT) >> CLOSURE_SHIFT;
            return ((d & OVERFLOW_CLOSURE_BIT) == 0 && owner < self.defs.n_real).then_some(d);
        }
        if let Some(&h) = self.synth_inv.get(&d) {
            return Some(h);
        }
        // The prior's closures (numbered from `n_defs` there) are numbers reserved from `closure_base` on here; the defs
        // between are this world's own.
        d.checked_sub(self.defs.closure_base)?.checked_add(self.defs.n_defs)
    }

    /// Maps a prior def into this world (`None` if outside the shared prefix when `!same_world`).
    fn def_here(&self, d: u32) -> Option<u32> {
        if d == UNSET {
            return Some(UNSET);
        }
        if !self.same_world && d & ON_DEMAND_CLOSURE_BIT != 0 {
            let owner = (d & !ON_DEMAND_CLOSURE_BIT) >> CLOSURE_SHIFT;
            return ((d & OVERFLOW_CLOSURE_BIT) == 0 && owner < self.defs.n_real).then_some(d);
        }
        let r = self.defs.def(d);
        (r != UNSET).then_some(r)
    }

    /// The merged id of the prior's function for `key` (named in `tcx`, an interner that extends the one the remap
    /// wrote into), if the prior lowered it.
    pub fn find(&self, tcx: &Tcx, key: &Key) -> Option<FuncId> {
        if key.kind == kind::ITEM
            && key.args.is_empty()
            && let Some(hd) = self.host_def(key.def)
            && let Ok(i) = self.prior.items.binary_search_by_key(&hd, |x| x.0)
        {
            return Some(FuncId(self.prior.items[i].1));
        }
        let form = canon::canon_key_with(tcx, &HostOlds { on: self }, key)?;
        let h = crate::shards::form_hash(&form);
        let p = &self.prior;
        let g = p.by_hash.find(h, |g| p.forms[g as usize].as_ref() == form.as_slice())?;
        Some(FuncId(p.fid[g as usize]))
    }

    /// The key of the prior's function `f` in this world's interner `dst` (for its symbol), if it has one.
    pub fn key_of(&self, f: u32, dst: &mut Tcx) -> Option<Key> {
        match *self.prior.keys.get(f as usize)? {
            PKey::None => None,
            PKey::Item(d) => Some(Key::item(self.defs.def(d), vec![])),
            PKey::Form(g) => {
                let mut m = HostToHere { on: self, hit_unset: false };
                canon::decanon_with(dst, &self.prior.forms[g as usize], &mut m)
            }
        }
    }

    /// The prior's type `t` here.
    fn ty_here(&self, t: u32) -> u32 {
        if t == 0 || t == UNSET {
            return t;
        }
        self.tys.get(t as usize).copied().filter(|&x| x != UNSET).unwrap_or(UNSET)
    }

    /// An argument (type or tagged const) of this world as the prior's, if it has it.
    fn host_arg(&self, tcx: &Tcx, e: u32, d: u32) -> Option<u32> {
        if e == UNSET || e == 0 {
            return Some(e);
        }
        if e & CONST_TAG != 0 {
            return Some(CONST_TAG | self.host_list(tcx, e & !CONST_TAG, Lk::Const, d + 1)?);
        }
        self.inv_ty.get(e as usize).copied().filter(|&h| h != UNSET)
    }

    /// Rewrites a `Tcx` list's words according to `lk` via caller-supplied def/arg/sublist mappers.
    fn map_list<C>(
        ctx: &mut C,
        words: &[u32],
        lk: Lk,
        mut map_def: impl FnMut(&mut C, u32) -> Option<u32>,
        mut map_arg: impl FnMut(&mut C, u32) -> Option<u32>,
        mut map_args: impl FnMut(&mut C, u32) -> Option<u32>,
    ) -> Option<Vec<u32>> {
        let mut w = words.to_vec();
        match lk {
            Lk::Args => {
                for x in &mut w {
                    *x = map_arg(ctx, *x)?;
                }
            }
            Lk::FnPtr => {
                for x in w.iter_mut().skip(1) {
                    *x = map_arg(ctx, *x)?;
                }
            }
            Lk::Dyn => {
                let p = dyn_parts(words);
                if p.binds.end > words.len() {
                    return None;
                }
                w[0] = map_def(ctx, words[0])?;
                for j in 2..p.args.start.saturating_sub(1) {
                    w[j] = map_def(ctx, words[j])?;
                }
                for j in p.args.clone() {
                    w[j] = map_arg(ctx, words[j])?;
                }
                for j in p.binds.clone().step_by(2) {
                    w[j] = map_def(ctx, words[j])?;
                    w[j + 1] = map_arg(ctx, words[j + 1])?;
                }
            }
            Lk::Words => {}
            Lk::Const => match words.first().copied() {
                Some(ck::VALUE) if words.len() > 1 => w[1] = map_arg(ctx, words[1])?,
                Some(ck::UNEVAL) if words.len() > 2 && words[2] != 0 && words[2] != UNSET => {
                    w[2] = map_args(ctx, words[2])?;
                }
                _ => {}
            },
        }
        Some(w)
    }

    /// The prior's list with the words of this world's list `l` (read as `lk`), if it has one.
    fn host_list(&self, tcx: &Tcx, l: u32, lk: Lk, d: u32) -> Option<u32> {
        if l == 0 || l == UNSET || l == EMPTY_LIST {
            return Some(l);
        }
        if d > 64 {
            return None;
        }
        let words = tcx.list(l);
        if words.is_empty() {
            return Some(EMPTY_LIST);
        }
        let w = Self::map_list(
            &mut (),
            words,
            lk,
            |_, def| self.host_def(def),
            |_, e| self.host_arg(tcx, e, d),
            |_, sub| self.host_list(tcx, sub, Lk::Args, d + 1),
        )?;
        self.prior.tcx.lookup_list(&w)
    }

    /// The prior's list `l` (read as `lk`) in this world's interner `dst`.
    fn list_here(&self, dst: &mut Tcx, l: u32, lk: Lk) -> Option<u32> {
        if l == 0 || l == UNSET || l == EMPTY_LIST {
            return Some(l);
        }
        let words = self.prior.tcx.list(l);
        let w = Self::map_list(
            dst,
            words,
            lk,
            |_, d| self.def_here(d),
            |dst, e| self.arg_here(dst, e),
            |dst, sub| self.list_here(dst, sub, Lk::Args),
        )?;
        Some(dst.intern_list(&w))
    }

    fn arg_here(&self, dst: &mut Tcx, e: u32) -> Option<u32> {
        if e != UNSET && e & CONST_TAG != 0 {
            return Some(CONST_TAG | self.list_here(dst, e & !CONST_TAG, Lk::Const)?);
        }
        let t = self.ty_here(e);
        (t != UNSET || e == UNSET).then_some(t)
    }
}

/// A key of this world written in the prior's terms (the module comment).
struct HostOlds<'o> {
    on: &'o OnPrior,
}

impl Olds for HostOlds<'_> {
    fn ty(&self, _tcx: &Tcx, t: u32) -> Option<u32> {
        if t == UNSET {
            return Some(t);
        }
        let h = *self.on.inv_ty.get(t as usize)?;
        (h != UNSET && h < self.on.prior.prefix.types).then_some(h)
    }

    fn list(&self, tcx: &Tcx, l: u32, lk: Lk) -> Option<u32> {
        if l == 0 || l == UNSET {
            return Some(l);
        }
        self.on.host_list(tcx, l, lk, 0).filter(|&h| h < self.on.prior.prefix.pool)
    }

    fn def(&self, d: u32) -> Option<u32> {
        self.on.host_def(d)
    }
}

/// A canonical form of the prior read into this world's interner.
struct HostToHere<'o> {
    on: &'o OnPrior,
    hit_unset: bool,
}

impl OldsIn for HostToHere<'_> {
    fn ty(&mut self, _dst: &mut Tcx, t: u32) -> Option<u32> {
        let r = self.on.ty_here(t);
        (r != UNSET || t == UNSET).then_some(r)
    }

    fn list(&mut self, dst: &mut Tcx, l: u32, lk: Lk) -> Option<u32> {
        self.on.list_here(dst, l, lk)
    }

    fn def(&mut self, d: u32) -> u32 {
        match self.on.def_here(d) {
            Some(r) => r,
            None => {
                self.hit_unset = true;
                UNSET
            }
        }
    }
}

/// Canonical forms, their indices by hash, and their merged ids.
pub(crate) type Forms = (Vec<Arc<[u32]>>, FormIndex, Vec<u32>);

/// What `shards::run` keeps of a lowering for `Prior` (`Opts::keep`); `lower_all` adds the rest (`Prior::of`).
pub(crate) struct Kept {
    /// The shards' shared prefix of the interner, and the functions the start declared (key, merged id).
    pub prefix: Prefix,
    pub start_keys: Vec<(Key, u32)>,
    /// The claims' canonical forms, by hash, and their merged ids.
    pub claims: Forms,
    /// The roots (def, merged id).
    pub roots: Vec<(u32, u32)>,
    pub statics: FxMap<u32, u32>,
    pub init_of: FxMap<u32, u32>,
    pub val_of: FxMap<u32, bool>,
    pub logs: Vec<(Refs, Shift)>,
    pub lowered: Vec<Option<(u32, u32, u32)>>,
    pub ext_calls: Vec<u32>,
}

/// Re-canonicalizes a single prior claim `g` relative to `prefix` using `local_tcx` (`local_tcx` extends the frozen
/// `0..prefix` interner; any temporary `>= prefix` types are erased structurally by `canon_key`).
#[inline]
fn chain_one(on: &OnPrior, local_tcx: &mut Tcx, prefix: Prefix, g: usize) -> Option<(Arc<[u32]>, u64, u32)> {
    let p = &on.prior;
    let key = if on.same_world {
        canon::decanon(local_tcx, &p.forms[g])?
    } else {
        let mut m = HostToHere { on, hit_unset: false };
        let key = canon::decanon_with(local_tcx, &p.forms[g], &mut m)?;
        if m.hit_unset {
            return None;
        }
        key
    };
    let form = canon::canon_key(local_tcx, prefix, &key)?;
    let h = crate::shards::form_hash(&form);
    Some((Arc::from(form), h, p.fid[g]))
}

/// What a lowering kept on a prior lowering of the same world (`OnPrior::same_world`) keeps of the prior too, so that
/// a later lowering finds the functions of both: the prior's claims, their forms written again relative to this
/// lowering's prefix (read back into `tcx`, this lowering's main interner, which extends the prior's), its functions
/// without arguments, and its reference logs after this lowering's (as the replay numbered them). The rest (statics,
/// initializers, the replay's ranges, stubs and counts, `CallExt` ops) already covers both.
pub(crate) fn chain(mut k: Kept, on: &OnPrior, tcx: &mut Tcx) -> Kept {
    let _span = concorde_cpu::trace::span("lower: prior chain");
    let p = &on.prior;
    let (forms, by_hash, fid) = &mut k.claims;
    let n = p.forms.len();
    // Deterministic order by merged `fid` (independent of shard completion timing).
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by_key(|&g| p.fid[g]);
    // Freeze `tcx` so workers clone the read-only `0..k.prefix` base in O(1) (`Arc` clone) without polluting
    // `Prior.tcx` with temporary `>= k.prefix` types that `canon_key` erases anyway.
    tcx.freeze();
    let pool = concorde_cpu::shared_pool();
    if n >= 1024 && pool.threads() >= 2 {
        const CHUNK: usize = 256;
        let n_chunks = n.div_ceil(CHUNK);
        let mut chunk_outs: Vec<Vec<(Arc<[u32]>, u64, u32)>> = (0..n_chunks).map(|_| Vec::new()).collect();
        struct ChainCtx<'a> {
            on: &'a OnPrior,
            base_tcx: &'a Tcx,
            order: &'a [usize],
            prefix: Prefix,
            out: *mut Vec<(Arc<[u32]>, u64, u32)>,
        }
        // SAFETY: `on` and frozen `base_tcx` are strictly read-only across workers, and each worker claims
        // exclusive disjoint chunk indices `ci < n_chunks` and writes solely to `out.add(ci)`.
        unsafe impl Sync for ChainCtx<'_> {}
        let ctx = ChainCtx { on, base_tcx: tcx, order: &order, prefix: k.prefix, out: chunk_outs.as_mut_ptr() };
        let ctx_ref = &ctx;
        let next = std::sync::atomic::AtomicUsize::new(0);
        pool.run(&|_| {
            let mut local_tcx = ctx_ref.base_tcx.clone();
            loop {
                let ci = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if ci >= n_chunks {
                    break;
                }
                let lo = ci * CHUNK;
                let hi = (lo + CHUNK).min(n);
                let mut batch = Vec::with_capacity(hi - lo);
                for &g in &ctx_ref.order[lo..hi] {
                    if let Some(entry) = chain_one(ctx_ref.on, &mut local_tcx, ctx_ref.prefix, g) {
                        batch.push(entry);
                    }
                }
                // SAFETY: `ci < n_chunks` is exclusively owned by this worker.
                unsafe { *ctx_ref.out.add(ci) = batch };
            }
            drop(local_tcx);
        });
        let total: usize = chunk_outs.iter().map(Vec::len).sum();
        by_hash.reserve(total);
        forms.reserve(total);
        fid.reserve(total);
        for batch in chunk_outs {
            for (form, h, f) in batch {
                by_hash.push(h, forms.len() as u32);
                forms.push(form);
                fid.push(f);
            }
        }
    } else {
        let mut local_tcx = tcx.clone();
        by_hash.reserve(n);
        forms.reserve(n);
        fid.reserve(n);
        for g in order {
            if let Some((form, h, f)) = chain_one(on, &mut local_tcx, k.prefix, g) {
                by_hash.push(h, forms.len() as u32);
                forms.push(form);
                fid.push(f);
            }
        }
    }
    if on.same_world {
        k.roots.extend(p.items.iter().copied());
    } else {
        for &(d, f) in &p.items {
            if let Some(hd) = on.def_here(d)
                && hd != UNSET
            {
                k.roots.push((hd, f));
            }
        }
    }
    k.logs.extend(p.logs.iter().cloned());
    k
}

impl Prior {
    /// The prior a finished lowering leaves (`k`, its main context's interner `tcx`, its counts and stubs `st`, its
    /// module's `n_funcs`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn of(
        k: Kept,
        tcx: Tcx,
        st: &crate::worklist::Stats,
        n_funcs: usize,
        settings: Settings,
        adts: Option<std::sync::Arc<concorde_layout::AdtTable>>,
        attr_bits: Vec<u32>,
        sig_consts: Arc<FxMap<(u32, u32), Arc<concorde_check::typed::TypedBody>>>,
    ) -> Prior {
        let (mut forms, mut by_hash, mut fid) = k.claims;
        let mut keys = vec![PKey::None; n_funcs];
        for (g, &f) in fid.iter().enumerate() {
            if let Some(x) = keys.get_mut(f as usize) {
                *x = PKey::Form(g as u32);
            }
        }
        let mut items = k.roots;
        // The start's functions with arguments (`lang_start::<()>`) by form too: none of them is a claim.
        for (key, f) in k.start_keys {
            if key.kind == kind::ITEM && key.args.is_empty() {
                items.push((key.def, f));
            } else if let Some(form) = canon::canon_key(&tcx, k.prefix, &key) {
                let g = forms.len() as u32;
                by_hash.push(crate::shards::form_hash(&form), g);
                forms.push(Arc::from(form));
                fid.push(f);
                if let Some(x) = keys.get_mut(f as usize) {
                    *x = PKey::Form(g);
                }
            }
        }
        // The claims that are plain items (a non-generic fn or initializer claimed as an instance, as a lowering
        // without roots claims them all): found by def too, so that a later lowering's roots skip them.
        for (form, &f) in forms.iter().zip(&fid) {
            if let [k, d, 0] = form[..]
                && k == kind::ITEM as u32
            {
                items.push((d, f));
            }
        }
        items.retain(|x| x.1 != u32::MAX);
        items.sort_unstable();
        items.dedup_by_key(|x| x.0);
        for &(d, f) in &items {
            if let Some(x) = keys.get_mut(f as usize) {
                *x = PKey::Item(d);
            }
        }
        Prior {
            tcx,
            prefix: k.prefix,
            forms,
            by_hash,
            fid,
            items,
            keys,
            statics: k.statics,
            init_of: k.init_of,
            val_of: k.val_of,
            logs: k.logs,
            lowered: k.lowered,
            stubs: st.stubs.clone(),
            what: st.what.clone(),
            ok: st.ok,
            stubbed: st.stubbed,
            tls_zeroed: st.tls_zeroed.clone(),
            ext_calls: k.ext_calls,
            n_funcs,
            settings,
            adts,
            attr_bits,
            sig_consts,
        }
    }

    /// The merged id of the prior's function without arguments for def `d` of this world (a root, a start's).
    pub(crate) fn item(&self, d: u32) -> Option<u32> {
        self.items.binary_search_by_key(&d, |x| x.0).ok().map(|i| self.items[i].1)
    }

    /// Whether def `d` of this world has a monomorphic function entry in `self.items`.
    pub fn has_item(&self, d: u32) -> bool {
        self.item(d).is_some()
    }
}

impl crate::cx::Cx<'_> {
    /// This lowering's `Settings` (once the panic handler is known).
    pub(crate) fn settings(&mut self) -> Settings {
        Settings {
            target: self.target,
            panic_handler: self.panic_handler,
            global_alloc: self.global_allocator(),
            exports: !self.exports().is_empty(),
            panic_abort: self.panic_abort,
            user_ovf: self.user_ovf,
            opt_mode: self.opt_mode,
        }
    }
}

/// What the back end reads of the module's functions without their ops (`ModuleBuf::measured`), for a module that is a
/// prior lowering's (measured by its merge, `prior`) with this lowering's after it (measured by this merge, `own`): the
/// functions between the two (the prior's entry and this one's start) are measured here, so that one list covers them
/// all.
pub(crate) fn measured(
    m: &concorde_codegen::ir::ModuleBuf,
    prior: concorde_codegen::ir::Measured,
    own: concorde_codegen::ir::Measured,
    _is_x86: bool,
) -> concorde_codegen::ir::Measured {
    use concorde_codegen::ir::{LPAD_CATCH, Measured, MeasuredFn, REF_DATA, REF_TLV};
    use concorde_codegen::opcodes::*;
    let ops = m.ops();
    let (lo, hi) = (prior.hi, own.lo);
    // The functions starting between, with their ids.
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let mut between: Vec<(u32, u32)> =
        ffo.iter().enumerate().filter(|&(_, &o)| o >= lo && o < hi).map(|(f, &o)| (o, f as u32)).collect();
    between.sort_unstable();
    between.dedup_by_key(|x| x.0);
    let mut funcs = prior.funcs;
    let mut refs = prior.refs;
    let piece = refs.len() as u32;
    let mut mine = vec![];
    for (k, &(first, id)) in between.iter().enumerate() {
        let end = between.get(k + 1).map_or(hi, |x| x.0);
        let (r0, mut pads) = (mine.len() as u32, false);
        for op in &ops[first as usize..end as usize] {
            if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) && op.b & !LPAD_CATCH != 0 {
                pads = true;
            }
            match op.code {
                OP_CALL | OP_TAILCALL | OP_FUNCADDR => mine.push(op.a),
                OP_GLOBALADDR if op.flags & 7 == 0 => mine.push(REF_DATA | op.a),
                OP_TLSADDR => mine.push(REF_TLV | op.a),
                _ => {}
            }
        }
        funcs.push(MeasuredFn { first, id, words: 0, pads, refs: (piece, r0, mine.len() as u32) });
    }
    refs.push(mine);
    let shift = refs.len() as u32;
    funcs.extend(own.funcs.into_iter().map(|f| MeasuredFn { refs: (f.refs.0 + shift, f.refs.1, f.refs.2), ..f }));
    refs.extend(own.refs);
    Measured { lo: prior.lo, hi: own.hi, funcs, refs }
}

/// What `lower_all` sets aside of a prior's module when it takes it: what its merge measured and the symbols of what
/// its executable kept (`symbols`: the names of the prior's functions this executable keeps too).
pub(crate) struct Taken {
    pub measured: Option<Box<concorde_codegen::ir::Measured>>,
    pub names: Vec<Box<str>>,
}

/// `lower_all`'s start on a prior lowering (`env_prior`, whose module `m` is): taken when its settings are this
/// lowering's and the shards run (its statics and thread-locals become this context's, its functions this context's
/// through `Cx::prior`, and the start's references are logged for the replay's start, `shards::run`); else `m` is
/// replaced by a fresh module of its capacity and everything is lowered here.
pub(crate) fn take<'a>(
    cx: &mut crate::cx::Cx<'a>,
    m: &mut concorde_codegen::ir::ModuleBuf,
    env_prior: Option<OnPrior>,
    ctx: Option<&concorde_gpu::MetalContext>,
    opts: &crate::worklist::Opts,
) -> crate::R<Option<Taken>> {
    let Some(on) = env_prior else { return Ok(None) };
    let ok = on.prior.settings == cx.settings() && opts.shards > 1 && ctx.is_some();
    if !ok {
        let caps = concorde_codegen::ir::Caps {
            ops: m.ops.len(),
            funcs: m.func_first_op.len(),
            blocks: m.block_first_op.len(),
        };
        let ctx = ctx.ok_or("lowering on a prior lowering's module needs the Metal context")?;
        *m = concorde_codegen::ir::ModuleBuf::new(ctx, caps)?;
        return Ok(None);
    }
    let on: &'a OnPrior = Box::leak(Box::new(on));
    cx.statics.extend(on.prior.statics.iter().map(|(&d, &o)| (d, o)));
    cx.refs = Some(Box::default());
    cx.prior = Some(on);
    m.strip_plan = None;
    Ok(Some(Taken { measured: m.measured.take(), names: std::mem::take(&mut m.names) }))
}

/// The roots this lowering lowers on a prior lowering: those the prior did not (`own`, in order); and per root the
/// prior's merged id, if it has it.
pub(crate) fn own_roots(cx: &crate::cx::Cx, roots: &[u32]) -> (Vec<u32>, Vec<Option<u32>>) {
    let Some(p) = cx.prior else { return (roots.to_vec(), vec![]) };
    let theirs: Vec<Option<u32>> = roots.iter().map(|&d| p.host_def(d).and_then(|h| p.prior.item(h))).collect();
    let own = roots.iter().zip(&theirs).filter(|x| x.1.is_none()).map(|x| *x.0).collect();
    (own, theirs)
}

/// `lower_all`'s end on a prior lowering: its counts, stubs (reached from this `main` or not) and zeroed thread-locals
/// join this lowering's, and the measured functions cover both lowerings' (`measured`).
pub(crate) fn finish(
    cx: &crate::cx::Cx,
    m: &mut concorde_codegen::ir::ModuleBuf,
    st: &mut crate::worklist::Stats,
    taken: &mut Taken,
    prior_roots: &[Option<u32>],
) {
    let Some(on) = cx.prior else { return };
    let p = &on.prior;
    st.prior_funcs = p.n_funcs;
    for c in 0..class::N {
        st.ok[c] += p.ok[c];
        st.stubbed[c] += p.stubbed[c];
    }
    st.stubs.extend(p.stubs.iter().map(|s| Stub {
        reachable: st.reachable.get(s.fid as usize) == Some(&true),
        user: false,
        ..s.clone()
    }));
    st.stubs.sort_by_key(|x| x.fid);
    // Every root's id in the roots' order: the prior's, else the next of this lowering's (in the same order).
    let mut own = std::mem::take(&mut st.root_fids).into_iter();
    st.root_fids = prior_roots.iter().map(|r| r.or_else(|| own.next()).unwrap_or(u32::MAX)).collect();
    let mut z = p.tls_zeroed.clone();
    z.append(&mut st.tls_zeroed);
    st.tls_zeroed = z;
    if let (Some(pm), Some(own)) = (taken.measured.take(), m.measured.take()) {
        let is_x86 = cx.target.arch == concorde_load::Arch::X86_64;
        m.measured = Some(Box::new(measured(m, *pm, *own, is_x86)));
    }
}

impl OnPrior {
    /// What the prior's function `f` is (for diagnostics), if it is one.
    pub(crate) fn what(&self, f: usize) -> Option<What> {
        self.prior.what.get(f).copied()
    }
}
