//! Dead-stripping the written image, as `ld -dead_strip` does (`IR.md`, "Dead-stripping"; allowed once everything has
//! been compiled, docs/ARCHITECTURE.md, "Speed strategy").
//!
//! Every function is still measured and emitted, its words checked like any other's (an op without a stencil, a value
//! that does not fit its field), so a bug in it is still found. Only the image leaves out the functions nothing in it
//! refers to: they take no room in its layout, and their words go to scratch memory.
//!
//! Functions are the runs of ops from each `Prologue` (as for the unwind tables). The roots are what the image refers
//! to by itself: the entry function, the personality, and every function a relocation outside the listed data items
//! points at (`ModuleBuf::data_items`; every relocation when there is no list). A kept function brings in every
//! function it calls (`Call`) or takes the address of (`FuncAddr`), and every data item it addresses (`GlobalAddr`),
//! whose relocations bring in the functions and items they point at. The data image itself is written whole.
//!
//! What a function refers to comes from `ModuleBuf::measured` where the frontend recorded it while writing the ops
//! (lowering's merge does), else from its ops.
//!
//! A kept function's ops may not name a block of a function the image leaves out: lowering never makes a branch or a
//! landing pad outside its own function, and the emit checks it (an op that does is rejected like one without a
//! stencil).

use std::sync::atomic::{AtomicBool, Ordering};

use crate::cpu::par_chunks;
use crate::ir::{
    FN_HINT_COLD, FN_HINT_INLINE_NEVER, LPAD_CATCH, Measured, ModuleBuf, Op, REF_DATA, REF_TLV, RelocTarget,
};
use crate::opcodes::*;
use concorde_cpu::{FxMap, shared_pool};

/// The functions of a module and which of them the image keeps.
#[derive(Default)]
pub struct Funcs {
    /// First op (a `Prologue`) of each function, in op order. Ops before the first one belong to no function and are
    /// always kept.
    pub starts: Vec<u32>,
    /// Per function: whether a call in it has a landing pad (it gets an LSDA when it is kept).
    pub pads: Vec<bool>,
    /// Per function: whether the image keeps it.
    pub live: Vec<bool>,
    /// Per function: its words where the frontend measured them (`Measured`), `u32::MAX` where the back end does.
    pub words: Vec<u32>,
    /// Per function: its references where the frontend recorded them (`Measured::refs`), else its ops are read.
    refs: Vec<Option<(u32, u32, u32)>>,
    /// Per function id: its function (index into `starts`; `u32::MAX` for none). Left empty by `all`.
    pub of_id: Vec<u32>,
    /// Per listed data item (`ModuleBuf::data_items`): whether live code/data reaches it. Left empty by `all`.
    pub item_live: Vec<bool>,
    /// Per thread-local variable (`ModuleBuf::tlvs`): whether live code reaches it via `OP_TLSADDR`. Left empty by `all`.
    pub tlv_live: Vec<bool>,
    /// Sorted data offsets of `tk::DYN` vtable method relocations pruned by whole-program VFE. Empty when VFE is
    /// inactive or on `Funcs::all`.
    pub(crate) vfe_dead: Vec<u32>,
    /// Per `FuncId`: whether a `NativeFn` in `m.native_fns` is reachable (empty when `!m.has_native_fns()`).
    pub(crate) native_live: Vec<bool>,
}

/// Sorted data offsets of `tk::DYN` vtable method relocations whose trait method is never virtually called in the
/// closed program (empty when VFE is inactive).
fn vfe_dead_reloc_offs(m: &ModuleBuf) -> Vec<u32> {
    if m.virt_called.is_empty() || m.vtable_method_relocs.is_empty() {
        return Vec::new();
    }
    let mut dead: Vec<u32> = m
        .vtable_method_relocs
        .iter()
        .filter_map(|&(off, meth)| {
            let called = m.virt_called.get(meth as usize).copied().unwrap_or(true);
            (!called).then_some(off)
        })
        .collect();
    if !dead.is_sorted() {
        dead.sort_unstable();
    }
    dead.dedup();
    dead
}

/// Byte intervals `(off, end)` in `m.tdata` for every TLV (`(0, 0)` for zero-initialized / empty TLVs).
pub(crate) fn tlv_ranges(m: &ModuleBuf) -> Vec<(u32, u32)> {
    let mut ranges = vec![(0u32, 0u32); m.tlvs.len()];
    let mut next_off = m.tdata.len() as u32;
    for (i, tlv) in m.tlvs.iter().enumerate().rev() {
        if !tlv.zero {
            ranges[i] = (tlv.off, next_off);
            next_off = tlv.off;
        }
    }
    ranges
}

impl Funcs {
    /// The function whose ops start at `first` was rewritten (a trap stub, which refers to nothing and has no landing
    /// pads): the back end measures its words where it emits it. What the image keeps stays as it was worked out.
    pub fn forget(&mut self, first: u32) {
        if let Ok(r) = self.starts.binary_search(&first) {
            self.words[r] = u32::MAX;
            self.pads[r] = false;
        }
    }

    /// The functions of `m`, keeping only what the image refers to.
    pub fn reachable(m: &ModuleBuf) -> Funcs {
        let mut f = Funcs::of_inner(m, true);
        let (live, item_live, tlv_live, vfe_dead, native_live) = walk(m, &f);
        f.live = live;
        f.item_live = item_live;
        f.tlv_live = tlv_live;
        f.vfe_dead = vfe_dead;
        f.native_live = native_live;
        f
    }

    /// Synchronizes `native_live` from already-computed `live` / `of_id` after a 1-to-1 IR-to-native pass (such as
    /// TPDE `-O0`) populates `m.native_fns` without altering the call graph, avoiding a redundant `Funcs::reachable`
    /// walk during native Mach-O/ELF linking.
    pub fn sync_native_live(&mut self, m: &ModuleBuf) {
        if !m.has_native_fns() {
            return;
        }
        let n_funcs = m.n_funcs;
        self.native_live.clear();
        self.native_live.resize(n_funcs, false);
        for fid in 0..n_funcs {
            if m.native_fns.get(fid).is_some_and(Option::is_some) {
                let r = self.of_id.get(fid).copied().unwrap_or(u32::MAX);
                if r != u32::MAX && self.live.get(r as usize).copied().unwrap_or(false) {
                    self.native_live[fid] = true;
                }
            }
        }
    }

    /// The functions of `m`, all kept.
    pub fn all(m: &ModuleBuf) -> Funcs {
        let mut f = Funcs::of_inner(m, false);
        f.live = vec![true; f.starts.len()];
        f
    }

    /// The functions of `m` (none kept yet): those `m.measured` lists, and the runs of the other ops.
    /// When `with_of_id` is true, also populates `of_id` in the same pass over `m.measured` (checking `usable` once).
    fn of_inner(m: &ModuleBuf, with_of_id: bool) -> Funcs {
        let ops = m.ops();
        let n_ops = ops.len();
        let Some(ms) = m.measured.as_deref().filter(|ms| usable(ms, n_ops)) else {
            let (starts, pads) = crate::unwind::functions(ops);
            let n = starts.len();
            let mut f = Funcs { starts, pads, words: vec![u32::MAX; n], refs: vec![None; n], ..Default::default() };
            if with_of_id {
                f.of_id = functions_of_ids_fallback(m, &f);
            }
            return f;
        };
        let cap = ms.funcs.len() + 64;
        let mut f = Funcs {
            starts: Vec::with_capacity(cap),
            pads: Vec::with_capacity(cap),
            words: Vec::with_capacity(cap),
            refs: Vec::with_capacity(cap),
            ..Default::default()
        };
        f.scan(ops, 0, ms.lo);
        let head = f.starts.len();
        let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
        let mut of_id = if with_of_id { vec![u32::MAX; ffo.len()] } else { Vec::new() };
        let mut filled = 0usize;
        // Ops after the measured ones before the next `Prologue` belong to the last measured function.
        let joined = ops.get(ms.hi as usize).is_some_and(|op| op.code != OP_PROLOGUE);
        for (k, mf) in ms.funcs.iter().enumerate() {
            f.starts.push(mf.first);
            if with_of_id && ffo.get(mf.id as usize) == Some(&mf.first) {
                if of_id[mf.id as usize] == u32::MAX {
                    filled += 1;
                }
                of_id[mf.id as usize] = (head + k) as u32;
            }
            if mf.words == u32::MAX || (joined && k + 1 == ms.funcs.len()) {
                // Changed since it was measured (`Measured::forget`), or longer.
                let end = ms.funcs.get(k + 1).map_or(ms.hi, |x| x.first);
                f.pads.push(ops[mf.first as usize..end as usize].iter().any(has_pad));
                f.words.push(u32::MAX);
                f.refs.push(None);
            } else {
                f.pads.push(mf.pads);
                f.words.push(mf.words);
                f.refs.push(Some(mf.refs));
            }
        }
        f.scan(ops, ms.hi, n_ops as u32);
        if with_of_id {
            if filled < ffo.len() {
                let n = n_ops as u32;
                let lookup = |o: u32| if o < n { f.holder(o).map_or(u32::MAX, |i| i as u32) } else { u32::MAX };
                for (id, x) in of_id.iter_mut().enumerate().filter(|(_, x)| **x == u32::MAX) {
                    *x = lookup(ffo[id]);
                }
            }
            f.of_id = of_id;
        }
        f
    }

    /// Adds the functions of the ops `lo..hi` (unmeasured; ops before the first `Prologue` belong to the function before).
    fn scan(&mut self, ops: &[Op], lo: u32, hi: u32) {
        for (i, op) in ops[lo as usize..hi as usize].iter().enumerate() {
            if op.code == OP_PROLOGUE {
                self.starts.push(lo + i as u32);
                self.pads.push(false);
                self.words.push(u32::MAX);
                self.refs.push(None);
            } else if has_pad(op)
                && let Some(p) = self.pads.last_mut()
            {
                *p = true;
            }
        }
    }

    /// One past the last op of function `i`.
    pub fn end(&self, i: usize, n_ops: usize) -> u32 {
        self.starts.get(i + 1).copied().unwrap_or(n_ops as u32)
    }

    /// The function holding op `o` (`None` before the first one).
    pub fn holder(&self, o: u32) -> Option<usize> {
        self.starts.partition_point(|&s| s <= o).checked_sub(1)
    }
}

/// Whether `ms` describes ops `lo..hi` of a module of `n` ops consistently (functions in order, filling the range).
fn usable(ms: &Measured, n: usize) -> bool {
    ms.lo <= ms.hi
        && ms.hi as usize <= n
        && (!ms.funcs.is_empty() || ms.lo == ms.hi)
        && ms.funcs.first().is_none_or(|f| f.first == ms.lo)
        && ms.funcs.windows(2).all(|w| w[0].first < w[1].first)
        && ms.funcs.last().is_none_or(|f| f.first < ms.hi)
        && ms.funcs.iter().all(|f| (f.refs.0 as usize) < ms.refs.len().max(1))
}

/// A call with a landing pad.
fn has_pad(op: &Op) -> bool {
    matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) && op.b & !LPAD_CATCH != 0
}

/// Raw pointer for the parallel fill of `walk`'s table (each chunk writes its own range).
#[derive(Clone, Copy)]
struct Out(*mut u32);
unsafe impl Send for Out {}
unsafe impl Sync for Out {}
impl Out {
    fn p(self) -> *mut u32 {
        self.0
    }
}

/// The worklists of `walk`: functions (indices into `starts`, in the order they were found), data items (indices into
/// `data_items`), and thread-locals (indices into `tlvs`) kept.
struct Marks {
    live: Vec<bool>,
    funcs: Vec<u32>,
    native_live: Vec<bool>,
    native_q: Vec<u32>,
    item_live: Vec<bool>,
    items: Vec<u32>,
    tlv_live: Vec<bool>,
    tlvs: Vec<u32>,
}

impl Marks {
    /// Keeps function `i` (if any), queueing it the first time. The walk takes functions in the order they were found,
    /// a while after this: what it will read of the function is asked for now (`prefetch`; other cores wrote it).
    fn func(&mut self, i: Option<usize>, f: &Funcs) {
        if let Some(i) = i
            && !self.live[i]
        {
            self.live[i] = true;
            self.funcs.push(i as u32);
            prefetch(&f.refs[i]);
        }
    }

    fn item(&mut self, i: Option<usize>) {
        if let Some(i) = i
            && !self.item_live[i]
        {
            self.item_live[i] = true;
            self.items.push(i as u32);
        }
    }

    fn tlv(&mut self, i: u32) {
        let i = i as usize;
        if i < self.tlv_live.len() && !self.tlv_live[i] {
            self.tlv_live[i] = true;
            self.tlvs.push(i as u32);
        }
    }
}

/// Asks for the cache line of `*x` ahead of its use.
#[inline]
fn prefetch<T>(x: &T) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: a prefetch of a valid address; it reads nothing.
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) x as *const T, options(nostack, readonly))
    };
    #[cfg(not(target_arch = "aarch64"))]
    let _ = x;
}

/// How far ahead (in functions) the walk asks for a function's references.
const AHEAD: usize = 8;

/// Fallback `of_id` lookup by binary-searching `f.starts` when `m.measured` is absent or unusable.
fn functions_of_ids_fallback(m: &ModuleBuf, f: &Funcs) -> Vec<u32> {
    let n = m.n_ops as u32;
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let lookup = |o: u32| if o < n { f.holder(o).map_or(u32::MAX, |i| i as u32) } else { u32::MAX };
    let mut of_id = vec![u32::MAX; ffo.len()];
    let out = Out(of_id.as_mut_ptr());
    par_chunks(shared_pool(), ffo.len(), 4096, &|lo, hi| {
        for (id, &o) in ffo.iter().enumerate().take(hi).skip(lo) {
            // SAFETY: each chunk writes its own range of `of_id`.
            unsafe { *out.p().add(id) = lookup(o) };
        }
    });
    of_id
}

/// Tests whether sorted `vfe_dead` contains `at`, using a monotonic hint cursor to avoid binary searches on sorted relocs.
#[inline]
fn vfe_contains_hint(vfe_dead: &[u32], at: u32, hint: &mut usize) -> bool {
    if vfe_dead.is_empty() {
        return false;
    }
    let mut h = *hint;
    if h < vfe_dead.len() && vfe_dead[h] <= at {
        while h < vfe_dead.len() && vfe_dead[h] < at {
            h += 1;
        }
        *hint = h;
        return h < vfe_dead.len() && vfe_dead[h] == at;
    }
    let p = vfe_dead.partition_point(|&x| x < at);
    *hint = p;
    p < vfe_dead.len() && vfe_dead[p] == at
}

/// Which functions (indices into `f.starts`), data items, and TLVs the image keeps: a worklist from the roots over
/// what each function it reaches refers to and the relocations of each reachable data item or thread-local variable.
fn walk(m: &ModuleBuf, f: &Funcs) -> (Vec<bool>, Vec<bool>, Vec<bool>, Vec<u32>, Vec<bool>) {
    let ops = m.ops();
    let n = ops.len() as u32;
    let of_id = &f.of_id;
    let id = |x: u32| of_id.get(x as usize).filter(|&&i| i != u32::MAX).map(|&i| i as usize);
    // The data items and their relocations (by place), pruning uncalled `tk::DYN` vtable method slots under VFE.
    // For large sorted `data_items`, a 1 KiB direct-mapped bucket index narrows every `item_of(o)` lookup from an
    // 18-step binary search across L2/L3 to a single cache-line window.
    let items = &m.data_items;
    const ITEM_BUCKET_SHIFT: u32 = 10;
    const MAX_ITEM_BUCKETS: usize = 262_144;
    let item_max_end = items.last().map_or(0u32, |&(o, l)| o.saturating_add(l));
    let item_buckets: Vec<u32> = if items.len() >= 1024 {
        let nb = ((item_max_end as usize) >> ITEM_BUCKET_SHIFT) + 1;
        if nb <= MAX_ITEM_BUCKETS {
            let mut b = vec![0u32; nb + 1];
            let mut idx = 0usize;
            for (bi, slot) in b.iter_mut().enumerate() {
                let lim = (bi as u64) << ITEM_BUCKET_SHIFT;
                while idx < items.len() && (items[idx].0 as u64) < lim {
                    idx += 1;
                }
                *slot = idx as u32;
            }
            b
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    let item_of = |o: u32| {
        if items.is_empty() || o >= item_max_end {
            return None;
        }
        let i = if !item_buckets.is_empty() {
            let b = (o as usize) >> ITEM_BUCKET_SHIFT;
            let lo = item_buckets[b].saturating_sub(1) as usize;
            let hi = item_buckets[b + 1] as usize;
            lo + items[lo..hi].partition_point(|x| x.0 <= o).checked_sub(1)?
        } else {
            items.partition_point(|x| x.0 <= o).checked_sub(1)?
        };
        (o < items[i].0 + items[i].1).then_some(i)
    };
    enum Rels<'a> {
        Orig(&'a [crate::ir::Reloc]),
        Owned(Vec<(u32, RelocTarget)>),
    }
    impl Rels<'_> {
        #[inline]
        fn len(&self) -> usize {
            match self {
                Self::Orig(s) => s.len(),
                Self::Owned(v) => v.len(),
            }
        }
        #[inline]
        fn at(&self, i: usize) -> u32 {
            match self {
                Self::Orig(s) => s[i].at,
                Self::Owned(v) => v[i].0,
            }
        }
        #[inline]
        fn target(&self, i: usize) -> RelocTarget {
            match self {
                Self::Orig(s) => s[i].target,
                Self::Owned(v) => v[i].1,
            }
        }
    }
    let vfe_dead = vfe_dead_reloc_offs(m);
    let m_relocs = m.relocs.as_slice();
    let rels: Rels<'_> = if vfe_dead.is_empty() && m_relocs.is_sorted_by_key(|r| r.at) {
        Rels::Orig(m_relocs)
    } else {
        let mut v: Vec<(u32, RelocTarget)> = if m_relocs.len() >= 16_384 && !vfe_dead.is_empty() {
            const REL_CHUNK: usize = 4096;
            let n_chunks = m_relocs.len().div_ceil(REL_CHUNK);
            let mut chunks: Vec<Vec<(u32, RelocTarget)>> = (0..n_chunks).map(|_| Vec::new()).collect();
            let chunks_base = chunks.as_mut_ptr() as usize;
            par_chunks(shared_pool(), n_chunks, 1, &|lo_c, hi_c| {
                let mut vfe_hint = 0usize;
                for c in lo_c..hi_c {
                    let lo = c * REL_CHUNK;
                    let hi = (lo + REL_CHUNK).min(m_relocs.len());
                    let mut local = Vec::with_capacity(hi - lo);
                    for r in &m_relocs[lo..hi] {
                        if !(matches!(r.target, RelocTarget::Func(_))
                            && vfe_contains_hint(&vfe_dead, r.at, &mut vfe_hint))
                        {
                            local.push((r.at, r.target));
                        }
                    }
                    // SAFETY: chunk index `c` is uniquely owned by this worker.
                    unsafe { *(chunks_base as *mut Vec<(u32, RelocTarget)>).add(c) = local };
                }
            });
            let total_r: usize = chunks.iter().map(Vec::len).sum();
            let mut flat = Vec::with_capacity(total_r);
            for ch in chunks {
                flat.extend(ch);
            }
            flat
        } else {
            let mut vfe_hint = 0usize;
            m_relocs
                .iter()
                .filter(|r| {
                    !(matches!(r.target, RelocTarget::Func(_)) && vfe_contains_hint(&vfe_dead, r.at, &mut vfe_hint))
                })
                .map(|r| (r.at, r.target))
                .collect()
        };
        if !v.is_sorted_by_key(|r| r.0) {
            v.sort_by_key(|r| r.0);
        }
        Rels::Owned(v)
    };
    let tlv_rng = tlv_ranges(m);
    let mut trels: Vec<(u32, RelocTarget)> = m.tdata_relocs.iter().map(|r| (r.at, r.target)).collect();
    if !trels.is_sorted_by_key(|r| r.0) {
        trels.sort_by_key(|r| r.0);
    }
    let refs = m.measured.as_deref().map_or(&[][..], |ms| &ms.refs[..]);
    let has_native = m.has_native_fns();
    // Map each `f.starts` rank `r` (for `ffo[fid] > 0`) to its canonical lowest-id `NativeFn` so ICF-aliased
    // `FuncId`s sharing the same `OP_PROLOGUE` redirect straight to the `NativeFn` without keeping a duplicate stencil.
    let native_of_rank: Vec<u32> = if has_native && !f.starts.is_empty() {
        let mut map = vec![u32::MAX; f.starts.len()];
        let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
        for (fid, nf) in m.native_fns.iter().enumerate().take(m.n_funcs) {
            if nf.is_some() && ffo[fid] > 0 {
                let r = of_id[fid];
                if r != u32::MAX && map[r as usize] == u32::MAX {
                    map[r as usize] = fid as u32;
                }
            }
        }
        map
    } else {
        Vec::new()
    };
    let mut w = Marks {
        live: vec![false; f.starts.len()],
        funcs: vec![],
        native_live: if has_native { vec![false; m.n_funcs] } else { vec![] },
        native_q: vec![],
        item_live: vec![false; items.len()],
        items: vec![],
        tlv_live: vec![false; m.tlvs.len()],
        tlvs: vec![],
    };
    let mark_fn = |w: &mut Marks, fid: u32| {
        if has_native {
            if m.native_fns.get(fid as usize).is_some_and(Option::is_some) {
                let fi = fid as usize;
                if fi < w.native_live.len() && !w.native_live[fi] {
                    w.native_live[fi] = true;
                    w.native_q.push(fid);
                }
                return;
            }
            if !native_of_rank.is_empty()
                && let Some(r) = id(fid)
            {
                let canon = native_of_rank[r];
                if canon != u32::MAX {
                    let ci = canon as usize;
                    if ci < w.native_live.len() && !w.native_live[ci] {
                        w.native_live[ci] = true;
                        w.native_q.push(canon);
                    }
                    return;
                }
            }
        }
        w.func(id(fid), f);
    };
    let follow = |w: &mut Marks, t: RelocTarget| match t {
        RelocTarget::Func(x) => mark_fn(w, x.0),
        RelocTarget::Data(o) => w.item(item_of(o)),
        RelocTarget::Rodata(_) => {}
    };
    mark_fn(&mut w, m.entry_func);
    if let Some((x, _)) = m.personality {
        mark_fn(&mut w, x.0);
    }
    for &(_, x) in &m.exports {
        mark_fn(&mut w, x);
    }
    for &(_, off) in &m.data_exports {
        w.item(item_of(off));
    }
    // Single O(|items| + |rels|) two-pointer sweep: follows relocations outside every listed item AND records each
    // item's exact `(lo, hi)` slice in `rels` so the BFS visits every reachable item in O(1) with zero binary searches.
    let mut item_rels: Vec<(u32, u32)> = Vec::with_capacity(items.len());
    let mut k = 0usize;
    let n_rels = rels.len();
    for &(at, len) in items {
        while k < n_rels && rels.at(k) < at {
            follow(&mut w, rels.target(k));
            k += 1;
        }
        let lo = k;
        let end = at.saturating_add(len);
        while k < n_rels && rels.at(k) < end {
            k += 1;
        }
        item_rels.push((lo as u32, k as u32));
    }
    while k < n_rels {
        follow(&mut w, rels.target(k));
        k += 1;
    }
    // Any `tdata_relocs` outside every non-zero TLV interval (should be empty for `add_tlv`) remain roots.
    if !trels.is_empty() {
        let first_tlv_off = m.tlvs.iter().find(|t| !t.zero).map_or(m.tdata.len() as u32, |t| t.off);
        for r in trels.iter().take_while(|r| r.0 < first_tlv_off) {
            follow(&mut w, r.1);
        }
    }
    // Functions are taken in the order they were found (the prefetches then have time to arrive).
    let mut next = 0;
    loop {
        if let Some(i) = w.items.pop() {
            let (lo, hi) = item_rels[i as usize];
            for ri in lo as usize..hi as usize {
                follow(&mut w, rels.target(ri));
            }
            continue;
        }
        if let Some(i) = w.tlvs.pop() {
            let (at, end) = tlv_rng[i as usize];
            if at < end {
                let lo = trels.partition_point(|r| r.0 < at);
                for r in trels[lo..].iter().take_while(|r| r.0 < end) {
                    follow(&mut w, r.1);
                }
            }
            continue;
        }
        if let Some(fid) = w.native_q.pop() {
            if let Some(Some(nf)) = m.native_fns.get(fid as usize) {
                for r in &nf.relocs {
                    match *r {
                        crate::ir::NativeReloc::CallFunc { func, .. }
                        | crate::ir::NativeReloc::FuncAddr { func, .. }
                        | crate::ir::NativeReloc::X64Rel32Func { func, .. } => mark_fn(&mut w, func),
                        crate::ir::NativeReloc::DataAddr { off, .. }
                        | crate::ir::NativeReloc::X64Rel32Data { data_off: off, .. } => w.item(item_of(off)),
                        crate::ir::NativeReloc::TlsAddr { tlv, .. }
                        | crate::ir::NativeReloc::Arm64TlsLocalExec { tlv, .. }
                        | crate::ir::NativeReloc::Arm64TlsDescGot { tlv, .. }
                        | crate::ir::NativeReloc::X64TlsLocalExec { tlv, .. }
                        | crate::ir::NativeReloc::X64TlsDescGot { tlv, .. }
                        | crate::ir::NativeReloc::X64TlvDesc { tlv, .. } => w.tlv(tlv),
                        _ => {}
                    }
                }
            }
            continue;
        }
        let Some(&i) = w.funcs.get(next) else { break };
        next += 1;
        // The references (or the first ops) of a function the walk takes soon.
        if let Some(&j) = w.funcs.get(next + AHEAD) {
            match f.refs[j as usize] {
                Some((p, lo, _)) => {
                    if let Some(x) = refs[p as usize].get(lo as usize) {
                        prefetch(x)
                    }
                }
                None => prefetch(&ops[f.starts[j as usize] as usize]),
            }
        }
        if let Some((p, lo, hi)) = f.refs[i as usize] {
            for &x in &refs[p as usize][lo as usize..hi as usize] {
                if x & REF_DATA != 0 {
                    w.item(item_of(x & !REF_DATA));
                } else if x & REF_TLV != 0 {
                    w.tlv(x & !REF_TLV);
                } else {
                    mark_fn(&mut w, x);
                }
            }
            continue;
        }
        let (s, e) = (f.starts[i as usize], f.starts.get(i as usize + 1).copied().unwrap_or(n));
        for op in &ops[s as usize..e as usize] {
            match op.code {
                OP_CALL | OP_TAILCALL | OP_FUNCADDR => mark_fn(&mut w, op.a),
                // (`sub` 1 is rodata, 2 an import.)
                OP_GLOBALADDR if op.flags & 7 == 0 => w.item(item_of(op.a)),
                // (`sub` 1/2 are already-lowered ELF Local-Exec TPREL offsets.)
                OP_TLSADDR if op.flags & 7 == 0 => w.tlv(op.a),
                _ => {}
            }
        }
    }
    (w.live, w.item_live, w.tlv_live, vfe_dead, w.native_live)
}

/// Raw pointer for parallel per-element writes in `fold_identical`.
#[derive(Clone, Copy)]
struct HashOut(*mut (u64, u32));
unsafe impl Send for HashOut {}
unsafe impl Sync for HashOut {}
impl HashOut {
    fn p(self) -> *mut (u64, u32) {
        self.0
    }
}

/// Normalizes one IR op in function `[s, active_end)` (index `self_r` in `plan.starts`):
/// - Rewrites internal branch targets and landing pads (`LPAD_CATCH` bit preserved) to function-local op offsets.
/// - Canonicalizes direct `OP_CALL`/`OP_TAILCALL` targets through `of_id` + `thunk_canon` and maps self-recursion to
///   `u32::MAX` (never rewriting `OP_FUNCADDR`, preserving pointer identity).
#[inline]
fn normalize_op(
    mut op: Op,
    s: u32,
    active_end: u32,
    bfo: &[u32],
    self_r: u32,
    of_id: &[u32],
    thunk_canon: &[u32],
) -> Option<Op> {
    match op.code {
        OP_BR => {
            let t = *bfo.get(op.a as usize)?;
            if t < s || t > active_end {
                return None;
            }
            op.a = t - s;
        }
        OP_JMPNZ | OP_JMPZ | OP_BR_OVF => {
            let t = *bfo.get(op.b as usize)?;
            if t < s || t > active_end {
                return None;
            }
            op.b = t - s;
        }
        OP_JMP_EQ..=OP_JMP_SLE => {
            let t = *bfo.get(op.d as usize)?;
            if t < s || t > active_end {
                return None;
            }
            op.d = t - s;
        }
        OP_CALL | OP_CALLIND | OP_CALLEXT => {
            if op.b != 0 {
                let catch = op.b & LPAD_CATCH;
                let bid = op.b & !LPAD_CATCH;
                let t = *bfo.get(bid as usize)?;
                if t < s || t > active_end || t - s >= LPAD_CATCH {
                    return None;
                }
                op.b = (t - s) | catch;
            }
            if op.code == OP_CALL
                && let Some(&cr) = of_id.get(op.a as usize)
                && cr != u32::MAX
            {
                let canon_r = thunk_canon.get(cr as usize).copied().filter(|&x| x != u32::MAX).unwrap_or(cr);
                op.a = if canon_r == self_r { u32::MAX } else { canon_r };
            }
        }
        OP_TAILCALL => {
            if let Some(&cr) = of_id.get(op.a as usize)
                && cr != u32::MAX
            {
                let canon_r = thunk_canon.get(cr as usize).copied().filter(|&x| x != u32::MAX).unwrap_or(cr);
                op.a = if canon_r == self_r { u32::MAX } else { canon_r };
            }
        }
        _ => {}
    }
    Some(op)
}

#[inline]
fn hash_op(mut h: u64, op: Op) -> u64 {
    const K: u64 = 0x517cc1b727220a95;
    let w0 = (op.code as u64) | ((op.ty as u64) << 8) | ((op.flags as u64) << 16) | ((op.d as u64) << 32);
    let w1 = (op.a as u64) | ((op.b as u64) << 32);
    h = (h.rotate_left(5) ^ w0).wrapping_mul(K);
    (h.rotate_left(5) ^ w1).wrapping_mul(K)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn funcs_equal(
    ops: &[Op],
    bfo: &[u32],
    r1: u32,
    s1: usize,
    r2: u32,
    s2: usize,
    len: usize,
    of_id: &[u32],
    thunk_canon: &[u32],
) -> bool {
    let (s1u, e1u) = (s1 as u32, (s1 + len) as u32);
    let (s2u, e2u) = (s2 as u32, (s2 + len) as u32);
    for k in 0..len {
        let Some(a) = normalize_op(ops[s1 + k], s1u, e1u, bfo, r1, of_id, thunk_canon) else {
            return false;
        };
        let Some(b) = normalize_op(ops[s2 + k], s2u, e2u, bfo, r2, of_id, thunk_canon) else {
            return false;
        };
        if a != b {
            return false;
        }
    }
    true
}

#[inline]
fn fast_sig(ops: &[Op], s: usize, active_end: usize) -> u64 {
    const K: u64 = 0x517cc1b727220a95;
    let n = active_end - s;
    let mut h = hash_op((n as u64).wrapping_mul(K), ops[s]);
    for &(min_n, idx) in &[(2, s + 1), (3, active_end - 1), (4, s + (n >> 1))] {
        if n >= min_n {
            let o = ops[idx];
            let w = (o.code as u64) | ((o.ty as u64) << 8) | ((o.flags as u64) << 16);
            h = (h.rotate_left(5) ^ w).wrapping_mul(K);
        }
    }
    h
}

/// Raw mutable pointer for parallel per-chunk `m.ops` rewrites in `fold_identical_ex` / `compact_data`.
#[derive(Clone, Copy)]
struct OpsMut(*mut Op);
unsafe impl Send for OpsMut {}
unsafe impl Sync for OpsMut {}
impl OpsMut {
    #[inline]
    fn p(self) -> *mut Op {
        self.0
    }
}

/// Safe parallel IR Identical Code Folding (ICF) + Mold Safe-ICF 4-byte tail-thunks (`FTLC #2`):
/// - Deduplicates live functions with identical normalized IR bodies (including unwind landing pads with `LPAD_CATCH`
///   preserved, self-recursive calls, and 2-round bottom-up call-graph propagation).
/// - Address-not-taken duplicates fold directly (`0 B`, `plan.live[r2] = false`, `FuncId`s redirected to `r_canon`).
/// - Address-taken / vtable / drop-glue duplicates (`pinned_r`, `>= 6` ops) preserve distinct pointer identity while
///   rewriting in-place to a 2-op frameless tail-thunk (`OP_PROLOGUE sub=4; OP_TAILCALL sub=2 canon_fid` -> single
///   4-byte `b _canon` on ARM64 / 5-byte `jmp _canon` on x86_64) and bypassing the thunk at direct call sites!
/// Returns the total number of folded + tail-thunked duplicate functions.
pub fn fold_identical(m: &mut ModuleBuf, plan: &mut Funcs) -> usize {
    fold_identical_ex(m, plan, 2, true)
}

/// Configurable entry point for [`fold_identical`]: `-O0` (`DEFAULT`) passes `max_rounds = 1, enable_thunks = false`
/// for maximum compile speed (single exact pass, zero tail-thunk rewrites), while `-O1+`/`-Os`/`-Oz` pass
/// `max_rounds = 2, enable_thunks = true` for full bottom-up caller re-folding + Mold Safe-ICF tail-thunks.
pub fn fold_identical_ex(m: &mut ModuleBuf, plan: &mut Funcs, max_rounds: usize, enable_thunks: bool) -> usize {
    const MIN_THUNK_OPS: usize = 6;
    const NOP: Op = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
    let rounds = max_rounds.max(1);

    let nf = plan.starts.len();
    let n_funcs = m.n_funcs;
    if nf < 2 || plan.of_id.len() != n_funcs {
        return 0;
    }
    let n_ops = m.n_ops;

    // Address-taken / ABI-rooted `FuncId`s must keep distinct pointer identity (`fn_a as usize != fn_b as usize`).
    let pinned_fid: Vec<AtomicBool> = (0..n_funcs).map(|_| AtomicBool::new(false)).collect();
    let pin = |f: u32| {
        if let Some(slot) = pinned_fid.get(f as usize)
            && !slot.load(Ordering::Relaxed)
        {
            slot.store(true, Ordering::Relaxed);
        }
    };
    pin(m.entry_func);
    if let Some((f, _)) = m.personality {
        pin(f.0);
    }
    for &(_, f) in &m.exports {
        pin(f);
    }
    let m_relocs = m.relocs.as_slice();
    let vfe_dead = &plan.vfe_dead;
    let pin_relocs = |lo: usize, hi: usize| {
        let mut vfe_hint = 0usize;
        for r in &m_relocs[lo..hi] {
            if let RelocTarget::Func(f) = r.target
                && !vfe_contains_hint(vfe_dead, r.at, &mut vfe_hint)
                && let Some(slot) = pinned_fid.get(f.0 as usize)
                && !slot.load(Ordering::Relaxed)
            {
                slot.store(true, Ordering::Relaxed);
            }
        }
    };
    if m_relocs.len() >= 16_384 {
        par_chunks(shared_pool(), m_relocs.len(), 4096, &pin_relocs);
    } else {
        pin_relocs(0, m_relocs.len());
    }
    for r in &m.tdata_relocs {
        if let RelocTarget::Func(f) = r.target {
            pin(f.0);
        }
    }

    {
        let ops = m.ops();
        let pre = plan.starts.first().map_or(n_ops, |&s| (s as usize).min(n_ops));
        for op in &ops[..pre] {
            if op.code == OP_FUNCADDR {
                pin(op.a);
            }
        }
        let live_rs: Vec<usize> = (0..nf).filter(|&r| plan.live[r]).collect();
        if live_rs.len() < 2 {
            return 0;
        }
        let scan_addr = |lo: usize, hi: usize| {
            for &r in &live_rs[lo..hi] {
                let (s, e) = (plan.starts[r] as usize, plan.end(r, n_ops) as usize);
                for op in &ops[s..e] {
                    if op.code == OP_FUNCADDR
                        && let Some(slot) = pinned_fid.get(op.a as usize)
                        && !slot.load(Ordering::Relaxed)
                    {
                        slot.store(true, Ordering::Relaxed);
                    }
                }
            }
        };
        if live_rs.len() >= 512 {
            par_chunks(shared_pool(), live_rs.len(), 256, &scan_addr);
        } else {
            scan_addr(0, live_rs.len());
        }
    }

    // Per-function pin flags, never-thunk guards (entry / personality / orphaned), and canonical FuncId per `r`.
    let mut pinned_r = vec![false; nf];
    let mut never_thunk_r = vec![false; nf];
    let mut r_to_fid = vec![u32::MAX; nf];
    {
        let ffo = &m.func_first_op.as_slice()[..n_funcs];
        for (fid, &r_u32) in plan.of_id.iter().enumerate() {
            if r_u32 == u32::MAX {
                continue;
            }
            let r = r_u32 as usize;
            if r >= nf {
                continue;
            }
            let exact = ffo[fid] == plan.starts[r];
            if exact && r_to_fid[r] == u32::MAX {
                r_to_fid[r] = fid as u32;
            }
            if pinned_fid[fid].load(Ordering::Relaxed) || !exact {
                pinned_r[r] = true;
            }
            if !exact || fid as u32 == m.entry_func || m.personality.is_some_and(|(pf, _)| pf.0 == fid as u32) {
                never_thunk_r[r] = true;
            }
        }
    }

    let mut thunk_canon = vec![u32::MAX; nf];
    let mut is_thunk_fid: Vec<bool> = Vec::new();
    let mut total_folded = 0usize;

    // Bottom-up fixed-point ICF: Round 1 folds leaves (+ pinned tail-thunks when `enable_thunks`); Round 2 folds
    // callers whose direct callees were unified in Round 1.
    for _round in 0..rounds {
        let live_rs: Vec<usize> =
            (0..nf).filter(|&r| plan.live[r] && thunk_canon[r] == u32::MAX).collect();
        if live_rs.len() < 2 {
            break;
        }

        let (cands, hashes) = {
            let ops = m.ops();
            let bfo = &m.block_first_op.as_slice()[..m.n_blocks];

            let mut pre_sigs = vec![(0u64, 0u32); live_rs.len()];
            let pre_out = HashOut(pre_sigs.as_mut_ptr());
            let compute_sigs = |lo: usize, hi: usize| {
                for i in lo..hi {
                    let r = live_rs[i];
                    let (s, e) = (plan.starts[r] as usize, plan.end(r, n_ops) as usize);
                    if s < e && ops[s].code == OP_PROLOGUE {
                        let mut active_end = e;
                        while active_end > s + 1 && ops[active_end - 1].code == OP_NOP {
                            active_end -= 1;
                        }
                        let sig = fast_sig(ops, s, active_end);
                        // SAFETY: each chunk writes its own disjoint index `i`.
                        unsafe { *pre_out.p().add(i) = (sig, active_end as u32) };
                    }
                }
            };
            if live_rs.len() >= 512 {
                par_chunks(shared_pool(), live_rs.len(), 256, &compute_sigs);
            } else {
                compute_sigs(0, live_rs.len());
            }

            // Filter unique pre-signatures via 16-bucket radix sort (parallelized across cores, zero FxMap allocation).
            let need_hash = vec![false; live_rs.len()];
            {
                let mut buckets: [Vec<(u64, u32)>; 16] = std::array::from_fn(|_| Vec::new());
                let est = live_rs.len() / 16 + 16;
                for b in &mut buckets {
                    b.reserve(est);
                }
                for (i, &(sig, active_end)) in pre_sigs.iter().enumerate() {
                    if active_end != 0 {
                        buckets[(sig >> 60) as usize].push((sig, i as u32));
                    }
                }
                let need_atomic: &[AtomicBool] = unsafe {
                    // SAFETY: `AtomicBool` has identical size and alignment to `bool`; each `i` is unique across buckets.
                    std::slice::from_raw_parts(need_hash.as_ptr() as *const AtomicBool, need_hash.len())
                };
                let process_sig_bucket = |b: &mut Vec<(u64, u32)>| {
                    b.sort_unstable_by_key(|&(sig, _)| sig);
                    let mut j = 0usize;
                    while j < b.len() {
                        let sig = b[j].0;
                        let mut k = j + 1;
                        while k < b.len() && b[k].0 == sig {
                            k += 1;
                        }
                        if k - j >= 2 {
                            for &(_, idx) in &b[j..k] {
                                need_atomic[idx as usize].store(true, Ordering::Relaxed);
                            }
                        }
                        j = k;
                    }
                };
                if live_rs.len() >= 4096 {
                    let b_ptr = buckets.as_mut_ptr() as usize;
                    shared_pool().for_each_claimed(16, 1, |bi| {
                        // SAFETY: each worker owns its disjoint bucket `bi < 16`.
                        let b = unsafe { &mut *(b_ptr as *mut Vec<(u64, u32)>).add(bi) };
                        process_sig_bucket(b);
                    });
                } else {
                    for b in &mut buckets {
                        process_sig_bucket(b);
                    }
                }
            }
            let cands: Vec<(usize, usize)> = live_rs
                .iter()
                .zip(&pre_sigs)
                .zip(&need_hash)
                .filter_map(|((&r, &(_, active_end)), &keep)| keep.then_some((r, active_end as usize)))
                .collect();
            if cands.len() < 2 {
                break;
            }

            let mut hashes = vec![(0u64, 0u32); cands.len()];
            let out = HashOut(hashes.as_mut_ptr());
            let of_id_ref = &plan.of_id;
            let tc_ref = &thunk_canon;
            let hash_range = |lo: usize, hi: usize| {
                for (i, &(r, active_end)) in cands.iter().enumerate().take(hi).skip(lo) {
                    let s = plan.starts[r] as usize;
                    let (su, eu) = (s as u32, active_end as u32);
                    let mut h = (active_end - s) as u64;
                    let mut ok = true;
                    for op in &ops[s..active_end] {
                        match normalize_op(*op, su, eu, bfo, r as u32, of_id_ref, tc_ref) {
                            Some(norm) => h = hash_op(h, norm),
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    // SAFETY: each chunk writes its own disjoint index `i`.
                    unsafe { *out.p().add(i) = if ok { (h, (active_end - s) as u32) } else { (0, 0) } };
                }
            };
            if cands.len() >= 512 {
                par_chunks(shared_pool(), cands.len(), 128, &hash_range);
            } else {
                hash_range(0, cands.len());
            }
            (cands, hashes)
        };

        // Group exact equivalence classes deterministically via 16-bucket radix sort + parallel `funcs_equal`.
        let mut classes: Vec<Vec<(usize, usize)>> = Vec::new(); // elements: (r, len)
        {
            let ops = m.ops();
            let bfo = &m.block_first_op.as_slice()[..m.n_blocks];
            let mut buckets: [Vec<(u64, u32, u32)>; 16] = std::array::from_fn(|_| Vec::new());
            for (&(r, _), &(h, len)) in cands.iter().zip(&hashes) {
                if len != 0 {
                    buckets[(h >> 60) as usize].push((h, len, r as u32));
                }
            }
            let mut b_classes: [Vec<Vec<(usize, usize)>>; 16] = std::array::from_fn(|_| Vec::new());
            let starts = &plan.starts;
            let of_id_ref = &plan.of_id;
            let tc_ref = &thunk_canon;
            let group_bucket = |b: &mut Vec<(u64, u32, u32)>, out_cls: &mut Vec<Vec<(usize, usize)>>| {
                b.sort_unstable();
                let mut j = 0usize;
                let mut run_cls: Vec<Vec<(usize, usize)>> = Vec::new();
                while j < b.len() {
                    let (h, len, _) = b[j];
                    let mut k = j + 1;
                    while k < b.len() && b[k].0 == h && b[k].1 == len {
                        k += 1;
                    }
                    if k - j >= 2 {
                        run_cls.clear();
                        for &(_, _, r_u32) in &b[j..k] {
                            let r = r_u32 as usize;
                            let s2 = starts[r] as usize;
                            if let Some(cls) = run_cls.iter_mut().find(|cls| {
                                let (rp, _) = cls[0];
                                funcs_equal(
                                    ops,
                                    bfo,
                                    rp as u32,
                                    starts[rp] as usize,
                                    r_u32,
                                    s2,
                                    len as usize,
                                    of_id_ref,
                                    tc_ref,
                                )
                            }) {
                                cls.push((r, len as usize));
                            } else {
                                run_cls.push(vec![(r, len as usize)]);
                            }
                        }
                        for cls in run_cls.drain(..) {
                            if cls.len() >= 2 {
                                out_cls.push(cls);
                            }
                        }
                    }
                    j = k;
                }
            };
            if cands.len() >= 1024 {
                let b_ptr = buckets.as_mut_ptr() as usize;
                let c_ptr = b_classes.as_mut_ptr() as usize;
                shared_pool().for_each_claimed(16, 1, |bi| {
                    // SAFETY: each worker owns its disjoint bucket `bi < 16`.
                    let b = unsafe { &mut *(b_ptr as *mut Vec<(u64, u32, u32)>).add(bi) };
                    let out_cls = unsafe { &mut *(c_ptr as *mut Vec<Vec<(usize, usize)>>).add(bi) };
                    group_bucket(b, out_cls);
                });
            } else {
                for (b, out_cls) in buckets.iter_mut().zip(b_classes.iter_mut()) {
                    group_bucket(b, out_cls);
                }
            }
            for bc in b_classes {
                classes.extend(bc);
            }
            classes.sort_unstable_by_key(|cls| cls[0].0);
        }

        let mut direct_folds: Vec<(usize, usize)> = Vec::new();
        let mut thunk_folds: Vec<(usize, usize, u32)> = Vec::new(); // (r2, r_canon, canon_fid)
        for cls in &classes {
            if cls.len() < 2 {
                continue;
            }
            // Prefer the first pinned member as canonical (never needs a thunk when folding unpinned dups into it).
            let canon_idx = cls.iter().position(|&(r, _)| pinned_r[r]).unwrap_or(0);
            let (r_canon, _) = cls[canon_idx];
            let canon_fid = r_to_fid[r_canon];
            for (idx, &(r2, len2)) in cls.iter().enumerate() {
                if idx == canon_idx {
                    continue;
                }
                if !pinned_r[r2] {
                    direct_folds.push((r2, r_canon));
                } else if enable_thunks
                    && !never_thunk_r[r2]
                    && len2 >= MIN_THUNK_OPS
                    && canon_fid != u32::MAX
                    && r_to_fid[r2] != u32::MAX
                {
                    thunk_folds.push((r2, r_canon, canon_fid));
                }
            }
        }

        let round_count = direct_folds.len() + thunk_folds.len();
        if round_count == 0 {
            break;
        }
        total_folded += round_count;

        if !direct_folds.is_empty() {
            let mut remap_r = vec![u32::MAX; nf];
            for &(r2, r1) in &direct_folds {
                remap_r[r2] = r1 as u32;
                plan.live[r2] = false;
            }
            let ffo_mut = m.func_first_op.as_mut_slice();
            for (fid, r_slot) in plan.of_id.iter_mut().enumerate() {
                let r = *r_slot;
                if r != u32::MAX && (r as usize) < nf {
                    let r1 = remap_r[r as usize];
                    if r1 != u32::MAX {
                        ffo_mut[fid] = plan.starts[r1 as usize];
                        *r_slot = r1;
                    }
                }
            }
        }

        if !thunk_folds.is_empty() {
            if is_thunk_fid.is_empty() {
                is_thunk_fid.resize(n_funcs, false);
            }
            let mut thunk_r_target: Vec<u32> = vec![u32::MAX; nf];
            for &(r2, r_canon, canon_fid) in &thunk_folds {
                let s2 = plan.starts[r2] as usize;
                let e2 = plan.end(r2, n_ops) as usize;
                {
                    let ops_mut = m.ops.as_mut_slice();
                    ops_mut[s2] = Op { code: OP_PROLOGUE, ty: TY_I64, flags: 4, d: 0, a: 0, b: 0 };
                    ops_mut[s2 + 1] = Op { code: OP_TAILCALL, ty: TY_I64, flags: 2, d: 0, a: canon_fid, b: 0 };
                    ops_mut[s2 + 2..e2].fill(NOP);
                }
                plan.pads[r2] = false;
                plan.words[r2] = u32::MAX;
                if let Some(ms) = m.measured.as_mut() {
                    ms.forget(s2 as u32);
                }
                thunk_canon[r2] = r_canon as u32;
                thunk_r_target[r2] = canon_fid;
            }
            // Intersect (`&=`) `canon_fid`'s sound metadata (`FN_HINT_SRET`, `FN_HINT_RET_BOOL`, `param_noalias`,
            // `param_readonly`, `param_word_freeze`) with every thunked duplicate BEFORE clearing the thunk's own
            // metadata — matching `lift.rs:154-212` so direct callers redirected to `canon_fid` and indirect callers
            // jumping through the thunk never observe unshared alias/freeze/return guarantees!
            let mut fid_to_canon: Vec<u32> = vec![u32::MAX; n_funcs];
            let mut canon_dups: FxMap<u32, Vec<u32>> = FxMap::default();
            for (fid, &r_u32) in plan.of_id.iter().enumerate() {
                if r_u32 != u32::MAX && (r_u32 as usize) < nf {
                    let cf = thunk_r_target[r_u32 as usize];
                    if cf != u32::MAX {
                        is_thunk_fid[fid] = true;
                        fid_to_canon[fid] = cf;
                        canon_dups.entry(cf).or_default().push(fid as u32);
                    }
                }
            }
            if !canon_dups.is_empty() {
                // Capture `param_word_freeze` + original `param_readonly` masks before mutating them.
                let mut raw_wf: FxMap<(u32, u8), u64> = FxMap::default();
                if !m.param_word_freeze.is_empty() {
                    for &(f, reg, mask) in &m.param_word_freeze {
                        if mask != 0 && reg < 8 {
                            raw_wf.entry((f, reg)).and_modify(|v| *v |= mask).or_insert(mask);
                        }
                    }
                }
                let mut touched_canons: FxMap<u32, [u64; 8]> = FxMap::default();
                for (&cf, dups) in &canon_dups {
                    let orig_ro_c = m.param_readonly_mask(cf);
                    let mut new_ro_c = orig_ro_c;
                    let mut new_na_c = m.param_noalias_mask(cf);
                    let mut drop_hints = 0u8;
                    for &dup_fid in dups {
                        let dup_h = m.fn_hints.get(dup_fid as usize).copied().unwrap_or(0);
                        drop_hints |= (!dup_h) & (crate::ir::FN_HINT_SRET | crate::ir::FN_HINT_RET_BOOL);
                        new_na_c &= m.param_noalias_mask(dup_fid);
                        new_ro_c &= m.param_readonly_mask(dup_fid);
                    }
                    if !raw_wf.is_empty() {
                        let eff_wf = |f: u32, r: u8, ro_mask: u16| -> u64 {
                            if (ro_mask & (1u16 << r)) != 0 {
                                u64::MAX
                            } else {
                                raw_wf.get(&(f, r)).copied().unwrap_or(0)
                            }
                        };
                        let mut wf_arr = [0u64; 8];
                        for r in 0..8u8 {
                            if (new_ro_c & (1u16 << r)) != 0 {
                                continue;
                            }
                            let mut cur = eff_wf(cf, r, orig_ro_c);
                            if cur != 0 {
                                for &dup_fid in dups {
                                    cur &= eff_wf(dup_fid, r, m.param_readonly_mask(dup_fid));
                                    if cur == 0 {
                                        break;
                                    }
                                }
                            }
                            wf_arr[r as usize] = cur;
                        }
                        touched_canons.insert(cf, wf_arr);
                    }
                    if let Some(ch) = m.fn_hints.get_mut(cf as usize) {
                        *ch &= !drop_hints;
                    }
                    if let Some(cna) = m.param_noalias.get_mut(cf as usize) {
                        *cna = new_na_c;
                    }
                    if let Some(cro) = m.param_readonly.get_mut(cf as usize) {
                        *cro = new_ro_c;
                    }
                }
                if !touched_canons.is_empty() {
                    m.param_word_freeze.retain(|&(f, _, _)| !touched_canons.contains_key(&f));
                    for (&cf, wf_arr) in &touched_canons {
                        for (r, &mask) in wf_arr.iter().enumerate() {
                            if mask != 0 {
                                m.param_word_freeze.push((cf, r as u8, mask));
                            }
                        }
                    }
                }
                // Now clear stale per-fid metadata for thunked FuncIds and mark `FN_HINT_INLINE_NEVER`.
                for dups in canon_dups.values() {
                    for &dup_fid in dups {
                        let fid = dup_fid as usize;
                        if let Some(h) = m.fn_hints.get_mut(fid) {
                            *h = (*h & FN_HINT_COLD) | FN_HINT_INLINE_NEVER;
                        } else {
                            m.set_fn_hint(dup_fid, FN_HINT_INLINE_NEVER);
                        }
                        if let Some(na) = m.param_noalias.get_mut(fid) {
                            *na = 0;
                        }
                        if let Some(ro) = m.param_readonly.get_mut(fid) {
                            *ro = 0;
                        }
                        if let Some(fo) = m.func_frame_objs.get_mut(fid) {
                            *fo = (0, 0, 0);
                        }
                    }
                }
            }
            // Bypass newly created tail-thunks at direct `OP_CALL`/`OP_TAILCALL` sites in live non-thunk functions
            // in parallel across `shared_pool()` (preserving `OP_FUNCADDR` and `m.relocs` untouched so pointer
            // identity is 100% preserved).
            let bypass_rs: Vec<usize> =
                (0..nf).filter(|&r| plan.live[r] && thunk_canon[r] == u32::MAX).collect();
            let ops_ptr = OpsMut(m.ops.as_mut_slice().as_mut_ptr());
            let fid_to_canon_ref = &fid_to_canon;
            let plan_ref = &*plan;
            let bypass_range = |lo: usize, hi: usize| {
                for &r in &bypass_rs[lo..hi] {
                    let s = plan_ref.starts[r] as usize;
                    let e = plan_ref.end(r, n_ops) as usize;
                    // SAFETY: each `r` owns its strictly disjoint `[s..e)` slice of `m.ops`.
                    let slice = unsafe { std::slice::from_raw_parts_mut(ops_ptr.p().add(s), e - s) };
                    for op in slice {
                        if matches!(op.code, OP_CALL | OP_TAILCALL)
                            && let Some(&cf) = fid_to_canon_ref.get(op.a as usize)
                            && cf != u32::MAX
                        {
                            op.a = cf;
                        }
                    }
                }
            };
            if bypass_rs.len() >= 512 {
                par_chunks(shared_pool(), bypass_rs.len(), 256, &bypass_range);
            } else {
                bypass_range(0, bypass_rs.len());
            }
        }
    }

    if !is_thunk_fid.is_empty() && !m.param_word_freeze.is_empty() {
        m.param_word_freeze.retain(|&(f, _, _)| !is_thunk_fid.get(f as usize).copied().unwrap_or(false));
    }
    total_folded
}

/// Statistics returned by [`merge_rodata`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RodataMergeStats {
    pub before_bytes: usize,
    pub after_bytes: usize,
    pub items_total: usize,
    pub exact_deduped: usize,
    pub suffix_merged: usize,
}

/// Deduplicates identical read-only data items and performs O(N log N) string-suffix / tail merging on 1-byte-aligned
/// rodata slices (gated on `-Os` / `-Oz` / `--merge-rodata`). Remaps every `OP_GLOBALADDR(sub = 1)` and every
/// `RelocTarget::Rodata` in `m.relocs` and `m.tdata_relocs`, preserving exact alignment for all `align > 1` items.
pub fn merge_rodata(m: &mut ModuleBuf) -> RodataMergeStats {
    let before_bytes = m.rodata.len();
    if before_bytes == 0 {
        return RodataMergeStats::default();
    }
    let old_ro = &m.rodata;
    let ops = m.ops();

    // 1. Collect all referenced rodata offsets (ops + data relocs + tdata relocs).
    let mut ref_offs: Vec<u32> = Vec::new();
    let mut span_guards: Vec<(u32, u32)> = Vec::new();
    for op in ops {
        if op.code == OP_GLOBALADDR && (op.flags & 7) == 1 && (op.a as usize) <= before_bytes {
            ref_offs.push(op.a);
        }
    }
    for r in m.relocs.iter().chain(m.tdata_relocs.iter()) {
        if let RelocTarget::Rodata(off) = r.target
            && (off as usize) <= before_bytes
        {
            ref_offs.push(off);
            if r.addend > 0 {
                let end = off.saturating_add(r.addend).min(before_bytes as u32);
                span_guards.push((off, end));
            }
        }
    }
    if ref_offs.is_empty() {
        m.rodata.clear();
        m.rodata_items.clear();
        return RodataMergeStats { before_bytes, after_bytes: 0, ..Default::default() };
    }
    ref_offs.sort_unstable();
    ref_offs.dedup();

    // 2. Partition `old_ro` into disjoint `(off, len, align)` items.
    //    Use `m.rodata_items` when complete & sorted; otherwise infer clean contiguous spans from `ref_offs`.
    let items_valid = !m.rodata_items.is_empty()
        && m.rodata_items.windows(2).all(|w| w[0].0.saturating_add(w[0].1) <= w[1].0)
        && m.rodata_items.last().is_some_and(|&(o, l, _)| (o as usize + l as usize) == before_bytes)
        && ref_offs.iter().all(|&ro| {
            if ro as usize == before_bytes {
                return true;
            }
            let i = m.rodata_items.partition_point(|it| it.0 <= ro);
            i > 0 && {
                let (o, l, _) = m.rodata_items[i - 1];
                ro < o + l || (l == 0 && ro == o)
            }
        })
        && span_guards.iter().all(|&(lo, hi)| {
            let i = m.rodata_items.partition_point(|it| it.0 <= lo);
            i > 0 && {
                let (o, l, _) = m.rodata_items[i - 1];
                hi <= o + l
            }
        });

    let mut items: Vec<(u32, u32, u32)> = Vec::new(); // (old_off, len, align)
    if items_valid {
        // Keep only referenced items (plus exact bounds).
        for &(o, l, al2) in &m.rodata_items {
            let end = o + l;
            let p = ref_offs.partition_point(|&x| x < o);
            if p < ref_offs.len() && (ref_offs[p] < end || (l == 0 && ref_offs[p] == o)) {
                items.push((o, l, 1u32 << (al2 as u32).min(12)));
            }
        }
    } else {
        // Infer items from sorted `ref_offs`, merging any interval spanned by a non-zero reloc addend.
        let n_ref = ref_offs.len();
        let mut idx = 0usize;
        while idx < n_ref {
            let start = ref_offs[idx];
            if start as usize >= before_bytes {
                break;
            }
            let mut end = ref_offs.get(idx + 1).copied().unwrap_or(before_bytes as u32).min(before_bytes as u32);
            loop {
                let mut grew = false;
                for &(glo, ghi) in &span_guards {
                    if glo >= start && glo < end && ghi > end {
                        end = ghi;
                        grew = true;
                    }
                }
                if !grew {
                    break;
                }
            }
            items.push((start, end - start, 1));
            idx += 1;
            while idx < n_ref && ref_offs[idx] < end {
                idx += 1;
            }
        }
    }
    let items_total = items.len();
    if items_total == 0 {
        m.rodata.clear();
        m.rodata_items.clear();
        return RodataMergeStats { before_bytes, after_bytes: 0, ..Default::default() };
    }

    // 3. Cross-alignment exact content deduplication keyed by `bytes` alone:
    //    when an `align = 1` slice and an `align = 8` slice share identical bytes, promote to `max(align_a, align_b)`
    //    so every caller gets valid alignment from a single copy!
    let mut uniq_by_content: FxMap<&[u8], usize> =
        FxMap::with_capacity_and_hasher(items_total, Default::default());
    let mut uniq_items: Vec<(u32, u32, u32)> = Vec::with_capacity(items_total); // (old_off, len, align)
    let mut item_to_uniq: Vec<usize> = Vec::with_capacity(items_total);
    let mut exact_deduped = 0usize;
    for &(o, l, align) in &items {
        let slice = &old_ro[o as usize..(o + l) as usize];
        if let Some(&u) = uniq_by_content.get(slice) {
            if align > uniq_items[u].2 {
                uniq_items[u].2 = align;
            }
            item_to_uniq.push(u);
            exact_deduped += 1;
        } else {
            let u = uniq_items.len();
            uniq_by_content.insert(slice, u);
            uniq_items.push((o, l, align));
            item_to_uniq.push(u);
        }
    }

    // 4. O(N log N) Reversed-Byte Sort Suffix / Tail Merging for `align == 1` non-empty items:
    //    `A` is a suffix of `B` iff `rev(A)` is a prefix of `rev(B)`. In ascending reversed-lexicographical order,
    //    every suffix-mergeable item is a suffix of the immediately following element!
    let n_uniq = uniq_items.len();
    let mut host_of: Vec<Option<(usize, u32)>> = vec![None; n_uniq]; // Some((root_uniq_idx, delta_from_root_start))
    let mut str_idxs: Vec<usize> = (0..n_uniq).filter(|&u| uniq_items[u].2 == 1 && uniq_items[u].1 > 0).collect();
    str_idxs.sort_unstable_by(|&a, &b| {
        let sa = &old_ro[uniq_items[a].0 as usize..(uniq_items[a].0 + uniq_items[a].1) as usize];
        let sb = &old_ro[uniq_items[b].0 as usize..(uniq_items[b].0 + uniq_items[b].1) as usize];
        sa.iter().rev().cmp(sb.iter().rev())
    });
    let mut suffix_merged = 0usize;
    if str_idxs.len() >= 2 {
        // Walk backwards so each element resolves immediately to its final longest host!
        for k in (0..str_idxs.len() - 1).rev() {
            let u = str_idxs[k];
            let next_u = str_idxs[k + 1];
            let su = &old_ro[uniq_items[u].0 as usize..(uniq_items[u].0 + uniq_items[u].1) as usize];
            let (root, root_len) = match host_of[next_u] {
                Some((r, _)) => (r, uniq_items[r].1),
                None => (next_u, uniq_items[next_u].1),
            };
            let sr = &old_ro[uniq_items[root].0 as usize..(uniq_items[root].0 + root_len) as usize];
            if sr.len() >= su.len() && sr.ends_with(su) {
                host_of[u] = Some((root, (sr.len() - su.len()) as u32));
                suffix_merged += 1;
            }
        }
    }

    // 4b. O(N) 4-byte k-mer interior substring packing for Rust non-NUL `align == 1` slices (`4..=64` B):
    //     C-strings (`CStr`, `Location::filename`) end with `\0` and are strictly excluded so NUL-termination holds.
    //     Because every match requires `host_len > cand_len`, the host graph is strictly acyclic!
    {
        const MAX_INDEX_PER_ROOT: usize = 512;
        const MAX_TOTAL_KMERS: usize = 262_144;
        let mut long_roots: Vec<usize> =
            (0..n_uniq).filter(|&u| host_of[u].is_none() && uniq_items[u].1 >= 8).collect();
        long_roots.sort_unstable_by(|&a, &b| uniq_items[b].1.cmp(&uniq_items[a].1).then_with(|| a.cmp(&b)));
        let mut kmer_index: FxMap<u32, [(u32, u32); 2]> = FxMap::default();
        let mut total_kmers = 0usize;
        'index: for &r in &long_roots {
            let (o, l, _) = uniq_items[r];
            let sr = &old_ro[o as usize..(o + l) as usize];
            let lim = sr.len().saturating_sub(3).min(MAX_INDEX_PER_ROOT);
            for pos in 0..lim {
                let k = u32::from_le_bytes([sr[pos], sr[pos + 1], sr[pos + 2], sr[pos + 3]]);
                match kmer_index.get_mut(&k) {
                    None => {
                        kmer_index.insert(k, [(r as u32, pos as u32), (u32::MAX, 0)]);
                        total_kmers += 1;
                        if total_kmers >= MAX_TOTAL_KMERS {
                            break 'index;
                        }
                    }
                    Some(slots) if slots[1].0 == u32::MAX && slots[0].0 != r as u32 => {
                        slots[1] = (r as u32, pos as u32);
                    }
                    _ => {}
                }
            }
        }
        if !kmer_index.is_empty() {
            for u in 0..n_uniq {
                if host_of[u].is_some() {
                    continue;
                }
                let (o, l, align) = uniq_items[u];
                if align != 1 || !(4..=64).contains(&l) {
                    continue;
                }
                let su = &old_ro[o as usize..(o + l) as usize];
                if su.ends_with(&[0]) {
                    continue;
                }
                let k = u32::from_le_bytes([su[0], su[1], su[2], su[3]]);
                let Some(&slots) = kmer_index.get(&k) else {
                    continue;
                };
                for &(host_u32, pos_u32) in &slots {
                    if host_u32 == u32::MAX {
                        break;
                    }
                    let host = host_u32 as usize;
                    let pos = pos_u32 as usize;
                    if host == u || uniq_items[host].1 <= l {
                        continue;
                    }
                    let (ho, hl, _) = uniq_items[host];
                    let sr = &old_ro[ho as usize..(ho + hl) as usize];
                    if pos + (l as usize) <= sr.len() && &sr[pos..pos + (l as usize)] == su {
                        host_of[u] = Some((host, pos_u32));
                        suffix_merged += 1;
                        break;
                    }
                }
            }
        }
    }

    // 5. Emit surviving roots (`align > 1` descending by alignment first to minimize padding, then `align == 1`).
    let mut roots: Vec<usize> = (0..n_uniq).filter(|&u| host_of[u].is_none()).collect();
    roots.sort_unstable_by(|&a, &b| uniq_items[b].2.cmp(&uniq_items[a].2).then_with(|| a.cmp(&b)));

    let mut new_rodata = Vec::with_capacity(before_bytes);
    let mut new_ro_items = Vec::with_capacity(roots.len());
    let mut uniq_new_off = vec![0u32; n_uniq];
    for &u in &roots {
        let (o, l, align) = uniq_items[u];
        let a = align.max(1) as usize;
        while !new_rodata.len().is_multiple_of(a) {
            new_rodata.push(0);
        }
        let noff = new_rodata.len() as u32;
        new_rodata.extend_from_slice(&old_ro[o as usize..(o + l) as usize]);
        uniq_new_off[u] = noff;
        new_ro_items.push((noff, l, a.trailing_zeros().min(12) as u8));
    }
    for u in 0..n_uniq {
        if host_of[u].is_some() {
            let mut cur = u;
            let mut delta = 0u32;
            while let Some((h, d)) = host_of[cur] {
                delta += d;
                cur = h;
            }
            uniq_new_off[u] = uniq_new_off[cur] + delta;
        }
    }

    // 6. Remap every `OP_GLOBALADDR(sub = 1)` and every `RelocTarget::Rodata` in `relocs` and `tdata_relocs`.
    let item_new_off: Vec<u32> = item_to_uniq.iter().map(|&u| uniq_new_off[u]).collect();
    let new_end = new_rodata.len() as u32;
    let remap = |old_off: u32| -> u32 {
        if old_off as usize >= before_bytes {
            return new_end;
        }
        let i = items.partition_point(|it| it.0 <= old_off);
        if i > 0 {
            let (io, il, _) = items[i - 1];
            if old_off < io + il || (il == 0 && old_off == io) {
                return item_new_off[i - 1] + (old_off - io);
            }
        }
        old_off
    };
    let n_ops = m.n_ops;
    for op in &mut m.ops.as_mut_slice()[..n_ops] {
        if op.code == OP_GLOBALADDR && (op.flags & 7) == 1 {
            op.a = remap(op.a);
        }
    }
    for r in m.relocs.iter_mut().chain(m.tdata_relocs.iter_mut()) {
        if let RelocTarget::Rodata(off) = &mut r.target {
            *off = remap(*off);
        }
    }
    let after_bytes = new_rodata.len();
    m.rodata = new_rodata;
    m.rodata_items = new_ro_items;
    RodataMergeStats { before_bytes, after_bytes, items_total, exact_deduped, suffix_merged }
}

/// Statistics returned by [`compact_data`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DataCompactStats {
    pub before_bytes: usize,
    pub after_bytes: usize,
    pub dead_items_dropped: usize,
    pub immut_deduped: usize,
}

/// Dead-strips unreachable `m.data_items` (using `plan.item_live`) and re-deduplicates post-ICF / post-VFE
/// `m.immut_data_items` (such as vtables whose methods collapsed to identical canonical targets or nulled VFE slots).
/// Preserves alignment (up to 64 B), unlisted data spans (`personality`, `init_array` strictly at tail), and
/// remaps all `OP_GLOBALADDR(sub = 0)`, `m.relocs`, `m.tdata_relocs`, `m.data_exports`, `m.personality`,
/// `m.init_array`, `m.vtable_method_relocs`, and `m.measured` `REF_DATA` entries.
pub fn compact_data(m: &mut ModuleBuf, plan: &mut Funcs) -> DataCompactStats {
    let old_len = m.data.len();
    if old_len == 0
        || m.data_items.is_empty()
        || plan.item_live.len() != m.data_items.len()
        || !m.data_items.windows(2).all(|w| w[0].0.saturating_add(w[0].1) <= w[1].0)
        || m.data_items.last().is_some_and(|&(o, l)| (o as usize).saturating_add(l as usize) > old_len)
    {
        return DataCompactStats { before_bytes: old_len, after_bytes: old_len, ..Default::default() };
    }

    #[derive(Clone, Copy)]
    struct Span {
        off: u32,
        len: u32,
        align: u32,
        live: bool,
        listed: bool,
        immut: bool,
        static_pinned: bool,
        pinned: bool,
        is_init_array: bool,
    }

    // 1. Partition `0..old_len` into sorted disjoint spans (listed `data_items` + unlisted gaps kept verbatim).
    let mut spans: Vec<Span> = Vec::with_capacity(m.data_items.len() + 8);
    let mut cursor = 0u32;
    let immut_sorted = m.immut_data_items.is_sorted_by_key(|x| x.0);
    let is_immut = |o: u32, l: u32| -> bool {
        if immut_sorted {
            m.immut_data_items.binary_search_by_key(&o, |x| x.0).is_ok_and(|i| m.immut_data_items[i].1 == l)
        } else {
            m.immut_data_items.contains(&(o, l))
        }
    };
    let pinned_sorted = m.pinned_data_items.is_sorted_by_key(|x| x.0);
    let is_static_pinned = |o: u32, l: u32| -> bool {
        if pinned_sorted {
            m.pinned_data_items.binary_search_by_key(&o, |x| x.0).is_ok_and(|i| m.pinned_data_items[i].1 == l)
        } else {
            m.pinned_data_items.contains(&(o, l))
        }
    };
    for (idx, &(o, l)) in m.data_items.iter().enumerate() {
        if o > cursor {
            let align = 1u32 << cursor.trailing_zeros().min(6);
            spans.push(Span {
                off: cursor,
                len: o - cursor,
                align,
                live: true,
                listed: false,
                immut: false,
                static_pinned: false,
                pinned: true,
                is_init_array: false,
            });
        }
        // Rust's layout invariant guarantees every allocation's size `l` is a multiple of its alignment, so
        // `(o | l).trailing_zeros().min(6)` preserves up to 64B alignment without spurious padding on small items.
        let align = if l > 0 { 1u32 << (o | l).trailing_zeros().min(6) } else { 1u32 << o.trailing_zeros().min(6) };
        let immut = l > 0 && is_immut(o, l);
        let static_pinned = is_static_pinned(o, l);
        spans.push(Span {
            off: o,
            len: l,
            align,
            live: plan.item_live[idx],
            listed: true,
            immut,
            static_pinned,
            pinned: !immut || static_pinned,
            is_init_array: false,
        });
        cursor = o + l;
    }
    if (cursor as usize) < old_len {
        let align = 1u32 << cursor.trailing_zeros().min(6);
        spans.push(Span {
            off: cursor,
            len: old_len as u32 - cursor,
            align,
            live: true,
            listed: false,
            immut: false,
            static_pinned: false,
            pinned: true,
            is_init_array: false,
        });
    }

    let span_of = |spans: &[Span], off: u32| -> Option<usize> {
        let i = spans.partition_point(|s| s.off <= off);
        (i > 0 && off < spans[i - 1].off + spans[i - 1].len).then_some(i - 1)
    };

    // Pin & keep live every span touched by `data_exports`, `personality`, `init_array`, or `tdata_relocs`.
    for &(_, off) in &m.data_exports {
        if let Some(si) = span_of(&spans, off) {
            spans[si].live = true;
            spans[si].pinned = true;
        }
    }
    if let Some((_, at)) = m.personality
        && let Some(si) = span_of(&spans, at)
    {
        spans[si].live = true;
        spans[si].pinned = true;
    }
    if let Some(at) = m.init_array
        && let Some(si) = span_of(&spans, at)
    {
        spans[si].live = true;
        spans[si].pinned = true;
        spans[si].is_init_array = true;
    }
    for r in &m.tdata_relocs {
        if let RelocTarget::Data(off) = r.target
            && let Some(si) = span_of(&spans, off)
        {
            spans[si].live = true;
        }
    }

    // Ensure `m.relocs` is sorted by `at` so each span's internal relocations are a contiguous slice.
    if !m.relocs.is_sorted_by_key(|r| r.at) {
        m.relocs.sort_unstable_by_key(|r| r.at);
    }

    // 2. Post-ICF + VFE re-deduplication of live unpinned immutable spans (e.g. vtables, const records).
    #[derive(Hash, PartialEq, Eq)]
    struct ImmutKey {
        bytes: Vec<u8>,
        relocs: Vec<(u32, u8, u32, u32)>, // (rel_at, kind, norm_target, addend)
    }

    let n_spans = spans.len();
    let mut canon_of: Vec<usize> = (0..n_spans).collect();
    let mut dead_items_dropped = 0usize;
    let mut immut_deduped = 0usize;
    let mut immut_map: FxMap<ImmutKey, usize> = FxMap::default();
    let vfe_dead = &plan.vfe_dead;
    let of_id = &plan.of_id;
    let mut rel_cur = 0usize;
    let mut vfe_hint = 0usize;
    let mut span_rel_ranges: Vec<(usize, usize)> = vec![(0, 0); n_spans];

    for (si, sp) in spans.iter().enumerate() {
        while rel_cur < m.relocs.len() && m.relocs[rel_cur].at < sp.off {
            rel_cur += 1;
        }
        let r_lo = rel_cur;
        while rel_cur < m.relocs.len() && m.relocs[rel_cur].at < sp.off + sp.len {
            rel_cur += 1;
        }
        span_rel_ranges[si] = (r_lo, rel_cur);
    }

    for si in 0..n_spans {
        let sp = spans[si];
        if !sp.live {
            if sp.listed {
                dead_items_dropped += 1;
            }
            continue;
        }
        if sp.pinned || !sp.immut {
            continue;
        }
        let (r_lo, r_hi) = span_rel_ranges[si];
        let mut bytes = m.data[sp.off as usize..(sp.off + sp.len) as usize].to_vec();
        let mut norm_rels = Vec::with_capacity(r_hi - r_lo);
        for r in &m.relocs[r_lo..r_hi] {
            if vfe_contains_hint(vfe_dead, r.at, &mut vfe_hint) {
                let rel = (r.at - sp.off) as usize;
                if rel + 8 <= bytes.len() {
                    bytes[rel..rel + 8].fill(0);
                }
                continue;
            }
            let rel = (r.at - sp.off) as usize;
            if rel + 8 <= bytes.len() {
                bytes[rel..rel + 8].fill(0);
            }
            let (kind, val) = match r.target {
                RelocTarget::Func(f) => {
                    let norm_f = of_id.get(f.0 as usize).copied().filter(|&x| x != u32::MAX).unwrap_or(f.0);
                    (0u8, norm_f)
                }
                RelocTarget::Data(d) => (1u8, d),
                RelocTarget::Rodata(ro) => (2u8, ro),
            };
            norm_rels.push((rel as u32, kind, val, r.addend));
        }
        let key = ImmutKey { bytes, relocs: norm_rels };
        match immut_map.get(&key) {
            Some(&canon_si) => {
                canon_of[si] = canon_si;
                if sp.align > spans[canon_si].align {
                    spans[canon_si].align = sp.align;
                }
                immut_deduped += 1;
            }
            None => {
                immut_map.insert(key, si);
            }
        }
    }

    if dead_items_dropped == 0 && immut_deduped == 0 && vfe_dead.is_empty() {
        return DataCompactStats { before_bytes: old_len, after_bytes: old_len, ..Default::default() };
    }

    // 3. Emit surviving canonical spans into `new_data` (`init_array` span strictly last).
    let mut new_data: Vec<u8> = Vec::with_capacity(old_len);
    let mut span_new_off: Vec<u32> = vec![u32::MAX; n_spans];
    let mut new_data_items: Vec<(u32, u32)> = Vec::with_capacity(m.data_items.len());
    let mut new_immut_items: Vec<(u32, u32)> = Vec::with_capacity(m.immut_data_items.len());
    let mut new_pinned_items: Vec<(u32, u32)> = Vec::with_capacity(m.pinned_data_items.len());

    let mut emit_span = |si: usize| {
        let sp = spans[si];
        let (r_lo, r_hi) = span_rel_ranges[si];
        let a = sp.align.max(1) as usize;
        if r_lo < r_hi && !sp.off.is_multiple_of(8) {
            let phase = (sp.off as usize) & 7;
            while (new_data.len() & 7) != phase {
                new_data.push(0);
            }
        } else {
            while !new_data.len().is_multiple_of(a) {
                new_data.push(0);
            }
        }
        let noff = new_data.len() as u32;
        new_data.extend_from_slice(&m.data[sp.off as usize..(sp.off + sp.len) as usize]);
        span_new_off[si] = noff;
        if sp.listed {
            new_data_items.push((noff, sp.len));
            if sp.immut {
                new_immut_items.push((noff, sp.len));
            }
            if sp.static_pinned {
                new_pinned_items.push((noff, sp.len));
            }
        }
    };
    for si in 0..n_spans {
        if spans[si].live && canon_of[si] == si && !spans[si].is_init_array {
            emit_span(si);
        }
    }
    for si in 0..n_spans {
        if spans[si].live && canon_of[si] == si && spans[si].is_init_array {
            emit_span(si);
        }
    }
    for si in 0..n_spans {
        if spans[si].live && canon_of[si] != si {
            span_new_off[si] = span_new_off[canon_of[si]];
        }
    }

    let new_len = new_data.len() as u32;
    let remap_data = |old_off: u32| -> u32 {
        if old_off as usize >= old_len {
            return new_len;
        }
        if let Some(si) = span_of(&spans, old_off) {
            let noff = span_new_off[si];
            if noff != u32::MAX {
                return noff + (old_off - spans[si].off);
            }
            return 0;
        }
        0
    };

    // 4. Remap `m.ops` (parallel across `shared_pool()`), `m.relocs`, `m.tdata_relocs`, `m.data_exports`,
    //    `m.personality`, `m.init_array`, `m.vtable_method_relocs`, and `m.measured` `REF_DATA` entries.
    let n_ops = m.n_ops;
    let ops_ptr = OpsMut(m.ops.as_mut_slice().as_mut_ptr());
    let remap_ops = |lo: usize, hi: usize| {
        // SAFETY: `par_chunks` partitions `0..n_ops` into strictly disjoint `[lo..hi)` ranges.
        let slice = unsafe { std::slice::from_raw_parts_mut(ops_ptr.p().add(lo), hi - lo) };
        for op in slice {
            if op.code == OP_GLOBALADDR && (op.flags & 7) == 0 {
                op.a = remap_data(op.a);
            }
        }
    };
    if n_ops >= 32_768 {
        par_chunks(shared_pool(), n_ops, 16_384, &remap_ops);
    } else {
        remap_ops(0, n_ops);
    }
    let mut new_relocs = Vec::with_capacity(m.relocs.len());
    let mut vfe_hint2 = 0usize;
    for r in &m.relocs {
        if vfe_contains_hint(vfe_dead, r.at, &mut vfe_hint2) {
            continue;
        }
        let Some(si) = span_of(&spans, r.at) else { continue };
        if !spans[si].live || canon_of[si] != si {
            continue;
        }
        let new_at = span_new_off[si] + (r.at - spans[si].off);
        let new_target = match r.target {
            RelocTarget::Data(d) => RelocTarget::Data(remap_data(d)),
            other => other,
        };
        new_relocs.push(crate::ir::Reloc { at: new_at, target: new_target, addend: r.addend });
    }
    m.relocs = new_relocs;
    for r in &mut m.tdata_relocs {
        if let RelocTarget::Data(d) = &mut r.target {
            *d = remap_data(*d);
        }
    }
    for (_, off) in &mut m.data_exports {
        *off = remap_data(*off);
    }
    if let Some((_, at)) = &mut m.personality {
        *at = remap_data(*at);
    }
    if let Some(at) = &mut m.init_array {
        *at = remap_data(*at);
    }
    if !m.vtable_method_relocs.is_empty() {
        let mut vfe_hint3 = 0usize;
        let mut new_vmr = Vec::with_capacity(m.vtable_method_relocs.len());
        for &(off, meth) in &m.vtable_method_relocs {
            if vfe_contains_hint(vfe_dead, off, &mut vfe_hint3) {
                continue;
            }
            if let Some(si) = span_of(&spans, off)
                && spans[si].live
                && canon_of[si] == si
            {
                new_vmr.push((span_new_off[si] + (off - spans[si].off), meth));
            }
        }
        m.vtable_method_relocs = new_vmr;
    }
    if !m.vtable_method_sigs.is_empty() {
        let mut vfe_hint4 = 0usize;
        let mut new_vms = Vec::with_capacity(m.vtable_method_sigs.len());
        for &(off, meth, sig) in &m.vtable_method_sigs {
            if vfe_contains_hint(vfe_dead, off, &mut vfe_hint4) {
                continue;
            }
            if let Some(si) = span_of(&spans, off)
                && spans[si].live
                && canon_of[si] == si
            {
                new_vms.push((span_new_off[si] + (off - spans[si].off), meth, sig));
            }
        }
        m.vtable_method_sigs = new_vms;
    }
    for nf in m.native_fns.iter_mut().flatten() {
        for r in &mut nf.relocs {
            match r {
                crate::ir::NativeReloc::DataAddr { off, .. } => *off = remap_data(*off),
                crate::ir::NativeReloc::X64Rel32Data { data_off, .. } => *data_off = remap_data(*data_off),
                _ => {}
            }
        }
    }
    if let Some(ms) = m.measured.as_mut() {
        for piece in &mut ms.refs {
            for r in piece.iter_mut() {
                if *r & REF_DATA != 0 {
                    let old_off = *r & !REF_DATA;
                    *r = REF_DATA | remap_data(old_off);
                }
            }
        }
    }
    let after_bytes = new_data.len();
    m.data = new_data;
    m.data_items = new_data_items;
    m.immut_data_items = new_immut_items;
    m.pinned_data_items = new_pinned_items;
    plan.item_live = vec![true; m.data_items.len()];
    plan.vfe_dead.clear();
    DataCompactStats { before_bytes: old_len, after_bytes, dead_items_dropped, immut_deduped }
}

#[cfg(test)]
mod wave120_tests {
    use super::*;
    use crate::builder::FuncBuilder;
    use crate::ir::{Caps, ModuleBuf, Reloc, RelocTarget};
    use crate::opcodes::{OP_ADD, OP_JMP_EQ, OP_SUB};
    use concorde_gpu::MetalContext;

    #[test]
    fn wave120_icf_lpad_self_rec_tail_thunk_and_two_round_caller_fold() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 16, blocks: 64 }).unwrap();

        // 1. Two pinned identical >= 6-op functions with self-recursion + unwind landing pad.
        //    Both have their address taken (`OP_FUNCADDR`), so neither can be raw-aliased;
        //    the second MUST become a 2-op frameless tail-thunk (`OP_PROLOGUE(4); OP_TAILCALL(2, canon)`),
        //    and direct callers of the second must bypass the thunk to `canon` AND fold in Round 2!
        let f_rec_a = m.declare_func();
        let f_rec_b = m.declare_func();
        let f_call_a = m.declare_func();
        let f_call_b = m.declare_func();
        let f_entry = m.declare_func();
        m.entry_func = f_entry.0;

        for f in [f_rec_a, f_rec_b] {
            let mut b = FuncBuilder::new(&mut m, f, 0);
            let ps = b.params(&[TY_I64]);
            let x = ps[0];
            let one = b.konst_new(TY_I64, 1);
            let done_bb = b.new_block();
            let rec_bb = b.new_block();
            let lp_bb = b.new_block();
            b.jmp_cmp(OP_JMP_EQ, TY_I64, x, one, done_bb);
            b.br(rec_bb);
            b.place(rec_bb);
            let dec = b.slot(TY_I64);
            b.op(OP_SUB, TY_I64, 0, dec, x, one);
            b.unwind = lp_bb.0;
            let r = b.call(f, &[(TY_I64, dec)], Some(TY_I64)).unwrap();
            b.unwind = 0;
            let sum = b.slot(TY_I64);
            b.op(OP_ADD, TY_I64, 0, sum, r, one);
            b.ret_val(TY_I64, sum);
            b.place(done_bb);
            b.ret_val(TY_I64, one);
            b.place(lp_bb);
            b.trap();
            b.finish();
        }

        // Two unpinned wrappers calling `f_rec_a` and `f_rec_b` respectively:
        // Round 1 turns `f_rec_b` into a tail-thunk to `f_rec_a` AND bypasses direct calls in `f_call_b`;
        // Round 2 then sees `f_call_a` and `f_call_b` are identical and folds `f_call_b -> f_call_a`!
        for (f, callee) in [(f_call_a, f_rec_a), (f_call_b, f_rec_b)] {
            let mut b = FuncBuilder::new(&mut m, f, 0);
            let ps = b.params(&[TY_I64]);
            let r = b.call(callee, &[(TY_I64, ps[0])], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r);
            b.finish();
        }

        // Entry takes addresses of both `f_rec_a` and `f_rec_b` (pinning both) and calls `f_call_a` + `f_call_b`.
        {
            let mut b = FuncBuilder::new(&mut m, f_entry, 0);
            let p1 = b.slot(TY_PTR);
            let p2 = b.slot(TY_PTR);
            b.op(OP_FUNCADDR, TY_PTR, 0, p1, f_rec_a.0, 0);
            b.op(OP_FUNCADDR, TY_PTR, 0, p2, f_rec_b.0, 0);
            let c5 = b.konst_new(TY_I64, 5);
            let r1 = b.call(f_call_a, &[(TY_I64, c5)], Some(TY_I64)).unwrap();
            let r2 = b.call(f_call_b, &[(TY_I64, c5)], Some(TY_I64)).unwrap();
            let out = b.slot(TY_I64);
            b.op(OP_ADD, TY_I64, 0, out, r1, r2);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        // Attach asymmetric metadata on `f_rec_a` vs `f_rec_b` so we verify `thunk_folds` intersects (`&=`)
        // `canon_fid` metadata with every thunked duplicate BEFORE clearing the thunk's own metadata!
        m.set_fn_hint(f_rec_a.0, crate::ir::FN_HINT_SRET | crate::ir::FN_HINT_RET_BOOL);
        m.set_fn_hint(f_rec_b.0, crate::ir::FN_HINT_RET_BOOL); // lacks FN_HINT_SRET!
        m.set_param_attrs(f_rec_a.0, 0b11, 0b11);
        m.set_param_attrs(f_rec_b.0, 0b01, 0b10);
        m.add_param_word_freeze(f_rec_a.0, 0, 0b111);
        m.add_param_word_freeze(f_rec_b.0, 0, 0b011);

        let mut plan = Funcs::reachable(&m);
        let folded = fold_identical(&mut m, &mut plan);
        assert!(folded >= 2, "expected >= 2 folds (1 tail-thunk + 1 Round-2 caller fold), got {folded}");

        // Canonical `f_rec_a` MUST have intersected hints/alias/word_freeze with thunked `f_rec_b`!
        let h_a = m.fn_hints.get(f_rec_a.0 as usize).copied().unwrap_or(0);
        assert_eq!(h_a & crate::ir::FN_HINT_SRET, 0, "FN_HINT_SRET must be cleared on canon when thunk dup lacks it");
        assert_ne!(h_a & crate::ir::FN_HINT_RET_BOOL, 0, "shared FN_HINT_RET_BOOL must be preserved on canon");
        assert_eq!(m.param_noalias_mask(f_rec_a.0), 0b01, "param_noalias must &= with thunk dup");
        assert_eq!(m.param_readonly_mask(f_rec_a.0), 0b10, "param_readonly must &= with thunk dup");
        assert!(
            m.param_word_freeze.contains(&(f_rec_a.0, 0, 0b011))
                && !m.param_word_freeze.iter().any(|&(f, _, _)| f == f_rec_b.0),
            "param_word_freeze must &= on canon and clear thunk dup: {:?}",
            m.param_word_freeze
        );

        // `f_rec_a` and `f_rec_b` MUST preserve distinct addresses (different `func_first_op`!).
        let st_a = m.func_first_op.as_slice()[f_rec_a.0 as usize];
        let st_b = m.func_first_op.as_slice()[f_rec_b.0 as usize];
        assert_ne!(st_a, st_b, "pinned duplicate must preserve distinct address via tail-thunk");

        // `f_rec_b` MUST be a 2-op frameless tail-thunk to `f_rec_a` with `FN_HINT_INLINE_NEVER`!
        let ops = &m.ops.as_slice()[..m.n_ops];
        assert_eq!(ops[st_b as usize].code, OP_PROLOGUE);
        assert_eq!(ops[st_b as usize].flags & 7, 4, "tail-thunk must use frameless OP_PROLOGUE sub=4");
        assert_eq!(ops[st_b as usize + 1].code, OP_TAILCALL);
        assert_eq!(ops[st_b as usize + 1].flags & 7, 2, "tail-thunk must use frameless OP_TAILCALL sub=2");
        assert_eq!(ops[st_b as usize + 1].a, f_rec_a.0, "tail-thunk must target canonical f_rec_a");
        assert_ne!(
            m.fn_hints.get(f_rec_b.0 as usize).copied().unwrap_or(0) & FN_HINT_INLINE_NEVER,
            0,
            "tail-thunk must carry FN_HINT_INLINE_NEVER"
        );

        // Round 2 MUST have folded unpinned `f_call_b` directly into `f_call_a`!
        assert_eq!(
            m.func_first_op.as_slice()[f_call_a.0 as usize],
            m.func_first_op.as_slice()[f_call_b.0 as usize],
            "Round 2 bottom-up ICF must fold callers of tail-thunked callees"
        );
    }

    #[test]
    fn wave120_merge_rodata_cross_align_and_non_nul_interior_packing() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 4, blocks: 8 }).unwrap();

        // 1. Cross-alignment exact dedup: identical 16-byte bytes at align=1 and align=8 -> ONE copy at align >= 8!
        let a1 = m.add_rodata(b"0123456789abcdef", 1);
        let a8 = m.add_rodata(b"0123456789abcdef", 8);
        // 2. Non-NUL Rust interior slice (`"alpha_beta"`) inside a longer string (`"prefix_alpha_beta_suffix"`) -> packs!
        let big = m.add_rodata(b"prefix_alpha_beta_suffix", 1);
        let mid = m.add_rodata(b"alpha_beta", 1);
        // 3. NUL-terminated CStr (`"beta\0"`) MUST NOT pack into interior of `"alpha_beta_gamma\0"`!
        let c_big = m.add_rodata(b"alpha_beta_gamma\0", 1);
        let c_mid = m.add_rodata(b"beta\0", 1);

        let f = m.declare_func();
        m.entry_func = f.0;
        {
            let mut b = FuncBuilder::new(&mut m, f, 0);
            for off in [a1, a8, big, mid, c_big, c_mid] {
                let d = b.slot(TY_PTR);
                b.op(OP_GLOBALADDR, TY_PTR, 1, d, off, 0);
            }
            b.ret();
            b.finish();
        }

        let st = merge_rodata(&mut m);
        assert!(st.after_bytes < st.before_bytes, "expected rodata shrinkage: {st:?}");
        let addrs: Vec<u32> = m.ops.as_slice()[..m.n_ops]
            .iter()
            .filter(|op| op.code == OP_GLOBALADDR && (op.flags & 7) == 1)
            .map(|op| op.a)
            .collect();
        assert_eq!(addrs.len(), 6);
        // Cross-alignment exact dedup: `a1` and `a8` map to the SAME 8-byte-aligned offset!
        assert_eq!(addrs[0], addrs[1], "cross-alignment exact slices must deduplicate");
        assert_eq!(addrs[0] % 8, 0, "merged cross-alignment slice must satisfy max(align)=8");
        assert_eq!(&m.rodata[addrs[0] as usize..addrs[0] as usize + 16], b"0123456789abcdef");
        // Non-NUL interior substring packing: `mid` sits at `big + 7`!
        assert_eq!(addrs[3], addrs[2] + 7, "non-NUL Rust slice must pack inside longer root");
        assert_eq!(&m.rodata[addrs[3] as usize..addrs[3] as usize + 10], b"alpha_beta");
        // NUL-terminated CStr MUST retain its trailing NUL (never packed into non-NUL interior)!
        assert_eq!(&m.rodata[addrs[5] as usize..addrs[5] as usize + 5], b"beta\0");
        assert_eq!(&m.rodata[addrs[4] as usize..addrs[4] as usize + 17], b"alpha_beta_gamma\0");
    }

    #[test]
    fn wave120_compact_data_drops_dead_items_and_rededups_post_icf_vtables() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 8, blocks: 16 }).unwrap();

        let f_drop = m.declare_func();
        let f_m1 = m.declare_func();
        let f_m2 = m.declare_func();
        let f_init = m.declare_func();
        let f_entry = m.declare_func();
        m.entry_func = f_entry.0;

        for (f, val) in [(f_drop, 0u64), (f_m1, 11), (f_m2, 22)] {
            let mut b = FuncBuilder::new(&mut m, f, 0);
            let c = b.konst_new(TY_I64, val);
            b.ret_val(TY_I64, c);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, f_init, 0);
            b.ret();
            b.finish();
        }

        // Data layout:
        // - dead_big: 64B dead item (unreferenced -> dropped!)
        // - vt1: 16B immutable vtable (`[f_drop, f_m1]`), where slot 8 (`f_m1`) is an uncalled virtual method
        // - vt2: 16B immutable vtable (`[f_drop, f_m2]`), where slot 8 (`f_m2`) is an uncalled virtual method
        //   -> VFE zeroes both dead virtual method slots, making `vt1` and `vt2` identical so `compact_data` dedups them!
        // - init_arr: 8B init_array pointing to `f_init` (MUST stay at tail of `m.data`!)
        let dead_off = m.add_data(&[0xDEu8; 64], 8);
        m.data_items.push((dead_off, 64));
        let vt1_off = m.add_data(&[0u8; 16], 8);
        m.data_items.push((vt1_off, 16));
        m.immut_data_items.push((vt1_off, 16));
        m.relocs.push(Reloc { at: vt1_off, target: RelocTarget::Func(f_drop), addend: 0 });
        m.relocs.push(Reloc { at: vt1_off + 8, target: RelocTarget::Func(f_m1), addend: 0 });
        m.vtable_method_relocs.push((vt1_off + 8, 0));
        let vt2_off = m.add_data(&[0u8; 16], 8);
        m.data_items.push((vt2_off, 16));
        m.immut_data_items.push((vt2_off, 16));
        m.relocs.push(Reloc { at: vt2_off, target: RelocTarget::Func(f_drop), addend: 0 });
        m.relocs.push(Reloc { at: vt2_off + 8, target: RelocTarget::Func(f_m2), addend: 0 });
        m.vtable_method_relocs.push((vt2_off + 8, 1));
        m.virt_called = vec![false, false];
        let init_off = m.add_data(&[0u8; 8], 8);
        m.data_items.push((init_off, 8));
        m.init_array = Some(init_off);
        m.relocs.push(Reloc { at: init_off, target: RelocTarget::Func(f_init), addend: 0 });

        {
            let mut b = FuncBuilder::new(&mut m, f_entry, 0);
            let d1 = b.slot(TY_PTR);
            let d2 = b.slot(TY_PTR);
            b.op(OP_GLOBALADDR, TY_PTR, 0, d1, vt1_off, 0);
            b.op(OP_GLOBALADDR, TY_PTR, 0, d2, vt2_off, 0);
            b.ret();
            b.finish();
        }

        let mut plan = Funcs::reachable(&m);
        let _ = fold_identical(&mut m, &mut plan);
        let st = compact_data(&mut m, &mut plan);
        assert_eq!(st.dead_items_dropped, 1, "64B dead item must be dropped: {st:?}");
        assert_eq!(st.immut_deduped, 1, "two identical post-VFE vtables must dedup into 1: {st:?}");
        assert_eq!(st.after_bytes, 24, "only 16B vtable + 8B init_array remain (24B): {st:?}");

        // Both `OP_GLOBALADDR` in `f_entry` must now point to the SAME deduplicated vtable offset!
        let data_addrs: Vec<u32> = m.ops.as_slice()[..m.n_ops]
            .iter()
            .filter(|op| op.code == OP_GLOBALADDR && (op.flags & 7) == 0)
            .map(|op| op.a)
            .collect();
        assert_eq!(data_addrs, vec![0, 0]);
        // `init_array` MUST sit at the tail (`16..24 == m.data.len()`).
        assert_eq!(m.init_array, Some(16));
        assert_eq!(m.data.len(), 24);
    }

    #[test]
    fn wave128_compact_data_never_merges_distinct_immutable_named_statics() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 4, blocks: 8 }).unwrap();
        let f_entry = m.declare_func();
        m.entry_func = f_entry.0;

        // Two byte-identical immutable named statics (e.g. `tracing-core` `TEST_CALLSITE_1` & `TEST_CALLSITE_2`):
        // both are in `immut_data_items` (for SCCP/devirt) AND in `pinned_data_items` (must keep distinct addresses!).
        let st_a = m.add_data(&[0x42u8; 8], 8);
        m.data_items.push((st_a, 8));
        m.immut_data_items.push((st_a, 8));
        m.pinned_data_items.push((st_a, 8));

        let st_b = m.add_data(&[0x42u8; 8], 8);
        m.data_items.push((st_b, 8));
        m.immut_data_items.push((st_b, 8));
        m.pinned_data_items.push((st_b, 8));

        // Plus two byte-identical anonymous immutable blobs (NOT in `pinned_data_items`): MUST still dedup!
        let anon_a = m.add_data(&[0x42u8; 8], 8);
        m.data_items.push((anon_a, 8));
        m.immut_data_items.push((anon_a, 8));

        let anon_b = m.add_data(&[0x42u8; 8], 8);
        m.data_items.push((anon_b, 8));
        m.immut_data_items.push((anon_b, 8));

        {
            let mut b = FuncBuilder::new(&mut m, f_entry, 0);
            for off in [st_a, st_b, anon_a, anon_b] {
                let d = b.slot(TY_PTR);
                b.op(OP_GLOBALADDR, TY_PTR, 0, d, off, 0);
            }
            b.ret();
            b.finish();
        }

        let mut plan = Funcs::reachable(&m);
        let st = compact_data(&mut m, &mut plan);
        assert_eq!(st.immut_deduped, 1, "only anonymous immutable items may deduplicate: {st:?}");
        let addrs: Vec<u32> = m.ops.as_slice()[..m.n_ops]
            .iter()
            .filter(|op| op.code == OP_GLOBALADDR && (op.flags & 7) == 0)
            .map(|op| op.a)
            .collect();
        assert_eq!(addrs.len(), 4);
        assert_ne!(addrs[0], addrs[1], "distinct named statics MUST keep distinct addresses!");
        assert_ne!(addrs[0], addrs[2], "named static must not merge with anonymous blob!");
        assert_ne!(addrs[1], addrs[2], "named static must not merge with anonymous blob!");
        assert_eq!(addrs[2], addrs[3], "anonymous immutable blobs MUST still deduplicate!");
        assert_eq!(m.pinned_data_items.len(), 2);
        assert_eq!(m.immut_data_items.len(), 3);
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn wave120_live_jit_tail_thunk_and_w48_six_reg_return() {
        use crate::jit::{JitConfig, JitImage};
        use crate::opcodes::{OP_ARG, OP_CALLIND, OP_ICMP_NE, OP_RETVAL, OP_ZEXT, TY_I8};

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 8, blocks: 16 }).unwrap();

        let f_a = m.declare_func();
        let f_b = m.declare_func();
        let f_entry = m.declare_func();
        m.entry_func = f_entry.0;

        // Two pinned identical functions that take `x` in `x0` and return an 8-word (64B `W64`) aggregate
        // `[x+1, ..., x+8]` across `x0..=x7` (`OP_ARG 0..=7; OP_RET`).
        for f in [f_a, f_b] {
            let mut b = FuncBuilder::new(&mut m, f, 0);
            let ps = b.params(&[TY_I64]);
            let x = ps[0];
            let mut ws = [0u32; 8];
            for (k, w) in ws.iter_mut().enumerate() {
                let c = b.konst_new(TY_I64, (k as u64) + 1);
                *w = b.bin_new(OP_ADD, TY_I64, x, c);
            }
            for (k, &w) in ws.iter().enumerate() {
                b.op(OP_ARG, TY_I64, k as u16, 0, w, 0);
            }
            b.ret();
            b.finish();
        }

        // Entry takes addresses of BOTH `f_a` and `f_b` (pinning both -> `f_b` becomes a 4B frameless tail-thunk!),
        // verifies `f_a != f_b`, then invokes `f_b` INDIRECTLY via `OP_CALLIND` with `x = 10`, captures all 8 words
        // via `OP_RETVAL sub=0..=7`, and returns `sum(ws) + (f_a != f_b) == (11+12+13+14+15+16+17+18) + 1 == 117`!
        {
            let mut b = FuncBuilder::new(&mut m, f_entry, 0);
            let p1 = b.slot(TY_PTR);
            let p2 = b.slot(TY_PTR);
            b.op(OP_FUNCADDR, TY_PTR, 0, p1, f_a.0, 0);
            b.op(OP_FUNCADDR, TY_PTR, 0, p2, f_b.0, 0);
            let ne_b = b.cmp_new(OP_ICMP_NE, TY_I64, p1, p2);
            let ne = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, ne, ne_b, 0);

            let x10 = b.konst_new(TY_I64, 10);
            b.op(OP_ARG, TY_I64, 0, 0, x10, 0);
            b.op(OP_CALLIND, TY_I64, 0, 0, p2, 0);
            let mut rks = [0u32; 8];
            for k in 0..8usize {
                rks[k] = b.slot(TY_I64);
                b.op(OP_RETVAL, TY_I64, k as u16, rks[k], 0, 0);
            }
            let mut acc = ne;
            for rk in rks {
                acc = b.bin_new(OP_ADD, TY_I64, acc, rk);
            }
            b.ret_val(TY_I64, acc);
            b.finish();
        }

        let mut plan = Funcs::reachable(&m);
        // `-O0` fast mode (`max_rounds = 1, enable_thunks = false`) must skip pinned tail-thunking.
        assert_eq!(fold_identical_ex(&mut m, &mut plan, 1, false), 0);
        // `-O1+` full mode (`max_rounds = 2, enable_thunks = true`) turns pinned `f_b` into a 4B tail-thunk!
        let folded = fold_identical(&mut m, &mut plan);
        assert_eq!(folded, 1, "pinned f_b must fold into 4B tail-thunk to f_a");
        let st_b = m.func_first_op.as_slice()[f_b.0 as usize] as usize;
        assert_eq!(m.ops.as_slice()[st_b].flags & 7, 4);
        assert_eq!(m.ops.as_slice()[st_b + 1].code, OP_TAILCALL);
        assert_eq!(m.ops.as_slice()[st_b + 1].flags & 7, 2);

        // Execute live on Apple Silicon ARM64!
        let mut jit = JitImage::load(&m, JitConfig::default()).unwrap();
        assert_eq!(jit.run(&["w121"]).unwrap(), 117);
    }

    #[test]
    fn wave130_parallel_radix_icf_folds_4200_live_functions_deterministically() {
        use crate::builder::FuncBuilder;
        use crate::ir::Caps;
        use concorde_gpu::MetalContext;

        // 4,200 live helper functions = 1,400 distinct bodies × 3 identical copies each,
        // exercising both parallel 16-bucket radix paths (`live_rs >= 4096` and `cands >= 1024`).
        const GROUPS: usize = 1400;
        const COPIES: usize = 3;
        const HELPERS: usize = GROUPS * COPIES;
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 65_536, funcs: HELPERS + 4, blocks: 64 }).unwrap();
        let f_entry = m.declare_func();
        let mut helpers = Vec::with_capacity(HELPERS);
        for _ in 0..HELPERS {
            helpers.push(m.declare_func());
        }
        m.entry_func = f_entry.0;
        for (i, &fid) in helpers.iter().enumerate() {
            let group = (i % GROUPS) as u64;
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let k = b.konst_new(TY_I64, group.wrapping_mul(7) + 1);
            b.ret_val(TY_I64, k);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, f_entry, 0);
            let acc = b.konst_new(TY_I64, 0);
            let rv = b.slot(TY_I64);
            for &fid in &helpers {
                b.op(OP_CALL, TY_I64, 0, 0, fid.0, 0);
                b.op(OP_RETVAL, TY_I64, 0, rv, 0, 0);
                b.bin(OP_ADD, TY_I64, acc, acc, rv);
            }
            b.ret_val(TY_I64, acc);
            b.finish();
        }
        let mut plan = Funcs::reachable(&m);
        let folded = fold_identical_ex(&mut m, &mut plan, 1, false);
        assert_eq!(folded, GROUPS * (COPIES - 1));
        for g in 0..GROUPS {
            let canon_r = plan.of_id[helpers[g].0 as usize];
            assert!(plan.live[canon_r as usize]);
            for c in 1..COPIES {
                let dup_fid = helpers[c * GROUPS + g].0 as usize;
                assert_eq!(plan.of_id[dup_fid], canon_r);
            }
        }
    }
}
