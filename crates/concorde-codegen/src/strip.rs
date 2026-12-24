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
use crate::ir::{LPAD_CATCH, Measured, ModuleBuf, Op, REF_DATA, REF_TLV, RelocTarget};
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
        // Ops after the measured ones before the next `Prologue` belong to the last measured function.
        let joined = ops.get(ms.hi as usize).is_some_and(|op| op.code != OP_PROLOGUE);
        for (k, mf) in ms.funcs.iter().enumerate() {
            f.starts.push(mf.first);
            if with_of_id && ffo.get(mf.id as usize) == Some(&mf.first) {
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
            let n = n_ops as u32;
            let lookup = |o: u32| if o < n { f.holder(o).map_or(u32::MAX, |i| i as u32) } else { u32::MAX };
            for (id, x) in of_id.iter_mut().enumerate().filter(|(_, x)| **x == u32::MAX) {
                *x = lookup(ffo[id]);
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
    let items = &m.data_items;
    let item_of = |o: u32| {
        let i = items.partition_point(|x| x.0 <= o).checked_sub(1)?;
        (o < items[i].0 + items[i].1).then_some(i)
    };
    let vfe_dead = vfe_dead_reloc_offs(m);
    let m_relocs = m.relocs.as_slice();
    let mut rels: Vec<(u32, RelocTarget)> = if m_relocs.len() >= 16_384 && !vfe_dead.is_empty() {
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
                    if !(matches!(r.target, RelocTarget::Func(_)) && vfe_contains_hint(&vfe_dead, r.at, &mut vfe_hint)) {
                        local.push((r.at, r.target));
                    }
                }
                // SAFETY: chunk index `c` is uniquely owned by this worker.
                unsafe { *(chunks_base as *mut Vec<(u32, RelocTarget)>).add(c) = local };
            }
        });
        let total_r: usize = chunks.iter().map(Vec::len).sum();
        let mut v = Vec::with_capacity(total_r);
        for ch in chunks {
            v.extend(ch);
        }
        v
    } else {
        let mut vfe_hint = 0usize;
        m_relocs
            .iter()
            .filter(|r| !(matches!(r.target, RelocTarget::Func(_)) && vfe_contains_hint(&vfe_dead, r.at, &mut vfe_hint)))
            .map(|r| (r.at, r.target))
            .collect()
    };
    if !rels.is_sorted_by_key(|r| r.0) {
        rels.sort_by_key(|r| r.0);
    }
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
    for &(at, len) in items {
        while k < rels.len() && rels[k].0 < at {
            follow(&mut w, rels[k].1);
            k += 1;
        }
        let lo = k;
        let end = at.saturating_add(len);
        while k < rels.len() && rels[k].0 < end {
            k += 1;
        }
        item_rels.push((lo as u32, k as u32));
    }
    for r in &rels[k..] {
        follow(&mut w, r.1);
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
            for r in &rels[lo as usize..hi as usize] {
                follow(&mut w, r.1);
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

/// Normalizes one IR op in function `[s, active_end)` by rewriting internal block targets to function-local op offsets.
/// Returns `None` if a branch names an out-of-range block or a call carries a landing pad.
#[inline]
fn normalize_op(mut op: Op, s: u32, active_end: u32, bfo: &[u32]) -> Option<Op> {
    let slot = match op.code {
        OP_BR => Some(&mut op.a),
        OP_JMPNZ | OP_JMPZ | OP_BR_OVF => Some(&mut op.b),
        OP_JMP_EQ..=OP_JMP_SLE => Some(&mut op.d),
        OP_CALL | OP_CALLIND | OP_CALLEXT if op.b != 0 => return None,
        _ => None,
    };
    if let Some(bid) = slot {
        let t = *bfo.get(*bid as usize)?;
        if t < s || t > active_end {
            return None;
        }
        *bid = t - s;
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
fn funcs_equal(ops: &[Op], bfo: &[u32], s1: usize, s2: usize, len: usize) -> bool {
    let (s1u, e1u) = (s1 as u32, (s1 + len) as u32);
    let (s2u, e2u) = (s2 as u32, (s2 + len) as u32);
    for k in 0..len {
        let Some(a) = normalize_op(ops[s1 + k], s1u, e1u, bfo) else {
            return false;
        };
        let Some(b) = normalize_op(ops[s2 + k], s2u, e2u, bfo) else {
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

/// Safe parallel IR Identical Code Folding (ICF): deduplicates address-not-taken, landing-pad-free live functions with
/// identical normalized IR bodies (modulo function-local branch target offsets and trailing `OP_NOP`s), redirecting
/// folded `FuncId`s in `m.func_first_op` and `plan.of_id` to the canonical lowest-index function and marking duplicates
/// dead in `plan.live`. Returns the number of folded functions.
pub fn fold_identical(m: &mut ModuleBuf, plan: &mut Funcs) -> usize {
    let nf = plan.starts.len();
    let n_funcs = m.n_funcs;
    if nf < 2 || plan.of_id.len() != n_funcs {
        return 0;
    }
    let n_ops = m.n_ops;
    let ops = m.ops();
    let bfo = &m.block_first_op.as_slice()[..m.n_blocks];

    // Address-taken / ABI-rooted `FuncId`s cannot be folded without changing pointer identity (`fn_a as usize == fn_b`).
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
    // Fused parallel scan over live functions: pins `OP_FUNCADDR` targets (read-before-write to avoid 16-core cache-line
    // ping-pong on hot vtable/drop targets) AND computes `(fast_sig, active_end)` while `ops[s..e]` is hot in L1 cache.
    let mut pre_sigs = vec![(0u64, 0u32); live_rs.len()];
    let pre_out = HashOut(pre_sigs.as_mut_ptr());
    let scan_and_sig = |lo: usize, hi: usize| {
        for i in lo..hi {
            let r = live_rs[i];
            let (s, e) = (plan.starts[r] as usize, plan.end(r, n_ops) as usize);
            for op in &ops[s..e] {
                if op.code == OP_FUNCADDR
                    && let Some(slot) = pinned_fid.get(op.a as usize)
                    && !slot.load(Ordering::Relaxed)
                {
                    slot.store(true, Ordering::Relaxed);
                }
            }
            if !plan.pads[r] && s < e && ops[s].code == OP_PROLOGUE {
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
        par_chunks(shared_pool(), live_rs.len(), 256, &scan_and_sig);
    } else {
        scan_and_sig(0, live_rs.len());
    }

    // Per-function pin flags (O(n_funcs), zero CSR allocation).
    let ffo = &m.func_first_op.as_slice()[..n_funcs];
    let mut pinned_r = vec![false; nf];
    for (fid, &r_u32) in plan.of_id.iter().enumerate() {
        if r_u32 == u32::MAX {
            continue;
        }
        let r = r_u32 as usize;
        if r < nf && (pinned_fid[fid].load(Ordering::Relaxed) || ffo[fid] != plan.starts[r]) {
            pinned_r[r] = true;
        }
    }

    let mut elig_meta: Vec<(usize, usize)> = Vec::with_capacity(live_rs.len());
    let mut sig_first: FxMap<u64, u32> = FxMap::with_capacity_and_hasher(live_rs.len(), Default::default());
    let mut need_hash: Vec<bool> = Vec::with_capacity(live_rs.len());
    for (&r, &(sig, active_end)) in live_rs.iter().zip(&pre_sigs) {
        if active_end == 0 || pinned_r[r] {
            continue;
        }
        let idx = elig_meta.len() as u32;
        elig_meta.push((r, active_end as usize));
        match sig_first.get(&sig) {
            None => {
                sig_first.insert(sig, idx);
                need_hash.push(false);
            }
            Some(&first_idx) => {
                need_hash[first_idx as usize] = true;
                need_hash.push(true);
            }
        }
    }
    let cands: Vec<(usize, usize)> =
        elig_meta.into_iter().zip(need_hash).filter_map(|(item, keep)| keep.then_some(item)).collect();
    if cands.len() < 2 {
        return 0;
    }

    // Parallel normalized-body hashing over colliding candidates only.
    let mut hashes = vec![(0u64, 0u32); cands.len()];
    let out = HashOut(hashes.as_mut_ptr());
    let hash_range = |lo: usize, hi: usize| {
        for (i, &(r, active_end)) in cands.iter().enumerate().take(hi).skip(lo) {
            let s = plan.starts[r] as usize;
            let (su, eu) = (s as u32, active_end as u32);
            let mut h = (active_end - s) as u64;
            let mut ok = true;
            for op in &ops[s..active_end] {
                match normalize_op(*op, su, eu, bfo) {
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

    // Deterministic grouping in ascending `r` order + exact normalized equality verification.
    let mut first_by_key: FxMap<(u64, u32), u32> = FxMap::with_capacity_and_hasher(cands.len(), Default::default());
    let mut extra_by_key: FxMap<(u64, u32), Vec<u32>> = Default::default();
    let mut folds: Vec<(usize, usize)> = Vec::new();
    for (&(r, _), &(h, len)) in cands.iter().zip(&hashes) {
        if len == 0 {
            continue;
        }
        let key = (h, len);
        match first_by_key.get(&key) {
            None => {
                first_by_key.insert(key, r as u32);
            }
            Some(&r1) => {
                let s1 = plan.starts[r1 as usize] as usize;
                let s2 = plan.starts[r] as usize;
                if funcs_equal(ops, bfo, s1, s2, len as usize) {
                    folds.push((r, r1 as usize));
                } else {
                    let extras = extra_by_key.entry(key).or_default();
                    if let Some(&rp) = extras
                        .iter()
                        .find(|&&rp| funcs_equal(ops, bfo, plan.starts[rp as usize] as usize, s2, len as usize))
                    {
                        folds.push((r, rp as usize));
                    } else {
                        extras.push(r as u32);
                    }
                }
            }
        }
    }

    if folds.is_empty() {
        return 0;
    }
    let mut remap_r = vec![u32::MAX; nf];
    for &(r2, r1) in &folds {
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
    folds.len()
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

    // 3. Exact content deduplication keyed by `(align, bytes)`.
    let mut uniq_by_content: FxMap<(u32, &[u8]), usize> =
        FxMap::with_capacity_and_hasher(items_total, Default::default());
    let mut uniq_items: Vec<(u32, u32, u32)> = Vec::with_capacity(items_total); // (old_off, len, align)
    let mut item_to_uniq: Vec<usize> = Vec::with_capacity(items_total);
    let mut exact_deduped = 0usize;
    for &(o, l, align) in &items {
        let slice = &old_ro[o as usize..(o + l) as usize];
        if let Some(&u) = uniq_by_content.get(&(align, slice)) {
            item_to_uniq.push(u);
            exact_deduped += 1;
        } else {
            let u = uniq_items.len();
            uniq_by_content.insert((align, slice), u);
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
        if let Some((root, delta)) = host_of[u] {
            uniq_new_off[u] = uniq_new_off[root] + delta;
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
