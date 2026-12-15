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
        let mut f = Funcs::of(m);
        f.of_id = functions_of_ids(m, &f);
        let (live, item_live, tlv_live, vfe_dead) = walk(m, &f);
        f.live = live;
        f.item_live = item_live;
        f.tlv_live = tlv_live;
        f.vfe_dead = vfe_dead;
        f
    }

    /// The functions of `m`, all kept.
    pub fn all(m: &ModuleBuf) -> Funcs {
        let mut f = Funcs::of(m);
        f.live = vec![true; f.starts.len()];
        f
    }

    /// The functions of `m` (none kept yet): those `m.measured` lists, and the runs of the other ops.
    fn of(m: &ModuleBuf) -> Funcs {
        let ops = m.ops();
        let Some(ms) = m.measured.as_deref().filter(|ms| usable(ms, ops.len())) else {
            let (starts, pads) = crate::unwind::functions(ops);
            let n = starts.len();
            return Funcs { starts, pads, words: vec![u32::MAX; n], refs: vec![None; n], ..Default::default() };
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
        // Ops after the measured ones before the next `Prologue` belong to the last measured function.
        let joined = ops.get(ms.hi as usize).is_some_and(|op| op.code != OP_PROLOGUE);
        for (k, mf) in ms.funcs.iter().enumerate() {
            f.starts.push(mf.first);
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
        f.scan(ops, ms.hi, ops.len() as u32);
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

/// Each function id's function (index into `f.starts`; `u32::MAX` for none): from `m.measured` where it says, else
/// looked up by its first op.
fn functions_of_ids(m: &ModuleBuf, f: &Funcs) -> Vec<u32> {
    let n = m.n_ops as u32;
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let lookup = |o: u32| if o < n { f.holder(o).map_or(u32::MAX, |i| i as u32) } else { u32::MAX };
    let mut of_id = vec![u32::MAX; ffo.len()];
    if let Some(ms) = m.measured.as_deref().filter(|ms| usable(ms, n as usize)) {
        let head = f.starts.partition_point(|&s| s < ms.lo);
        for (k, mf) in ms.funcs.iter().enumerate() {
            if ffo.get(mf.id as usize) == Some(&mf.first) {
                of_id[mf.id as usize] = (head + k) as u32;
            }
        }
        for (id, x) in of_id.iter_mut().enumerate().filter(|(_, x)| **x == u32::MAX) {
            *x = lookup(ffo[id]);
        }
        return of_id;
    }
    let out = Out(of_id.as_mut_ptr());
    par_chunks(shared_pool(), ffo.len(), 4096, &|lo, hi| {
        for (id, &o) in ffo.iter().enumerate().take(hi).skip(lo) {
            // SAFETY: each chunk writes its own range of `of_id`.
            unsafe { *out.p().add(id) = lookup(o) };
        }
    });
    of_id
}

/// Which functions (indices into `f.starts`), data items, and TLVs the image keeps: a worklist from the roots over
/// what each function it reaches refers to and the relocations of each reachable data item or thread-local variable.
fn walk(m: &ModuleBuf, f: &Funcs) -> (Vec<bool>, Vec<bool>, Vec<bool>, Vec<u32>) {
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
    let is_vfe_dead = |at: u32, target: RelocTarget| {
        !vfe_dead.is_empty() && matches!(target, RelocTarget::Func(_)) && vfe_dead.binary_search(&at).is_ok()
    };
    let m_relocs = m.relocs.as_slice();
    let mut rels: Vec<(u32, RelocTarget)> = if m_relocs.len() >= 16_384 && !vfe_dead.is_empty() {
        const REL_CHUNK: usize = 4096;
        let n_chunks = m_relocs.len().div_ceil(REL_CHUNK);
        let mut chunks: Vec<Vec<(u32, RelocTarget)>> = (0..n_chunks).map(|_| Vec::new()).collect();
        let chunks_base = chunks.as_mut_ptr() as usize;
        par_chunks(shared_pool(), n_chunks, 1, &|lo_c, hi_c| {
            for c in lo_c..hi_c {
                let lo = c * REL_CHUNK;
                let hi = (lo + REL_CHUNK).min(m_relocs.len());
                let mut local = Vec::with_capacity(hi - lo);
                for r in &m_relocs[lo..hi] {
                    if !is_vfe_dead(r.at, r.target) {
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
        m_relocs.iter().filter(|r| !is_vfe_dead(r.at, r.target)).map(|r| (r.at, r.target)).collect()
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
    let mut w = Marks {
        live: vec![false; f.starts.len()],
        funcs: vec![],
        item_live: vec![false; items.len()],
        items: vec![],
        tlv_live: vec![false; m.tlvs.len()],
        tlvs: vec![],
    };
    let follow = |w: &mut Marks, t: RelocTarget| match t {
        RelocTarget::Func(x) => w.func(id(x.0), f),
        RelocTarget::Data(o) => w.item(item_of(o)),
        RelocTarget::Rodata(_) => {}
    };
    w.func(id(m.entry_func), f);
    if let Some((x, _)) = m.personality {
        w.func(id(x.0), f);
    }
    for &(_, x) in &m.exports {
        w.func(id(x), f);
    }
    // Relocations outside every listed item.
    let mut k = 0;
    for &(at, len) in items {
        while k < rels.len() && rels[k].0 < at {
            follow(&mut w, rels[k].1);
            k += 1;
        }
        k = k.max(rels.partition_point(|r| r.0 < at + len));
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
            let (at, len) = items[i as usize];
            let lo = rels.partition_point(|r| r.0 < at);
            for r in rels[lo..].iter().take_while(|r| r.0 < at + len) {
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
                    w.func(id(x), f);
                }
            }
            continue;
        }
        let (s, e) = (f.starts[i as usize], f.starts.get(i as usize + 1).copied().unwrap_or(n));
        for op in &ops[s as usize..e as usize] {
            match op.code {
                OP_CALL | OP_TAILCALL | OP_FUNCADDR => w.func(id(op.a), f),
                // (`sub` 1 is rodata, 2 an import.)
                OP_GLOBALADDR if op.flags & 7 == 0 => w.item(item_of(op.a)),
                OP_TLSADDR => w.tlv(op.a),
                _ => {}
            }
        }
    }
    (w.live, w.item_live, w.tlv_live, vfe_dead)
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
        OP_CALL | OP_CALLIND | OP_CALLEXT if op.b != 0 => return None,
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
    let len = (active_end - s) as u64;
    let p = ops[s];
    let mut h = len.wrapping_mul(K);
    let pw0 = (p.code as u64) | ((p.ty as u64) << 8) | ((p.flags as u64) << 16) | ((p.d as u64) << 32);
    let pw1 = (p.a as u64) | ((p.b as u64) << 32);
    h = (h.rotate_left(5) ^ pw0).wrapping_mul(K);
    h = (h.rotate_left(5) ^ pw1).wrapping_mul(K);
    if active_end - s >= 2 {
        let f = ops[s + 1];
        let fw = (f.code as u64) | ((f.ty as u64) << 8) | ((f.flags as u64) << 16);
        h = (h.rotate_left(5) ^ fw).wrapping_mul(K);
    }
    if active_end - s >= 3 {
        let l = ops[active_end - 1];
        let lw = (l.code as u64) | ((l.ty as u64) << 8) | ((l.flags as u64) << 16);
        h = (h.rotate_left(5) ^ lw).wrapping_mul(K);
    }
    if active_end - s >= 4 {
        let mid = ops[s + ((active_end - s) >> 1)];
        let mw = (mid.code as u64) | ((mid.ty as u64) << 8) | ((mid.flags as u64) << 16);
        h = (h.rotate_left(5) ^ mw).wrapping_mul(K);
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
        if let Some(slot) = pinned_fid.get(f as usize) {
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
        for r in &m_relocs[lo..hi] {
            if let RelocTarget::Func(f) = r.target
                && (vfe_dead.is_empty() || vfe_dead.binary_search(&r.at).is_err())
                && let Some(slot) = pinned_fid.get(f.0 as usize)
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
    let scan_funcaddr = |lo: usize, hi: usize| {
        for &r in &live_rs[lo..hi] {
            let (s, e) = (plan.starts[r] as usize, plan.end(r, n_ops) as usize);
            for op in &ops[s..e] {
                if op.code == OP_FUNCADDR
                    && let Some(slot) = pinned_fid.get(op.a as usize)
                {
                    slot.store(true, Ordering::Relaxed);
                }
            }
        }
    };
    if live_rs.len() >= 512 {
        par_chunks(shared_pool(), live_rs.len(), 256, &scan_funcaddr);
    } else {
        scan_funcaddr(0, live_rs.len());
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

    // Parallel `active_end` + O(1) `fast_sig` pre-filter across live functions (eliminates cold `ops` cache misses
    // from the serial hash-table probe; zero false negatives, 100% deterministic ascending `r` order).
    let mut pre_sigs = vec![(0u64, 0u32); live_rs.len()];
    let pre_out = HashOut(pre_sigs.as_mut_ptr());
    let compute_sigs = |lo: usize, hi: usize| {
        for i in lo..hi {
            let r = live_rs[i];
            let s = plan.starts[r] as usize;
            let e = plan.end(r, n_ops) as usize;
            if plan.pads[r] || pinned_r[r] || s >= e || ops[s].code != OP_PROLOGUE {
                continue;
            }
            let mut active_end = e;
            while active_end > s + 1 && ops[active_end - 1].code == OP_NOP {
                active_end -= 1;
            }
            let sig = fast_sig(ops, s, active_end);
            // SAFETY: each chunk writes its own disjoint index `i`.
            unsafe { *pre_out.p().add(i) = (sig, active_end as u32) };
        }
    };
    if live_rs.len() >= 1024 {
        par_chunks(shared_pool(), live_rs.len(), 256, &compute_sigs);
    } else {
        compute_sigs(0, live_rs.len());
    }

    let mut elig_meta: Vec<(usize, usize)> = Vec::with_capacity(live_rs.len());
    let mut sig_first: FxMap<u64, u32> = FxMap::with_capacity_and_hasher(live_rs.len(), Default::default());
    let mut need_hash: Vec<bool> = Vec::with_capacity(live_rs.len());
    for (&r, &(sig, active_end)) in live_rs.iter().zip(&pre_sigs) {
        if active_end == 0 {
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
