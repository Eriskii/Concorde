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

use crate::cpu::par_chunks;
use crate::ir::{LPAD_CATCH, Measured, ModuleBuf, Op, REF_DATA, REF_TLV, RelocTarget};
use crate::opcodes::*;
use concorde_cpu::shared_pool;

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
        let (live, item_live, tlv_live) = walk(m, &f);
        f.live = live;
        f.item_live = item_live;
        f.tlv_live = tlv_live;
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
fn walk(m: &ModuleBuf, f: &Funcs) -> (Vec<bool>, Vec<bool>, Vec<bool>) {
    let ops = m.ops();
    let n = ops.len() as u32;
    let of_id = &f.of_id;
    let id = |x: u32| of_id.get(x as usize).filter(|&&i| i != u32::MAX).map(|&i| i as usize);
    // The data items and their relocations (by place).
    let items = &m.data_items;
    let item_of = |o: u32| {
        let i = items.partition_point(|x| x.0 <= o).checked_sub(1)?;
        (o < items[i].0 + items[i].1).then_some(i)
    };
    let mut rels: Vec<(u32, RelocTarget)> = m.relocs.iter().map(|r| (r.at, r.target)).collect();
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
    (w.live, w.item_live, w.tlv_live)
}
