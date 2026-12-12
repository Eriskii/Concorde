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
//! A kept function's ops may not name a block of a function the image leaves out: lowering never makes a branch or a
//! landing pad outside its own function, and the emit checks it (an op that does is rejected like one without a
//! stencil).

use crate::cpu::par_chunks;
use crate::ir::{ModuleBuf, Op, RelocTarget};
use crate::opcodes::*;
use concorde_cpu::shared_pool;

/// The functions of a module and which of them the image keeps.
pub struct Funcs {
    /// First op (a `Prologue`) of each function, in op order. Ops before the first one belong to no function and are
    /// always kept.
    pub starts: Vec<u32>,
    /// Per function: whether a call in it has a landing pad (it gets an LSDA when it is kept).
    pub pads: Vec<bool>,
    /// Per function: whether the image keeps it.
    pub live: Vec<bool>,
}

impl Funcs {
    /// The functions of `m`, keeping only what the image refers to.
    pub fn reachable(m: &ModuleBuf) -> Funcs {
        let (starts, pads) = crate::unwind::functions(m.ops());
        let live = walk(m, &starts);
        Funcs { starts, pads, live }
    }

    /// The functions of `m`, all kept.
    pub fn all(m: &ModuleBuf) -> Funcs {
        let (starts, pads) = crate::unwind::functions(m.ops());
        let live = vec![true; starts.len()];
        Funcs { starts, pads, live }
    }

    /// One past the last op of function `i`.
    pub fn end(&self, i: usize, n_ops: usize) -> u32 {
        self.starts.get(i + 1).copied().unwrap_or(n_ops as u32)
    }

    /// The function holding op `o` (`None` before the first one).
    pub fn holder(&self, o: u32) -> Option<usize> {
        self.starts.partition_point(|&s| s <= o).checked_sub(1)
    }

    /// Whether the image keeps op `o` (ops before the first function are kept).
    pub fn keeps_op(&self, o: u32) -> bool {
        self.holder(o).is_none_or(|i| self.live[i])
    }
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

/// The worklists of `walk`: functions (indices into `starts`) and data items (indices into `data_items`) kept.
struct Marks {
    live: Vec<bool>,
    funcs: Vec<u32>,
    item_live: Vec<bool>,
    items: Vec<u32>,
}

impl Marks {
    /// Keeps function `i` (if any), queueing it the first time; its first ops are fetched now, so that the walk finds
    /// them in the cache (they were written by other cores).
    fn func(&mut self, i: Option<usize>, starts: &[u32], ops: &[Op]) {
        if let Some(i) = i
            && !self.live[i]
        {
            self.live[i] = true;
            self.funcs.push(i as u32);
            prefetch(ops, starts[i] as usize);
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
}

/// Asks for the cache lines of `ops[at..]` (the first 512 bytes) ahead of their use.
#[inline]
fn prefetch(ops: &[Op], at: usize) {
    #[cfg(target_arch = "aarch64")]
    for k in (0..32).step_by(8) {
        if let Some(op) = ops.get(at + k) {
            // SAFETY: a prefetch of a valid address; it reads nothing.
            unsafe { std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) op as *const Op, options(nostack, readonly)) };
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (ops, at);
}

/// Which functions (indices into `starts`) the image keeps: a worklist from the roots over the ops of each function it
/// reaches and the relocations of each data item.
fn walk(m: &ModuleBuf, starts: &[u32]) -> Vec<bool> {
    let ops = m.ops();
    let n = ops.len() as u32;
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    // Each function id's function, looked up in parallel.
    let mut of_id = vec![u32::MAX; ffo.len()];
    let out = Out(of_id.as_mut_ptr());
    par_chunks(shared_pool(), ffo.len(), 4096, &|lo, hi| {
        for (f, &o) in ffo.iter().enumerate().take(hi).skip(lo) {
            let i = if o < n { starts.partition_point(|&s| s <= o).checked_sub(1) } else { None };
            // SAFETY: each chunk writes its own range of `of_id`.
            unsafe { *out.p().add(f) = i.map_or(u32::MAX, |i| i as u32) };
        }
    });
    let id = |f: u32| of_id.get(f as usize).filter(|&&i| i != u32::MAX).map(|&i| i as usize);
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
    let mut w =
        Marks { live: vec![false; starts.len()], funcs: vec![], item_live: vec![false; items.len()], items: vec![] };
    let follow = |w: &mut Marks, t: RelocTarget| match t {
        RelocTarget::Func(f) => w.func(id(f.0), starts, ops),
        RelocTarget::Data(o) => w.item(item_of(o)),
        RelocTarget::Rodata(_) => {}
    };
    w.func(id(m.entry_func), starts, ops);
    if let Some((f, _)) = m.personality {
        w.func(id(f.0), starts, ops);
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
    loop {
        if let Some(i) = w.items.pop() {
            let (at, len) = items[i as usize];
            let lo = rels.partition_point(|r| r.0 < at);
            for r in rels[lo..].iter().take_while(|r| r.0 < at + len) {
                follow(&mut w, r.1);
            }
            continue;
        }
        let Some(i) = w.funcs.pop() else { break };
        let (s, e) = (starts[i as usize], starts.get(i as usize + 1).copied().unwrap_or(n));
        for op in &ops[s as usize..e as usize] {
            match op.code {
                OP_CALL | OP_FUNCADDR => w.func(id(op.a), starts, ops),
                OP_GLOBALADDR if op.flags & 1 == 0 => w.item(item_of(op.a)),
                _ => {}
            }
        }
    }
    if std::env::var_os("CONCORDE_STRIP_TRACE").is_some() {
        let kept_ops: usize = (0..starts.len())
            .filter(|&i| w.live[i])
            .map(|i| starts.get(i + 1).copied().unwrap_or(n) as usize - starts[i] as usize)
            .sum();
        eprintln!(
            "[strip] {} of {} functions kept ({kept_ops} of {n} ops), {} of {} data items reached",
            w.live.iter().filter(|&&l| l).count(),
            starts.len(),
            w.item_live.iter().filter(|&&l| l).count(),
            items.len()
        );
    }
    w.live
}
