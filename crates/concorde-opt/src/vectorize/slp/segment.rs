//! A stretch of instructions without calls or atomics, and which of them must stay in order.

use concorde_cpu::FxMap;

use crate::ir::{AbiReg, BlockId, ICmpOp, Inst, IntBinOp, SsaFn, Terminator, Ty, Val};
use crate::scev::{Atom, Defs, Lin};

/// Longer stretches are cut: dependences are found pair by pair.
const MAX_INSTS: usize = 600;
const MAX_ACCESSES: usize = 160;

/// An address: a stack slot plus `lin`, or `lin` alone, whose terms then contain the pointer.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub slot: Option<u32>,
    pub lin: Lin,
    /// The value the address was computed from (invalid for a direct access to a slot).
    ptr: Val,
}

#[derive(Clone, Copy, Debug)]
pub struct Access {
    /// Index of the instruction in the segment.
    pub at: u32,
    pub store: bool,
    pub place: Place,
    pub size: u32,
}

/// What objects a pointer may lead to.
const CALLER: u8 = 1;
const RESULT: u8 = 2;
const GLOBAL: u8 = 4;
const SLOT: u8 = 8;
const ANY: u8 = 16;

/// Facts about the values of a function, kept while the pass changes it: a value never gets another meaning.
#[derive(Default)]
pub struct Values {
    places: FxMap<u32, (Option<u32>, Lin)>,
    from: FxMap<u32, u8>,
}

/// The function as it is now.
pub struct View<'a> {
    pub f: &'a SsaFn,
    pub defs: &'a Defs,
    pub preds: &'a [Vec<BlockId>],
}

impl View<'_> {
    fn inst(&self, v: Val) -> Option<&Inst> {
        self.defs.inst(self.f, v)
    }
}

impl Values {
    /// Clears cached per-function maps for reuse, dropping oversized backing buffers (`> 4096` entries) to cap RSS.
    pub fn reset(&mut self) {
        if self.places.capacity() > 4096 {
            self.places = FxMap::default();
        } else {
            self.places.clear();
        }
        if self.from.capacity() > 4096 {
            self.from = FxMap::default();
        } else {
            self.from.clear();
        }
    }

    /// `v` as an address or a 64-bit number.
    fn resolve(&mut self, w: &View, v: Val, depth: u32) -> (Option<u32>, Lin) {
        if let Some(&r) = self.places.get(&v.0) {
            return r;
        }
        let opaque = (None, Lin::atom(64, Atom::Val(v)));
        if depth == 0 {
            return opaque;
        }
        let r = w.inst(v).and_then(|i| self.combine(w, i, depth - 1)).unwrap_or(opaque);
        self.places.insert(v.0, r);
        r
    }

    fn combine(&mut self, w: &View, i: &Inst, depth: u32) -> Option<(Option<u32>, Lin)> {
        let plus = |a: (Option<u32>, Lin), b: (Option<u32>, Lin), k: u64| {
            (b.0.is_none()).then(|| Some((a.0, a.1.add_scaled(&b.1, k)?)))?
        };
        match *i {
            Inst::Const { ty, val, .. } if ty.is_scalar_gpr() => Some((None, Lin::konst_of(64, val & ty.mask_u64()))),
            Inst::StackAddr { slot, off, .. } => Some((Some(slot.0), Lin::konst_of(64, off as u64))),
            Inst::Copy { src, .. } | Inst::Bitcast { src, dst_ty: Ty::I64 | Ty::Ptr, .. }
                if matches!(w.f.val_ty(src), Ty::I64 | Ty::Ptr) =>
            {
                Some(self.resolve(w, src, depth))
            }
            Inst::PtrIdx { base, idx, scale, .. } => {
                let (b, x) = (self.resolve(w, base, depth), self.resolve(w, idx, depth));
                plus(b, x, 1 << scale)
            }
            Inst::IntBinImm { ty: Ty::I64 | Ty::Ptr, op, lhs, imm, .. } => {
                let k = Lin::konst_of(64, imm);
                match op {
                    IntBinOp::Add => plus(self.resolve(w, lhs, depth), (None, k), 1),
                    IntBinOp::Sub => plus(self.resolve(w, lhs, depth), (None, k), u64::MAX),
                    IntBinOp::Mul => plus((None, Lin::konst_of(64, 0)), self.resolve(w, lhs, depth), imm),
                    IntBinOp::Shl if imm < 64 => {
                        plus((None, Lin::konst_of(64, 0)), self.resolve(w, lhs, depth), 1 << imm)
                    }
                    _ => None,
                }
            }
            Inst::IntBin { ty: Ty::I64 | Ty::Ptr, op: IntBinOp::Add, lhs, rhs, .. } => {
                let (a, b) = (self.resolve(w, lhs, depth), self.resolve(w, rhs, depth));
                if b.0.is_some() { plus(b, a, 1) } else { plus(a, b, 1) }
            }
            Inst::IntBin { ty: Ty::I64 | Ty::Ptr, op: IntBinOp::Sub, lhs, rhs, .. } => {
                plus(self.resolve(w, lhs, depth), self.resolve(w, rhs, depth), u64::MAX)
            }
            Inst::MAdd { ty: Ty::I64 | Ty::Ptr, lhs, rhs, acc, is_sub, .. } => {
                let (k, x) = match (w.defs.konst(w.f, lhs), w.defs.konst(w.f, rhs)) {
                    (_, Some(k)) => (k, lhs),
                    (Some(k), _) => (k, rhs),
                    _ => return None,
                };
                let k = if is_sub { k.wrapping_neg() } else { k };
                plus(self.resolve(w, acc, depth), self.resolve(w, x, depth), k)
            }
            _ => None,
        }
    }

    fn place(&mut self, w: &View, ptr: Val, off: i64) -> Option<Place> {
        let (slot, lin) = self.resolve(w, ptr, 12);
        Some(Place { slot, lin: lin.add(&Lin::konst_of(64, off as u64))?, ptr })
    }

    /// The place `base + (idx << scale)`.
    fn indexed(&mut self, w: &View, base: Val, idx: Val, scale: u8) -> Option<Place> {
        let mut p = self.place(w, base, 0)?;
        let (slot, lin) = self.resolve(w, idx, 12);
        p.lin = p.lin.add_scaled(&lin, 1 << scale)?;
        slot.is_none().then_some(p)
    }

    /// The memory `i` reads and writes, as `(store, place, size)`. `Err`: more than that.
    pub fn accesses(&mut self, w: &View, i: &Inst) -> Result<Vec<(bool, Place, u32)>, ()> {
        let direct = |slot: u32, off: u32| {
            Some(Place { slot: Some(slot), lin: Lin::konst_of(64, off as u64), ptr: Val::INVALID })
        };
        let one = |store: bool, p: Option<Place>, size: u32| Ok(vec![(store, p.ok_or(())?, size)]);
        match *i {
            Inst::Load { ty, ptr, off, .. } => one(false, self.place(w, ptr, off as i64), ty.bytes()),
            Inst::Store { ty, ptr, off, .. } => one(true, self.place(w, ptr, off as i64), ty.bytes()),
            Inst::LoadIdx { ty, base, idx, scale, .. } => one(false, self.indexed(w, base, idx, scale), ty.bytes()),
            Inst::StoreIdx { ty, base, idx, scale, .. } => one(true, self.indexed(w, base, idx, scale), ty.bytes()),
            Inst::VecLoad { ptr, off, .. } => one(false, self.place(w, ptr, off as i64), 16),
            Inst::VecStore { ptr, off, .. } => one(true, self.place(w, ptr, off as i64), 16),
            Inst::SlotLoad { ty, slot, off, .. } => one(false, direct(slot.0, off), ty.bytes()),
            Inst::SlotStore { ty, slot, off, .. } => one(true, direct(slot.0, off), ty.bytes()),
            Inst::MemCpy { dst, src, len } => {
                Ok(vec![(false, self.place(w, src, 0).ok_or(())?, len), (true, self.place(w, dst, 0).ok_or(())?, len)])
            }
            Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => Ok(vec![
                (false, direct(src_slot.0, src_off).ok_or(())?, len),
                (true, direct(dst_slot.0, dst_off).ok_or(())?, len),
            ]),
            _ if i.may_read_mem() || i.may_write_mem() => Err(()),
            _ => Ok(Vec::new()),
        }
    }

    /// Whether two accesses can never touch the same byte.
    pub fn apart(&mut self, w: &View, a: &Access, b: &Access) -> bool {
        let (p, q) = (&a.place, &b.place);
        if p.slot != q.slot && p.slot.is_some() && q.slot.is_some() {
            return true;
        }
        if p.slot == q.slot
            && let Some(d) = p.lin.sub(&q.lin)
        {
            // They meet where the distance is between these.
            let (lo, hi) = (1 - a.size as i128, b.size as i128 - 1);
            if let Some(d) = d.sconst() {
                return (d as i128) < lo || (d as i128) > hi;
            }
            if let Some((min, max, step)) = self.values_of(w, &d) {
                let c = d.c as i64 as i128;
                let lo = lo.max(min);
                let first = lo + (c - lo).rem_euclid(step);
                if first > hi.min(max) {
                    return true;
                }
            }
        }
        // A slot whose address nobody took, or a pointer that does not come from a slot's address.
        let mut other = |s: u32, v: Val| !w.f.slots[s as usize].escaped || self.origin(w, v) & (SLOT | ANY) == 0;
        match (p.slot, q.slot) {
            (Some(_), Some(_)) => false,
            (Some(s), None) => other(s, q.ptr),
            (None, Some(s)) => other(s, p.ptr),
            (None, None) => {
                let (x, y) = (self.origin(w, p.ptr), self.origin(w, q.ptr));
                // The caller's pointers may lead to globals, but nobody else knows the buffer for the result.
                (x | y) & ANY == 0 && x & y == 0 && (x | y) & (CALLER | GLOBAL) != CALLER | GLOBAL
            }
        }
    }

    /// Smallest and largest value of `l` as a signed number, and what all its values differ by multiples of; `None` when
    /// it may wrap around.
    fn values_of(&mut self, w: &View, l: &Lin) -> Option<(i128, i128, i128)> {
        let c = l.c as i64 as i128;
        let (mut min, mut max, mut step) = (c, c, 0i128);
        for &(a, k) in l.terms() {
            let Atom::Val(v) = a else { return None };
            let k = k as i64 as i128;
            let end = k * largest(w, v)? as i128;
            min += end.min(0);
            max += end.max(0);
            step = gcd(step, k.abs());
        }
        let fits = min > i64::MIN as i128 && max < i64::MAX as i128;
        (fits && step > 0).then_some((min, max, step))
    }

    /// The kinds of objects `v` may point into: those of every value it was computed from, but for indices.
    fn origin(&mut self, w: &View, v: Val) -> u8 {
        if let Some(&o) = self.from.get(&v.0) {
            return o;
        }
        let (mut todo, mut seen) = (vec![v], vec![v]);
        let mut o = 0;
        while let Some(v) = todo.pop() {
            if seen.len() > 48 {
                o = ANY;
                break;
            }
            let mut from = |u: Val| {
                if !seen.contains(&u) {
                    seen.push(u);
                    todo.push(u);
                }
            };
            if let Some(p) = w.defs.phi(w.f, v) {
                p.args.iter().for_each(|&(_, a)| from(a));
                continue;
            }
            match w.inst(v) {
                Some(Inst::Param { reg, .. }) => {
                    let result = w.f.has_sret && *reg == AbiReg::Gpr(0);
                    o |= if result { RESULT } else { CALLER };
                }
                Some(Inst::Const { val, .. }) => o |= if *val >= 4096 && w.f.val_ty(v) == Ty::Ptr { ANY } else { 0 },
                Some(Inst::StackAddr { .. }) => o |= SLOT,
                Some(Inst::GlobalAddr { .. }) => o |= GLOBAL,
                Some(Inst::PtrIdx { base, .. }) => from(*base),
                Some(
                    i @ (Inst::IntBin { .. }
                    | Inst::IntBinImm { .. }
                    | Inst::MAdd { .. }
                    | Inst::Copy { .. }
                    | Inst::Bitcast { .. }
                    | Inst::Select { .. }),
                ) => i.for_each_use(from),
                _ => o |= ANY,
            }
        }
        // A pointer that comes from nowhere is a number somebody made up.
        let o = if o == 0 { ANY } else { o };
        self.from.insert(v.0, o);
        o
    }
}

fn gcd(a: i128, b: i128) -> i128 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The largest value `v` can have, as an unsigned number, where the function gets to at all.
fn largest(w: &View, v: Val) -> Option<u64> {
    if let Some(p) = w.defs.phi(w.f, v) {
        let b = w.defs.block(v);
        let mut max = 0;
        for &(from, a) in &p.args {
            let m = w.defs.konst(w.f, a).or_else(|| guarded(w, a, from, b))?;
            max = max.max(m);
        }
        return Some(max);
    }
    match *w.inst(v)? {
        Inst::Const { ty, val, .. } => Some(val & ty.mask_u64()),
        Inst::ZExt { src_ty, .. } if src_ty.bits() < 64 => Some(src_ty.mask_u64()),
        Inst::IntBinImm { op: IntBinOp::And, imm, .. } => Some(imm),
        Inst::IntBinImm { op: IntBinOp::LShr, imm, .. } if imm > 0 && imm < 64 => Some(u64::MAX >> imm),
        Inst::IntBinImm { op: IntBinOp::URem, imm, .. } if imm > 0 => Some(imm - 1),
        _ => None,
    }
}

/// The bound that a comparison gives `v` on the way from block `from` to block `to`.
fn guarded(w: &View, v: Val, mut from: BlockId, mut to: BlockId) -> Option<u64> {
    for _ in 0..4 {
        if let Terminator::BrICmpImm { ty: Ty::I64, op, lhs, imm, then_bb, else_bb } = w.f.blocks[from.index()].term
            && lhs == v
            && then_bb != else_bb
        {
            let op = if to == then_bb { op } else { op.invert() };
            match op {
                ICmpOp::ULt if imm > 0 => return Some(imm - 1),
                ICmpOp::ULe | ICmpOp::Eq => return Some(imm),
                _ => {}
            }
        }
        let [p] = w.preds[from.index()][..] else { return None };
        (from, to) = (p, from);
    }
    None
}

/// Instructions `start..end` of a block, none of which does more than compute, load and store.
pub struct Segment {
    pub block: usize,
    pub start: usize,
    pub end: usize,
    pub accesses: Vec<Access>,
    /// Per instruction: what must come before it (`starts[i]..starts[i + 1]` of `before`).
    starts: Vec<u32>,
    before: Vec<u32>,
}

impl Segment {
    /// The segment of block `b` that begins at `start`.
    pub fn new(w: &View, vals: &mut Values, b: usize, start: usize) -> Segment {
        let insts = &w.f.blocks[b].insts;
        let mut accesses = Vec::new();
        let mut end = start;
        while end < insts.len() && end - start < MAX_INSTS && accesses.len() < MAX_ACCESSES {
            let Ok(l) = vals.accesses(w, &insts[end]) else { break };
            let at = (end - start) as u32;
            accesses.extend(l.into_iter().map(|(store, place, size)| Access { at, store, place, size }));
            end += 1;
        }
        Segment { block: b, start, end, accesses, starts: Vec::new(), before: Vec::new() }
    }

    pub fn len(&self) -> usize {
        self.end - self.start
    }

    /// The instruction that defines `v`, if it is in the segment.
    pub fn find(&self, defs: &Defs, v: Val) -> Option<u32> {
        let (b, i) = defs.pos(v)?;
        (b == self.block && (self.start..self.end).contains(&i)).then(|| (i - self.start) as u32)
    }

    pub fn access(&self, at: u32) -> Option<&Access> {
        self.accesses.iter().find(|a| a.at == at)
    }

    /// Finds out what must stay in order.
    pub fn order(&mut self, w: &View, vals: &mut Values) {
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        for (j, b) in self.accesses.iter().enumerate() {
            for a in &self.accesses[..j] {
                if (a.store || b.store) && a.at != b.at && !vals.apart(w, a, b) {
                    pairs.push((b.at, a.at));
                }
            }
        }
        let insts = &w.f.blocks[self.block].insts[self.start..self.end];
        for (i, inst) in insts.iter().enumerate() {
            inst.for_each_use(|v| {
                if let Some(d) = self.find(w.defs, v) {
                    pairs.push((i as u32, d));
                }
            });
        }
        pairs.sort_unstable();
        pairs.dedup();
        self.starts = vec![0; self.len() + 1];
        for &(i, _) in &pairs {
            self.starts[i as usize + 1] += 1;
        }
        for i in 0..self.len() {
            self.starts[i + 1] += self.starts[i];
        }
        self.before = pairs.into_iter().map(|p| p.1).collect();
    }

    pub fn before(&self, i: u32) -> &[u32] {
        &self.before[self.starts[i as usize] as usize..self.starts[i as usize + 1] as usize]
    }
}
