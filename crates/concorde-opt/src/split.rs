//! Fields beside an array that is indexed: `struct { len: usize, data: [T; N] }` on the stack, and `for x in [a, b, c]`,
//! whose iterator holds its two ends beside the elements. An access at an index not known yet could reach any byte of
//! the slot, so `sroa` leaves all of it in memory, and a loop over such an array has a counter no pass sees.
//!
//! [`run`] tries it out on a copy of the function: the fields become slots of their own, and in front of every access
//! by index stands a test that ends the program should it reach a place a field had. The copy with its tests does the
//! same as the original as long as no test fails. Then the usual passes run on it (`clean`), which see the fields as
//! plain values now, and with them, mostly, the bounds of the indices. If they removed all tests, none can fail, and the
//! copy takes the place of the original. If tests of some fields are left, those fields stay where they were, and the
//! rest is tried once more.
//!
//! A constant table, `const T: [u32; 64]` read as `T[i]`, is a piece of a slot too: every use copies the constant to the
//! stack first. If the only thing ever written to those bytes is that copy, and it is made before each read, the reads go
//! to the constant itself, under tests that they stay inside of it, and the copy goes.

use crate::ir::*;

/// Slots looked at in one function, and per slot: accesses by index, fields.
const MAX_SLOTS: usize = 8;
const MAX_INDEXED: usize = 24;
const MAX_FIELDS: usize = 8;
/// Functions larger than this are not copied.
const MAX_INSTS: usize = 6000;
/// Tries per function.
const TRIES: usize = 3;
/// The address a failed test writes to, so that it is found again. The passes do not remove such a store.
const MARK: u64 = 0x5EED_0000_0000_1A00;
/// Indices up to here reach no field in front of the array by wrapping around.
const FAR: i64 = 1 << 40;

/// `slot + off + the sum of value << shift`.
#[derive(Clone, Copy, PartialEq)]
struct Addr {
    slot: u32,
    off: i64,
    terms: [Option<(Val, u8)>; 2],
}

/// A read or write of `size` bytes in a slot by one instruction.
struct Access {
    block: u32,
    inst: u32,
    at: Addr,
    size: i64,
    load: bool,
    store: bool,
    /// A `SlotLoad`, `SlotStore`, `Load` or `Store` at a known offset: it can go to another slot.
    moves: bool,
    /// The memory that is copied to it.
    from: Option<Const>,
}

/// An address in constant data: a global and an offset from it.
type Const = (GlobalKind, i64);

#[derive(Clone, Copy, Debug, PartialEq)]
struct Field {
    slot: u32,
    lo: i64,
    hi: i64,
    /// A table: the constant that is copied to all of it before it is read.
    table: Option<Const>,
}

/// All accesses to the slots that may be split; `None` if there is no access by index.
fn accesses(f: &SsaFn) -> Option<Vec<Access>> {
    let mut good: Vec<bool> = f.slots.iter().map(|s| !s.dead).collect();
    let mut addr: Vec<Option<Addr>> = vec![None; f.val_ty.len()];
    let mut global: Vec<Option<Const>> = vec![None; f.val_ty.len()];
    let mut out: Vec<Access> = Vec::new();
    let mut indexed = false;
    // (Definitions come before uses in this order, but for phis, which an address must not reach.)
    for b in f.rpo() {
        let block = &f.blocks[b.index()];
        for (i, inst) in block.insts.iter().enumerate() {
            let mut add = |at: Addr, size: i64, load: bool, store: bool, moves: bool| {
                indexed |= at.terms[0].is_some();
                let moves = moves && at.terms[0].is_none();
                out.push(Access { block: b.0, inst: i as u32, at, size, load, store, moves, from: None });
            };
            let plain = |slot: SlotId, off: u32| Addr { slot: slot.0, off: off as i64, terms: [None; 2] };
            let step = |a: Addr, by: i64| Addr { off: a.off + by, ..a };
            // The operand that may be an address in a slot; any other use of one is unknown.
            let mut base = None;
            match *inst {
                Inst::StackAddr { dst, slot, off } => {
                    addr[dst.index()] = Some(Addr { slot: slot.0, off: off as i64, terms: [None; 2] });
                }
                Inst::GlobalAddr { dst, kind: kind @ (GlobalKind::Rodata(_) | GlobalKind::Data(_)) } => {
                    global[dst.index()] = Some((kind, 0));
                }
                Inst::MemCpy { dst, src, len } => {
                    if let Some(a) = addr[src.index()] {
                        add(a, len as i64, true, false, false);
                    }
                    if let Some(a) = addr[dst.index()] {
                        add(a, len as i64, false, true, false);
                        out.last_mut().expect("just added").from = global[src.index()];
                    }
                    continue;
                }
                Inst::Bitcast { dst, dst_ty, src } if dst_ty.is_64() => {
                    base = Some(src);
                    global[dst.index()] = global[src.index()];
                    addr[dst.index()] = addr[src.index()];
                }
                Inst::IntBinImm { dst, ty, op: op @ (IntBinOp::Add | IntBinOp::Sub), lhs, imm } if ty.is_64() => {
                    base = Some(lhs);
                    let by = if op == IntBinOp::Add { imm as i64 } else { (imm as i64).wrapping_neg() };
                    if by.unsigned_abs() < 1 << 24 {
                        addr[dst.index()] = addr[lhs.index()].map(|a| step(a, by));
                        global[dst.index()] = global[lhs.index()].map(|(kind, off)| (kind, off + by));
                    } else {
                        base = None;
                    }
                }
                Inst::PtrIdx { dst, base: p, idx, scale } => {
                    base = Some(p);
                    addr[dst.index()] = addr[p.index()].and_then(|a| with_index(f, a, idx, scale));
                    if addr[dst.index()].is_none() {
                        base = None;
                    }
                }
                // (`&rows[i]`, for rows of a size that is no power of two.)
                Inst::IntBin { dst, ty, op: IntBinOp::Add, lhs, rhs } if ty.is_64() => {
                    let (p, by) = if addr[lhs.index()].is_some() { (lhs, rhs) } else { (rhs, lhs) };
                    addr[dst.index()] = addr[p.index()].and_then(|a| with_index(f, a, by, 0));
                    base = addr[dst.index()].map(|_| p);
                }
                Inst::SlotLoad { ty, slot, off, .. } => add(plain(slot, off), ty.bytes() as i64, true, false, true),
                Inst::SlotStore { ty, slot, off, .. } => add(plain(slot, off), ty.bytes() as i64, false, true, true),
                Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                    add(plain(src_slot, src_off), len as i64, true, false, false);
                    add(plain(dst_slot, dst_off), len as i64, false, true, false);
                }
                Inst::Load { ty, ptr, off, .. } => {
                    base = Some(ptr);
                    if let Some(a) = addr[ptr.index()] {
                        add(step(a, off as i64), ty.bytes() as i64, true, false, true);
                    }
                }
                Inst::Store { ty, ptr, off, .. } => {
                    base = Some(ptr);
                    if let Some(a) = addr[ptr.index()] {
                        add(step(a, off as i64), ty.bytes() as i64, false, true, true);
                    }
                }
                Inst::VecStore { ptr, off, .. } => {
                    base = Some(ptr);
                    if let Some(a) = addr[ptr.index()] {
                        add(step(a, off as i64), 16, false, true, false);
                    }
                }
                Inst::LoadIdx { ty, base: p, idx, scale, .. } | Inst::StoreIdx { ty, base: p, idx, scale, .. } => {
                    base = Some(p);
                    if let Some(a) = addr[p.index()] {
                        match with_index(f, a, idx, scale) {
                            Some(a) => add(a, ty.bytes() as i64, inst.dst().is_some(), inst.dst().is_none(), false),
                            None => base = None,
                        }
                    }
                }
                _ => {}
            }
            // An address used in any other way, also as the second operand of these.
            let mut seen = false;
            inst.for_each_use(|v| {
                if let Some(a) = addr[v.index()] {
                    if base != Some(v) || seen {
                        good[a.slot as usize] = false;
                    }
                    seen = true;
                }
            });
        }
        block.term.for_each_use(|v| {
            if let Some(a) = addr[v.index()] {
                good[a.slot as usize] = false;
            }
        });
    }
    if !indexed {
        return None;
    }
    for a in f.blocks.iter().flat_map(|b| &b.phis).flat_map(|p| &p.args).filter_map(|&(_, v)| addr[v.index()]) {
        good[a.slot as usize] = false;
    }
    out.retain(|a| good[a.at.slot as usize]);
    Some(out)
}

fn with_index(f: &SsaFn, a: Addr, idx: Val, scale: u8) -> Option<Addr> {
    let free = a.terms.iter().position(|t| t.is_none())?;
    if f.val_ty(idx) != Ty::I64 {
        return None;
    }
    let mut out = a;
    out.terms[free] = Some((idx, scale));
    Some(out)
}

/// The tables, and the bytes that are read and written at known offsets only, each piece apart, in slots with an array
/// that is indexed.
fn fields(f: &SsaFn, all: &[Access], constant: impl Fn(GlobalKind, i64, i64) -> bool) -> Vec<Field> {
    let mut slots: Vec<u32> = all.iter().filter(|a| a.at.terms[0].is_some()).map(|a| a.at.slot).collect();
    slots.sort_unstable();
    slots.dedup();
    slots.truncate(MAX_SLOTS);
    let mut dom = None;
    let mut out = Vec::new();
    for slot in slots {
        let of = || all.iter().filter(move |a| a.at.slot == slot);
        let by_index = || of().filter(|a| a.at.terms[0].is_some());
        if by_index().count() > MAX_INDEXED {
            continue;
        }
        let mut found: Vec<Field> = Vec::new();
        for c in of() {
            let (Some((kind, off)), None) = (c.from, c.at.terms[0]) else { continue };
            let (lo, hi) = (c.at.off, c.at.off + c.size);
            if found.iter().any(|x| lo < x.hi && x.lo < hi) || !constant(kind, off, c.size) {
                continue;
            }
            let same = |a: &Access| a.from == c.from && (a.at.off, a.size) == (lo, c.size) && a.at.terms[0].is_none();
            let copies: Vec<&Access> = of().filter(|a| a.store && same(a)).collect();
            let dom = dom.get_or_insert_with(|| DomTree::compute_with_preds(f).0);
            let before = |a: &Access| {
                copies.iter().any(|c| {
                    if c.block == a.block { c.inst < a.inst } else { dom.dominates(BlockId(c.block), BlockId(a.block)) }
                })
            };
            let fine = of().all(|a| {
                let inside = lo <= a.at.off && a.at.off + a.size <= hi;
                let plain = matches!(
                    f.blocks[a.block as usize].insts[a.inst as usize],
                    Inst::SlotLoad { .. } | Inst::Load { .. } | Inst::LoadIdx { .. }
                );
                match () {
                    _ if inside && a.store => same(a),
                    _ if inside => plain && before(a),
                    _ => clear(a, lo, hi),
                }
            });
            if fine {
                found.push(Field { slot, lo, hi, table: c.from });
            }
        }
        let tables = found.len();
        let mut known: Vec<&Access> = of()
            .filter(|a| a.at.terms[0].is_none())
            .filter(|a| !found.iter().any(|x| x.lo <= a.at.off && a.at.off < x.hi))
            .collect();
        known.sort_unstable_by_key(|a| a.at.off);
        let mut k = 0;
        while k < known.len() {
            let (lo, mut hi, first) = (known[k].at.off, known[k].at.off, k);
            while k < known.len() && (k == first || known[k].at.off < hi) {
                hi = hi.max(known[k].at.off + known[k].size);
                k += 1;
            }
            let part = &known[first..k];
            let whole = part.iter().all(|a| a.moves) && part.iter().any(|a| a.load) && part.iter().any(|a| a.store);
            // An access by index that starts in it at index 0 never keeps clear of it. (One that starts in a table stays
            // there.)
            let in_table = |a: &Access| found[..tables].iter().any(|x| x.lo <= a.at.off && a.at.off < x.hi);
            if whole && hi - lo <= 16 && lo >= 0 && by_index().all(|a| in_table(a) || clear(a, lo, hi)) {
                found.push(Field { slot, lo, hi, table: None });
            }
        }
        found.truncate(tables + MAX_FIELDS);
        out.extend(found);
    }
    out.truncate(64);
    out
}

/// Whether `a`, at index 0, has nothing to do with these bytes.
fn clear(a: &Access, lo: i64, hi: i64) -> bool {
    hi <= a.at.off || a.at.off + a.size <= lo
}

/// An access by index; the largest numbers of bytes it may be away from its start, with the fields each is about, as bits;
/// and the address to read from instead, if it reads a table.
type Test<'a> = (&'a Access, Vec<(i64, u64)>, Option<(Val, i64)>);

/// Moves `fields` into slots of their own, reads tables from the constants, and puts the tests in front of the accesses
/// by index. A failed test stores the numbers of the fields it is about, as bits, at [`MARK`].
fn split(f: &mut SsaFn, all: &[Access], fields: &[Field]) {
    // Per field: its slot or the address of its table.
    let mut starts: Vec<Inst> = Vec::new();
    let mut table = |f: &mut SsaFn, (kind, off): Const| {
        let start = f.new_val(Ty::Ptr);
        starts.push(Inst::GlobalAddr { dst: start, kind });
        if off == 0 {
            return start;
        }
        let dst = f.new_val(Ty::Ptr);
        starts.push(Inst::IntBinImm { dst, ty: Ty::Ptr, op: IntBinOp::Add, lhs: start, imm: off as u64 });
        dst
    };
    let new: Vec<Result<SlotId, Val>> = fields
        .iter()
        .map(|x| {
            if let Some(t) = x.table {
                return Err(table(f, t));
            }
            let old = f.slots[x.slot as usize];
            let align = if x.lo == 0 { old.align } else { old.align.min(1 << x.lo.trailing_zeros().min(4)) };
            let off = if old.orig_off == u32::MAX { u32::MAX } else { old.orig_off.saturating_add(x.lo as u32) };
            Ok(f.new_slot((x.hi - x.lo) as u32, align, off))
        })
        .collect();
    let mut tests: Vec<Test> = Vec::new();
    for a in all {
        let of = || fields.iter().enumerate().filter(|(_, x)| x.slot == a.at.slot);
        let home = of().find(|(_, x)| x.lo <= a.at.off && a.at.off < x.hi);
        if a.at.terms[0].is_none() {
            let Some((k, x)) = home else { continue };
            let gone = f.new_val(Ty::I64);
            let inst = &mut f.blocks[a.block as usize].insts[a.inst as usize];
            let off = (a.at.off - x.lo) as u32;
            let slot = match new[k] {
                Ok(slot) => slot,
                Err(ptr) => {
                    *inst = match *inst {
                        Inst::SlotLoad { dst, ty, .. } | Inst::Load { dst, ty, .. } => {
                            Inst::Load { dst, ty, ptr, off: off as i32 }
                        }
                        // The copy: something without a use.
                        _ => Inst::Const { dst: gone, ty: Ty::I64, val: 0 },
                    };
                    continue;
                }
            };
            *inst = match *inst {
                Inst::SlotLoad { dst, ty, .. } | Inst::Load { dst, ty, .. } => Inst::SlotLoad { dst, ty, slot, off },
                Inst::SlotStore { ty, val, .. } | Inst::Store { ty, val, .. } => Inst::SlotStore { ty, slot, off, val },
                _ => unreachable!("a field with an access that cannot move"),
            };
            continue;
        }
        if let Some((k, x)) = home {
            let ptr = new[k].expect_err("an access by index that starts in a field");
            tests.push((a, vec![(x.hi - a.at.off - a.size, 1 << k)], Some((ptr, a.at.off - x.lo))));
            continue;
        }
        let below = of().filter(|(_, x)| x.hi <= a.at.off).fold(0u64, |m, (k, _)| m | 1 << k);
        let mut limits: Vec<(i64, u64)> = Vec::new();
        for (k, x) in of().filter(|(_, x)| x.hi > a.at.off) {
            limits.push((x.lo - a.at.off - a.size, 1 << k));
        }
        if below != 0 {
            limits.push((FAR, below));
        }
        limits.sort_unstable();
        if !limits.is_empty() {
            tests.push((a, limits, None));
        }
    }
    // From the last access of a block to its first, so that the places of the others stay right.
    tests.sort_by_key(|(a, ..)| std::cmp::Reverse((a.block, a.inst)));
    for (a, limits, table) in tests {
        let b = a.block as usize;
        let mut rest = f.blocks[b].insts.split_off(a.inst as usize);
        if let Some((mut base, off)) = table {
            let mut way = Vec::new();
            for &(idx, scale) in a.at.terms.iter().flatten() {
                let dst = f.new_val(Ty::Ptr);
                way.push(Inst::PtrIdx { dst, base, idx, scale });
                base = dst;
            }
            let (Inst::Load { dst, ty, .. } | Inst::LoadIdx { dst, ty, .. }) = rest[0] else {
                unreachable!("a table that is not only loaded from")
            };
            way.push(Inst::Load { dst, ty, ptr: base, off: off as i32 });
            rest.splice(..1, way);
        }
        let mut sum = None;
        for &(v, shift) in a.at.terms.iter().flatten() {
            let mut part = v;
            if shift > 0 {
                part = f.new_val(Ty::I64);
                let imm = shift as u64;
                let shl = Inst::IntBinImm { dst: part, ty: Ty::I64, op: IntBinOp::Shl, lhs: v, imm };
                f.blocks[b].insts.push(shl);
            }
            sum = Some(match sum {
                None => part,
                Some(lhs) => {
                    let dst = f.new_val(Ty::I64);
                    f.blocks[b].insts.push(Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Add, lhs, rhs: part });
                    dst
                }
            });
        }
        let lhs = sum.expect("an access by index");
        let (depth, cold) = (f.blocks[b].loop_depth, f.blocks[b].is_cold);
        let term = std::mem::replace(&mut f.blocks[b].term, Terminator::Trap);
        let mut at = b;
        for (limit, about) in limits {
            let (bad, next) = (f.new_block(), f.new_block());
            let (ptr, val) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64));
            f.blocks[bad.index()].insts = vec![
                Inst::Const { dst: ptr, ty: Ty::Ptr, val: MARK },
                Inst::Const { dst: val, ty: Ty::I64, val: about },
                Inst::AtomicStore { ty: Ty::I64, ord: AtomicOrd::Relaxed, ptr, val },
            ];
            f.blocks[bad.index()].term = Terminator::Trap;
            f.blocks[bad.index()].is_cold = true;
            f.blocks[at].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::UGt,
                lhs,
                imm: limit as u64,
                then_bb: bad,
                else_bb: next,
            };
            at = next.index();
            f.blocks[at].loop_depth = depth;
            f.blocks[at].is_cold = cold;
        }
        f.blocks[at].insts = rest;
        f.blocks[at].term = term;
        let mut succs: Vec<BlockId> = Vec::new();
        f.blocks[at].for_each_succ(|s| succs.push(s));
        for s in succs {
            for arg in f.blocks[s.index()].phis.iter_mut().flat_map(|p| &mut p.args).filter(|a| a.0.index() == b) {
                arg.0 = BlockId(at as u32);
            }
        }
    }
    // (Last, as the accesses are known by their places.)
    let entry = &mut f.blocks[0].insts;
    let at = entry.iter().take_while(|i| matches!(i, Inst::Param { .. })).count();
    entry.splice(at..at, starts);
}

fn atomic_stores(f: &SsaFn) -> usize {
    f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::AtomicStore { .. })).count()
}

/// The fields that tests still in `f` are about, as bits. `before` is the number of atomic stores without the tests.
fn left(f: &SsaFn, before: usize) -> u64 {
    let mut value: Vec<Option<u64>> = vec![None; f.val_ty.len()];
    for b in f.rpo() {
        for i in &f.blocks[b.index()].insts {
            match *i {
                Inst::Const { dst, val, .. } => value[dst.index()] = Some(val),
                Inst::Bitcast { dst, src, .. } => value[dst.index()] = value[src.index()],
                _ => {}
            }
        }
    }
    let mut out = 0;
    for b in &f.blocks {
        for i in &b.insts {
            let Inst::AtomicStore { ptr, val, .. } = *i else { continue };
            // (One right before the end of the program whose address is not plain may be one of the tests.)
            let ours =
                value[ptr.index()].map_or(matches!(b.term, Terminator::Trap | Terminator::Unreachable), |p| p == MARK);
            if ours {
                out |= value[val.index()].unwrap_or(u64::MAX);
            }
        }
    }
    if out == 0 && atomic_stores(f) > before { u64::MAX } else { out }
}

/// `constant` says whether so many bytes from an offset of a global on are never written. `clean` promotes slots to values
/// and folds what became known.
pub fn run(f: &mut SsaFn, constant: impl Fn(GlobalKind, i64, i64) -> bool, mut clean: impl FnMut(&mut SsaFn)) -> bool {
    if !f.slots.iter().any(|s| !s.dead && s.escaped) || f.inst_count() > MAX_INSTS {
        return false;
    }
    let Some(all) = accesses(f) else { return false };
    let (mut fields, before) = (fields(f, &all, constant), atomic_stores(f));
    for _ in 0..TRIES {
        if fields.is_empty() {
            return false;
        }
        let mut g = f.clone();
        split(&mut g, &all, &fields);
        clean(&mut g);
        let bits = left(&g, before);
        if bits == 0 {
            *f = g;
            return true;
        }
        let mut k = 0;
        fields.retain(|_| {
            k += 1;
            bits >> (k - 1) & 1 == 0
        });
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runcheck::{World, differs};
    use crate::testgen::{Build, Rng};

    fn clean(f: &mut SsaFn) {
        crate::mem2reg::run(f);
        crate::sccp::run(f);
        crate::gvn::run(f, 3);
    }

    fn check(before: &SsaFn, f: &SsaFn, inputs: std::ops::Range<u64>) {
        let texts = || format!("{}\n{}", crate::dump::text(before), crate::dump::text(f));
        f.verify().unwrap_or_else(|e| panic!("{e}\n{}", texts()));
        if let Some(e) = differs(&World::default(), before, f, inputs, &mut Default::default()) {
            panic!("{e}\n{}", texts());
        }
    }

    /// Reads and writes at known offsets of the slot with the array.
    fn direct(f: &SsaFn, at: u32) -> usize {
        let all = f.blocks.iter().flat_map(|b| &b.insts);
        all.filter(|i| match **i {
            Inst::SlotLoad { off, .. } | Inst::SlotStore { off, .. } => off == at,
            _ => false,
        })
        .count()
    }

    fn slot(b: &mut Build, size: u32) -> (SlotId, Val) {
        let s = b.f.new_slot(size, 8, 0);
        b.f.slots[s.index()].escaped = true;
        (s, b.def(Ty::Ptr, |dst| Inst::StackAddr { dst, slot: s, off: 0 }))
    }

    /// `for x in [a, b, 7] { sum = sum * 31 ^ x }`, with the iterator's position at 0 and its elements from 8 on.
    #[test]
    fn an_array_that_is_walked_by_value() {
        let (mut b, p) = Build::new(2, 4);
        let (s, base) = slot(&mut b, 32);
        let (zero, seven) = (b.konst(0), b.konst(7));
        for (off, val) in [(0, zero), (8, p[0]), (16, p[1]), (24, seven)] {
            b.push(Inst::SlotStore { ty: Ty::I64, slot: s, off, val });
        }
        b.jump(1);
        b.to(1);
        let sum = b.phi(&[(0, zero)]);
        let at = b.def(Ty::I64, |dst| Inst::SlotLoad { dst, ty: Ty::I64, slot: s, off: 0 });
        b.br_imm(ICmpOp::Eq, at, 3, 3, 2);
        b.to(2);
        let next = b.imm(IntBinOp::Add, at, 1);
        b.push(Inst::SlotStore { ty: Ty::I64, slot: s, off: 0, val: next });
        let data = b.def(Ty::Ptr, |dst| Inst::IntBinImm { dst, ty: Ty::Ptr, op: IntBinOp::Add, lhs: base, imm: 8 });
        let x = b.def(Ty::I64, |dst| Inst::LoadIdx { dst, ty: Ty::I64, base: data, idx: at, scale: 3 });
        let m = b.imm(IntBinOp::Mul, sum, 31);
        let m = b.bin(IntBinOp::Xor, m, x);
        b.arg(sum, 2, m);
        b.jump(1);
        b.to(3);
        b.ret(&[sum]);
        let (before, mut f) = (b.f.clone(), b.f);
        assert_eq!(before.verify(), Ok(()));
        assert!(run(&mut f, |_, _, _| false, clean));
        assert_eq!((direct(&f, 0), direct(&f, 8)), (0, 1), "{}", crate::dump::text(&f));
        check(&before, &f, 0..40);
    }

    /// A stack of eight numbers, `{ n, data }` or `{ data, n }`, and a program of pushes and pops picked by the bits of a
    /// parameter. `full`, `empty`: whether a push and a pop look at `n` first.
    fn stack(n_first: bool, full: bool, empty: bool, stride: u8) -> SsaFn {
        let (mut b, p) = Build::new(3, 8);
        let (n_at, data_at) = if n_first { (0, 8) } else { (8 << stride, 0) };
        let (s, base) = slot(&mut b, 8 + (8 << stride));
        let zero = b.konst(0);
        b.push(Inst::SlotStore { ty: Ty::I64, slot: s, off: n_at, val: zero });
        let data =
            b.def(Ty::Ptr, |dst| Inst::IntBinImm { dst, ty: Ty::Ptr, op: IntBinOp::Add, lhs: base, imm: data_at });
        for k in 0..8 {
            b.push(Inst::SlotStore { ty: Ty::I64, slot: s, off: data_at as u32 + (k << stride), val: zero });
        }
        b.jump(1);
        b.to(1);
        let (i, sum) = (b.phi(&[(0, zero)]), b.phi(&[(0, zero)]));
        let n = b.def(Ty::I64, |dst| Inst::SlotLoad { dst, ty: Ty::I64, slot: s, off: n_at });
        let bit = b.bin(IntBinOp::LShr, p[0], i);
        let bit = b.imm(IntBinOp::And, bit, 1);
        b.br_imm(ICmpOp::Eq, bit, 0, 2, 4);
        b.to(2);
        if full {
            b.br_imm(ICmpOp::ULt, n, 8, 3, 6)
        } else {
            b.jump(3)
        }
        b.to(3);
        b.push(Inst::StoreIdx { ty: Ty::I64, base: data, idx: n, scale: stride, val: p[1] });
        let more = b.imm(IntBinOp::Add, n, 1);
        b.push(Inst::SlotStore { ty: Ty::I64, slot: s, off: n_at, val: more });
        b.jump(6);
        b.to(4);
        if empty {
            b.br_imm(ICmpOp::Ne, n, 0, 5, 6)
        } else {
            b.jump(5)
        }
        b.to(5);
        let less = b.imm(IntBinOp::Sub, n, 1);
        b.push(Inst::SlotStore { ty: Ty::I64, slot: s, off: n_at, val: less });
        let x = b.def(Ty::I64, |dst| Inst::LoadIdx { dst, ty: Ty::I64, base: data, idx: less, scale: stride });
        let y = b.bin(IntBinOp::Add, sum, x);
        b.jump(6);
        b.to(6);
        let mut ways = vec![(3, sum), (5, y)];
        ways.extend(full.then_some((2, sum)));
        ways.extend(empty.then_some((4, sum)));
        let sum2 = b.phi(&ways);
        let i2 = b.imm(IntBinOp::Add, i, 1);
        b.arg(i, 6, i2);
        b.arg(sum, 6, sum2);
        b.br_imm(ICmpOp::ULt, i2, 40, 1, 7);
        b.to(7);
        b.ret(&[sum2]);
        assert_eq!(b.f.verify(), Ok(()));
        b.f
    }

    #[test]
    fn a_length_beside_the_elements() {
        for (k, n_first) in [true, false].into_iter().enumerate() {
            for (full, empty) in [(true, true), (true, false), (false, true), (false, false)] {
                let before = stack(n_first, full, empty, 3);
                let mut f = before.clone();
                // Without both questions `n` may be anything.
                assert_eq!(
                    run(&mut f, |_, _, _| false, clean),
                    full && empty,
                    "{k} {full} {empty}: {}",
                    crate::dump::text(&f)
                );
                check(&before, &f, 0..60);
                let n_at = if n_first { 0 } else { 64 };
                assert_eq!(direct(&f, n_at) > 0, !(full && empty));
            }
        }
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Table {
        Fine,
        /// Behind another local of the slot that is read and written by index without a question.
        BesideLoose,
        Unbounded,
        SecondStore,
        ReadFirst,
        CopiedOnOneWay,
        Atomic,
        Passed,
    }

    /// `for i in 0..n { sum = sum * 31 ^ T[i % 8] }`, with `T` copied to the stack in every round.
    fn table(kind: Table) -> SsaFn {
        let (mut b, p) = Build::new(3, 5);
        let (s, base) = slot(&mut b, 128);
        let zero = b.konst(0);
        let n = b.imm(IntBinOp::And, p[0], 15);
        if matches!(kind, Table::ReadFirst | Table::CopiedOnOneWay) {
            b.push(Inst::SlotStore { ty: Ty::I64, slot: s, off: 32, val: p[1] });
        }
        b.jump(1);
        b.to(1);
        let (i, sum) = (b.phi(&[(0, zero)]), b.phi(&[(0, zero)]));
        b.br(ICmpOp::ULt, i, n, 2, 4);
        b.to(2);
        let from = b.def(Ty::Ptr, |dst| Inst::GlobalAddr { dst, kind: GlobalKind::Rodata(8) });
        let to = b.def(Ty::Ptr, |dst| Inst::StackAddr { dst, slot: s, off: 32 });
        let mut sum2 = sum;
        if kind == Table::ReadFirst {
            let x = b.def(Ty::I64, |dst| Inst::SlotLoad { dst, ty: Ty::I64, slot: s, off: 32 });
            sum2 = b.bin(IntBinOp::Add, sum2, x);
        }
        if kind == Table::CopiedOnOneWay {
            // (Block 3 is reached from 1 as well, and then reads what the round before left.)
            let two = b.f.blocks[1].term.clone();
            let Terminator::BrICmp { ty, op, lhs, rhs, .. } = two else { unreachable!() };
            b.f.blocks[1].term = Terminator::BrICmp { ty, op, lhs, rhs, then_bb: BlockId(2), else_bb: BlockId(3) };
        }
        b.push(Inst::MemCpy { dst: to, src: from, len: 64 });
        if kind == Table::SecondStore {
            b.push(Inst::SlotStore { ty: Ty::I64, slot: s, off: 48, val: i });
        }
        b.jump(3);
        b.to(3);
        let to = b.def(Ty::Ptr, |dst| Inst::StackAddr { dst, slot: s, off: 32 });
        let idx = b.imm(IntBinOp::And, i, if kind == Table::Unbounded { 15 } else { 7 });
        let x = b.def(Ty::I64, |dst| Inst::LoadIdx { dst, ty: Ty::I64, base: to, idx, scale: 3 });
        let y = b.def(Ty::I64, |dst| Inst::Load { dst, ty: Ty::I64, ptr: to, off: 8 });
        if kind == Table::Atomic {
            _ = b.def(Ty::I64, |dst| Inst::AtomicLoad { dst, ty: Ty::I64, ord: AtomicOrd::Relaxed, ptr: to });
        }
        if kind == Table::Passed {
            b.push(Inst::Store { ty: Ty::Ptr, ptr: p[2], off: 0, val: to });
        }
        if kind == Table::BesideLoose {
            // A field that a loose index may reach, but not the table.
            let n = b.def(Ty::I64, |dst| Inst::SlotLoad { dst, ty: Ty::I64, slot: s, off: 24 });
            let more = b.imm(IntBinOp::Add, n, 1);
            b.push(Inst::SlotStore { ty: Ty::I64, slot: s, off: 24, val: more });
            let idx = b.imm(IntBinOp::And, p[2], 3);
            b.push(Inst::StoreIdx { ty: Ty::I64, base, idx, scale: 3, val: i });
        }
        let m = b.imm(IntBinOp::Mul, sum2, 31);
        let m = b.bin(IntBinOp::Xor, m, x);
        let m = b.bin(IntBinOp::Add, m, y);
        let i2 = b.imm(IntBinOp::Add, i, 1);
        b.arg(i, 3, i2);
        b.arg(sum, 3, m);
        if kind == Table::CopiedOnOneWay {
            b.br_imm(ICmpOp::ULt, i2, 9, 1, 4)
        } else {
            b.jump(1)
        }
        b.to(4);
        b.ret(&[if kind == Table::CopiedOnOneWay { m } else { sum }]);
        assert_eq!(b.f.verify(), Ok(()), "{kind:?}: {}", crate::dump::text(&b.f));
        b.f
    }

    #[test]
    fn a_constant_table() {
        use Table::*;
        let world = World { rodata: (0..72).map(|k| k * 37 % 251).collect(), ..World::default() };
        for kind in [Fine, BesideLoose, Unbounded, SecondStore, ReadFirst, CopiedOnOneWay, Atomic, Passed] {
            let before = table(kind);
            let mut f = before.clone();
            let constant = |kind, off, len| (kind, off, len) == (GlobalKind::Rodata(8), 0, 64);
            let taken = run(&mut f, constant, clean);
            let text = crate::dump::text(&f);
            assert_eq!(taken, matches!(kind, Fine | BesideLoose), "{kind:?}: {text}");
            let copies = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::MemCpy { .. })).count();
            assert_eq!(copies, !taken as usize, "{kind:?}: {text}");
            f.verify().unwrap_or_else(|e| panic!("{e}\n{text}"));
            if let Some(e) = differs(&world, &before, &f, 0..60, &mut Default::default()) {
                panic!("{kind:?}: {e}\n{}\n{text}", crate::dump::text(&before));
            }
            // One that something writes to.
            let mut f = before.clone();
            assert!(!run(&mut f, |_, _, _| false, clean), "{kind:?}");
        }
    }

    /// Any mix of fields and accesses by index, with and without questions about the index: the copy is only taken where
    /// it does the same.
    #[test]
    fn random_slots_do_the_same() {
        let mut taken = 0;
        for seed in 0..6000u64 {
            let mut r = Rng(seed);
            let (mut b, p) = Build::new(3, 4);
            let size = 8 * (2 + r.below(6) as u32);
            let (s, base) = slot(&mut b, size);
            for off in (0..size).step_by(8) {
                let val = p[r.below(3)];
                b.push(Inst::SlotStore { ty: Ty::I64, slot: s, off, val });
            }
            let zero = b.konst(0);
            b.jump(1);
            b.to(1);
            let (i, sum) = (b.phi(&[(0, zero)]), b.phi(&[(0, zero)]));
            let mut have = vec![i, sum, p[0], p[1]];
            for _ in 0..2 + r.below(8) {
                let off = 8 * r.below(size as usize / 8) as u32;
                let v = have[r.below(have.len())];
                match r.below(6) {
                    0 | 1 => have.push(b.def(Ty::I64, |dst| Inst::SlotLoad { dst, ty: Ty::I64, slot: s, off })),
                    2 => b.push(Inst::SlotStore { ty: Ty::I64, slot: s, off, val: v }),
                    3 => {
                        let k = r.below(size as usize / 8) as u64 + 1;
                        have.push(b.imm(if r.one_in(2) { IntBinOp::URem } else { IntBinOp::And }, v, k));
                    }
                    k => {
                        let (at, n) = (r.below(size as usize / 8) as u64, r.below(size as usize / 8) as u64 + 1);
                        // Never outside of the slot: that would be undefined.
                        let idx = b.imm(IntBinOp::URem, v, n.min(size as u64 / 8 - at));
                        let lhs = base;
                        let to = b.def(Ty::Ptr, |dst| Inst::IntBinImm {
                            dst,
                            ty: Ty::Ptr,
                            op: IntBinOp::Add,
                            lhs,
                            imm: 8 * at,
                        });
                        if k == 4 {
                            have.push(b.def(Ty::I64, |dst| Inst::LoadIdx {
                                dst,
                                ty: Ty::I64,
                                base: to,
                                idx,
                                scale: 3,
                            }));
                        } else {
                            b.push(Inst::StoreIdx { ty: Ty::I64, base: to, idx, scale: 3, val: v });
                        }
                    }
                }
            }
            let x = have[r.below(have.len())];
            let m = b.imm(IntBinOp::Mul, sum, 31);
            let sum2 = b.bin(IntBinOp::Xor, m, x);
            let i2 = b.imm(IntBinOp::Add, i, 1);
            b.arg(i, 1, i2);
            b.arg(sum, 1, sum2);
            b.br_imm(ICmpOp::ULt, i2, 9, 1, 2);
            b.to(2);
            let ends: Vec<Val> = (0..2)
                .map(|k| b.def(Ty::I64, |dst| Inst::SlotLoad { dst, ty: Ty::I64, slot: s, off: 8 * k }))
                .collect();
            b.ret(&[sum2, ends[0], ends[1]]);
            let (before, mut f) = (b.f.clone(), b.f);
            assert_eq!(before.verify(), Ok(()));
            if run(&mut f, |_, _, _| false, clean) {
                taken += 1;
                check(&before, &f, seed..seed + 12);
            } else {
                assert_eq!(crate::dump::text(&before), crate::dump::text(&f));
            }
        }
        assert!(taken > 1000, "{taken}");
    }
}
