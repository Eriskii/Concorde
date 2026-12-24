//! Loops that count by clearing one bit after another.
//!
//! ```text
//!     while x != 0 { x &= x - 1; n += k; }
//! ```
//!
//! runs once per set bit of `x`. That is how the lowering spells `count_ones`, and how people write it by hand. The loop
//! becomes the number of set bits, and what it added up in the meantime becomes a product.

use crate::OptTarget;
use crate::ir::{BlockId, DomTree, ICmpOp, Inst, IntBinOp, IntUnOp, SsaFn, Terminator, Ty, Val};
use crate::loops::LoopForest;
use crate::scev::{Defs, Rec, Scev, branch_cmp, emit};

/// Replaces every such loop. Returns how many; their blocks are unreachable then.
pub fn run(f: &mut SsaFn, target: OptTarget) -> usize {
    let (dom, preds) = DomTree::compute_with_preds(f);
    let forest = LoopForest::build(f, &dom, &preds);
    let mut found = Vec::new();
    if !forest.is_empty() {
        let defs = Defs::new(f);
        for l in 0..forest.loops.len() {
            found.extend(bits_loop(f, &dom, &preds, &forest, &defs, l));
        }
    }
    // A result of one loop can be the bits of the next: replaced values are looked up as the loops go.
    let mut now: Vec<(Val, Val)> = Vec::new();
    for b in &found {
        replace(f, b, target, &mut now);
    }
    found.len()
}

/// A loop to replace.
struct BitsLoop {
    header: BlockId,
    blocks: Vec<BlockId>,
    /// The edge that leaves it.
    exit: (BlockId, BlockId),
    /// The bits before the first iteration.
    x: Val,
    ty: Ty,
    /// The test is at the bottom: the loop runs once even without a bit.
    once: bool,
    /// It is only entered with a bit: it is behind a test of its own.
    some: bool,
    /// The block with that test, if it need not be one: without a bit, what the loop computes is what comes out past it.
    guard: Option<BlockId>,
    /// Values used behind the loop; `None` is the bits themselves, of which none is left.
    outs: Vec<(Val, Option<Rec>)>,
}

fn bits_loop(
    f: &SsaFn,
    dom: &DomTree,
    preds: &[Vec<BlockId>],
    forest: &LoopForest,
    defs: &Defs,
    l: usize,
) -> Option<BitsLoop> {
    let lp = &forest.loops[l];
    let (&[latch], &[exit]) = (&lp.latches[..], &lp.exits[..]) else { return None };
    if !lp.innermost || lp.blocks.len() > 3 {
        return None;
    }
    let pure = |b: &BlockId| f.blocks[b.index()].insts.iter().all(|i| !i.has_side_effects() && !i.may_read_mem());
    if !lp.blocks.iter().all(pure) {
        return None;
    }
    // The bits: `x` with `next = x & (x - 1)`.
    let mut bits = None;
    for p in &f.blocks[lp.header.index()].phis {
        let (from, start, next) = match p.args[..] {
            [(a, next), (b, start)] | [(b, start), (a, next)] if a == latch && b != latch => (b, start, next),
            _ => return None,
        };
        if matches!(p.ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64) && clears_lowest(f, defs, p.dst, next) {
            bits = Some((p.dst, next, start, p.ty, from));
        }
    }
    let (x, next, start, ty, from) = bits?;
    // The loop ends when none is left: `x == 0` at the top or `next == 0` at the bottom.
    let (cmp, then_bb, _) = branch_cmp(f, defs, exit.0)?;
    let k = match cmp.rhs {
        Ok(v) => defs.konst(f, v)?,
        Err(k) => k,
    };
    let once = cmp.lhs == next;
    let leaves_on = if then_bb == exit.1 { cmp.op } else { cmp.op.invert() };
    if cmp.ty.bits() != ty.bits()
        || k & ty.mask_u64() != 0
        || leaves_on != ICmpOp::Eq
        || !(once || cmp.lhs == x)
        || exit.0 != if once { latch } else { lp.header }
    {
        return None;
    }
    let mut used: Vec<Val> = Vec::new();
    let mut add = |v: Val| {
        if !used.contains(&v) && lp.blocks.contains(&defs.block(v)) {
            used.push(v);
        }
    };
    for (b, block) in f.blocks.iter().enumerate() {
        if !lp.blocks.contains(&BlockId(b as u32)) {
            block.phis.iter().flat_map(|p| &p.args).for_each(|a| add(a.1));
            block.insts.iter().for_each(|i| i.for_each_use(&mut add));
            block.term.for_each_use(&mut add);
        }
    }
    let mut se = Scev::new(f, dom, forest, defs, l);
    let mut outs = Vec::new();
    for v in used {
        let rec = if v == cmp.lhs { None } else { Some(se.rec(v)?) };
        outs.push((v, rec));
    }
    // The test in front: in the block before the loop, or in the one before that.
    let mut guard = None;
    if once {
        let above = match preds[from.index()][..] {
            [g] if f.blocks[from.index()].phis.is_empty() => Some((g, from)),
            _ => None,
        };
        guard = [Some((from, lp.header)), above].into_iter().flatten().find_map(|(g, to)| {
            let (cmp, then_bb, else_bb) = branch_cmp(f, defs, g)?;
            let zero = match cmp.rhs {
                Ok(v) => defs.konst(f, v)?,
                Err(k) => k,
            };
            let op = if then_bb == to { cmp.op } else { cmp.op.invert() };
            let other = if then_bb == to { else_bb } else { then_bb };
            let tests = cmp.lhs == start && cmp.ty.bits() == ty.bits() && zero & ty.mask_u64() == 0;
            (tests && op == ICmpOp::Ne && other != to).then_some((g, other))
        });
    }
    let some = guard.is_some();
    // Past the test, every value that differs from the loop's must be what the loop makes of no bits.
    let mut idle = |&(g, other): &(BlockId, BlockId)| {
        let cheap = |i: &Inst| !i.has_side_effects() && !i.may_read_mem();
        let between = &f.blocks[from.index()].insts;
        other == exit.1
            && (from == g || between.len() <= 8 && between.iter().all(cheap))
            && f.blocks[other.index()].phis.iter().all(|p| {
                let arg = |b: BlockId| p.args.iter().find(|a| a.0 == b).map(|a| a.1);
                let (Some(past), Some(out)) = (arg(g), arg(exit.0)) else { return false };
                match outs.iter().find(|o| o.0 == out) {
                    None => past == out,
                    Some((_, None)) => past == start || defs.konst(f, past).is_some_and(|k| k & ty.mask_u64() == 0),
                    Some((_, Some(rec))) => {
                        let before = rec.start.sub(&rec.step);
                        before.is_some() && se.rec(past).filter(|p| p.invariant()).map(|p| p.start) == before
                    }
                }
            })
    };
    let guard = guard.filter(&mut idle).map(|g| g.0);
    Some(BitsLoop { header: lp.header, blocks: lp.blocks.clone(), exit, x: start, ty, once, some, guard, outs })
}

/// Whether `next` is `x & (x - 1)`.
fn clears_lowest(f: &SsaFn, defs: &Defs, x: Val, next: Val) -> bool {
    let Some(&Inst::IntBin { ty, op: IntBinOp::And, lhs, rhs, .. }) = defs.inst(f, next) else { return false };
    let less = match (lhs == x, rhs == x) {
        (true, false) => rhs,
        (false, true) => lhs,
        _ => return false,
    };
    let all = ty.mask_u64();
    let (op, a, k) = match defs.inst(f, less) {
        Some(&Inst::IntBinImm { op, lhs, imm, .. }) => (op, lhs, imm & all),
        Some(&Inst::IntBin { op, lhs, rhs, .. }) => match defs.konst(f, rhs) {
            Some(k) => (op, lhs, k & all),
            None => return false,
        },
        _ => return false,
    };
    a == x && (op, k) == if op == IntBinOp::Add { (op, all) } else { (IntBinOp::Sub, 1) }
}

/// Puts the count and the values used behind the loop into its header, which then leaves at once.
fn replace(f: &mut SsaFn, l: &BitsLoop, target: OptTarget, now: &mut Vec<(Val, Val)>) {
    let mut o = Out { f, insts: Vec::new() };
    let n = o.count(l.x, l.ty, target);
    // The iteration that leaves: number `n` with the test at the top, the one before with the test at the bottom.
    let n = if l.once && !l.some {
        let more = o.push(Ty::I8, |dst| Inst::ICmpImm { dst, ty: Ty::I64, op: ICmpOp::Ne, lhs: n, imm: 0 });
        let more = o.push(Ty::I64, |dst| Inst::ZExt { dst, dst_ty: Ty::I64, src_ty: Ty::I8, src: more });
        o.bin(Ty::I64, IntBinOp::Sub, n, more)
    } else {
        n
    };
    let first = now.len();
    for (v, rec) in &l.outs {
        let ty = o.f.val_ty(*v);
        let int = if ty == Ty::Ptr { Ty::I64 } else { ty };
        let Some(rec) = rec else {
            let zero = o.push(ty, |dst| Inst::Const { dst, ty, val: 0 });
            now.push((*v, zero));
            continue;
        };
        // (With a bit, one iteration less from one step further back: where a counter starts at 0, just `n`.)
        let start = match rec.start.sub(&rec.step) {
            Some(before) if l.once && l.some => before,
            _ => rec.start,
        };
        let n = match start == rec.start || rec.step.is_zero() {
            true if l.once && l.some => o.imm(Ty::I64, IntBinOp::Sub, n, 1),
            _ => n,
        };
        let mut r = emit(o.f, &mut o.insts, &start, ty);
        if !rec.step.is_zero() {
            let n = match int {
                Ty::I64 => n,
                _ => o.push(int, |dst| Inst::Trunc { dst, dst_ty: int, src_ty: Ty::I64, src: n }),
            };
            let by = match rec.step.konst() {
                Some(1) => n,
                Some(k) => o.imm(int, IntBinOp::Mul, n, k),
                None => {
                    let step = emit(o.f, &mut o.insts, &rec.step, int);
                    o.bin(int, IntBinOp::Mul, n, step)
                }
            };
            let lhs = r;
            r = match start.is_zero() && ty == int {
                true => by,
                false => o.push(ty, |dst| Inst::IntBin { dst, ty: int, op: IntBinOp::Add, lhs, rhs: by }),
            };
        }
        now.push((*v, r));
    }
    let mut insts = o.insts;
    // What this loop takes from loops replaced before it.
    let get = |now: &[(Val, Val)], v: &mut Val| {
        if let Some(&(_, n)) = now.iter().find(|n| n.0 == *v) {
            *v = n;
        }
    };
    insts.iter_mut().for_each(|i| i.remap_uses(|v| get(&now[..first], v)));
    for &b in &l.blocks {
        let b = &mut f.blocks[b.index()];
        b.phis.clear();
        b.insts.clear();
        b.term = Terminator::Trap;
    }
    let h = &mut f.blocks[l.header.index()];
    h.insts = insts;
    h.term = Terminator::Jump(l.exit.1);
    for b in &mut f.blocks {
        b.phis.iter_mut().flat_map(|p| &mut p.args).for_each(|a| get(&now[first..], &mut a.1));
        b.insts.iter_mut().for_each(|i| i.remap_uses(|v| get(&now[first..], v)));
        b.term.remap_uses(|v| get(&now[first..], v));
    }
    for p in &mut f.blocks[l.exit.1.index()].phis {
        p.args.iter_mut().filter(|a| a.0 == l.exit.0).for_each(|a| a.0 = l.header);
    }
    if let Some(g) = l.guard {
        let term = &mut f.blocks[g.index()].term;
        let mut on = BlockId::INVALID;
        term.for_each_succ(|s| on = if s == l.exit.1 { on } else { s });
        *term = Terminator::Jump(on);
        f.blocks[l.exit.1.index()].phis.iter_mut().for_each(|p| p.args.retain(|a| a.0 != g));
    }
}

struct Out<'a> {
    f: &'a mut SsaFn,
    insts: Vec<Inst>,
}

impl Out<'_> {
    fn push(&mut self, ty: Ty, make: impl FnOnce(Val) -> Inst) -> Val {
        let dst = self.f.new_val(ty);
        self.insts.push(make(dst));
        dst
    }

    fn bin(&mut self, ty: Ty, op: IntBinOp, lhs: Val, rhs: Val) -> Val {
        self.push(ty, |dst| Inst::IntBin { dst, ty, op, lhs, rhs })
    }

    fn imm(&mut self, ty: Ty, op: IntBinOp, lhs: Val, imm: u64) -> Val {
        self.push(ty, |dst| Inst::IntBinImm { dst, ty, op, lhs, imm })
    }

    /// The number of set bits of `x` as an `I64`.
    fn count(&mut self, x: Val, from: Ty, target: OptTarget) -> Val {
        use IntBinOp as B;
        // (The instruction is for 32 or 64 bits.)
        let (ty, x) = match from {
            Ty::I8 | Ty::I16 => {
                (Ty::I32, self.push(Ty::I32, |dst| Inst::ZExt { dst, dst_ty: Ty::I32, src_ty: from, src: x }))
            }
            _ => (from, x),
        };
        let n = if matches!(target, OptTarget::Arm64Macos | OptTarget::Arm64Linux) {
            self.push(ty, |dst| Inst::IntUn { dst, ty, op: IntUnOp::Popcnt, src: x })
        } else {
            // Sums of pairs, of fours, of bytes; the product adds up all bytes in its highest one.
            let every = |byte: u64| (byte * 0x0101_0101_0101_0101) & ty.mask_u64();
            let half = self.imm(ty, B::LShr, x, 1);
            let odd = self.imm(ty, B::And, half, every(0x55));
            let pairs = self.bin(ty, B::Sub, x, odd);
            let low = self.imm(ty, B::And, pairs, every(0x33));
            let high = self.imm(ty, B::LShr, pairs, 2);
            let high = self.imm(ty, B::And, high, every(0x33));
            let fours = self.bin(ty, B::Add, low, high);
            let up = self.imm(ty, B::LShr, fours, 4);
            let both = self.bin(ty, B::Add, fours, up);
            let bytes = self.imm(ty, B::And, both, every(0x0F));
            let sum = self.imm(ty, B::Mul, bytes, every(1));
            self.imm(ty, B::LShr, sum, ty.bits() as u64 - 8)
        };
        match ty {
            Ty::I64 => n,
            _ => self.push(Ty::I64, |dst| Inst::ZExt { dst, dst_ty: Ty::I64, src_ty: ty, src: n }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testgen::{Build, Rng, same};

    const TYS: [Ty; 4] = [Ty::I8, Ty::I16, Ty::I32, Ty::I64];

    /// `while x != 0 { x = x op (x - 1); n += k; m -= y; }`, or with the test at the bottom; returns `n`, `m` and `x`.
    /// `square` makes `n` a value that is no fixed step per iteration.
    fn bits(ty: Ty, op: IntBinOp, top: bool, square: bool, k: u64) -> SsaFn {
        let (mut b, p) = Build::new(3, 4);
        let resize = |b: &mut Build, v: Val| match ty {
            Ty::I64 => v,
            _ => b.def(ty, |dst| Inst::Trunc { dst, dst_ty: ty, src_ty: Ty::I64, src: v }),
        };
        let (x0, y) = (resize(&mut b, p[0]), p[1]);
        b.jump(1);
        b.to(1);
        let ph = |b: &mut Build, ty: Ty, v: Val| {
            let dst = b.f.new_val(ty);
            b.f.blocks[1].phis.push(crate::ir::Phi { dst, ty, args: vec![(BlockId(0), v)] });
            dst
        };
        let (x, n, m) = (ph(&mut b, ty, x0), ph(&mut b, Ty::I64, p[2]), ph(&mut b, Ty::I64, p[1]));
        let zero = |x, t: u32, e: u32| Terminator::BrICmpImm {
            ty,
            op: ICmpOp::Eq,
            lhs: x,
            imm: 0,
            then_bb: BlockId(t),
            else_bb: BlockId(e),
        };
        if top {
            b.f.blocks[1].term = zero(x, 3, 2);
            b.to(2);
        }
        let less = b.def(ty, |dst| Inst::IntBinImm { dst, ty, op: IntBinOp::Add, lhs: x, imm: ty.mask_u64() });
        let next = b.def(ty, |dst| Inst::IntBin { dst, ty, op, lhs: less, rhs: x });
        let n1 = if square { b.bin(IntBinOp::Mul, n, n) } else { b.imm(IntBinOp::Add, n, k) };
        let m1 = b.bin(IntBinOp::Sub, m, y);
        let latch = if top { 2 } else { 1 };
        for (i, v) in [next, n1, m1].into_iter().enumerate() {
            b.f.blocks[1].phis[i].args.push((BlockId(latch), v));
        }
        let outs = if top {
            b.jump(1);
            [n, m, x]
        } else {
            b.f.blocks[1].term = zero(next, 3, 1);
            // The old and the new value of counters.
            [n, m1, next]
        };
        b.to(3);
        let last = match ty {
            Ty::I64 => outs[2],
            _ => b.def(Ty::I64, |dst| Inst::ZExt { dst, dst_ty: Ty::I64, src_ty: ty, src: outs[2] }),
        };
        b.ret(&[outs[0], outs[1], last]);
        b.f
    }

    #[test]
    fn loops_over_bits_become_a_count() {
        let mut r = Rng(77);
        for target in [OptTarget::Arm64Macos, OptTarget::X86_64Linux] {
            for (ty, top) in TYS.iter().flat_map(|&t| [(t, true), (t, false)]) {
                for k in [1, 5, u64::MAX] {
                    let f = bits(ty, IntBinOp::And, top, false, k);
                    f.verify().unwrap();
                    let mut g = f.clone();
                    assert_eq!(run(&mut g, target), 1, "{ty:?} {top}");
                    crate::sccp::simplify_cfg(&mut g);
                    g.verify().unwrap();
                    assert_eq!(g.blocks.iter().filter(|b| matches!(b.term, Terminator::BrICmpImm { .. })).count(), 0);
                    for _ in 0..40 {
                        same(&f, &g, r.next()).unwrap_or_else(|e| panic!("{ty:?} top {top} k {k}: {e}"));
                    }
                }
            }
        }
    }

    #[test]
    fn rotated_loops_need_no_test_in_front() {
        let mut r = Rng(78);
        for ty in TYS {
            for k in [1, 5, u64::MAX] {
                let f = bits(ty, IntBinOp::And, true, false, k);
                let mut g = f.clone();
                assert_eq!(crate::rotate::run(&mut g), 1);
                crate::sccp::run(&mut g);
                let mut h = g.clone();
                // Something else comes out past the test than what the loop makes of no bits.
                let param = |n: usize| {
                    let mut params = f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Param { .. }));
                    params.nth(n).and_then(|i| i.dst()).expect("a parameter")
                };
                let exits = h.blocks.iter_mut().filter(|b| matches!(b.term, Terminator::Ret(_)));
                for a in exits.flat_map(|b| &mut b.phis).flat_map(|p| &mut p.args).filter(|a| a.1 == param(2)) {
                    a.1 = param(1);
                }
                // Only entered without a bit.
                let mut e = g.clone();
                for b in &mut e.blocks {
                    match &mut b.term {
                        Terminator::BrICmpImm { op, .. } | Terminator::BrICmp { op, .. }
                            if !b.phis.iter().any(|p| p.ty == ty) =>
                        {
                            *op = op.invert();
                        }
                        _ => {}
                    }
                }
                for (mut g, stays) in [(g, 0), (h, 1), (e, 1)] {
                    let before = g.clone();
                    assert_eq!(run(&mut g, OptTarget::Arm64Macos), 1);
                    crate::sccp::simplify_cfg(&mut g);
                    g.verify().unwrap();
                    let tests = |b: &&crate::ir::Block| {
                        matches!(b.term, Terminator::BrICmpImm { .. } | Terminator::BrICmp { .. })
                    };
                    let left = g.blocks.iter().filter(tests).count();
                    assert!(left <= stays, "{left}\n{}", crate::dump::text(&g));
                    for _ in 0..40 {
                        same(&before, &g, r.next()).unwrap_or_else(|e| panic!("{ty:?} k {k}: {e}"));
                    }
                }
            }
        }
    }

    #[test]
    fn other_loops_stay() {
        for top in [true, false] {
            let or = bits(Ty::I64, IntBinOp::Or, top, false, 1);
            assert_eq!(run(&mut or.clone(), OptTarget::Arm64Macos), 0);
            let square = bits(Ty::I64, IntBinOp::And, top, true, 1);
            assert_eq!(run(&mut square.clone(), OptTarget::Arm64Macos), 0);
            let ptr_bits = bits(Ty::Ptr, IntBinOp::And, top, false, 1);
            assert_eq!(run(&mut ptr_bits.clone(), OptTarget::Arm64Macos), 0);
        }
    }
}
