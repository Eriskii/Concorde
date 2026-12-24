//! Loops that count by clearing one bit after another.
//!
//!     while x != 0 { x &= x - 1; n += k; }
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
            found.extend(bits_loop(f, &dom, &forest, &defs, l));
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
    /// Values used behind the loop; `None` is the bits themselves, of which none is left.
    outs: Vec<(Val, Option<Rec>)>,
}

fn bits_loop(f: &SsaFn, dom: &DomTree, forest: &LoopForest, defs: &Defs, l: usize) -> Option<BitsLoop> {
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
        let (start, next) = match p.args[..] {
            [(a, next), (b, start)] | [(b, start), (a, next)] if a == latch && b != latch => (start, next),
            _ => return None,
        };
        if p.ty.is_scalar_gpr() && clears_lowest(f, defs, p.dst, next) {
            bits = Some((p.dst, next, start, p.ty));
        }
    }
    let (x, next, start, ty) = bits?;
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
    Some(BitsLoop { header: lp.header, blocks: lp.blocks.clone(), exit, x: start, ty, once, outs })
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
    let n = if l.once {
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
        let mut r = emit(o.f, &mut o.insts, &rec.start, ty);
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
            let start = r;
            r = o.push(ty, |dst| Inst::IntBin { dst, ty: int, op: IntBinOp::Add, lhs: start, rhs: by });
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
            let every = |byte: u64| byte * 0x0101_0101_0101_0101 & ty.mask_u64();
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
    fn other_loops_stay() {
        for top in [true, false] {
            let or = bits(Ty::I64, IntBinOp::Or, top, false, 1);
            assert_eq!(run(&mut or.clone(), OptTarget::Arm64Macos), 0);
            let square = bits(Ty::I64, IntBinOp::And, top, true, 1);
            assert_eq!(run(&mut square.clone(), OptTarget::Arm64Macos), 0);
        }
    }
}
