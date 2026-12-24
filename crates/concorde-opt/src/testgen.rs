//! Random functions for tests: programs with loops of many shapes, cycles with two entries, bounds and overflow checks,
//! switches and unwinding calls, built on stack slots and promoted by `mem2reg`. [`same`] compares two versions of one of them.

use crate::interp::{End, run_with};
use crate::ir::{
    AbiReg, BlockId, CallInfo, CallTarget, GlobalKind, ICmpOp, Inst, IntBinOp, IntUnOp, OvfOp, SlotId, SsaFn,
    Terminator, Ty, Val,
};

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    pub fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }

    pub fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[self.below(xs.len())]
    }

    /// Mostly small numbers, some at the ends of the integer types.
    pub fn number(&mut self) -> u64 {
        let k = self.next() % 9;
        match self.below(6) {
            0 => k.wrapping_neg(),
            1 => self.pick(&[0x7f, 0xff, 0x7fff_ffff, 0xffff_ffff, u64::MAX >> 1]).wrapping_add(k).wrapping_sub(4),
            2 => self.next() % 200,
            _ => k,
        }
    }
}

const CMP: [ICmpOp; 10] = [
    ICmpOp::ULt,
    ICmpOp::ULe,
    ICmpOp::UGt,
    ICmpOp::UGe,
    ICmpOp::Ne,
    ICmpOp::Eq,
    ICmpOp::SLt,
    ICmpOp::SLe,
    ICmpOp::SGt,
    ICmpOp::SGe,
];

struct Gen {
    r: Rng,
    f: SsaFn,
    at: usize,
    vars: Vec<(SlotId, Ty)>,
    /// Where `continue` and `break` go, innermost last.
    loops: Vec<(BlockId, BlockId)>,
    /// Statements left.
    budget: usize,
}

/// The function of number `seed`; it has three `I64` parameters.
pub fn function(seed: u64) -> SsaFn {
    let mut g = Gen {
        r: Rng(seed),
        f: SsaFn::new(0, format!("random {seed}")),
        at: 0,
        vars: Vec::new(),
        loops: Vec::new(),
        budget: 0,
    };
    g.budget = 4 + g.r.below(24);
    g.f.new_block();
    let params: Vec<Val> =
        (0..3).map(|n| g.def(Ty::I64, |dst| Inst::Param { dst, ty: Ty::I64, reg: AbiReg::Gpr(n) })).collect();
    let narrow = g.r.pick(&[Ty::I8, Ty::I16, Ty::I32]);
    for ty in [Ty::I64, Ty::I64, Ty::I64, Ty::I32, Ty::I32, narrow, narrow] {
        let slot = g.f.new_slot(ty.bytes(), ty.bytes(), u32::MAX);
        g.vars.push((slot, ty));
        let p = g.r.pick(&params);
        let v = if g.r.one_in(4) { g.konst(ty) } else { g.cast(p, ty) };
        g.set(g.vars.len() - 1, v);
    }
    g.block();
    let all: Vec<(AbiReg, Ty, Val)> = (0..g.vars.len())
        .map(|i| {
            let v = g.get(i);
            (AbiReg::Gpr(i as u8), Ty::I64, g.cast(v, Ty::I64))
        })
        .collect();
    g.end(Terminator::Ret(all));
    crate::mem2reg::run(&mut g.f);
    crate::sccp::compact_unreachable_blocks(&mut g.f);
    g.f.verify().unwrap();
    g.f
}

impl Gen {
    fn push(&mut self, i: Inst) {
        self.f.blocks[self.at].insts.push(i);
    }

    fn def(&mut self, ty: Ty, make: impl FnOnce(Val) -> Inst) -> Val {
        let v = self.f.new_val(ty);
        self.push(make(v));
        v
    }

    fn end(&mut self, t: Terminator) {
        self.f.blocks[self.at].term = t;
    }

    fn go(&mut self, b: BlockId) {
        self.at = b.index();
    }

    fn get(&mut self, i: usize) -> Val {
        let (slot, ty) = self.vars[i];
        self.def(ty, |dst| Inst::SlotLoad { dst, ty, slot, off: 0 })
    }

    fn set(&mut self, i: usize, val: Val) {
        let (slot, ty) = self.vars[i];
        self.push(Inst::SlotStore { ty, slot, off: 0, val });
    }

    fn konst(&mut self, ty: Ty) -> Val {
        let val = self.r.number() & ty.mask_u64();
        self.def(ty, |dst| Inst::Const { dst, ty, val })
    }

    fn cast(&mut self, src: Val, to: Ty) -> Val {
        let from = self.f.val_ty(src);
        match (from.bits().cmp(&to.bits()), self.r.one_in(2)) {
            (std::cmp::Ordering::Equal, _) => src,
            (std::cmp::Ordering::Greater, _) => self.def(to, |dst| Inst::Trunc { dst, dst_ty: to, src_ty: from, src }),
            (_, true) => self.def(to, |dst| Inst::ZExt { dst, dst_ty: to, src_ty: from, src }),
            (_, false) => self.def(to, |dst| Inst::SExt { dst, dst_ty: to, src_ty: from, src }),
        }
    }

    /// A variable or a constant of type `ty`.
    fn operand(&mut self, ty: Ty) -> Val {
        if self.r.one_in(3) {
            return self.konst(ty);
        }
        let i = self.r.below(self.vars.len());
        let v = self.get(i);
        self.cast(v, ty)
    }

    fn arith(&mut self, ty: Ty) -> Val {
        use IntBinOp::*;
        let lhs = self.operand(ty);
        let op =
            self.r.pick(&[Add, Add, Sub, Sub, Mul, And, And, Or, Xor, Shl, LShr, AShr, UDiv, URem, URem, SDiv, SRem]);
        let bits = ty.bits() as u64;
        let imm = match op {
            Shl | LShr | AShr => self.r.next() % bits,
            UDiv | URem | SDiv | SRem => self.r.number() & (ty.mask_u64() >> 1) | 1,
            And => self.r.pick(&[1, 3, 7, 15, 63, 0xff, !7]),
            _ => self.r.number(),
        } & ty.mask_u64();
        let plain = matches!(op, Add | Sub | Mul | And | Or | Xor);
        if plain && self.r.one_in(2) {
            let rhs = self.operand(ty);
            return self.def(ty, |dst| Inst::IntBin { dst, ty, op, lhs, rhs });
        }
        self.def(ty, |dst| Inst::IntBinImm { dst, ty, op, lhs, imm })
    }

    /// `cond ? x : 0`, or the other way round, as a mask: `x & -(cond as ty)`.
    fn masked(&mut self, x: Val, cond: Val, ty: Ty, holds: bool) -> Val {
        let wide = |g: &mut Gen| match ty {
            Ty::I8 => cond,
            _ => g.def(ty, |dst| Inst::ZExt { dst, dst_ty: ty, src_ty: Ty::I8, src: cond }),
        };
        let m = match (holds, self.r.one_in(2)) {
            (false, true) => {
                let lhs = wide(self);
                self.def(ty, |dst| Inst::IntBinImm { dst, ty, op: IntBinOp::Sub, lhs, imm: 1 })
            }
            _ => {
                let src = wide(self);
                let m = self.def(ty, |dst| Inst::IntUn { dst, ty, op: IntUnOp::Neg, src });
                if holds { m } else { self.def(ty, |dst| Inst::IntUn { dst, ty, op: IntUnOp::Not, src: m }) }
            }
        };
        let (lhs, rhs) = if self.r.one_in(2) { (x, m) } else { (m, x) };
        self.def(ty, |dst| Inst::IntBin { dst, ty, op: IntBinOp::And, lhs, rhs })
    }

    /// `cond ? x : y` in one of its spellings.
    fn choice(&mut self, ty: Ty) -> Val {
        let (cond, x, y) = (self.cond(1), self.operand(ty), self.operand(ty));
        match self.r.below(5) {
            0 => self.masked(x, cond, ty, true),
            1 => {
                let d = self.def(ty, |dst| Inst::IntBin { dst, ty, op: IntBinOp::Xor, lhs: x, rhs: y });
                let d = self.masked(d, cond, ty, true);
                self.def(ty, |dst| Inst::IntBin { dst, ty, op: IntBinOp::Xor, lhs: d, rhs: y })
            }
            2 => {
                let (a, b) = (self.masked(x, cond, ty, true), self.masked(y, cond, ty, false));
                self.def(ty, |dst| Inst::IntBin { dst, ty, op: IntBinOp::Or, lhs: a, rhs: b })
            }
            3 => {
                // `s != 0 ? x : 0` with `s = cond ? x : 0`: the niche of an `Option` that is taken apart again.
                let s = self.masked(x, cond, ty, true);
                let some = self.def(Ty::I8, |dst| Inst::ICmpImm { dst, ty, op: ICmpOp::Ne, lhs: s, imm: 0 });
                let zero = self.def(ty, |dst| Inst::Const { dst, ty, val: 0 });
                // Now and then another value, which makes it something else.
                let tval = if self.r.one_in(4) { y } else { x };
                self.def(ty, |dst| Inst::Select { dst, ty, cond: some, tval, fval: zero })
            }
            _ => self.def(ty, |dst| Inst::Select { dst, ty, cond, tval: x, fval: y }),
        }
    }

    /// One value compared with two constants.
    fn two_sided(&mut self) -> (Ty, Val, [(ICmpOp, u64); 2]) {
        let ty = self.r.pick(&[Ty::I64, Ty::I32, Ty::I8]);
        let x = self.operand(ty);
        let near = self.r.number();
        let mut test = || (self.r.pick(&CMP), near.wrapping_add(self.r.next() % 9) & ty.mask_u64());
        let tests = [test(), test()];
        (ty, x, tests)
    }

    /// A flag that is 0 or 1.
    fn cond(&mut self, depth: usize) -> Val {
        if depth > 0 && self.r.one_in(6) {
            let (ty, lhs, tests) = self.two_sided();
            let [a, b] = tests.map(|(op, imm)| self.def(Ty::I8, |dst| Inst::ICmpImm { dst, ty, op, lhs, imm }));
            let ty = Ty::I8;
            return match self.r.below(4) {
                0 => {
                    let fval = self.def(ty, |dst| Inst::Const { dst, ty, val: 0 });
                    self.def(ty, |dst| Inst::Select { dst, ty, cond: a, tval: b, fval })
                }
                1 => {
                    let tval = self.def(ty, |dst| Inst::Const { dst, ty, val: 1 });
                    self.def(ty, |dst| Inst::Select { dst, ty, cond: a, tval, fval: b })
                }
                2 => self.def(ty, |dst| Inst::IntBin { dst, ty, op: IntBinOp::And, lhs: a, rhs: b }),
                _ => self.def(ty, |dst| Inst::IntBin { dst, ty, op: IntBinOp::Or, lhs: a, rhs: b }),
            };
        }
        if depth > 0 && self.r.one_in(4) {
            let (lhs, op) = (self.cond(depth - 1), self.r.pick(&[IntBinOp::And, IntBinOp::Or, IntBinOp::Xor]));
            if op == IntBinOp::Xor {
                return self.def(Ty::I8, |dst| Inst::IntBinImm { dst, ty: Ty::I8, op, lhs, imm: 1 });
            }
            let rhs = self.cond(depth - 1);
            return self.def(Ty::I8, |dst| Inst::IntBin { dst, ty: Ty::I8, op, lhs, rhs });
        }
        let ty = self.r.pick(&[Ty::I64, Ty::I64, Ty::I32, Ty::I8]);
        let (lhs, op) = (self.operand(ty), self.r.pick(&CMP));
        if self.r.one_in(3) {
            let imm = self.r.number() & ty.mask_u64();
            return self.def(Ty::I8, |dst| Inst::ICmpImm { dst, ty, op, lhs, imm });
        }
        let rhs = self.operand(ty);
        self.def(Ty::I8, |dst| Inst::ICmp { dst, ty, op, lhs, rhs })
    }

    fn branch(&mut self, then_bb: BlockId, else_bb: BlockId) {
        if self.r.one_in(4) {
            // Two tests of one value with a common target.
            let (ty, lhs, tests) = self.two_sided();
            let mid = self.f.new_block();
            let common = self.r.pick(&[then_bb, else_bb]);
            let other = if common == then_bb { else_bb } else { then_bb };
            for (i, (op, imm)) in tests.into_iter().enumerate() {
                let on = if i == 0 { mid } else { other };
                let (then_bb, else_bb) = if self.r.one_in(2) { (on, common) } else { (common, on) };
                self.end(Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb });
                self.go(mid);
                if i == 0 && self.r.one_in(3) {
                    let j = self.r.below(self.vars.len());
                    let v = self.operand(self.vars[j].1);
                    self.set(j, v);
                }
            }
            return;
        }
        if self.r.one_in(6) {
            // Whether there is a value, as an iterator's `next` asks it.
            let (ty, holds) = (self.r.pick(&[Ty::I64, Ty::I32]), self.r.one_in(2));
            let (x, cond, op) = (self.operand(ty), self.cond(1), self.r.pick(&[ICmpOp::Eq, ICmpOp::Ne]));
            let lhs = self.masked(x, cond, ty, holds);
            return self.end(Terminator::BrICmpImm { ty, op, lhs, imm: 0, then_bb, else_bb });
        }
        let ty = self.r.pick(&[Ty::I64, Ty::I32]);
        let t = match self.r.below(3) {
            0 => Terminator::BrIf { cond: self.cond(2), then_bb, else_bb },
            1 => Terminator::BrICmp {
                ty,
                op: self.r.pick(&CMP),
                lhs: self.operand(ty),
                rhs: self.operand(ty),
                then_bb,
                else_bb,
            },
            _ => {
                let (lhs, op, imm) = (self.operand(ty), self.r.pick(&CMP), self.r.number() & ty.mask_u64());
                Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb }
            }
        };
        self.end(t);
    }

    /// Goes on in a new block where `cond` holds, and panics elsewhere.
    fn check(&mut self, cond: Val, holds: bool) {
        let (ok, bad) = (self.f.new_block(), self.f.new_block());
        let (then_bb, else_bb) = if holds { (ok, bad) } else { (bad, ok) };
        self.end(Terminator::BrIf { cond, then_bb, else_bb });
        self.go(bad);
        self.call(1000 + bad.0, false);
        self.end(Terminator::Unreachable);
        self.go(ok);
    }

    fn call(&mut self, target: u32, unwinds: bool) {
        let i = self.r.below(self.vars.len());
        let (arg, ret) = (self.get(i), self.f.new_val(Ty::I64));
        let ty = self.vars[i].1;
        let pad = unwinds.then(|| self.f.new_block());
        self.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(target),
            args: vec![(AbiReg::Gpr(0), ty, arg)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, ret)],
            lpad: pad,
            lpad_catch: true,
        })));
        let next = self.f.new_block();
        let j = self.r.below(self.vars.len());
        if let Some(pad) = pad {
            // The pad goes on in the same place, with another value.
            self.end(Terminator::Jump(next));
            self.go(pad);
            let k = self.konst(self.vars[j].1);
            self.set(j, k);
            self.end(Terminator::Jump(next));
        } else {
            let v = self.cast(ret, self.vars[j].1);
            self.set(j, v);
            self.end(Terminator::Jump(next));
        }
        self.go(next);
    }

    /// `x[i]` with a bounds check against a variable.
    fn index(&mut self) {
        let (i, n) = (self.operand(Ty::I64), self.operand(Ty::I64));
        let ok = self.def(Ty::I8, |dst| Inst::ICmp { dst, ty: Ty::I64, op: ICmpOp::ULt, lhs: i, rhs: n });
        self.check(ok, true);
        let kind = GlobalKind::Data(self.at as u32);
        let base = self.def(Ty::Ptr, |dst| Inst::GlobalAddr { dst, kind });
        let ptr = self.def(Ty::Ptr, |dst| Inst::PtrIdx { dst, base, idx: i, scale: 2 });
        if self.r.one_in(2) {
            let val = self.operand(Ty::I32);
            self.push(Inst::Store { ty: Ty::I32, ptr, off: 0, val });
        } else {
            let v = self.def(Ty::I32, |dst| Inst::Load { dst, ty: Ty::I32, ptr, off: 0 });
            let j = self.r.below(self.vars.len());
            let v = self.cast(v, self.vars[j].1);
            self.set(j, v);
        }
    }

    /// Arithmetic with an overflow check.
    fn checked(&mut self) {
        let j = self.r.below(self.vars.len());
        let ty = self.vars[j].1;
        let (lhs, rhs) = (self.operand(ty), self.operand(ty));
        let op = self.r.pick(&[
            OvfOp::AddU,
            OvfOp::AddU,
            OvfOp::SubU,
            OvfOp::SubU,
            OvfOp::AddS,
            OvfOp::SubS,
            OvfOp::MulU,
            OvfOp::MulS,
        ]);
        let (dst_val, dst_ovf) = (self.f.new_val(ty), self.f.new_val(Ty::I8));
        self.push(Inst::IntOvf { dst_val, dst_ovf, ty, op, lhs, rhs });
        if self.r.one_in(5) {
            // The flag as a number.
            let v = self.cast(dst_ovf, ty);
            self.set(j, v);
            return;
        }
        self.check(dst_ovf, false);
        self.set(j, dst_val);
    }

    /// A loop over one variable: tested at the top or at the bottom, up or down, by one or more.
    fn counted(&mut self) {
        let j = self.r.below(self.vars.len());
        let ty = self.vars[j].1;
        if self.r.one_in(2) {
            let v = self.konst(ty);
            self.set(j, v);
        }
        let limit = if self.r.one_in(2) { self.konst(ty) } else { self.operand(ty) };
        let step = self.r.pick(&[1u64, 1, 1, 2, 3, 4, 8]);
        let down = self.r.one_in(4);
        let op = if self.r.one_in(6) {
            self.r.pick(&CMP)
        } else if down {
            self.r.pick(&[ICmpOp::UGt, ICmpOp::UGt, ICmpOp::UGe, ICmpOp::Ne, ICmpOp::SGt, ICmpOp::SGe])
        } else {
            self.r.pick(&[ICmpOp::ULt, ICmpOp::ULt, ICmpOp::ULe, ICmpOp::Ne, ICmpOp::SLt, ICmpOp::SLe])
        };
        let (head, body, latch, exit) =
            (self.f.new_block(), self.f.new_block(), self.f.new_block(), self.f.new_block());
        let top = self.r.one_in(2);
        self.end(Terminator::Jump(if top { head } else { body }));
        self.go(head);
        let lhs = self.get(j);
        self.end(Terminator::BrICmp { ty, op, lhs, rhs: limit, then_bb: body, else_bb: exit });
        self.go(body);
        self.loops.push((latch, exit));
        self.block();
        self.loops.pop();
        self.end(Terminator::Jump(latch));
        self.go(latch);
        let lhs = self.get(j);
        let op = if down { IntBinOp::Sub } else { IntBinOp::Add };
        let v = self.def(ty, |dst| Inst::IntBinImm { dst, ty, op, lhs, imm: step });
        self.set(j, v);
        self.end(Terminator::Jump(head));
        self.go(exit);
    }

    /// A cycle of two blocks that is entered at either of them, as an `await` in a loop makes it. It goes round up to a
    /// few times, in half of the cases for one reason only.
    fn cycle(&mut self) {
        let (a, b, on, next) = (self.f.new_block(), self.f.new_block(), self.f.new_block(), self.f.new_block());
        let (ty, slot) = (Ty::I64, self.f.new_slot(8, 8, u32::MAX));
        let val = self.r.next() % 6;
        let val = self.def(ty, |dst| Inst::Const { dst, ty, val });
        self.push(Inst::SlotStore { ty, slot, off: 0, val });
        self.branch(a, b);
        self.go(a);
        self.block();
        self.branch(b, next);
        self.go(b);
        self.block();
        if self.r.one_in(2) {
            self.end(Terminator::Jump(on));
        } else {
            self.branch(on, next);
        }
        self.go(on);
        let lhs = self.def(ty, |dst| Inst::SlotLoad { dst, ty, slot, off: 0 });
        let val = self.def(ty, |dst| Inst::IntBinImm { dst, ty, op: IntBinOp::Sub, lhs, imm: 1 });
        self.push(Inst::SlotStore { ty, slot, off: 0, val });
        self.end(Terminator::BrICmpImm { ty, op: ICmpOp::Ne, lhs, imm: 0, then_bb: a, else_bb: next });
        self.go(next);
    }

    fn block(&mut self) {
        for _ in 0..1 + self.r.below(4) {
            if self.budget == 0 {
                return;
            }
            self.budget -= 1;
            self.statement();
        }
    }

    fn statement(&mut self) {
        match self.r.below(17) {
            0..=3 => {
                let j = self.r.below(self.vars.len());
                let v = self.arith(self.vars[j].1);
                self.set(j, v);
            }
            4 => {
                let j = self.r.below(self.vars.len());
                let v = self.choice(self.vars[j].1);
                self.set(j, v);
            }
            5 | 6 => self.index(),
            7 => self.checked(),
            8 | 9 => self.counted(),
            10 | 11 => {
                let (a, b, next) = (self.f.new_block(), self.f.new_block(), self.f.new_block());
                self.branch(a, b);
                for x in [a, b] {
                    self.go(x);
                    self.block();
                    self.end(Terminator::Jump(next));
                }
                self.go(next);
            }
            12 => {
                let (then_bb, else_bb) = (self.f.new_block(), self.f.new_block());
                self.branch(then_bb, else_bb);
                self.go(then_bb);
                let to = match self.loops.last() {
                    Some(&(latch, exit)) => self.r.pick(&[latch, exit]),
                    None => else_bb,
                };
                self.block();
                self.end(Terminator::Jump(to));
                self.go(else_bb);
            }
            13 => {
                let val = self.operand(Ty::I32);
                let val =
                    self.def(Ty::I32, |dst| Inst::IntBinImm { dst, ty: Ty::I32, op: IntBinOp::And, lhs: val, imm: 7 });
                let (default, next) = (self.f.new_block(), self.f.new_block());
                let arms: Vec<BlockId> = (0..1 + self.r.below(4)).map(|_| self.f.new_block()).collect();
                let mut cases: Vec<(u64, BlockId)> = Vec::new();
                for k in 0..8 {
                    if !self.r.one_in(3) {
                        cases.push((k, self.r.pick(&arms)));
                    }
                }
                self.end(Terminator::Switch { val, ty: Ty::I32, default, cases });
                for b in arms.into_iter().chain([default]) {
                    self.go(b);
                    self.block();
                    self.end(Terminator::Jump(next));
                }
                self.go(next);
            }
            14 => self.cycle(),
            _ => {
                let unwinds = self.r.one_in(2);
                self.call(self.at as u32, unwinds);
            }
        }
    }
}

/// Additions that say they stay inside of an object: `PtrIdx`, and those of type `Ptr`. A pass that makes new ones for
/// anything else breaks tests for null.
pub fn object_steps(f: &SsaFn) -> usize {
    let step = |i: &&Inst| match **i {
        Inst::PtrIdx { .. } | Inst::MAdd { ty: Ty::Ptr, .. } => true,
        Inst::IntBin { ty, op, .. } | Inst::IntBinImm { ty, op, .. } => ty == Ty::Ptr && op == IntBinOp::Add,
        _ => false,
    };
    f.blocks.iter().flat_map(|b| &b.insts).filter(step).count()
}

/// Runs both functions with many arguments; what they do must be the same, as far as both run.
pub fn same(a: &SsaFn, b: &SsaFn, seed: u64) -> Result<(), String> {
    let mut r = Rng(seed);
    for _ in 0..12 {
        let args = [r.number(), r.number(), r.number()];
        let (x, y) = (run_with(a, &args, 1500, |_, _| {}), run_with(b, &args, 1500, |_, _| {}));
        let n = x.events.len().min(y.events.len());
        let cut = x.end == End::Limit || y.end == End::Limit;
        if x.events[..n] != y.events[..n] || (!cut && x != y) {
            return Err(format!("{} with {args:?}:\n{x:?}\n{y:?}", a.name));
        }
    }
    Ok(())
}

/// Builds a small function by hand, for tests of single cases.
pub struct Build {
    pub f: SsaFn,
    at: usize,
}

impl Build {
    /// A function with `params` `I64` parameters and `blocks` blocks; instructions go into block 0 until [`Build::to`].
    pub fn new(params: u8, blocks: usize) -> (Build, Vec<Val>) {
        let mut b = Build { f: SsaFn::new(0, "test".into()), at: 0 };
        for _ in 0..blocks {
            b.f.new_block();
        }
        let ps = (0..params).map(|n| b.def(Ty::I64, |dst| Inst::Param { dst, ty: Ty::I64, reg: AbiReg::Gpr(n) }));
        let ps = ps.collect();
        (b, ps)
    }

    pub fn to(&mut self, b: u32) {
        self.at = b as usize;
    }

    pub fn def(&mut self, ty: Ty, make: impl FnOnce(Val) -> Inst) -> Val {
        let v = self.f.new_val(ty);
        self.f.blocks[self.at].insts.push(make(v));
        v
    }

    pub fn push(&mut self, i: Inst) {
        self.f.blocks[self.at].insts.push(i);
    }

    pub fn konst(&mut self, val: u64) -> Val {
        self.def(Ty::I64, |dst| Inst::Const { dst, ty: Ty::I64, val })
    }

    pub fn imm(&mut self, op: IntBinOp, lhs: Val, imm: u64) -> Val {
        self.def(Ty::I64, |dst| Inst::IntBinImm { dst, ty: Ty::I64, op, lhs, imm })
    }

    pub fn bin(&mut self, op: IntBinOp, lhs: Val, rhs: Val) -> Val {
        self.def(Ty::I64, |dst| Inst::IntBin { dst, ty: Ty::I64, op, lhs, rhs })
    }

    /// A phi whose arguments may still be unknown; see [`Build::arg`].
    pub fn phi(&mut self, args: &[(u32, Val)]) -> Val {
        let dst = self.f.new_val(Ty::I64);
        let args = args.iter().map(|&(b, v)| (BlockId(b), v)).collect();
        self.f.blocks[self.at].phis.push(crate::ir::Phi { dst, ty: Ty::I64, args });
        dst
    }

    pub fn arg(&mut self, phi: Val, from: u32, v: Val) {
        let mut phis = self.f.blocks.iter_mut().flat_map(|b| &mut b.phis);
        phis.find(|p| p.dst == phi).expect("a phi").args.push((BlockId(from), v));
    }

    pub fn br(&mut self, op: ICmpOp, lhs: Val, rhs: Val, yes: u32, no: u32) {
        let (then_bb, else_bb) = (BlockId(yes), BlockId(no));
        self.f.blocks[self.at].term = Terminator::BrICmp { ty: Ty::I64, op, lhs, rhs, then_bb, else_bb };
    }

    pub fn br_imm(&mut self, op: ICmpOp, lhs: Val, imm: u64, yes: u32, no: u32) {
        let (then_bb, else_bb) = (BlockId(yes), BlockId(no));
        self.f.blocks[self.at].term = Terminator::BrICmpImm { ty: Ty::I64, op, lhs, imm, then_bb, else_bb };
    }

    pub fn jump(&mut self, b: u32) {
        self.f.blocks[self.at].term = Terminator::Jump(BlockId(b));
    }

    pub fn ret(&mut self, vs: &[Val]) {
        let vs = vs.iter().enumerate().map(|(i, &v)| (AbiReg::Gpr(i as u8), self.f.val_ty(v), v)).collect();
        self.f.blocks[self.at].term = Terminator::Ret(vs);
    }
}

/// Loops that double a number, once and then up to `n` times, each one the exit of the one before it. All but the first
/// have another way in. `op` compares the counter with the number.
pub fn loops_in_a_row(loops: u32, op: ICmpOp) -> SsaFn {
    let (mut b, ps) = Build::new(3, loops as usize + 2);
    let (n, zero) = (b.imm(IntBinOp::And, ps[0], 31), b.konst(0));
    let n = b.imm(IntBinOp::Add, n, 1);
    b.br_imm(ICmpOp::ULt, ps[1], 5, 1, 2);
    let mut x = ps[2];
    for l in 1..=loops {
        b.to(l);
        let mut ways = vec![(l - 1, zero)];
        let mut from = vec![(l - 1, x)];
        if l == 2 {
            ways = vec![(0, zero), (1, zero)];
            from = vec![(0, ps[2]), (1, x)];
        }
        let (i, v) = (b.phi(&ways), b.phi(&from));
        x = b.bin(IntBinOp::Add, v, v);
        let j = b.imm(IntBinOp::Add, i, 1);
        b.arg(i, l, j);
        b.arg(v, l, x);
        b.br(op, j, n, l, l + 1);
    }
    b.to(loops + 1);
    b.ret(&[x]);
    assert_eq!(b.f.verify(), Ok(()));
    b.f
}
