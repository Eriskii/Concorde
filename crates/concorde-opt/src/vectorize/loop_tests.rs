//! Random loops, vectorized and compared with themselves before: same memory, no access outside what the loop itself
//! touches.

use std::collections::BTreeMap;

use super::interp::{End, Mem, PAGE, Region, run};
use super::vectorize_loops;
use crate::OptTarget;
use crate::ir::*;

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 16
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    pub fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }

    pub fn pick<T: Copy>(&mut self, l: &[T]) -> T {
        l[self.below(l.len() as u64) as usize]
    }
}

/// How the loop uses one of its pointers: element `i * step + off` for a few `off`.
#[derive(Clone, Debug)]
pub struct Array {
    pub ty: Ty,
    pub step: i64,
    pub lo: i64,
    pub hi: i64,
    pub written: bool,
}

/// A function `(p0, p1, p2, p3, n, m, out, x)` with one loop over `n` iterations, some of which also ends on
/// iteration `m`. Results go to `out`.
pub struct Case {
    pub f: SsaFn,
    pub arrays: Vec<Array>,
}

struct Builder {
    f: SsaFn,
    cur: BlockId,
}

impl Builder {
    fn block(&mut self) -> BlockId {
        self.f.blocks.push(Block::empty());
        BlockId(self.f.blocks.len() as u32 - 1)
    }

    fn out(&mut self, i: Inst) {
        self.f.blocks[self.cur.index()].insts.push(i);
    }

    fn push(&mut self, ty: Ty, make: impl FnOnce(Val) -> Inst) -> Val {
        let dst = self.f.new_val(ty);
        self.out(make(dst));
        dst
    }

    fn konst(&mut self, ty: Ty, val: u64) -> Val {
        self.push(ty, |dst| Inst::Const { dst, ty, val: val & ty.mask_u64() })
    }

    fn end(&mut self, t: Terminator, next: BlockId) {
        self.f.blocks[self.cur.index()].term = t;
        self.cur = next;
    }

    fn phi(&mut self, b: BlockId, ty: Ty, args: Vec<(BlockId, Val)>) -> Val {
        let dst = self.f.new_val(ty);
        self.f.blocks[b.index()].phis.push(Phi { dst, ty, args });
        dst
    }
}

const INTS: [Ty; 4] = [Ty::I8, Ty::I16, Ty::I32, Ty::I64];
const ICMPS: [ICmpOp; 10] = [
    ICmpOp::Eq,
    ICmpOp::Ne,
    ICmpOp::ULt,
    ICmpOp::ULe,
    ICmpOp::UGt,
    ICmpOp::UGe,
    ICmpOp::SLt,
    ICmpOp::SLe,
    ICmpOp::SGt,
    ICmpOp::SGe,
];
const FCMPS: [FCmpOp; 6] = [FCmpOp::Eq, FCmpOp::Ne, FCmpOp::Lt, FCmpOp::Le, FCmpOp::Gt, FCmpOp::Ge];

/// Values that a body may use.
type Pool = Vec<Val>;

struct Body<'a> {
    b: &'a mut Builder,
    r: &'a mut Rng,
    arrays: Vec<Array>,
    /// Address of element 0 of each array on this iteration.
    at: Vec<Val>,
    main: Ty,
}

impl Body<'_> {
    fn get(&mut self, pool: &Pool, ty: Ty) -> Val {
        let l: Vec<Val> = pool.iter().copied().filter(|v| self.b.f.val_ty(*v) == ty).collect();
        if l.is_empty() || self.r.one_in(6) {
            let k = match ty {
                Ty::F32 => (self.r.below(9) as f32 - 4.0).to_bits() as u64,
                Ty::F64 => (self.r.below(9) as f64 / 2.0).to_bits(),
                _ => match self.r.below(4) {
                    0 => self.r.next(),
                    1 => u64::MAX,
                    _ => self.r.below(9),
                },
            };
            return self.b.konst(ty, k);
        }
        // Prefer recent ones, so that expressions grow deep.
        let i = l.len() - 1 - (self.r.below(l.len() as u64).min(self.r.below(l.len() as u64)) as usize);
        l[i]
    }

    fn place(&mut self, a: usize) -> i64 {
        let off = if self.r.one_in(2) { 0 } else { self.r.below(4) as i64 - 1 };
        self.arrays[a].lo = self.arrays[a].lo.min(off);
        self.arrays[a].hi = self.arrays[a].hi.max(off);
        off
    }

    fn load(&mut self, pool: &mut Pool) {
        let a = self.r.below(self.arrays.len() as u64) as usize;
        let ty = self.arrays[a].ty;
        let off = self.place(a) * ty.bytes() as i64;
        let ptr = self.at[a];
        pool.push(self.b.push(ty, |dst| Inst::Load { dst, ty, ptr, off: off as i32 }));
    }

    fn store(&mut self, pool: &Pool) {
        let l: Vec<usize> = (0..self.arrays.len()).filter(|&a| self.arrays[a].step.abs() == 1).collect();
        if l.is_empty() {
            return;
        }
        let a = self.r.pick(&l);
        let ty = self.arrays[a].ty;
        let off = (self.place(a) * ty.bytes() as i64) as i32;
        let (val, ptr) = (self.get(pool, ty), self.at[a]);
        self.arrays[a].written = true;
        self.b.out(Inst::Store { ty, ptr, off, val });
    }

    /// `if a[i + k] is something rare { a[i + k] = .. }`
    fn update(&mut self, pool: &mut Pool) {
        let l: Vec<usize> = (0..self.arrays.len()).filter(|&a| self.arrays[a].step.abs() == 1).collect();
        if l.is_empty() {
            return self.load(pool);
        }
        let a = self.r.pick(&l);
        let ty = self.arrays[a].ty;
        let (off, ptr) = ((self.place(a) * ty.bytes() as i64) as i32, self.at[a]);
        let old = self.b.push(ty, |dst| Inst::Load { dst, ty, ptr, off });
        pool.push(old);
        let cond = if ty.is_float() {
            let rhs = self.b.konst(ty, if ty == Ty::F32 { 7.5f32.to_bits() as u64 } else { 7.5f64.to_bits() });
            self.b.push(Ty::I8, |dst| Inst::FCmp { dst, ty, op: FCmpOp::Gt, lhs: old, rhs })
        } else {
            self.b.push(Ty::I8, |dst| Inst::ICmpImm { dst, ty, op: ICmpOp::Eq, lhs: old, imm: ty.mask_u64() })
        };
        let val = self.get(pool, ty);
        self.arrays[a].written = true;
        let (then, join) = (self.b.block(), self.b.block());
        self.b.end(Terminator::BrIf { cond, then_bb: then, else_bb: join }, then);
        self.b.out(Inst::Store { ty, ptr, off, val });
        self.b.end(Terminator::Jump(join), join);
    }

    /// Stores all (or now and then not all) fields of a struct, computed alike or not, with other accesses in between.
    fn store_struct(&mut self, pool: &mut Pool) {
        let l: Vec<usize> = (0..self.arrays.len()).filter(|&a| self.arrays[a].step >= 2).collect();
        if l.is_empty() {
            return self.store(pool);
        }
        let a = self.r.pick(&l);
        let (ty, n) = (self.arrays[a].ty, self.arrays[a].step);
        let from = self.r.pick(&l);
        let first = if self.r.one_in(2) { 0 } else { self.r.below(3) as i64 - 1 };
        let (like, k) = (self.r.one_in(2), self.get(pool, ty));
        let mut order: Vec<i64> = (0..n).collect();
        if self.r.one_in(3) {
            order.reverse();
        }
        let ptr = self.at[a];
        let mut vals = Vec::new();
        for &j in &order {
            let val = if like && (self.arrays[from].ty, self.arrays[from].step) == (ty, n) {
                self.arrays[from].hi = self.arrays[from].hi.max(j);
                let (ptr, off) = (self.at[from], (j * ty.bytes() as i64) as i32);
                let x = self.b.push(ty, |dst| Inst::Load { dst, ty, ptr, off });
                let c = self.b.konst(ty, if ty.is_float() { 0 } else { j as u64 * 3 + 1 });
                if ty.is_float() {
                    let y = self.b.push(ty, |dst| Inst::FltBin { dst, ty, op: FltBinOp::FMul, lhs: x, rhs: k });
                    self.b.push(ty, |dst| Inst::FltBin { dst, ty, op: FltBinOp::FAdd, lhs: y, rhs: c })
                } else {
                    let (lhs, rhs) = if j & 1 == 0 { (x, k) } else { (k, x) };
                    let y = self.b.push(ty, |dst| Inst::IntBin { dst, ty, op: IntBinOp::Mul, lhs, rhs });
                    self.b.push(ty, |dst| Inst::IntBin { dst, ty, op: IntBinOp::Xor, lhs: y, rhs: c })
                }
            } else {
                if self.r.one_in(3) {
                    self.load(pool);
                }
                self.get(pool, ty)
            };
            vals.push(val);
        }
        let at_once = self.r.one_in(2);
        for (&j, &val) in order.iter().zip(&vals) {
            if self.r.one_in(40) {
                continue;
            }
            if !at_once && self.r.one_in(4) {
                self.load(pool);
            }
            let at = first + j;
            self.arrays[a].lo = self.arrays[a].lo.min(at);
            self.arrays[a].hi = self.arrays[a].hi.max(at);
            self.b.out(Inst::Store { ty, ptr, off: (at * ty.bytes() as i64) as i32, val });
        }
        self.arrays[a].written = true;
    }

    fn cond(&mut self, pool: &Pool) -> Val {
        let ty = if self.r.one_in(3) { self.r.pick(&INTS) } else { self.main };
        if ty.is_float() {
            let (lhs, rhs, op) = (self.get(pool, ty), self.get(pool, ty), self.r.pick(&FCMPS));
            return self.b.push(Ty::I8, |dst| Inst::FCmp { dst, ty, op, lhs, rhs });
        }
        let (lhs, op) = (self.get(pool, ty), self.r.pick(&ICMPS));
        if self.r.one_in(2) {
            let imm = self.r.below(200) & ty.mask_u64();
            return self.b.push(Ty::I8, |dst| Inst::ICmpImm { dst, ty, op, lhs, imm });
        }
        let rhs = self.get(pool, ty);
        self.b.push(Ty::I8, |dst| Inst::ICmp { dst, ty, op, lhs, rhs })
    }

    fn step(&mut self, pool: &mut Pool) {
        let ty = if self.r.one_in(4) {
            self.r.pick(&[Ty::I8, Ty::I16, Ty::I32, Ty::I64, Ty::F32, Ty::F64])
        } else {
            self.main
        };
        let v = match self.r.below(12) {
            0..=4 if ty.is_float() => {
                let op = self.r.pick(&[FltBinOp::FAdd, FltBinOp::FSub, FltBinOp::FMul, FltBinOp::FDiv]);
                let (lhs, rhs) = (self.get(pool, ty), self.get(pool, ty));
                self.b.push(ty, |dst| Inst::FltBin { dst, ty, op, lhs, rhs })
            }
            0..=3 => {
                use IntBinOp::*;
                let op = self.r.pick(&[Add, Sub, And, Or, Xor, Add, Sub, Mul, Shl, LShr, AShr]);
                let (lhs, rhs) = (self.get(pool, ty), self.get(pool, ty));
                self.b.push(ty, |dst| Inst::IntBin { dst, ty, op, lhs, rhs })
            }
            4 if self.r.one_in(2) => {
                // Rarely by 1; not by -1, which overflows.
                let op = self.r.pick(&[IntBinOp::UDiv, IntBinOp::SDiv, IntBinOp::URem, IntBinOp::SRem]);
                let d =
                    self.r.pick(&[1, 2, 3, 7, 10, 64, 100, 255, 641, 1000, 3u64.wrapping_neg(), 10u64.wrapping_neg()]);
                let d = d & ty.mask_u64();
                let (lhs, imm) = (self.get(pool, ty), if d == ty.mask_u64() || d == 0 { 5 } else { d });
                self.b.push(ty, |dst| Inst::IntBinImm { dst, ty, op, lhs, imm })
            }
            4 => {
                use IntBinOp::*;
                let op = self.r.pick(&[Add, Mul, Mul, And, Shl, LShr, AShr, Ror, Xor]);
                let imm = match op {
                    Shl | LShr | AShr | Ror => self.r.below(ty.bits() as u64),
                    _ => self.r.pick(&[
                        1,
                        5,
                        77,
                        127,
                        128,
                        255,
                        256,
                        1000,
                        40_000,
                        65_535,
                        65_537,
                        1 << 31,
                        u64::MAX - 6,
                    ]),
                };
                let (lhs, imm) = (self.get(pool, ty), imm & ty.mask_u64());
                self.b.push(ty, |dst| Inst::IntBinImm { dst, ty, op, lhs, imm })
            }
            5 if ty.is_float() => {
                let src = self.get(pool, ty);
                self.b.push(ty, |dst| Inst::FltUn { dst, ty, op: FltUnOp::FNeg, src })
            }
            5 => {
                let ops = [IntUnOp::Neg, IntUnOp::Not, IntUnOp::Popcnt];
                let ops = if ty.bits() < 32 { &ops[..2] } else { &ops };
                let (src, op) = (self.get(pool, ty), self.r.pick(ops));
                self.b.push(ty, |dst| Inst::IntUn { dst, ty, op, src })
            }
            6 | 7 => {
                let cond = self.cond(pool);
                let (tval, fval) = (self.get(pool, ty), self.get(pool, ty));
                self.b.push(ty, |dst| Inst::Select { dst, ty, cond, tval, fval })
            }
            8 | 9 => self.convert(pool),
            _ => {
                // Minimum or maximum, as `if a < b { a } else { b }`.
                let (a, b) = (self.get(pool, ty), self.get(pool, ty));
                let (c, x, y) = if self.r.one_in(2) { (ty, a, b) } else { (ty, b, a) };
                let cond = if c.is_float() {
                    self.b.push(Ty::I8, |dst| Inst::FCmp { dst, ty, op: FCmpOp::Lt, lhs: a, rhs: b })
                } else {
                    let op = self.r.pick(&[ICmpOp::ULt, ICmpOp::SLt, ICmpOp::UGe, ICmpOp::SGt]);
                    self.b.push(Ty::I8, |dst| Inst::ICmp { dst, ty, op, lhs: a, rhs: b })
                };
                self.b.push(ty, |dst| Inst::Select { dst, ty, cond, tval: x, fval: y })
            }
        };
        pool.push(v);
    }

    fn convert(&mut self, pool: &Pool) -> Val {
        let ty = if self.r.one_in(3) { self.r.pick(&INTS) } else { self.main };
        let src = self.get(pool, ty);
        let src_ty = self.b.f.val_ty(src);
        let signed = self.r.one_in(2);
        if src_ty.is_float() {
            return match self.r.below(4) {
                3 => self.clamped(src),
                0 if src_ty == Ty::F32 => self.b.push(Ty::F64, |dst| Inst::FpExt { dst, src }),
                0 => self.b.push(Ty::F32, |dst| Inst::FpTrunc { dst, src }),
                _ => {
                    let dst_ty = self.r.pick(&INTS);
                    self.b.push(dst_ty, |dst| Inst::FltToInt { dst, dst_ty, src_ty, signed, src })
                }
            };
        }
        if self.r.one_in(4) {
            let dst_ty = self.r.pick(&[Ty::F32, Ty::F64]);
            // `x as u64 as f32`, as `f32::from(u8)` and such.
            let (src, src_ty) = if src_ty != Ty::I64 && self.r.one_in(3) {
                let dst_ty = Ty::I64;
                let wide = if self.r.one_in(2) {
                    self.b.push(dst_ty, |dst| Inst::ZExt { dst, dst_ty, src_ty, src })
                } else {
                    self.b.push(dst_ty, |dst| Inst::SExt { dst, dst_ty, src_ty, src })
                };
                (wide, dst_ty)
            } else {
                (src, src_ty)
            };
            return self.b.push(dst_ty, |dst| Inst::IntToFlt { dst, dst_ty, src_ty, signed, src });
        }
        let dst_ty = self.r.pick(&INTS);
        if dst_ty.bits() < src_ty.bits() {
            self.b.push(dst_ty, |dst| Inst::Trunc { dst, dst_ty, src_ty, src })
        } else if dst_ty == src_ty {
            src
        } else {
            let lhs = if signed {
                self.b.push(dst_ty, |dst| Inst::SExt { dst, dst_ty, src_ty, src })
            } else {
                self.b.push(dst_ty, |dst| Inst::ZExt { dst, dst_ty, src_ty, src })
            };
            if self.r.one_in(2) {
                return lhs;
            }
            // Times a constant that fits in the narrow type, or does not.
            let imm = self.r.pick(&[3, 127, 128, 255, 256, 1000, 40_000, 65_536, 100_000]) & dst_ty.mask_u64();
            self.b.push(dst_ty, |dst| Inst::IntBinImm { dst, ty: dst_ty, op: IntBinOp::Mul, lhs, imm })
        }
    }

    /// `x as u8` and `x as i16` as they are lowered: to 64 bits, clamped, and cut off. Now and then with odd limits.
    fn clamped(&mut self, src: Val) -> Val {
        let (ty, src_ty) = (Ty::I64, self.b.f.val_ty(src));
        let signed = self.r.one_in(2);
        let dst_ty = self.r.pick(&[Ty::I8, Ty::I8, Ty::I16, Ty::I32]);
        let mut v = self.b.push(ty, |dst| Inst::FltToInt { dst, dst_ty: ty, src_ty, signed, src });
        let (lo, hi) = match (signed, self.r.below(6)) {
            (_, 0) => (-7, 1 << 40),
            (_, 1) => (100, 50),
            (true, _) => (-1 << (dst_ty.bits() - 1), (1 << (dst_ty.bits() - 1)) - 1),
            _ => (0, dst_ty.mask_u64() as i64),
        };
        let (less, more) = if signed { (ICmpOp::SLt, ICmpOp::SGt) } else { (ICmpOp::ULt, ICmpOp::UGt) };
        let mut ends = vec![(more, hi)];
        if signed {
            // Rarely twice from the same side.
            let op = if self.r.one_in(6) { more } else { less };
            ends.insert(self.r.below(2) as usize, (op, lo));
        }
        for (op, k) in ends {
            let end = self.b.konst(ty, k as u64);
            let cond = self.b.push(Ty::I8, |dst| Inst::ICmpImm { dst, ty, op, lhs: v, imm: k as u64 });
            v = self.b.push(ty, |dst| Inst::Select { dst, ty, cond, tval: end, fval: v });
        }
        self.b.push(dst_ty, |dst| Inst::Trunc { dst, dst_ty, src_ty: ty, src: v })
    }

    /// `if c { .. } else { .. }` with values and accumulators that join after it.
    fn branch(&mut self, pool: &mut Pool, accs: &mut [Val]) {
        let c = self.cond(pool);
        let (t, e, j) = (self.b.block(), self.b.block(), self.b.block());
        let one_sided = self.r.one_in(2);
        let from = self.b.cur;
        self.b.end(Terminator::BrIf { cond: c, then_bb: t, else_bb: if one_sided { j } else { e } }, t);
        let arm = |s: &mut Self, run: bool| {
            let mut p = pool.clone();
            let mut a = accs.to_vec();
            if run {
                for _ in 0..1 + s.r.below(3) {
                    match s.r.below(8) {
                        0 => s.load(&mut p),
                        1 => s.store(&p),
                        _ => s.step(&mut p),
                    }
                }
                for x in &mut a {
                    if s.r.one_in(2) {
                        *x = s.accumulate(&p, *x);
                    }
                }
            }
            (*p.last().unwrap(), a, s.b.cur)
        };
        let (x, xa, xb) = arm(self, true);
        self.b.end(Terminator::Jump(j), if one_sided { j } else { e });
        let (y, ya, yb) = if one_sided {
            (*pool.last().unwrap(), accs.to_vec(), from)
        } else {
            let r = arm(self, true);
            self.b.end(Terminator::Jump(j), j);
            r
        };
        if self.b.f.val_ty(x) == self.b.f.val_ty(y) {
            let ty = self.b.f.val_ty(x);
            pool.push(self.b.phi(j, ty, vec![(xb, x), (yb, y)]));
        }
        for (i, a) in accs.iter_mut().enumerate() {
            if xa[i] != ya[i] {
                let ty = self.b.f.val_ty(*a);
                *a = self.b.phi(j, ty, vec![(xb, xa[i]), (yb, ya[i])]);
            }
        }
        if one_sided {
            self.b.f.blocks[e.index()].term = Terminator::Unreachable;
        }
    }

    /// `acc op something`, always the same operation for one type.
    fn accumulate(&mut self, pool: &Pool, acc: Val) -> Val {
        let ty = self.b.f.val_ty(acc);
        let x = if !ty.is_float() && self.r.one_in(2) {
            let c = self.cond(pool);
            match ty {
                Ty::I8 => c,
                _ => self.b.push(ty, |dst| Inst::ZExt { dst, dst_ty: ty, src_ty: Ty::I8, src: c }),
            }
        } else {
            self.get(pool, ty)
        };
        if ty.is_float() {
            let op = if self.r.one_in(5) { FltBinOp::FSub } else { FltBinOp::FAdd };
            return self.b.push(ty, |dst| Inst::FltBin { dst, ty, op, lhs: acc, rhs: x });
        }
        match (acc.0 ^ self.main.bits()) % 7 {
            0..=2 => {
                let op = if self.r.one_in(4) { IntBinOp::Sub } else { IntBinOp::Add };
                self.b.push(ty, |dst| Inst::IntBin { dst, ty, op, lhs: acc, rhs: x })
            }
            3 => {
                let op = self.r.pick(&[IntBinOp::Or, IntBinOp::And, IntBinOp::Xor, IntBinOp::Mul]);
                self.b.push(ty, |dst| Inst::IntBin { dst, ty, op, lhs: x, rhs: acc })
            }
            4 => {
                let c = self.cond(pool);
                let k = self.b.konst(ty, 77);
                self.b.push(ty, |dst| Inst::Select { dst, ty, cond: c, tval: k, fval: acc })
            }
            _ => {
                let op = self.r.pick(&[ICmpOp::ULt, ICmpOp::SGt]);
                let c = self.b.push(Ty::I8, |dst| Inst::ICmp { dst, ty, op, lhs: x, rhs: acc });
                self.b.push(ty, |dst| Inst::Select { dst, ty, cond: c, tval: x, fval: acc })
            }
        }
    }
}

pub fn random_case(r: &mut Rng) -> Case {
    let mut b = Builder { f: SsaFn::new(0, "case".into()), cur: BlockId::ENTRY };
    b.block();
    let tys = [Ty::Ptr, Ty::Ptr, Ty::Ptr, Ty::Ptr, Ty::I64, Ty::I64, Ty::Ptr, Ty::I64];
    let params: Vec<Val> = tys.iter().map(|&t| b.f.new_val(t)).collect();
    b.f.params = params.iter().enumerate().map(|(i, &v)| (AbiReg::Gpr(i as u8), tys[i], v)).collect();
    let defs = b.f.params.iter().map(|&(reg, ty, dst)| Inst::Param { dst, ty, reg });
    b.f.blocks[0].insts = defs.collect();
    let (n, m, res, x) = (params[4], params[5], params[6], params[7]);
    let main = r.pick(&[Ty::I8, Ty::I8, Ty::I16, Ty::I32, Ty::I32, Ty::I64, Ty::F32, Ty::F64]);
    let arrays: Vec<Array> = (0..1 + r.below(4))
        .map(|_| {
            let ty = if r.one_in(4) { r.pick(&[Ty::I8, Ty::I16, Ty::I32, Ty::I64, Ty::F32, Ty::F64]) } else { main };
            let step = if r.one_in(4) { r.pick(&[-1, 0, 2, 3, 4, -2]) } else { 1 };
            Array { ty, step, lo: 0, hi: 0, written: false }
        })
        .collect();
    // Invariants: `x` in every type.
    let mut pool: Pool = Vec::new();
    for ty in [Ty::I8, Ty::I32] {
        pool.push(b.push(ty, |dst| Inst::Trunc { dst, dst_ty: ty, src_ty: Ty::I64, src: x }));
    }
    pool.push(b.push(Ty::F32, |dst| Inst::IntToFlt { dst, dst_ty: Ty::F32, src_ty: Ty::I64, signed: true, src: x }));
    let inits: Vec<Val> = (0..r.below(3))
        .map(|_| {
            let ty = if r.one_in(2) { main } else { r.pick(&[Ty::I32, Ty::I64, Ty::I64]) };
            let k = if ty.is_float() { 0 } else { r.below(3) };
            b.konst(ty, k)
        })
        .collect();
    let bumped = r.one_in(3);
    let top = r.one_in(3);
    let two_exits = r.one_in(5);
    let zero = b.konst(Ty::I64, 0);
    let (pre, head, exit) = (b.block(), b.block(), b.block());
    let entry = b.cur;
    // A bottom-tested loop has the test for no iterations in front.
    b.end(
        if top {
            Terminator::Jump(pre)
        } else {
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: n, imm: 0, then_bb: exit, else_bb: pre }
        },
        pre,
    );
    b.end(Terminator::Jump(head), head);
    let i = b.phi(head, Ty::I64, vec![(pre, zero)]);
    let accs: Vec<Val> = inits.iter().map(|&v| b.phi(head, b.f.val_ty(v), vec![(pre, v)])).collect();
    let mut ptrs = Vec::new();
    if bumped {
        for &p in &params[..arrays.len()] {
            ptrs.push(b.phi(head, Ty::Ptr, vec![(pre, p)]));
        }
    }
    let mut leaves: Vec<(BlockId, Vec<Val>)> = Vec::new();
    if top {
        let body = b.block();
        leaves.push((head, accs.clone()));
        b.end(Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: i, rhs: n, then_bb: body, else_bb: exit }, body);
    }
    let mut at = Vec::new();
    for (a, arr) in arrays.iter().enumerate() {
        if bumped {
            at.push(ptrs[a]);
        } else {
            let imm = (arr.step * arr.ty.bytes() as i64) as u64;
            let o = b.push(Ty::I64, |dst| Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Mul, lhs: i, imm });
            let base = params[a];
            at.push(b.push(Ty::Ptr, |dst| Inst::PtrIdx { dst, base, idx: o, scale: 0 }));
        }
    }
    if r.one_in(3) {
        let ty = r.pick(&INTS);
        pool.push(if ty == Ty::I64 {
            i
        } else {
            b.push(ty, |dst| Inst::Trunc { dst, dst_ty: ty, src_ty: Ty::I64, src: i })
        });
    }
    // The counter's increment, and what a reduction has so far.
    if r.one_in(6) {
        pool.push(b.push(Ty::I64, |dst| Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Add, lhs: i, imm: 1 }));
    }
    let shown = r.one_in(12);
    if shown {
        pool.extend(accs.first());
    }
    let mut g = Body { b: &mut b, r, arrays, at, main };
    let mut now = accs.clone();
    g.load(&mut pool);
    for _ in 0..1 + g.r.below(3) {
        match g.r.below(7) {
            0 | 1 => g.load(&mut pool),
            6 => g.update(&mut pool),
            2 if g.r.one_in(2) => g.store_struct(&mut pool),
            2 => g.store(&pool),
            3 => g.branch(&mut pool, &mut now),
            _ => {
                for _ in 0..1 + g.r.below(3) {
                    g.step(&mut pool);
                }
            }
        }
    }
    if two_exits {
        let go = g.b.block();
        leaves.push((g.b.cur, now.clone()));
        // The counter, a multiple of it (which may step past `m`), or a pointer that never is null.
        let (lhs, rhs) = match g.r.below(4) {
            0 | 1 => (i, m),
            2 => {
                let imm = 2 + g.r.below(3);
                let ty = Ty::I64;
                (g.b.push(ty, |dst| Inst::IntBinImm { dst, ty, op: IntBinOp::Mul, lhs: i, imm }), m)
            }
            _ => {
                let src = g.at[0];
                (g.b.push(Ty::I64, |dst| Inst::Bitcast { dst, dst_ty: Ty::I64, src }), zero)
            }
        };
        g.b.end(Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs, rhs, then_bb: exit, else_bb: go }, go);
    }
    if shown {
        pool.extend(now.first());
    }
    if g.r.one_in(2) || accs.is_empty() {
        if g.r.one_in(3) { g.store_struct(&mut pool) } else { g.store(&pool) }
    }
    for a in &mut now {
        if g.r.one_in(2) {
            *a = g.accumulate(&pool, *a);
        }
    }
    let arrays = g.arrays;
    let next = b.push(Ty::I64, |dst| Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Add, lhs: i, imm: 1 });
    let bumps: Vec<Val> = ptrs
        .iter()
        .zip(&arrays)
        .map(|(&p, a)| {
            let imm = (a.step * a.ty.bytes() as i64) as u64;
            b.push(Ty::Ptr, |dst| Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Add, lhs: p, imm })
        })
        .collect();
    let mut latch = b.cur;
    if top {
        b.end(Terminator::Jump(head), exit);
    } else {
        leaves.push((latch, now.clone()));
        let back = if r.one_in(2) { b.block() } else { head };
        b.end(
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: next, rhs: n, then_bb: exit, else_bb: back },
            exit,
        );
        if back != head {
            latch = back;
            b.f.blocks[back.index()].term = Terminator::Jump(head);
        }
    }
    for (k, v) in std::iter::once(next).chain(now.iter().copied()).chain(bumps).enumerate() {
        b.f.blocks[head.index()].phis[k].args.push((latch, v));
    }
    // Results: the accumulators, and the last `i` that is known.
    for (k, &init) in inits.iter().enumerate() {
        let ty = b.f.val_ty(init);
        let mut args: Vec<(BlockId, Val)> = leaves.iter().map(|(b, v)| (*b, v[k])).collect();
        if !top {
            args.push((entry, init));
        }
        let v = b.phi(exit, ty, args);
        b.out(Inst::Store { ty, ptr: res, off: 8 * k as i32, val: v });
    }
    if !top && !two_exits && r.one_in(2) {
        let v = b.phi(exit, Ty::I64, vec![(latch_of(&b.f, exit, entry), next), (entry, n)]);
        b.out(Inst::Store { ty: Ty::I64, ptr: res, off: 24, val: v });
    }
    b.f.blocks[exit.index()].term = Terminator::Ret(Vec::new());
    crate::sccp::simplify_cfg(&mut b.f);
    Case { f: b.f, arrays }
}

/// A function `(p0, p1, p2, p3, n, m, out, x)` with a loop over up to `n` elements of `p0` that ends where a condition on
/// the element holds, or at `m`. Results go to `out`: how it ended, and where.
fn random_search(r: &mut Rng) -> Case {
    let mut b = Builder { f: SsaFn::new(0, "search".into()), cur: BlockId::ENTRY };
    b.block();
    let tys = [Ty::Ptr, Ty::Ptr, Ty::Ptr, Ty::Ptr, Ty::I64, Ty::I64, Ty::Ptr, Ty::I64];
    let params: Vec<Val> = tys.iter().map(|&t| b.f.new_val(t)).collect();
    b.f.params = params.iter().enumerate().map(|(i, &v)| (AbiReg::Gpr(i as u8), tys[i], v)).collect();
    let defs = b.f.params.iter().map(|&(reg, ty, dst)| Inst::Param { dst, ty, reg });
    b.f.blocks[0].insts = defs.collect();
    let (n, m, res, x) = (params[4], params[5], params[6], params[7]);
    let ty = r.pick(&[Ty::I8, Ty::I8, Ty::I16, Ty::I32, Ty::I32, Ty::I64, Ty::F32, Ty::F64]);
    let size = ty.bytes() as u64;
    let mut pool: Pool = Vec::new();
    for ty in [Ty::I8, Ty::I32] {
        pool.push(b.push(ty, |dst| Inst::Trunc { dst, dst_ty: ty, src_ty: Ty::I64, src: x }));
    }
    // The loop ends by its pointer or by its counter, before the element is read or after.
    let (by_ptr, bottom, other) = (r.one_in(2), r.one_in(2), r.below(4));
    let end = b.push(Ty::Ptr, |dst| Inst::PtrIdx { dst, base: params[0], idx: n, scale: size.trailing_zeros() as u8 });
    let last = b.push(Ty::I64, |dst| Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Sub, lhs: n, imm: 1 });
    let zero = b.konst(Ty::I64, 0);
    let (pre, head, none) = (b.block(), b.block(), b.block());
    let empty = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: n, imm: 0, then_bb: none, else_bb: pre };
    b.end(if bottom { empty } else { Terminator::Jump(pre) }, pre);
    b.end(Terminator::Jump(head), head);
    let i = b.phi(head, Ty::I64, vec![(pre, zero)]);
    let p = b.phi(head, Ty::Ptr, vec![(pre, params[0])]);
    let test = |b: &mut Builder, r: &mut Rng, i: Val, p: Val, go: BlockId| {
        let (lhs, op, rhs) = match r.below(3) {
            _ if by_ptr => (p, ICmpOp::Ne, end),
            0 if bottom => (i, ICmpOp::ULe, last),
            0 | 1 => (i, ICmpOp::ULt, n),
            _ => (i, ICmpOp::Ne, n),
        };
        let ty = Ty::I64;
        match r.below(3) {
            0 => Terminator::BrICmp { ty, op: op.invert(), lhs, rhs, then_bb: none, else_bb: go },
            1 => Terminator::BrICmp { ty, op: op.swap(), lhs: rhs, rhs: lhs, then_bb: go, else_bb: none },
            _ => {
                let cond = b.push(Ty::I8, |dst| Inst::ICmp { dst, ty, op, lhs, rhs });
                Terminator::BrIf { cond, then_bb: go, else_bb: none }
            }
        }
    };
    if !bottom {
        let body = b.block();
        let t = test(&mut b, r, i, p, body);
        b.end(t, body);
    }
    if other == 0 {
        let go = b.block();
        b.end(Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: i, rhs: m, then_bb: none, else_bb: go }, go);
    }
    if other == 1 {
        let go = b.block();
        b.end(Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: p, imm: 0, then_bb: none, else_bb: go }, go);
    }
    let v = b.push(ty, |dst| Inst::Load { dst, ty, ptr: p, off: 0 });
    pool.push(v);
    let array = |ty, step| Array { ty, step, lo: 0, hi: 0, written: false };
    let mut arrays = vec![array(ty, 1)];
    // What it is compared with may be behind a pointer.
    let mut at = vec![p];
    if r.one_in(4) {
        arrays.push(array(ty, 0));
        at.push(params[1]);
        let ptr = params[1];
        pool.push(b.push(ty, |dst| Inst::Load { dst, ty, ptr, off: 0 }));
    }
    let mut hits = Vec::new();
    let mut g = Body { b: &mut b, r, arrays, at, main: ty };
    for _ in 0..1 + g.r.one_in(4) as u32 {
        for _ in 0..g.r.below(4) {
            g.step(&mut pool);
        }
        // Mostly something rare.
        let cond = match g.r.below(4) {
            0 => g.cond(&pool),
            1 | 2 if ty.is_float() => {
                let (rhs, op) = (g.get(&pool, ty), g.r.pick(&FCMPS));
                g.b.push(Ty::I8, |dst| Inst::FCmp { dst, ty, op, lhs: v, rhs })
            }
            _ => {
                let ints: Vec<Val> = pool.iter().copied().filter(|&v| !g.b.f.val_ty(v).is_float()).collect();
                let v = if ty.is_float() || g.r.one_in(3) { g.r.pick(&ints) } else { v };
                let (ty, imm) = (g.b.f.val_ty(v), g.r.below(300));
                let lhs = v;
                let op = if g.r.one_in(6) { ICmpOp::Ne } else { ICmpOp::Eq };
                g.b.push(Ty::I8, |dst| Inst::ICmpImm { dst, ty, op, lhs, imm: imm & ty.mask_u64() })
            }
        };
        let (hit, go) = (g.b.block(), g.b.block());
        hits.push(hit);
        g.b.end(Terminator::BrIf { cond, then_bb: hit, else_bb: go }, go);
    }
    let arrays = g.arrays;
    let next = b.push(Ty::I64, |dst| Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Add, lhs: i, imm: 1 });
    let bump = b.push(Ty::Ptr, |dst| Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Add, lhs: p, imm: size });
    let latch = b.cur;
    let t = if bottom { test(&mut b, r, next, bump, head) } else { Terminator::Jump(head) };
    b.end(t, none);
    b.f.blocks[head.index()].phis[0].args.push((latch, next));
    b.f.blocks[head.index()].phis[1].args.push((latch, bump));
    let show = |b: &mut Builder, how: u64, what: &[Val]| {
        let how = b.konst(Ty::I64, how);
        for (k, &val) in [how].iter().chain(what).enumerate() {
            let ty = b.f.val_ty(val);
            b.out(Inst::Store { ty, ptr: res, off: 8 * k as i32, val });
        }
        b.f.blocks[b.cur.index()].term = Terminator::Ret(Vec::new());
    };
    show(&mut b, 1, &[]);
    for (k, hit) in hits.into_iter().enumerate() {
        b.cur = hit;
        show(&mut b, 2 + k as u64, &[i, p, v]);
    }
    crate::sccp::simplify_cfg(&mut b.f);
    Case { f: b.f, arrays }
}

fn latch_of(f: &SsaFn, exit: BlockId, entry: BlockId) -> BlockId {
    f.preds()[exit.index()].iter().copied().find(|&b| b != entry).expect("the latch")
}

fn fill(r: &mut Rng, ty: Ty, out: &mut [u8]) {
    for c in out.chunks_mut(ty.bytes() as usize) {
        let v = match (ty, r.below(8)) {
            (Ty::F32, 0) => {
                let odd = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 3e9, -3e9, 5e9, 1e20, -1e20];
                odd[r.below(8) as usize].to_bits() as u64
            }
            (Ty::F32, _) => ((r.below(64) as f32 - 30.0) / 4.0).to_bits() as u64,
            (Ty::F64, 0) => [f64::INFINITY, f64::NAN, 3e9, -3e9, 5e9, 1e30, -1e30, 1e19][r.below(8) as usize].to_bits(),
            (Ty::F64, _) => ((r.below(64) as f64 - 30.0) / 4.0).to_bits(),
            (_, 0) => u64::MAX,
            (_, 1) => 1 << (ty.bits() - 1),
            (_, 2) => ty.mask_u64() >> 1,
            (_, 3) => 0,
            (_, 4 | 5) => r.below(200),
            _ => r.next() | r.next() << 48,
        };
        c.copy_from_slice(&v.to_le_bytes()[..c.len()]);
    }
}

/// Memory with exactly the bytes that `n` iterations may touch, and the arguments.
pub fn setup(r: &mut Rng, c: &Case, n: u64, base: u64) -> (Vec<Region>, Vec<u128>) {
    let mut args = vec![base; 8];
    let mut regions = Vec::new();
    let extent = |a: &Array| {
        let (s, last) = (a.ty.bytes() as i64, a.step * (n.max(1) as i64 - 1));
        ((a.lo + last.min(0)) * s, (a.hi + 1 + last.max(0)) * s)
    };
    let mut at = base;
    if r.one_in(2) && c.arrays.len() > 1 {
        // All in one piece, close together: they may overlap.
        let start: Vec<i64> = c
            .arrays
            .iter()
            .map(|a| (r.below(80) as i64 - 40) * if r.one_in(4) { 1 } else { a.ty.bytes() as i64 })
            .collect();
        let lo = c.arrays.iter().zip(&start).map(|(a, s)| s + extent(a).0).min().unwrap();
        let hi = c.arrays.iter().zip(&start).map(|(a, s)| s + extent(a).1).max().unwrap();
        let mut data = vec![0; (hi - lo) as usize];
        fill(r, c.arrays[0].ty, &mut data);
        regions.push(Region { base: at, data, writable: true });
        for (i, s) in start.iter().enumerate() {
            args[i] = at + (s - lo) as u64;
        }
    } else {
        for (i, a) in c.arrays.iter().enumerate() {
            let (lo, hi) = extent(a);
            let mut data = vec![0; (hi - lo) as usize];
            fill(r, a.ty, &mut data);
            args[i] = (at as i64 - lo) as u64;
            at += data.len() as u64 + 256 + r.below(8);
            regions.push(Region { base: args[i].wrapping_add(lo as u64), data, writable: a.written });
        }
    }
    let res = base + (1 << 20);
    regions.push(Region { base: res, data: vec![0; 32], writable: true });
    args[4] = n;
    args[5] = if r.one_in(2) { r.below(70) } else { u64::MAX };
    args[6] = res;
    args[7] = r.pick(&[0, 1, 5, u64::MAX, 200, 1 << 31]);
    (regions, args.into_iter().map(|a| a as u128).collect())
}

/// `regions` with more bytes on both sides, up to multiples of `size`.
fn widen(r: &mut Rng, regions: &mut [Region], size: u64) {
    for g in regions {
        let end = g.base + g.data.len() as u64;
        let (from, to) = (g.base & !(size - 1), end.next_multiple_of(size));
        let mut data: Vec<u8> = (from..to).map(|_| r.below(256) as u8).collect();
        data[(g.base - from) as usize..(end - from) as usize].copy_from_slice(&g.data);
        (g.base, g.data) = (from, data);
    }
}

/// What of `regions` the accesses `seen` prove to be there: the blocks of `size` bytes with an access, writable only if
/// some access stores to the region. A program may rely on no more, whatever its conditions are.
fn needed(regions: &[Region], seen: &[(u64, usize, bool)], size: u64) -> Vec<Region> {
    let mut out = Vec::new();
    for r in regions {
        let end = r.base + r.data.len() as u64;
        let mine: Vec<_> = seen.iter().filter(|a| a.0 >= r.base && a.0 < end).collect();
        let writable = mine.iter().any(|a| a.2);
        let blocks: std::collections::BTreeSet<u64> =
            mine.iter().flat_map(|a| a.0 / size..=(a.0 + a.1 as u64 - 1) / size).collect();
        let mut last: Option<Region> = None;
        for b in blocks {
            let (from, to) = ((b * size).max(r.base), (b * size + size).min(end));
            let data = &r.data[(from - r.base) as usize..(to - r.base) as usize];
            match &mut last {
                Some(l) if l.base + l.data.len() as u64 == from => l.data.extend_from_slice(data),
                _ => out.extend(last.replace(Region { base: from, data: data.to_vec(), writable })),
            }
        }
        out.extend(last);
    }
    out
}

/// The pages of `regions` that no access in `seen` writes to: they may be read-only.
fn only_read(regions: &[Region], seen: &[(u64, usize, bool)]) -> Vec<u64> {
    let pages = |at: u64, len: usize| at / PAGE..=(at + len.max(1) as u64 - 1) / PAGE;
    let mut out: Vec<u64> = regions.iter().flat_map(|r| pages(r.base, r.data.len())).collect();
    out.retain(|p| !seen.iter().any(|a| a.2 && pages(a.0, a.1).contains(p)));
    out
}

/// Says which case it was if the vectorizer itself panics.
struct Which(u64, usize);

impl Drop for Which {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!("CASE={}/{}", self.0, self.1);
        }
    }
}

/// Vectorizes `cases` random loops with `uf` vectors per round and compares. Returns how many were vectorized and why
/// the others were not.
fn compare(
    seed: u64,
    cases: usize,
    target: OptTarget,
    uf: Option<u32>,
    search: bool,
) -> (usize, BTreeMap<&'static str, usize>) {
    let mut done = 0;
    let mut whys = BTreeMap::new();
    // `CASES=20` runs twenty times as many, `SEED=1` others.
    let env = |name: &str| std::env::var(name).ok().and_then(|n| n.parse::<u64>().ok());
    let cases = cases * env("CASES").unwrap_or(1) as usize;
    let seed = seed + 1000 * env("SEED").unwrap_or(0);
    for c in 0..cases {
        let mut r = Rng(seed ^ (c as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut case = if search { random_search(&mut r) } else { random_case(&mut r) };
        // As the passes before leave it: with the test at the bottom, behind a copy of the test.
        if c % 2 == 0 && crate::rotate::run(&mut case.f) > 0 {
            crate::sccp::run(&mut case.f);
        }
        case.f.verify().unwrap_or_else(|e| panic!("case {c}: {e}\n{}", crate::dump::text(&case.f)));
        if std::env::var("CASE").is_ok_and(|n| n == format!("{seed}/{c}")) {
            eprintln!("{}", crate::dump::text(&case.f));
        }
        let _which = Which(seed, c);
        let mut v = case.f.clone();
        let n = vectorize_loops(&mut v, target, uf, &mut |_, _, why| {
            if let Some(w) = why {
                *whys.entry(w).or_insert(0) += 1;
            }
        });
        if n == 0 {
            assert_eq!((v.blocks.len(), v.val_ty.len()), (case.f.blocks.len(), case.f.val_ty.len()));
            continue;
        }
        done += 1;
        v.verify().unwrap_or_else(|e| panic!("case {c}: {e}\n{}", crate::dump::text(&v)));
        let max = if search { 300 } else { 68 };
        for n in 0..max {
            // All counts for one case in a few, some for the others.
            if c % 8 != 0 && r.below(4) != 0 {
                continue;
            }
            same(&mut r, &case, &v, n, search, &format!("case {c}, seed {seed}"));
        }
    }
    (done, whys)
}

/// Runs the loop and `v`, made from it, with `n` iterations on the same random memory.
fn same(r: &mut Rng, case: &Case, v: &SsaFn, n: u64, search: bool, name: &str) {
    // What a vector loop computes of addresses (where it starts, steps to, ends) may be outside of the object, so it is no
    // step along a pointer that says otherwise (see `Inst::PtrIdx`).
    let step = |i: &Inst| {
        matches!(
            i,
            Inst::PtrIdx { .. }
                | Inst::IntBin { ty: Ty::Ptr, .. }
                | Inst::IntBinImm { ty: Ty::Ptr, .. }
                | Inst::MAdd { ty: Ty::Ptr, .. }
        )
    };
    let new = &v.blocks[case.f.blocks.len()..];
    assert!(!new.iter().any(|b| b.insts.iter().any(step)), "{name}: {}", crate::dump::text(v));
    // Searches read whole blocks.
    let size = if search { 128 } else { 64 };
    let mut base = 0x10_0000 + if search { r.below(128) } else { 0 };
    if !search && r.one_in(2) {
        // A page ends in one of the arrays, or near them.
        base += PAGE - r.below(200 + 8 * n);
    }
    let (mut regions, args) = setup(r, case, n, base);
    if search {
        widen(r, &mut regions, size);
    }
    let mut a = Mem::new(regions.clone());
    let want = run(&case.f, &args, &mut a, 100_000);
    let mut b = Mem::new(needed(&regions, &a.1, size));
    b.2 = only_read(&regions, &a.1);
    let after = needed(&a.0, &a.1, size);
    let got = run(v, &args, &mut b, 200_000);
    let show = || format!("{name}, n {n}\n{}\n{}", crate::dump::text(&case.f), crate::dump::text(v));
    let want = want.unwrap_or_else(|e| panic!("the loop itself: {e}\n{}", show()));
    let got = got.unwrap_or_else(|e| panic!("vectorized: {e}\n{}", show()));
    assert_eq!(want.end, End::Ret(Vec::new()));
    assert_eq!(want.end, got.end, "{}", show());
    assert!(after == b.0, "memory differs, {}", show());
}

/// `for i in 0..n { p[i] = 4; if x == 5 { p[i] = -1 } }`, with the conditional store first if `before`.
fn stores_twice(ty: Ty, before: bool) -> Case {
    let mut b = Builder { f: SsaFn::new(0, "twice".into()), cur: BlockId::ENTRY };
    let (entry, head, then, join, exit) = (b.block(), b.block(), b.block(), b.block(), b.block());
    let tys = [Ty::Ptr, Ty::Ptr, Ty::Ptr, Ty::Ptr, Ty::I64, Ty::I64, Ty::Ptr, Ty::I64];
    let params: Vec<Val> = tys.iter().map(|&t| b.f.new_val(t)).collect();
    b.f.params = params.iter().enumerate().map(|(i, &v)| (AbiReg::Gpr(i as u8), tys[i], v)).collect();
    b.f.blocks[0].insts = b.f.params.iter().map(|&(reg, ty, dst)| Inst::Param { dst, ty, reg }).collect();
    let (n, x) = (params[4], params[7]);
    let zero = b.konst(Ty::I64, 0);
    b.end(Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: n, imm: 0, then_bb: exit, else_bb: head }, head);
    let i = b.phi(head, Ty::I64, vec![(entry, zero)]);
    let imm = ty.bytes() as u64;
    let o = b.push(Ty::I64, |dst| Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Mul, lhs: i, imm });
    let ptr = b.push(Ty::Ptr, |dst| Inst::PtrIdx { dst, base: params[0], idx: o, scale: 0 });
    let (always, some) = (b.konst(ty, 4), b.konst(ty, u64::MAX));
    if !before {
        b.out(Inst::Store { ty, ptr, off: 0, val: always });
    }
    b.end(Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: x, imm: 5, then_bb: then, else_bb: join }, then);
    b.out(Inst::Store { ty, ptr, off: 0, val: some });
    b.end(Terminator::Jump(join), join);
    if before {
        b.out(Inst::Store { ty, ptr, off: 0, val: always });
    }
    let next = b.push(Ty::I64, |dst| Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Add, lhs: i, imm: 1 });
    b.f.blocks[head.index()].phis[0].args.push((join, next));
    b.end(Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: next, rhs: n, then_bb: exit, else_bb: head }, exit);
    b.f.blocks[exit.index()].term = Terminator::Ret(Vec::new());
    Case { f: b.f, arrays: vec![Array { ty, step: 1, lo: 0, hi: 0, written: true }] }
}

/// `for i in 0..n { if p[i] == 5 { p[i] = 9 } }`, or from `p[0]` down.
fn replaces(ty: Ty, down: bool) -> Case {
    let mut b = Builder { f: SsaFn::new(0, "replaces".into()), cur: BlockId::ENTRY };
    let (entry, head, then, join, exit) = (b.block(), b.block(), b.block(), b.block(), b.block());
    let tys = [Ty::Ptr, Ty::Ptr, Ty::Ptr, Ty::Ptr, Ty::I64, Ty::I64, Ty::Ptr, Ty::I64];
    let params: Vec<Val> = tys.iter().map(|&t| b.f.new_val(t)).collect();
    b.f.params = params.iter().enumerate().map(|(i, &v)| (AbiReg::Gpr(i as u8), tys[i], v)).collect();
    b.f.blocks[0].insts = b.f.params.iter().map(|&(reg, ty, dst)| Inst::Param { dst, ty, reg }).collect();
    let n = params[4];
    let zero = b.konst(Ty::I64, 0);
    b.end(Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: n, imm: 0, then_bb: exit, else_bb: head }, head);
    let i = b.phi(head, Ty::I64, vec![(entry, zero)]);
    let step = if down { -1 } else { 1 };
    let imm = (ty.bytes() as i64 * step) as u64;
    let idx = b.push(Ty::I64, |dst| Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Mul, lhs: i, imm });
    let ptr = b.push(Ty::Ptr, |dst| Inst::PtrIdx { dst, base: params[0], idx, scale: 0 });
    let nine = b.konst(ty, 9);
    let lhs = b.push(ty, |dst| Inst::Load { dst, ty, ptr, off: 0 });
    b.end(Terminator::BrICmpImm { ty, op: ICmpOp::Eq, lhs, imm: 5, then_bb: then, else_bb: join }, then);
    b.out(Inst::Store { ty, ptr, off: 0, val: nine });
    b.end(Terminator::Jump(join), join);
    let next = b.push(Ty::I64, |dst| Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Add, lhs: i, imm: 1 });
    b.f.blocks[head.index()].phis[0].args.push((join, next));
    b.end(Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: next, rhs: n, then_bb: exit, else_bb: head }, exit);
    b.f.blocks[exit.index()].term = Terminator::Ret(Vec::new());
    Case { f: b.f, arrays: vec![Array { ty, step, lo: 0, hi: 0, written: true }] }
}

#[test]
fn nothing_is_written_on_a_page_without_a_hit() {
    // The page border at every place in the array, with hits on one side of it, on the other, and on both.
    let mut r = Rng(5);
    let mut cold = 0;
    for (ty, down, uf) in
        INTS.iter().flat_map(|&t| [false, true].map(|d| (t, d))).flat_map(|(t, d)| [1, 2, 4].map(|u| (t, d, u)))
    {
        let case = replaces(ty, down);
        case.f.verify().unwrap();
        let mut v = case.f.clone();
        let name = format!("{ty:?}, down: {down}, {uf} vectors");
        assert_eq!(vectorize_loops(&mut v, OptTarget::Arm64Macos, Some(uf), &mut |_, _, _| ()), 1, "{name}");
        v.verify().unwrap();
        cold += v.blocks.iter().filter(|b| b.is_cold).count();
        let size = ty.bytes() as u64;
        for n in [16, 17, 31, 64, 65, 103] {
            for border in 0..=n {
                for hits in [[0, 6], [6, 0], [6, 6], [1, 0], [0, 0]] {
                    // Elements not aligned now and then. (Then a hit may be on both pages.)
                    let start = 5 * PAGE - border * size + if r.one_in(3) { r.below(size) } else { 0 };
                    let mut data = Vec::new();
                    for i in 0..n {
                        let h = hits[(start + i * size >= 5 * PAGE) as usize];
                        let x = if h == 1 || h != 0 && r.one_in(h) { 5 } else { r.below(100) | 8 };
                        data.extend_from_slice(&x.to_le_bytes()[..size as usize]);
                    }
                    let regions = vec![Region { base: start, data, writable: true }];
                    let first = start + if down { (n - 1) * size } else { 0 };
                    let args = [first, 0, 0, 0, n, 0, 0, 0].map(|a| a as u128);
                    let mut a = Mem::new(regions.clone());
                    let mut b = Mem::new(regions.clone());
                    run(&case.f, &args, &mut a, 100_000).unwrap();
                    b.2 = only_read(&regions, &a.1);
                    let got = run(&v, &args, &mut b, 200_000);
                    let show = || format!("{name}, n {n}, border {border}, {hits:?}\n{}", crate::dump::text(&v));
                    got.unwrap_or_else(|e| panic!("{e}, {}", show()));
                    assert!(a.0 == b.0, "memory differs, {}", show());
                }
            }
        }
    }
    assert!(cold > 0);
}

#[test]
fn the_tail_hides_no_conditional_store() {
    // The last vector does some iterations again. If only the store without a condition were repeated for them, the
    // other one would be lost.
    let mut r = Rng(99);
    for (ty, before, uf) in
        INTS.iter().flat_map(|&t| [false, true].map(|b| (t, b))).flat_map(|(t, b)| [1, 2, 4].map(|u| (t, b, u)))
    {
        let case = stores_twice(ty, before);
        case.f.verify().unwrap();
        let mut v = case.f.clone();
        let name = format!("{ty:?}, before: {before}, {uf} vectors");
        assert_eq!(vectorize_loops(&mut v, OptTarget::Arm64Macos, Some(uf), &mut |_, _, _| ()), 1, "{name}");
        v.verify().unwrap();
        // (`setup` picks 5 for `x` one time in six.)
        (0..68).chain(0..68).chain(0..68).for_each(|n| same(&mut r, &case, &v, n, false, &name));
    }
}

#[test]
fn random_loops_compute_the_same() {
    let mut whys: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut done = 0;
    for (i, uf) in [1, 2, 4].into_iter().enumerate() {
        let (d, w) = compare(77 + i as u64, 1500, OptTarget::Arm64Macos, Some(uf), false);
        done += d;
        w.into_iter().for_each(|(k, n)| *whys.entry(k).or_insert(0) += n);
    }
    eprintln!("{done} vectorized; not: {whys:#?}");
    assert!(done > 1500, "{done}");
}

#[test]
fn random_loops_for_x86_compute_the_same() {
    let (done, whys) = compare(5, 1500, OptTarget::X86_64Linux, Some(2), false);
    eprintln!("{done} vectorized; not: {whys:#?}");
}

#[test]
fn random_searches_compute_the_same() {
    let mut whys: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut done = 0;
    for (i, uf) in [Some(1), Some(2), Some(4), None].into_iter().enumerate() {
        let (d, w) = compare(177 + i as u64, 150, OptTarget::Arm64Macos, uf, true);
        done += d;
        w.into_iter().for_each(|(k, n)| *whys.entry(k).or_insert(0) += n);
    }
    eprintln!("{done} searches vectorized; not: {whys:#?}");
    assert!(done > 300, "{done}");
}

#[test]
fn narrow_any_reduction_from_wider_splat_verifies_and_computes_the_same() {
    // Regression for H4: `let mut found: u8 = 7; for i in 0..len { if a[i] == 42 { found = x as u8; } }`.
    // `Graph::low` folds `Trunc(I64 -> I8, Splat(I64, x))` into `Node::Splat { elem: I8, val: x }` whose IR type is
    // still `Ty::I64`; `finish()` must normalize `val` to `Ty::I8` before building `Inst::Select`.
    let mut f = SsaFn::new(0, "narrow_any_splat".into());
    let (entry, head, body, exit) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
    let ptr = f.new_val(Ty::Ptr);
    let len = f.new_val(Ty::I64);
    let x = f.new_val(Ty::I64);
    let z0 = f.new_val(Ty::I64);
    let init = f.new_val(Ty::I8);
    let iv = f.new_val(Ty::I64);
    let found = f.new_val(Ty::I8);
    let elem = f.new_val(Ty::I8);
    let hit = f.new_val(Ty::I8);
    let x_and = f.new_val(Ty::I64);
    let x_lo = f.new_val(Ty::I8);
    let found_n = f.new_val(Ty::I8);
    let iv_n = f.new_val(Ty::I64);
    f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr), (AbiReg::Gpr(1), Ty::I64, len)];
    f.blocks[entry.index()].insts = vec![
        Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::IntBinImm { dst: x, ty: Ty::I64, op: IntBinOp::Xor, lhs: len, imm: 0x1234_5678_9ABC_DE99 },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        Inst::Const { dst: init, ty: Ty::I8, val: 7 },
    ];
    f.blocks[entry.index()].term = Terminator::Jump(head);
    f.blocks[head.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(entry, z0), (body, iv_n)] },
        Phi { dst: found, ty: Ty::I8, args: vec![(entry, init), (body, found_n)] },
    ];
    f.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    f.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: elem, ty: Ty::I8, base: ptr, idx: iv, scale: 0 },
        Inst::ICmpImm { dst: hit, ty: Ty::I8, op: ICmpOp::Eq, lhs: elem, imm: 42 },
        Inst::IntBinImm { dst: x_and, ty: Ty::I64, op: IntBinOp::And, lhs: x, imm: 0xFFFF },
        Inst::Trunc { dst: x_lo, dst_ty: Ty::I8, src_ty: Ty::I64, src: x_and },
        Inst::Select { dst: found_n, ty: Ty::I8, cond: hit, tval: x_lo, fval: found },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    f.blocks[body.index()].term = Terminator::Jump(head);
    f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, found)]);
    f.verify().unwrap();

    let mut v = f.clone();
    assert_eq!(vectorize_loops(&mut v, OptTarget::Arm64Macos, Some(1), &mut |_, _, _| ()), 1);
    v.verify().unwrap();

    for n in [0usize, 1, 15, 16, 17, 31, 32, 37] {
        for place in [None, Some(0), Some(n.saturating_sub(1))] {
            let mut data = vec![1u8; n];
            if let Some(p) = place.filter(|&p| p < n) {
                data[p] = 42;
            }
            let args = [0x1000u128, n as u128];
            let [a, b] = [&f, &v].map(|func| {
                let mut mem = Mem::new(vec![Region { base: 0x1000, data: data.clone(), writable: false }]);
                super::interp::run(func, &args, &mut mem, 10_000).unwrap().end
            });
            assert_eq!(a, b, "mismatch for n={n}, place={place:?}");
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        use concorde_codegen::patch::sym_hash;
        let nf = crate::emit_a64::compile_fn(&v).expect("compile narrow_any_splat");
        let mut jit = super::neon_tests::jit(vec![nf]);
        let mut data = vec![1u8; 37];
        assert_eq!(jit.call_i64(sym_hash("_f0"), data.as_ptr() as i64, data.len() as i64).unwrap(), 7);
        data[25] = 42;
        assert_eq!(
            jit.call_i64(sym_hash("_f0"), data.as_ptr() as i64, data.len() as i64).unwrap(),
            ((37u64 ^ 0x1234_5678_9ABC_DE99) & 0xFF) as i64
        );
    }
}

#[test]
fn trapping_divisions_in_loop_are_not_dropped() {
    // Regression for M1: `UDiv`/`SDiv`/`URem`/`SRem` that may trap (variable divisor, 0, or signed -1) must block
    // vectorization even when their result is unused, while safe constant divisions (e.g. / 3) still vectorize.
    let build = |op: IntBinOp, rhs_kind: Option<u64>, use_result: bool| {
        let mut f = SsaFn::new(0, "div_trap".into());
        let (entry, head, body, exit) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
        let a = f.new_val(Ty::Ptr);
        let b = f.new_val(Ty::Ptr);
        let out = f.new_val(Ty::Ptr);
        let len = f.new_val(Ty::I64);
        let z0 = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let va = f.new_val(Ty::I32);
        let vb = f.new_val(Ty::I32);
        let q = f.new_val(Ty::I32);
        let plus1 = f.new_val(Ty::I32);
        let iv_n = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, a),
            (AbiReg::Gpr(1), Ty::Ptr, b),
            (AbiReg::Gpr(2), Ty::Ptr, out),
            (AbiReg::Gpr(3), Ty::I64, len),
        ];
        f.blocks[entry.index()].insts = vec![
            Inst::Param { dst: a, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: b, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: out, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ];
        f.blocks[entry.index()].term = Terminator::Jump(head);
        f.blocks[head.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(entry, z0), (body, iv_n)] }];
        f.blocks[head.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
        let mut insts = vec![Inst::LoadIdx { dst: va, ty: Ty::I32, base: a, idx: iv, scale: 2 }];
        match rhs_kind {
            None => {
                insts.push(Inst::LoadIdx { dst: vb, ty: Ty::I32, base: b, idx: iv, scale: 2 });
                insts.push(Inst::IntBin { dst: q, ty: Ty::I32, op, lhs: va, rhs: vb });
            }
            Some(imm) => {
                insts.push(Inst::Const { dst: vb, ty: Ty::I32, val: imm });
                insts.push(Inst::IntBin { dst: q, ty: Ty::I32, op, lhs: va, rhs: vb });
            }
        }
        insts.push(Inst::IntBinImm { dst: plus1, ty: Ty::I32, op: IntBinOp::Add, lhs: va, imm: 1 });
        insts.push(Inst::StoreIdx { ty: Ty::I32, base: out, idx: iv, scale: 2, val: if use_result { q } else { plus1 } });
        insts.push(Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 });
        f.blocks[body.index()].insts = insts;
        f.blocks[body.index()].term = Terminator::Jump(head);
        f.blocks[exit.index()].term = Terminator::Ret(vec![]);
        f.verify().unwrap();
        f
    };

    for (op, rhs) in [
        (IntBinOp::UDiv, None),
        (IntBinOp::SDiv, None),
        (IntBinOp::UDiv, Some(0)),
        (IntBinOp::SDiv, Some(0)),
        (IntBinOp::SDiv, Some(0xFFFF_FFFF)),
        (IntBinOp::SRem, Some(0xFFFF_FFFF)),
    ] {
        let mut f = build(op, rhs, false);
        assert_eq!(
            vectorize_loops(&mut f, OptTarget::Arm64Macos, Some(1), &mut |_, _, _| ()),
            0,
            "must not drop trapping {op:?} rhs={rhs:?}"
        );
    }
    let mut safe = build(IntBinOp::UDiv, Some(3), true);
    assert_eq!(vectorize_loops(&mut safe, OptTarget::Arm64Macos, Some(1), &mut |_, _, _| ()), 1);
    safe.verify().unwrap();
}

#[test]
fn show_case() {
    let k: usize = std::env::var("CASE").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let mut r = Rng(5 ^ (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut c = random_case(&mut r);
    if std::env::var("ROTATE").is_ok() {
        crate::rotate::run(&mut c.f);
        crate::sccp::run(&mut c.f);
    }
    eprintln!("{}", crate::dump::text(&c.f));
    let mut f = c.f.clone();
    vectorize_loops(&mut f, OptTarget::Arm64Macos, Some(2), &mut |_, _, why| eprintln!("{why:?}"));
    eprintln!("{}", crate::dump::text(&f));
}
