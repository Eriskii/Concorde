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
    assert!(done > 500, "x86_64 vectorization hit rate regressed: {done}");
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
fn x86_64_reductions_and_constants_vectorize_and_match_scalar() {
    // `minmax_i32`: `mn = i32::MAX; mx = i32::MIN; for i in 0..n { v = a[i]; if v < mn { mn = v }; if v > mx { mx = v } }`
    // `sum_i32`: `acc = 0; for i in 0..n { acc += a[i] }`
    // `sat_add_u32`: `for i in 0..n { out[i] = a[i].saturating_add(b[i]) }` via `IntOvf(AddU)` + `Select`.
    let build_minmax = || {
        let mut f = SsaFn::new(0, "minmax_i32".into());
        let (entry, head, body, exit) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
        let ptr = f.new_val(Ty::Ptr);
        let len = f.new_val(Ty::I64);
        let z0 = f.new_val(Ty::I64);
        let imax = f.new_val(Ty::I32);
        let imin = f.new_val(Ty::I32);
        let iv = f.new_val(Ty::I64);
        let mn = f.new_val(Ty::I32);
        let mx = f.new_val(Ty::I32);
        let v = f.new_val(Ty::I32);
        let c_lt = f.new_val(Ty::I8);
        let c_gt = f.new_val(Ty::I8);
        let mn_n = f.new_val(Ty::I32);
        let mx_n = f.new_val(Ty::I32);
        let iv_n = f.new_val(Ty::I64);
        let mn64 = f.new_val(Ty::I64);
        let mx64 = f.new_val(Ty::I64);
        let res = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr), (AbiReg::Gpr(1), Ty::I64, len)];
        f.blocks[entry.index()].insts = vec![
            Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: imax, ty: Ty::I32, val: i32::MAX as u32 as u64 },
            Inst::Const { dst: imin, ty: Ty::I32, val: i32::MIN as u32 as u64 },
        ];
        f.blocks[entry.index()].term = Terminator::Jump(head);
        f.blocks[head.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(entry, z0), (body, iv_n)] },
            Phi { dst: mn, ty: Ty::I32, args: vec![(entry, imax), (body, mn_n)] },
            Phi { dst: mx, ty: Ty::I32, args: vec![(entry, imin), (body, mx_n)] },
        ];
        f.blocks[head.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
        f.blocks[body.index()].insts = vec![
            Inst::LoadIdx { dst: v, ty: Ty::I32, base: ptr, idx: iv, scale: 2 },
            Inst::ICmp { dst: c_lt, ty: Ty::I32, op: ICmpOp::SLt, lhs: v, rhs: mn },
            Inst::Select { dst: mn_n, ty: Ty::I32, cond: c_lt, tval: v, fval: mn },
            Inst::ICmp { dst: c_gt, ty: Ty::I32, op: ICmpOp::SGt, lhs: v, rhs: mx },
            Inst::Select { dst: mx_n, ty: Ty::I32, cond: c_gt, tval: v, fval: mx },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[body.index()].term = Terminator::Jump(head);
        f.blocks[exit.index()].insts = vec![
            Inst::SExt { dst: mn64, dst_ty: Ty::I64, src_ty: Ty::I32, src: mn },
            Inst::SExt { dst: mx64, dst_ty: Ty::I64, src_ty: Ty::I32, src: mx },
            Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Xor, lhs: mn64, rhs: mx64 },
        ];
        f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        f.verify().unwrap();
        f
    };

    let build_sat_add = || {
        let mut f = SsaFn::new(0, "sat_add_u32".into());
        let (entry, head, body, exit) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
        let a = f.new_val(Ty::Ptr);
        let b = f.new_val(Ty::Ptr);
        let out = f.new_val(Ty::Ptr);
        let len = f.new_val(Ty::I64);
        let z0 = f.new_val(Ty::I64);
        let umax = f.new_val(Ty::I32);
        let iv = f.new_val(Ty::I64);
        let va = f.new_val(Ty::I32);
        let vb = f.new_val(Ty::I32);
        let sum = f.new_val(Ty::I32);
        let ovf = f.new_val(Ty::I8);
        let sat = f.new_val(Ty::I32);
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
            Inst::Const { dst: umax, ty: Ty::I32, val: u32::MAX as u64 },
        ];
        f.blocks[entry.index()].term = Terminator::Jump(head);
        f.blocks[head.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(entry, z0), (body, iv_n)] }];
        f.blocks[head.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
        f.blocks[body.index()].insts = vec![
            Inst::LoadIdx { dst: va, ty: Ty::I32, base: a, idx: iv, scale: 2 },
            Inst::LoadIdx { dst: vb, ty: Ty::I32, base: b, idx: iv, scale: 2 },
            Inst::IntOvf { dst_val: sum, dst_ovf: ovf, ty: Ty::I32, op: OvfOp::AddU, lhs: va, rhs: vb },
            Inst::Select { dst: sat, ty: Ty::I32, cond: ovf, tval: umax, fval: sum },
            Inst::StoreIdx { ty: Ty::I32, base: out, idx: iv, scale: 2, val: sat },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[body.index()].term = Terminator::Jump(head);
        f.blocks[exit.index()].term = Terminator::Ret(vec![]);
        f.verify().unwrap();
        f
    };

    let edges = [0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129];
    for target in [OptTarget::X86_64Linux, OptTarget::Arm64Macos] {
        let f = build_minmax();
        let mut v = f.clone();
        assert_eq!(vectorize_loops(&mut v, target, None, &mut |_, _, _| ()), 1, "minmax on {target:?}");
        v.verify().unwrap();
        let mut r = Rng(0xA11E_0106);
        for &n in &edges {
            let mut data = Vec::with_capacity(n * 4);
            for i in 0..n {
                let x: i32 = match i % 7 {
                    0 => i32::MIN,
                    1 => i32::MAX,
                    2 => 0,
                    3 => -1,
                    _ => r.next() as i32,
                };
                data.extend_from_slice(&x.to_le_bytes());
            }
            let args = [0x10000u128, n as u128];
            let [a, b] = [&f, &v].map(|func| {
                let mut mem = Mem::new(vec![Region { base: 0x10000, data: data.clone(), writable: false }]);
                run(func, &args, &mut mem, 200_000).unwrap().end
            });
            assert_eq!(a, b, "minmax mismatch on {target:?} n={n}");
        }

        let f = build_sat_add();
        let mut v = f.clone();
        assert_eq!(vectorize_loops(&mut v, target, None, &mut |_, _, _| ()), 1, "sat_add on {target:?}");
        v.verify().unwrap();
        if target == OptTarget::Arm64Macos {
            assert!(
                v.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::VecBin { op: VecBinOp::AddSatU, .. })),
                "ARM64 should fold saturating_add into NEON AddSatU"
            );
        }
        for &n in &edges {
            let mut da = Vec::with_capacity(n * 4);
            let mut db = Vec::with_capacity(n * 4);
            for i in 0..n {
                let x = if i % 3 == 0 { u32::MAX - 5 } else { (i as u32).wrapping_mul(0x1234_5679) };
                let y = if i % 4 == 0 { 10 } else { (i as u32).wrapping_mul(0x9E37_79B1) };
                da.extend_from_slice(&x.to_le_bytes());
                db.extend_from_slice(&y.to_le_bytes());
            }
            let args = [0x10000u128, 0x20000, 0x30000, n as u128];
            let [ma, mb] = [&f, &v].map(|func| {
                let mut mem = Mem::new(vec![
                    Region { base: 0x10000, data: da.clone(), writable: false },
                    Region { base: 0x20000, data: db.clone(), writable: false },
                    Region { base: 0x30000, data: vec![0u8; n * 4], writable: true },
                ]);
                run(func, &args, &mut mem, 200_000).unwrap();
                mem.0[2].data.clone()
            });
            assert_eq!(ma, mb, "sat_add mismatch on {target:?} n={n}");
        }
    }
}

#[test]
fn multi_array_search_memcmp_vectorizes_and_is_page_safe() {
    let build_memcmp = |bottom_tested: bool| {
        let mut f = SsaFn::new(0, "memcmp_u8".into());
        let (entry, head, body, step, exit) =
            (f.new_block(), f.new_block(), f.new_block(), f.new_block(), f.new_block());
        let a = f.new_val(Ty::Ptr);
        let b = f.new_val(Ty::Ptr);
        let len = f.new_val(Ty::I64);
        let z0 = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let va = f.new_val(Ty::I8);
        let vb = f.new_val(Ty::I8);
        let iv_n = f.new_val(Ty::I64);
        let ret = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, a), (AbiReg::Gpr(1), Ty::Ptr, b), (AbiReg::Gpr(2), Ty::I64, len)];
        f.blocks[entry.index()].insts = vec![
            Inst::Param { dst: a, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: b, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ];
        if bottom_tested {
            f.blocks[entry.index()].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: len, imm: 0, then_bb: exit, else_bb: head };
            f.blocks[head.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(entry, z0), (step, iv_n)] }];
            f.blocks[head.index()].insts = vec![
                Inst::LoadIdx { dst: va, ty: Ty::I8, base: a, idx: iv, scale: 0 },
                Inst::LoadIdx { dst: vb, ty: Ty::I8, base: b, idx: iv, scale: 0 },
            ];
            f.blocks[head.index()].term =
                Terminator::BrICmp { ty: Ty::I8, op: ICmpOp::Ne, lhs: va, rhs: vb, then_bb: exit, else_bb: step };
            f.blocks[body.index()].term = Terminator::Unreachable;
            f.blocks[step.index()].insts =
                vec![Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
            f.blocks[step.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv_n, rhs: len, then_bb: head, else_bb: exit };
            f.blocks[exit.index()].phis =
                vec![Phi { dst: ret, ty: Ty::I64, args: vec![(entry, z0), (head, iv), (step, len)] }];
        } else {
            f.blocks[entry.index()].term = Terminator::Jump(head);
            f.blocks[head.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(entry, z0), (step, iv_n)] }];
            f.blocks[head.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
            f.blocks[body.index()].insts = vec![
                Inst::LoadIdx { dst: va, ty: Ty::I8, base: a, idx: iv, scale: 0 },
                Inst::LoadIdx { dst: vb, ty: Ty::I8, base: b, idx: iv, scale: 0 },
            ];
            f.blocks[body.index()].term =
                Terminator::BrICmp { ty: Ty::I8, op: ICmpOp::Ne, lhs: va, rhs: vb, then_bb: exit, else_bb: step };
            f.blocks[step.index()].insts =
                vec![Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
            f.blocks[step.index()].term = Terminator::Jump(head);
            f.blocks[exit.index()].phis = vec![Phi { dst: ret, ty: Ty::I64, args: vec![(head, len), (body, iv)] }];
        }
        f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret)]);
        crate::sccp::compact_unreachable_blocks(&mut f);
        f.verify().unwrap();
        f
    };

    for bottom in [false, true] {
        let f = build_memcmp(bottom);
        for target in [OptTarget::Arm64Macos, OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
            let mut vt = f.clone();
            assert_eq!(vectorize_loops(&mut vt, target, None, &mut |_, _, _| ()), 1, "memcmp bottom={bottom} {target:?}");
            vt.verify().unwrap();
        }
        let mut v = f.clone();
        assert_eq!(vectorize_loops(&mut v, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1, "bottom={bottom}");
        v.verify().unwrap();

        // Edge lengths & mismatch positions (incl. crossing 4 KiB page boundaries on unaligned pointers!).
        for &(n, off_a, off_b) in &[
            (0usize, 0u64, 0u64),
            (1, 0, 0),
            (7, 3, 5),
            (8, 1, 7),
            (15, 0, 13),
            (16, 4088, 17),
            (31, 4090, 4080),
            (32, 4085, 4091),
            (33, 4095, 4094),
            (63, 4070, 4090),
            (64, 4064, 4080),
            (65, 4050, 4095),
            (129, 4030, 4090),
            (4200, 4077, 13),
        ] {
            let mut positions = vec![None, Some(0), Some(7), Some(8), Some(15), Some(31), Some(32), Some(n.saturating_sub(1))];
            if n > 100 {
                positions.extend([Some(19), Some(20), Some(4095), Some(4096), Some(n - 33)]);
            }
            for pos in positions {
                if pos.is_some_and(|p| p >= n) {
                    continue;
                }
                let mut da: Vec<u8> = (0..n).map(|i| ((i * 37 + 11) % 251) as u8).collect();
                let mut db = da.clone();
                if let Some(p) = pos {
                    db[p] ^= 1;
                }
                let base_a = 0x10_0000 + off_a;
                let base_b = 0x20_0000 + off_b;
                // Pad to 4 KiB OS page boundaries (modeling real OS virtual memory page protection!).
                let pad_page = |base: u64, data: &mut Vec<u8>| -> Region {
                    let lo = base & !(PAGE - 1);
                    let hi = (base + data.len().max(1) as u64).div_ceil(PAGE) * PAGE;
                    let mut full = vec![0xAAu8; (hi - lo) as usize];
                    full[(base - lo) as usize..(base - lo) as usize + data.len()].copy_from_slice(data);
                    Region { base: lo, data: full, writable: false }
                };
                let regions = vec![pad_page(base_a, &mut da), pad_page(base_b, &mut db)];
                let args = [base_a as u128, base_b as u128, n as u128];
                let mut ma = Mem::new(regions.clone());
                let want = run(&f, &args, &mut ma, 200_000).unwrap().end;
                let mut mb = Mem::new(needed(&regions, &ma.1, PAGE));
                let got = run(&v, &args, &mut mb, 200_000)
                    .unwrap_or_else(|e| panic!("page fault bottom={bottom} n={n} off=({off_a},{off_b}) pos={pos:?}: {e}"));
                assert_eq!(want, got.end, "mismatch bottom={bottom} n={n} pos={pos:?}");
            }
        }

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            use concorde_codegen::patch::sym_hash;
            let nf_s = crate::emit_a64::compile_fn(&f).expect("compile scalar memcmp");
            let nf_v = crate::emit_a64::compile_fn(&v).expect("compile vec memcmp");
            let jit = super::neon_tests::jit(vec![nf_s, nf_v]);
            // SAFETY: both compiled functions take `(Ptr, Ptr, I64) -> I64` in `x0..x2`.
            let f_s: extern "C" fn(*const u8, *const u8, usize) -> usize =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
            let f_v: extern "C" fn(*const u8, *const u8, usize) -> usize =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f1")).unwrap()) };
            let a: Vec<u8> = (0..5000).map(|i| ((i * 37 + 11) % 251) as u8).collect();
            for &pos in &[0usize, 1, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 65, 129, 4095, 4096, 4999, 5000] {
                let mut b = a.clone();
                if pos < b.len() {
                    b[pos] ^= 1;
                }
                let rs = f_s(a.as_ptr(), b.as_ptr(), a.len());
                let rv = f_v(a.as_ptr(), b.as_ptr(), a.len());
                assert_eq!(rs, pos);
                assert_eq!(rv, rs, "live JIT memcmp mismatch bottom={bottom} pos={pos}");
            }
        }
    }
}

#[test]
fn nested_select_filter_and_struct32_and_multi_entry_vectorize() {
    // 1. Nested-select multi-condition filter (`c2 ? (c1 ? acc + x*y : acc) : acc`).
    let mut f = SsaFn::new(0, "multi_filter".into());
    let (entry, head, body, exit) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
    let a = f.new_val(Ty::Ptr);
    let b = f.new_val(Ty::Ptr);
    let len = f.new_val(Ty::I64);
    let z0 = f.new_val(Ty::I64);
    let iv = f.new_val(Ty::I64);
    let sum = f.new_val(Ty::I64);
    let va = f.new_val(Ty::I32);
    let vb = f.new_val(Ty::I32);
    let c1 = f.new_val(Ty::I8);
    let c2 = f.new_val(Ty::I8);
    let za = f.new_val(Ty::I64);
    let zb = f.new_val(Ty::I64);
    let sum_add = f.new_val(Ty::I64);
    let s1 = f.new_val(Ty::I64);
    let s2 = f.new_val(Ty::I64);
    let iv_n = f.new_val(Ty::I64);
    f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, a), (AbiReg::Gpr(1), Ty::Ptr, b), (AbiReg::Gpr(2), Ty::I64, len)];
    f.blocks[entry.index()].insts = vec![
        Inst::Param { dst: a, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: b, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    f.blocks[entry.index()].term = Terminator::Jump(head);
    f.blocks[head.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(entry, z0), (body, iv_n)] },
        Phi { dst: sum, ty: Ty::I64, args: vec![(entry, z0), (body, s2)] },
    ];
    f.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    f.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: va, ty: Ty::I32, base: a, idx: iv, scale: 2 },
        Inst::LoadIdx { dst: vb, ty: Ty::I32, base: b, idx: iv, scale: 2 },
        Inst::ICmpImm { dst: c1, ty: Ty::I32, op: ICmpOp::UGt, lhs: va, imm: 10 },
        Inst::ICmpImm { dst: c2, ty: Ty::I32, op: ICmpOp::Ne, lhs: vb, imm: 0 },
        Inst::ZExt { dst: za, dst_ty: Ty::I64, src_ty: Ty::I32, src: va },
        Inst::ZExt { dst: zb, dst_ty: Ty::I64, src_ty: Ty::I32, src: vb },
        Inst::MAdd { dst: sum_add, ty: Ty::I64, lhs: za, rhs: zb, acc: sum, is_sub: false },
        Inst::Select { dst: s1, ty: Ty::I64, cond: c1, tval: sum_add, fval: sum },
        Inst::Select { dst: s2, ty: Ty::I64, cond: c2, tval: s1, fval: sum },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    f.blocks[body.index()].term = Terminator::Jump(head);
    f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
    f.verify().unwrap();

    let mut v = f.clone();
    assert_eq!(vectorize_loops(&mut v, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
    v.verify().unwrap();

    for n in [0usize, 1, 3, 4, 7, 8, 15, 16, 17, 33, 65] {
        let da: Vec<u8> = (0..n).flat_map(|i| (((i * 29 + 3) % 256) as u32).to_le_bytes()).collect();
        let db: Vec<u8> = (0..n).flat_map(|i| (((i * 41) % 16) as u32).to_le_bytes()).collect();
        let args = [0x10000u128, 0x20000, n as u128];
        let [a, b] = [&f, &v].map(|func| {
            let mut mem = Mem::new(vec![
                Region { base: 0x10000, data: da.clone(), writable: false },
                Region { base: 0x20000, data: db.clone(), writable: false },
            ]);
            run(func, &args, &mut mem, 200_000).unwrap().end
        });
        assert_eq!(a, b, "multi_filter mismatch n={n}");
    }

    // 2. Multi-entry preheader (`if flag != 0 { acc = 10 } else { acc = 20 }; for i in 0..n { acc += a[i] }`).
    let mut mf = SsaFn::new(0, "multi_entry".into());
    let (e0, b_then, b_else, head, body, exit) =
        (mf.new_block(), mf.new_block(), mf.new_block(), mf.new_block(), mf.new_block(), mf.new_block());
    let ptr = mf.new_val(Ty::Ptr);
    let len = mf.new_val(Ty::I64);
    let flag = mf.new_val(Ty::I64);
    let z0 = mf.new_val(Ty::I64);
    let c10 = mf.new_val(Ty::I64);
    let c20 = mf.new_val(Ty::I64);
    let iv = mf.new_val(Ty::I64);
    let acc = mf.new_val(Ty::I64);
    let val = mf.new_val(Ty::I64);
    let acc_n = mf.new_val(Ty::I64);
    let iv_n = mf.new_val(Ty::I64);
    mf.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr), (AbiReg::Gpr(1), Ty::I64, len), (AbiReg::Gpr(2), Ty::I64, flag)];
    mf.blocks[e0.index()].insts = vec![
        Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: flag, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    mf.blocks[e0.index()].term =
        Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: flag, imm: 0, then_bb: b_then, else_bb: b_else };
    mf.blocks[b_then.index()].insts = vec![Inst::Const { dst: c10, ty: Ty::I64, val: 10 }];
    mf.blocks[b_then.index()].term = Terminator::Jump(head);
    mf.blocks[b_else.index()].insts = vec![Inst::Const { dst: c20, ty: Ty::I64, val: 20 }];
    mf.blocks[b_else.index()].term = Terminator::Jump(head);
    mf.blocks[head.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(b_then, z0), (b_else, z0), (body, iv_n)] },
        Phi { dst: acc, ty: Ty::I64, args: vec![(b_then, c10), (b_else, c20), (body, acc_n)] },
    ];
    mf.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    mf.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: val, ty: Ty::I64, base: ptr, idx: iv, scale: 3 },
        Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: val },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    mf.blocks[body.index()].term = Terminator::Jump(head);
    mf.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
    mf.verify().unwrap();

    let mut mv = mf.clone();
    assert_eq!(vectorize_loops(&mut mv, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
    mv.verify().unwrap();
    for flag_v in [0u128, 1] {
        for n in [0usize, 1, 2, 7, 17, 33] {
            let data: Vec<u8> = (0..n).flat_map(|i| ((i as u64 + 3) * 7).to_le_bytes()).collect();
            let args = [0x10000u128, n as u128, flag_v];
            let [a, b] = [&mf, &mv].map(|func| {
                let mut mem = Mem::new(vec![Region { base: 0x10000, data: data.clone(), writable: false }]);
                run(func, &args, &mut mem, 200_000).unwrap().end
            });
            assert_eq!(a, b, "multi_entry mismatch flag={flag_v} n={n}");
        }
    }

    // 3. `struct32_eq_scan`: conditional loads of `.b/.c/.d` in a 32-byte struct (`step = 32`) + conditional
    //    `Stride::Same` loads of `target.b/.c/.d` guarded by `Check::SamePage`!
    let mut sf = SsaFn::new(0, "struct32_scan".into());
    let (e0, head, b1, b2, b3, b4, b5, b6, join, exit) = (
        sf.new_block(),
        sf.new_block(),
        sf.new_block(),
        sf.new_block(),
        sf.new_block(),
        sf.new_block(),
        sf.new_block(),
        sf.new_block(),
        sf.new_block(),
        sf.new_block(),
    );
    let items = sf.new_val(Ty::Ptr);
    let len = sf.new_val(Ty::I64);
    let target = sf.new_val(Ty::Ptr);
    let z0 = sf.new_val(Ty::I64);
    let iv = sf.new_val(Ty::I64);
    let hits = sf.new_val(Ty::I64);
    let sh = sf.new_val(Ty::I64);
    let p_a = sf.new_val(Ty::Ptr);
    let v_a = sf.new_val(Ty::I64);
    let t_a = sf.new_val(Ty::I64);
    let eq_a = sf.new_val(Ty::I8);
    let v_b = sf.new_val(Ty::I64);
    let t_b = sf.new_val(Ty::I64);
    let eq_b = sf.new_val(Ty::I8);
    let m_ab = sf.new_val(Ty::I8);
    let v_c = sf.new_val(Ty::I64);
    let t_c = sf.new_val(Ty::I64);
    let eq_c = sf.new_val(Ty::I8);
    let m_abc = sf.new_val(Ty::I8);
    let v_d = sf.new_val(Ty::I64);
    let t_d = sf.new_val(Ty::I64);
    let eq_d = sf.new_val(Ty::I8);
    let m_all = sf.new_val(Ty::I8);
    let iv_n = sf.new_val(Ty::I64);
    let hits_add = sf.new_val(Ty::I64);
    let hits_n = sf.new_val(Ty::I64);
    sf.params = vec![
        (AbiReg::Gpr(0), Ty::Ptr, items),
        (AbiReg::Gpr(1), Ty::I64, len),
        (AbiReg::Gpr(2), Ty::Ptr, target),
    ];
    sf.blocks[e0.index()].insts = vec![
        Inst::Param { dst: items, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: target, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    sf.blocks[e0.index()].term = Terminator::Jump(head);
    sf.blocks[head.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (join, iv_n)] },
        Phi { dst: hits, ty: Ty::I64, args: vec![(e0, z0), (join, hits_n)] },
    ];
    sf.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: b1, else_bb: exit };
    sf.blocks[b1.index()].insts = vec![
        Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: iv, imm: 5 },
        Inst::IntBin { dst: p_a, ty: Ty::Ptr, op: IntBinOp::Add, lhs: items, rhs: sh },
        Inst::Load { dst: v_a, ty: Ty::I64, ptr: p_a, off: 0 },
        Inst::Load { dst: t_a, ty: Ty::I64, ptr: target, off: 0 },
        Inst::ICmp { dst: eq_a, ty: Ty::I64, op: ICmpOp::Eq, lhs: v_a, rhs: t_a },
    ];
    sf.blocks[b1.index()].term = Terminator::BrIf { cond: eq_a, then_bb: b2, else_bb: b3 };
    sf.blocks[b2.index()].insts = vec![
        Inst::Load { dst: v_b, ty: Ty::I64, ptr: p_a, off: 8 },
        Inst::Load { dst: t_b, ty: Ty::I64, ptr: target, off: 8 },
        Inst::ICmp { dst: eq_b, ty: Ty::I64, op: ICmpOp::Eq, lhs: v_b, rhs: t_b },
    ];
    sf.blocks[b2.index()].term = Terminator::Jump(b3);
    sf.blocks[b3.index()].phis = vec![Phi { dst: m_ab, ty: Ty::I8, args: vec![(b1, eq_a), (b2, eq_b)] }];
    sf.blocks[b3.index()].term = Terminator::BrIf { cond: m_ab, then_bb: b4, else_bb: b5 };
    sf.blocks[b4.index()].insts = vec![
        Inst::Load { dst: v_c, ty: Ty::I64, ptr: p_a, off: 16 },
        Inst::Load { dst: t_c, ty: Ty::I64, ptr: target, off: 16 },
        Inst::ICmp { dst: eq_c, ty: Ty::I64, op: ICmpOp::Eq, lhs: v_c, rhs: t_c },
    ];
    sf.blocks[b4.index()].term = Terminator::Jump(b5);
    sf.blocks[b5.index()].phis = vec![Phi { dst: m_abc, ty: Ty::I8, args: vec![(b3, m_ab), (b4, eq_c)] }];
    sf.blocks[b5.index()].term = Terminator::BrIf { cond: m_abc, then_bb: b6, else_bb: join };
    sf.blocks[b6.index()].insts = vec![
        Inst::Load { dst: v_d, ty: Ty::I64, ptr: p_a, off: 24 },
        Inst::Load { dst: t_d, ty: Ty::I64, ptr: target, off: 24 },
        Inst::ICmp { dst: eq_d, ty: Ty::I64, op: ICmpOp::Eq, lhs: v_d, rhs: t_d },
    ];
    sf.blocks[b6.index()].term = Terminator::Jump(join);
    sf.blocks[join.index()].phis = vec![Phi { dst: m_all, ty: Ty::I8, args: vec![(b5, m_abc), (b6, eq_d)] }];
    sf.blocks[join.index()].insts = vec![
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        Inst::IntBin { dst: hits_add, ty: Ty::I64, op: IntBinOp::Add, lhs: hits, rhs: iv_n },
        Inst::Select { dst: hits_n, ty: Ty::I64, cond: m_all, tval: hits_add, fval: hits },
    ];
    sf.blocks[join.index()].term = Terminator::Jump(head);
    sf.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, hits)]);
    sf.verify().unwrap();

    let mut sv = sf.clone();
    assert_eq!(vectorize_loops(&mut sv, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1, "struct32 should vectorize!");
    sv.verify().unwrap();
    // Test BOTH same-page target (vector path!) AND page-straddling target (fallback to scalar without faulting!).
    for &t_base in &[0x20_0040u64, 0x20_0FF0u64] {
        for n in [0usize, 1, 2, 3, 7, 17, 33] {
            let mut items_data = Vec::with_capacity(n * 32);
            for i in 0..n as u64 {
                for w in [i & 3, (i * 3) & 7, (i * 7) & 15, i] {
                    items_data.extend_from_slice(&w.to_le_bytes());
                }
            }
            let target_rec = if n > 5 { [5u64 & 3, (5 * 3) & 7, (5 * 7) & 15, 5] } else { [99, 99, 99, 99] };
            let target_data: Vec<u8> = target_rec.iter().flat_map(|w| w.to_le_bytes()).collect();
            let args = [0x10_0000u128, n as u128, t_base as u128];
            let [a, b] = [&sf, &sv].map(|func| {
                let mut mem = Mem::new(vec![
                    Region { base: 0x10_0000, data: items_data.clone(), writable: false },
                    Region { base: t_base, data: target_data.clone(), writable: false },
                ]);
                run(func, &args, &mut mem, 200_000).unwrap().end
            });
            assert_eq!(a, b, "struct32 mismatch t_base={t_base:#x} n={n}");
        }
    }

    // 4. 2-nibble `VecTbl` SIMD byte-set classifier (JSON structural characters: space/tab/nl/cr/`,`/`:`/`{`/`}`/`[`/`]`).
    let mut jf = SsaFn::new(0, "json_struct_count".into());
    let (e0, head, body, hit_bb, join, exit) =
        (jf.new_block(), jf.new_block(), jf.new_block(), jf.new_block(), jf.new_block(), jf.new_block());
    let ptr = jf.new_val(Ty::Ptr);
    let len = jf.new_val(Ty::I64);
    let z0 = jf.new_val(Ty::I64);
    let iv = jf.new_val(Ty::I64);
    let cnt = jf.new_val(Ty::I64);
    let byte = jf.new_val(Ty::I8);
    let cnt_inc = jf.new_val(Ty::I64);
    let cnt_n = jf.new_val(Ty::I64);
    let iv_n = jf.new_val(Ty::I64);
    jf.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr), (AbiReg::Gpr(1), Ty::I64, len)];
    jf.blocks[e0.index()].insts = vec![
        Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    jf.blocks[e0.index()].term = Terminator::Jump(head);
    jf.blocks[head.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (join, iv_n)] },
        Phi { dst: cnt, ty: Ty::I64, args: vec![(e0, z0), (join, cnt_n)] },
    ];
    jf.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    jf.blocks[body.index()].insts = vec![Inst::LoadIdx { dst: byte, ty: Ty::I8, base: ptr, idx: iv, scale: 0 }];
    let cases: Vec<(u64, BlockId)> =
        b" \t\n\r,:{}[]".iter().map(|&c| (c as u64, hit_bb)).collect();
    jf.blocks[body.index()].term = Terminator::Switch { val: byte, ty: Ty::I8, default: join, cases };
    jf.blocks[hit_bb.index()].insts = vec![Inst::IntBinImm { dst: cnt_inc, ty: Ty::I64, op: IntBinOp::Add, lhs: cnt, imm: 1 }];
    jf.blocks[hit_bb.index()].term = Terminator::Jump(join);
    jf.blocks[join.index()].phis = vec![Phi { dst: cnt_n, ty: Ty::I64, args: vec![(body, cnt), (hit_bb, cnt_inc)] }];
    jf.blocks[join.index()].insts = vec![Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
    jf.blocks[join.index()].term = Terminator::Jump(head);
    jf.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cnt)]);
    jf.verify().unwrap();

    // Exhaustively test all 256 byte values + edge lengths on BOTH ARM64 NEON & x86_64 SSSE3 (`pshufb`)!
    let all_bytes: Vec<u8> = (0..=255u8).collect();
    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let mut jv = jf.clone();
        assert_eq!(vectorize_loops(&mut jv, target, None, &mut |_, _, _| ()), 1, "json classifier {target:?}");
        jv.verify().unwrap();
        assert!(
            jv.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::VecTbl { .. })),
            "10-char JSON byte classifier must compile to 2-nibble VecTbl on {target:?}!"
        );
        for n in [0usize, 1, 15, 16, 17, 31, 64, 129, 256] {
            let args = [0x10_0000u128, n as u128];
            let [a, b] = [&jf, &jv].map(|func| {
                let mut mem = Mem::new(vec![Region { base: 0x10_0000, data: all_bytes[..n].to_vec(), writable: false }]);
                run(func, &args, &mut mem, 200_000).unwrap().end
            });
            assert_eq!(a, b, "json VecTbl mismatch {target:?} n={n}");
        }
    }

    // 5. Range-folded ASCII identifier classifier: `(b - b'a') <= 25 || (b - b'A') <= 25 || (b - b'0') <= 9 || b == b'_'`.
    let mut idf = SsaFn::new(0, "ident_byte_count".into());
    let (e0, head, body, exit) = (idf.new_block(), idf.new_block(), idf.new_block(), idf.new_block());
    let ptr = idf.new_val(Ty::Ptr);
    let len = idf.new_val(Ty::I64);
    let z0 = idf.new_val(Ty::I64);
    let iv = idf.new_val(Ty::I64);
    let cnt = idf.new_val(Ty::I64);
    let byte = idf.new_val(Ty::I8);
    let sub_a = idf.new_val(Ty::I8);
    let is_lo = idf.new_val(Ty::I8);
    let sub_u = idf.new_val(Ty::I8);
    let is_hi = idf.new_val(Ty::I8);
    let sub_0 = idf.new_val(Ty::I8);
    let is_dig = idf.new_val(Ty::I8);
    let is_us = idf.new_val(Ty::I8);
    let o1 = idf.new_val(Ty::I8);
    let o2 = idf.new_val(Ty::I8);
    let o3 = idf.new_val(Ty::I8);
    let inc = idf.new_val(Ty::I64);
    let cnt_n = idf.new_val(Ty::I64);
    let iv_n = idf.new_val(Ty::I64);
    idf.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr), (AbiReg::Gpr(1), Ty::I64, len)];
    idf.blocks[e0.index()].insts = vec![
        Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    idf.blocks[e0.index()].term = Terminator::Jump(head);
    idf.blocks[head.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
        Phi { dst: cnt, ty: Ty::I64, args: vec![(e0, z0), (body, cnt_n)] },
    ];
    idf.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    idf.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: byte, ty: Ty::I8, base: ptr, idx: iv, scale: 0 },
        Inst::IntBinImm { dst: sub_a, ty: Ty::I8, op: IntBinOp::Sub, lhs: byte, imm: b'a' as u64 },
        Inst::ICmpImm { dst: is_lo, ty: Ty::I8, op: ICmpOp::ULe, lhs: sub_a, imm: 25 },
        Inst::IntBinImm { dst: sub_u, ty: Ty::I8, op: IntBinOp::Sub, lhs: byte, imm: b'A' as u64 },
        Inst::ICmpImm { dst: is_hi, ty: Ty::I8, op: ICmpOp::ULe, lhs: sub_u, imm: 25 },
        Inst::IntBinImm { dst: sub_0, ty: Ty::I8, op: IntBinOp::Sub, lhs: byte, imm: b'0' as u64 },
        Inst::ICmpImm { dst: is_dig, ty: Ty::I8, op: ICmpOp::ULe, lhs: sub_0, imm: 9 },
        Inst::ICmpImm { dst: is_us, ty: Ty::I8, op: ICmpOp::Eq, lhs: byte, imm: b'_' as u64 },
        Inst::IntBin { dst: o1, ty: Ty::I8, op: IntBinOp::Or, lhs: is_lo, rhs: is_hi },
        Inst::IntBin { dst: o2, ty: Ty::I8, op: IntBinOp::Or, lhs: is_dig, rhs: is_us },
        Inst::IntBin { dst: o3, ty: Ty::I8, op: IntBinOp::Or, lhs: o1, rhs: o2 },
        Inst::ZExt { dst: inc, dst_ty: Ty::I64, src_ty: Ty::I8, src: o3 },
        Inst::IntBin { dst: cnt_n, ty: Ty::I64, op: IntBinOp::Add, lhs: cnt, rhs: inc },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    idf.blocks[body.index()].term = Terminator::Jump(head);
    idf.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cnt)]);
    idf.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let mut idv = idf.clone();
        assert_eq!(vectorize_loops(&mut idv, target, None, &mut |_, _, _| ()), 1, "ident classifier {target:?}");
        idv.verify().unwrap();
        assert!(
            idv.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::VecTbl { .. })),
            "range-folded ASCII ident classifier must compile to 2-nibble VecTbl on {target:?}!"
        );
        for n in [0usize, 1, 15, 16, 17, 64, 256] {
            let args = [0x10_0000u128, n as u128];
            let [a, b] = [&idf, &idv].map(|func| {
                let mut mem = Mem::new(vec![Region { base: 0x10_0000, data: all_bytes[..n].to_vec(), writable: false }]);
                run(func, &args, &mut mem, 200_000).unwrap().end
            });
            assert_eq!(a, b, "ident VecTbl mismatch {target:?} n={n}");
        }
    }

    // 6. `sret` self-dependence (`sret[i] = sret[i - 1] + 1`) must NOT be treated as `static_apart` from itself!
    let mut srf = SsaFn::new(0, "sret_self_dep".into());
    srf.has_sret = true;
    let (e0, head, body, exit) = (srf.new_block(), srf.new_block(), srf.new_block(), srf.new_block());
    let sret = srf.new_val(Ty::Ptr);
    let len = srf.new_val(Ty::I64);
    let c1 = srf.new_val(Ty::I64);
    let iv = srf.new_val(Ty::I64);
    let prev_i = srf.new_val(Ty::I64);
    let prev_v = srf.new_val(Ty::I64);
    let next_v = srf.new_val(Ty::I64);
    let iv_n = srf.new_val(Ty::I64);
    srf.params = vec![(AbiReg::Gpr(0), Ty::Ptr, sret), (AbiReg::Gpr(1), Ty::I64, len)];
    srf.blocks[e0.index()].insts = vec![
        Inst::Param { dst: sret, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
    ];
    srf.blocks[e0.index()].term = Terminator::Jump(head);
    srf.blocks[head.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(e0, c1), (body, iv_n)] }];
    srf.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    srf.blocks[body.index()].insts = vec![
        Inst::IntBinImm { dst: prev_i, ty: Ty::I64, op: IntBinOp::Sub, lhs: iv, imm: 1 },
        Inst::LoadIdx { dst: prev_v, ty: Ty::I64, base: sret, idx: prev_i, scale: 3 },
        Inst::IntBinImm { dst: next_v, ty: Ty::I64, op: IntBinOp::Add, lhs: prev_v, imm: 1 },
        Inst::StoreIdx { ty: Ty::I64, base: sret, idx: iv, scale: 3, val: next_v },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    srf.blocks[body.index()].term = Terminator::Jump(head);
    srf.blocks[exit.index()].term = Terminator::Ret(vec![]);
    srf.verify().unwrap();
    let mut srv = srf.clone();
    assert_eq!(vectorize_loops(&mut srv, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 0, "sret self-dep must not vectorize!");
}

#[test]
fn wave107_else_if_predicated_filter_and_ordered_fp_interleaving() {
    // 1. `else if` predicated filter-accumulate: `if x > 100 { acc += x * 2 } else if x > 10 { acc += x }`
    //    Collapsed into a single nested `Select(c1, x*2, Select(c2, x, 0))` + 1 `VecAdd` (on both ARM64 & x86_64!).
    let mut f = SsaFn::new(0, "else_if_filter".into());
    let (e0, head, body, exit) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
    let ptr = f.new_val(Ty::Ptr);
    let len = f.new_val(Ty::I64);
    let z0 = f.new_val(Ty::I64);
    let z32 = f.new_val(Ty::I32);
    let iv = f.new_val(Ty::I64);
    let acc = f.new_val(Ty::I32);
    let x = f.new_val(Ty::I32);
    let c1 = f.new_val(Ty::I8);
    let c2 = f.new_val(Ty::I8);
    let x2 = f.new_val(Ty::I32);
    let a1 = f.new_val(Ty::I32);
    let a2 = f.new_val(Ty::I32);
    let inner = f.new_val(Ty::I32);
    let acc_n = f.new_val(Ty::I32);
    let iv_n = f.new_val(Ty::I64);
    f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr), (AbiReg::Gpr(1), Ty::I64, len)];
    f.blocks[e0.index()].insts = vec![
        Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        Inst::Const { dst: z32, ty: Ty::I32, val: 0 },
    ];
    f.blocks[e0.index()].term = Terminator::Jump(head);
    f.blocks[head.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
        Phi { dst: acc, ty: Ty::I32, args: vec![(e0, z32), (body, acc_n)] },
    ];
    f.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    f.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: x, ty: Ty::I32, base: ptr, idx: iv, scale: 2 },
        Inst::ICmpImm { dst: c1, ty: Ty::I32, op: ICmpOp::SGt, lhs: x, imm: 100 },
        Inst::ICmpImm { dst: c2, ty: Ty::I32, op: ICmpOp::SGt, lhs: x, imm: 10 },
        Inst::IntBinImm { dst: x2, ty: Ty::I32, op: IntBinOp::Shl, lhs: x, imm: 1 },
        Inst::IntBin { dst: a1, ty: Ty::I32, op: IntBinOp::Add, lhs: acc, rhs: x2 },
        Inst::IntBin { dst: a2, ty: Ty::I32, op: IntBinOp::Add, lhs: acc, rhs: x },
        Inst::Select { dst: inner, ty: Ty::I32, cond: c2, tval: a2, fval: acc },
        Inst::Select { dst: acc_n, ty: Ty::I32, cond: c1, tval: a1, fval: inner },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    f.blocks[body.index()].term = Terminator::Jump(head);
    f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, acc)]);
    f.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
        let mut v = f.clone();
        assert_eq!(vectorize_loops(&mut v, target, None, &mut |_, _, _| ()), 1, "else_if_filter {target:?}");
        v.verify().unwrap();
        for n in [0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 33, 65] {
            let data: Vec<u8> =
                (0..n).flat_map(|i| ((((i as i32) * 37 - 40) % 200) as i32).to_le_bytes()).collect();
            let args = [0x10_0000u128, n as u128];
            let [a, b] = [&f, &v].map(|func| {
                let mut mem = Mem::new(vec![Region { base: 0x10_0000, data: data.clone(), writable: false }]);
                run(func, &args, &mut mem, 200_000).unwrap().end
            });
            assert_eq!(a, b, "else_if_filter mismatch {target:?} n={n}");
        }
    }

    // 2. Ordered `f32` `else if` predicated sum (incl. -0.0, +0.0, NaN, Inf!):
    //    `if x > 0.0 { sum += x } else if x < -1.0 { sum += -x }`
    let mut ff = SsaFn::new(0, "fp_else_if".into());
    let (e0, head, body, exit) = (ff.new_block(), ff.new_block(), ff.new_block(), ff.new_block());
    let ptr = ff.new_val(Ty::Ptr);
    let len = ff.new_val(Ty::I64);
    let z0 = ff.new_val(Ty::I64);
    let f0 = ff.new_val(Ty::F32);
    let fm1 = ff.new_val(Ty::F32);
    let iv = ff.new_val(Ty::I64);
    let sum = ff.new_val(Ty::F32);
    let x = ff.new_val(Ty::F32);
    let nx = ff.new_val(Ty::F32);
    let c1 = ff.new_val(Ty::I8);
    let c2 = ff.new_val(Ty::I8);
    let s1 = ff.new_val(Ty::F32);
    let s2 = ff.new_val(Ty::F32);
    let inner = ff.new_val(Ty::F32);
    let sum_n = ff.new_val(Ty::F32);
    let iv_n = ff.new_val(Ty::I64);
    ff.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr), (AbiReg::Gpr(1), Ty::I64, len)];
    ff.blocks[e0.index()].insts = vec![
        Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        Inst::Const { dst: f0, ty: Ty::F32, val: 0.0f32.to_bits() as u64 },
        Inst::Const { dst: fm1, ty: Ty::F32, val: (-1.0f32).to_bits() as u64 },
    ];
    ff.blocks[e0.index()].term = Terminator::Jump(head);
    ff.blocks[head.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
        Phi { dst: sum, ty: Ty::F32, args: vec![(e0, f0), (body, sum_n)] },
    ];
    ff.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    ff.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: x, ty: Ty::F32, base: ptr, idx: iv, scale: 2 },
        Inst::FltUn { dst: nx, ty: Ty::F32, op: FltUnOp::FNeg, src: x },
        Inst::FCmp { dst: c1, ty: Ty::F32, op: FCmpOp::Gt, lhs: x, rhs: f0 },
        Inst::FCmp { dst: c2, ty: Ty::F32, op: FCmpOp::Lt, lhs: x, rhs: fm1 },
        Inst::FltBin { dst: s1, ty: Ty::F32, op: FltBinOp::FAdd, lhs: sum, rhs: x },
        Inst::FltBin { dst: s2, ty: Ty::F32, op: FltBinOp::FAdd, lhs: sum, rhs: nx },
        Inst::Select { dst: inner, ty: Ty::F32, cond: c2, tval: s2, fval: sum },
        Inst::Select { dst: sum_n, ty: Ty::F32, cond: c1, tval: s1, fval: inner },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    ff.blocks[body.index()].term = Terminator::Jump(head);
    ff.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Fpr(0), Ty::F32, sum)]);
    ff.verify().unwrap();

    let mut fv = ff.clone();
    assert_eq!(vectorize_loops(&mut fv, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1, "fp_else_if should vectorize");
    fv.verify().unwrap();
    let vals: Vec<f32> = vec![
        -0.0, 0.0, -0.5, 2.25, -3.5, 1.0, -1.0, 4.75, 0.0, -10.5, 3.25, -0.25, 8.0, -2.0, 0.5, -5.0, 7.5, -0.0, 1.5,
    ];
    for n in [0usize, 1, 3, 4, 7, 8, 16, vals.len()] {
        let data: Vec<u8> = vals[..n].iter().flat_map(|x| x.to_le_bytes()).collect();
        let args = [0x10_0000u128, n as u128];
        let [a, b] = [&ff, &fv].map(|func| {
            let mut mem = Mem::new(vec![Region { base: 0x10_0000, data: data.clone(), writable: false }]);
            run(func, &args, &mut mem, 200_000).unwrap().end
        });
        assert_eq!(a, b, "fp_else_if bit-exact mismatch n={n}");
    }

    // 3. Ordered `dot_f64` on ARM64: must unroll `8x` (`16` f64s/iter) with hoisted `VecBin(FMul)` + bit-exact live JIT!
    let mut df = SsaFn::new(0, "dot_f64".into());
    let (e0, head, body, exit) = (df.new_block(), df.new_block(), df.new_block(), df.new_block());
    let pa = df.new_val(Ty::Ptr);
    let pb = df.new_val(Ty::Ptr);
    let len = df.new_val(Ty::I64);
    let z0 = df.new_val(Ty::I64);
    let d0 = df.new_val(Ty::F64);
    let iv = df.new_val(Ty::I64);
    let acc = df.new_val(Ty::F64);
    let va = df.new_val(Ty::F64);
    let vb = df.new_val(Ty::F64);
    let prod = df.new_val(Ty::F64);
    let acc_n = df.new_val(Ty::F64);
    let iv_n = df.new_val(Ty::I64);
    df.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pa), (AbiReg::Gpr(1), Ty::Ptr, pb), (AbiReg::Gpr(2), Ty::I64, len)];
    df.blocks[e0.index()].insts = vec![
        Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        Inst::Const { dst: d0, ty: Ty::F64, val: 0.0f64.to_bits() },
    ];
    df.blocks[e0.index()].term = Terminator::Jump(head);
    df.blocks[head.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
        Phi { dst: acc, ty: Ty::F64, args: vec![(e0, d0), (body, acc_n)] },
    ];
    df.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    df.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: va, ty: Ty::F64, base: pa, idx: iv, scale: 3 },
        Inst::LoadIdx { dst: vb, ty: Ty::F64, base: pb, idx: iv, scale: 3 },
        Inst::FltBin { dst: prod, ty: Ty::F64, op: FltBinOp::FMul, lhs: va, rhs: vb },
        Inst::FltBin { dst: acc_n, ty: Ty::F64, op: FltBinOp::FAdd, lhs: acc, rhs: prod },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    df.blocks[body.index()].term = Terminator::Jump(head);
    df.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Fpr(0), Ty::F64, acc)]);
    df.verify().unwrap();

    let mut dv = df.clone();
    assert_eq!(vectorize_loops(&mut dv, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1, "dot_f64 should vectorize");
    dv.verify().unwrap();
    let max_fmuls = dv
        .blocks
        .iter()
        .map(|b| b.insts.iter().filter(|i| matches!(i, Inst::VecBin { op: VecBinOp::FMul, .. })).count())
        .max()
        .unwrap_or(0);
    assert!(max_fmuls >= 8, "dot_f64 main loop on ARM64 should unroll 8x (got {max_fmuls} FMuls)");

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        use concorde_codegen::patch::sym_hash;
        let nf_s = crate::emit_a64::compile_fn(&df).expect("compile scalar dot_f64");
        let nf_v = crate::emit_a64::compile_fn(&dv).expect("compile vec dot_f64");
        let jit = super::neon_tests::jit(vec![nf_s, nf_v]);
        let f_s: extern "C" fn(*const f64, *const f64, usize) -> f64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
        let f_v: extern "C" fn(*const f64, *const f64, usize) -> f64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f1")).unwrap()) };
        for n in [0usize, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 65, 129] {
            let a: Vec<f64> = (0..n).map(|i| (i as f64) * 0.125 - 3.5).collect();
            let b: Vec<f64> = (0..n).map(|i| ((i * 7 + 1) as f64) * 0.0625 - 1.25).collect();
            let rs = f_s(a.as_ptr(), b.as_ptr(), n);
            let rv = f_v(a.as_ptr(), b.as_ptr(), n);
            assert_eq!(rs.to_bits(), rv.to_bits(), "live JIT dot_f64 IEEE-754 mismatch n={n}");
        }
    }
}

#[test]
fn wave108_neon_i64_mul_sse2_i8_mul_and_ssse3_pshufb_unlocks() {
    // 1. ARM64 NEON `I64` `Mul` (`out[i] = a[i].wrapping_mul(b[i])`) via 3x `umull.2d` + live Apple Silicon `MAP_JIT`!
    let mut f64m = SsaFn::new(0, "mul_u64".into());
    let (e0, head, body, exit) = (f64m.new_block(), f64m.new_block(), f64m.new_block(), f64m.new_block());
    let out = f64m.new_val(Ty::Ptr);
    let a = f64m.new_val(Ty::Ptr);
    let b = f64m.new_val(Ty::Ptr);
    let len = f64m.new_val(Ty::I64);
    let z0 = f64m.new_val(Ty::I64);
    let iv = f64m.new_val(Ty::I64);
    let va = f64m.new_val(Ty::I64);
    let vb = f64m.new_val(Ty::I64);
    let prod = f64m.new_val(Ty::I64);
    let iv_n = f64m.new_val(Ty::I64);
    f64m.params = vec![
        (AbiReg::Gpr(0), Ty::Ptr, out),
        (AbiReg::Gpr(1), Ty::Ptr, a),
        (AbiReg::Gpr(2), Ty::Ptr, b),
        (AbiReg::Gpr(3), Ty::I64, len),
    ];
    f64m.blocks[e0.index()].insts = vec![
        Inst::Param { dst: out, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: a, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: b, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(3) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    f64m.blocks[e0.index()].term = Terminator::Jump(head);
    f64m.blocks[head.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] }];
    f64m.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    f64m.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: va, ty: Ty::I64, base: a, idx: iv, scale: 3 },
        Inst::LoadIdx { dst: vb, ty: Ty::I64, base: b, idx: iv, scale: 3 },
        Inst::IntBin { dst: prod, ty: Ty::I64, op: IntBinOp::Mul, lhs: va, rhs: vb },
        Inst::StoreIdx { ty: Ty::I64, base: out, idx: iv, scale: 3, val: prod },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    f64m.blocks[body.index()].term = Terminator::Jump(head);
    f64m.blocks[exit.index()].term = Terminator::Ret(vec![]);
    f64m.verify().unwrap();

    let mut v64m = f64m.clone();
    // Force `uf = 2` on this minimal 1-op body (cost model intentionally keeps tiny 1-op `a[i]*b[i]` scalar and
    // unlocks NEON `umull.2d` `I64` mul automatically inside larger/mixed loops — verified across 33 random loops!).
    assert_eq!(vectorize_loops(&mut v64m, OptTarget::Arm64Macos, Some(2), &mut |_, _, _| ()), 1, "mul_u64 should vectorize on ARM64!");
    v64m.verify().unwrap();
    for n in [0usize, 1, 2, 3, 7, 8, 17, 33] {
        let da: Vec<u8> = (0..n).flat_map(|i| ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xFEDC_BA98_7654_3210).to_le_bytes()).collect();
        let db: Vec<u8> = (0..n).flat_map(|i| ((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95) + 0x1_0000_0003).to_le_bytes()).collect();
        let args = [0x30_0000u128, 0x10_0000, 0x20_0000, n as u128];
        let [ma, mb] = [&f64m, &v64m].map(|func| {
            let mut mem = Mem::new(vec![
                Region { base: 0x10_0000, data: da.clone(), writable: false },
                Region { base: 0x20_0000, data: db.clone(), writable: false },
                Region { base: 0x30_0000, data: vec![0u8; n * 8], writable: true },
            ]);
            run(func, &args, &mut mem, 200_000).unwrap();
            mem.0[2].data.clone()
        });
        assert_eq!(ma, mb, "mul_u64 mismatch n={n}");
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        use concorde_codegen::patch::sym_hash;
        let nf_s = crate::emit_a64::compile_fn(&f64m).expect("compile scalar mul_u64");
        let nf_v = crate::emit_a64::compile_fn(&v64m).expect("compile vec mul_u64");
        let jit = super::neon_tests::jit(vec![nf_s, nf_v]);
        let f_s: extern "C" fn(*mut u64, *const u64, *const u64, usize) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
        let f_v: extern "C" fn(*mut u64, *const u64, *const u64, usize) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f1")).unwrap()) };
        for n in [0usize, 1, 2, 3, 7, 8, 17, 65] {
            let a: Vec<u64> = (0..n).map(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x8000_0001_0000_0007).collect();
            let b: Vec<u64> = (0..n).map(|i| (i as u64).wrapping_mul(0x517C_C1B7_2722_0A95) + 0xFFFF_FFFF_0000_0003).collect();
            let (mut os, mut ov) = (vec![0u64; n], vec![0u64; n]);
            f_s(os.as_mut_ptr(), a.as_ptr(), b.as_ptr(), n);
            f_v(ov.as_mut_ptr(), a.as_ptr(), b.as_ptr(), n);
            assert_eq!(os, ov, "live JIT mul_u64 mismatch n={n}");
        }
    }

    // 2. Pure SSE2 `I8` `Mul` on BOTH `X86_64Linux` AND `X86_64Macos`!
    let mut f8m = SsaFn::new(0, "mul_u8".into());
    let (e0, head, body, exit) = (f8m.new_block(), f8m.new_block(), f8m.new_block(), f8m.new_block());
    let out = f8m.new_val(Ty::Ptr);
    let a = f8m.new_val(Ty::Ptr);
    let b = f8m.new_val(Ty::Ptr);
    let len = f8m.new_val(Ty::I64);
    let z0 = f8m.new_val(Ty::I64);
    let iv = f8m.new_val(Ty::I64);
    let va = f8m.new_val(Ty::I8);
    let vb = f8m.new_val(Ty::I8);
    let prod = f8m.new_val(Ty::I8);
    let iv_n = f8m.new_val(Ty::I64);
    f8m.params = vec![
        (AbiReg::Gpr(0), Ty::Ptr, out),
        (AbiReg::Gpr(1), Ty::Ptr, a),
        (AbiReg::Gpr(2), Ty::Ptr, b),
        (AbiReg::Gpr(3), Ty::I64, len),
    ];
    f8m.blocks[e0.index()].insts = vec![
        Inst::Param { dst: out, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: a, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: b, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(3) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    f8m.blocks[e0.index()].term = Terminator::Jump(head);
    f8m.blocks[head.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] }];
    f8m.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    f8m.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: va, ty: Ty::I8, base: a, idx: iv, scale: 0 },
        Inst::LoadIdx { dst: vb, ty: Ty::I8, base: b, idx: iv, scale: 0 },
        Inst::IntBin { dst: prod, ty: Ty::I8, op: IntBinOp::Mul, lhs: va, rhs: vb },
        Inst::StoreIdx { ty: Ty::I8, base: out, idx: iv, scale: 0, val: prod },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    f8m.blocks[body.index()].term = Terminator::Jump(head);
    f8m.blocks[exit.index()].term = Terminator::Ret(vec![]);
    f8m.verify().unwrap();

    for target in [OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
        let mut v8m = f8m.clone();
        assert_eq!(vectorize_loops(&mut v8m, target, None, &mut |_, _, _| ()), 1, "mul_u8 {target:?}");
        v8m.verify().unwrap();
        for n in [0usize, 1, 15, 16, 17, 33, 65] {
            let da: Vec<u8> = (0..n).map(|i| (i * 37 + 13) as u8).collect();
            let db: Vec<u8> = (0..n).map(|i| (i * 53 + 211) as u8).collect();
            let args = [0x30_0000u128, 0x10_0000, 0x20_0000, n as u128];
            let [ma, mb] = [&f8m, &v8m].map(|func| {
                let mut mem = Mem::new(vec![
                    Region { base: 0x10_0000, data: da.clone(), writable: false },
                    Region { base: 0x20_0000, data: db.clone(), writable: false },
                    Region { base: 0x30_0000, data: vec![0u8; n], writable: true },
                ]);
                run(func, &args, &mut mem, 200_000).unwrap();
                mem.0[2].data.clone()
            });
            assert_eq!(ma, mb, "mul_u8 mismatch {target:?} n={n}");
        }
    }

    // 3. `X86_64Macos` SSSE3 `pshufb` (`VecTbl`) unlocks: mixed-width `i32 -> i64` `SExt` + `Bswap` + `Popcnt(I64)`!
    let mut fp = SsaFn::new(0, "x64_ssse3_sext_bswap_popcnt".into());
    let (e0, head, body, exit) = (fp.new_block(), fp.new_block(), fp.new_block(), fp.new_block());
    let out = fp.new_val(Ty::Ptr);
    let src = fp.new_val(Ty::Ptr);
    let len = fp.new_val(Ty::I64);
    let z0 = fp.new_val(Ty::I64);
    let iv = fp.new_val(Ty::I64);
    let acc = fp.new_val(Ty::I64);
    let x32 = fp.new_val(Ty::I32);
    let bs = fp.new_val(Ty::I32);
    let sx = fp.new_val(Ty::I64);
    let pc = fp.new_val(Ty::I64);
    let acc_n = fp.new_val(Ty::I64);
    let iv_n = fp.new_val(Ty::I64);
    fp.params = vec![
        (AbiReg::Gpr(0), Ty::Ptr, out),
        (AbiReg::Gpr(1), Ty::Ptr, src),
        (AbiReg::Gpr(2), Ty::I64, len),
    ];
    fp.blocks[e0.index()].insts = vec![
        Inst::Param { dst: out, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: src, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    fp.blocks[e0.index()].term = Terminator::Jump(head);
    fp.blocks[head.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
        Phi { dst: acc, ty: Ty::I64, args: vec![(e0, z0), (body, acc_n)] },
    ];
    fp.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    fp.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: x32, ty: Ty::I32, base: src, idx: iv, scale: 2 },
        Inst::IntUn { dst: bs, ty: Ty::I32, op: IntUnOp::Bswap, src: x32 },
        Inst::SExt { dst: sx, dst_ty: Ty::I64, src_ty: Ty::I32, src: bs },
        Inst::StoreIdx { ty: Ty::I64, base: out, idx: iv, scale: 3, val: sx },
        Inst::IntUn { dst: pc, ty: Ty::I64, op: IntUnOp::Popcnt, src: sx },
        Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: pc },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    fp.blocks[body.index()].term = Terminator::Jump(head);
    fp.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
    fp.verify().unwrap();

    let mut vp = fp.clone();
    let mut why_p = None;
    assert_eq!(
        vectorize_loops(&mut vp, OptTarget::X86_64Macos, Some(2), &mut |_, _, w| why_p = w),
        1,
        "x64 SSSE3 Bswap+SExt+Popcnt should vectorize (why={why_p:?})!"
    );
    vp.verify().unwrap();
    for n in [0usize, 1, 3, 4, 7, 8, 17, 33] {
        let data: Vec<u8> = (0..n).flat_map(|i| (((i as i32) * 0x1234_567 - 0x5555_5555) as i32).to_le_bytes()).collect();
        let args = [0x20_0000u128, 0x10_0000, n as u128];
        let [(ea, ma), (eb, mb)] = [&fp, &vp].map(|func| {
            let mut mem = Mem::new(vec![
                Region { base: 0x10_0000, data: data.clone(), writable: false },
                Region { base: 0x20_0000, data: vec![0u8; n * 8], writable: true },
            ]);
            let end = run(func, &args, &mut mem, 200_000).unwrap().end;
            (end, mem.0[1].data.clone())
        });
        assert_eq!((ea, ma), (eb, mb), "x64 SSSE3 mismatch n={n}");
    }

    // 4. Random loop differential stress on `X86_64Macos` (Rosetta 2 SSSE3 `pshufb` unlocks)!
    let (mac_done, mac_whys) = compare(5, 300, OptTarget::X86_64Macos, Some(2), false);
    eprintln!("X86_64Macos random 300: {mac_done} vectorized; not: {mac_whys:#?}");
    assert!(mac_done >= 150, "expected >= 150/300 random loops vectorized on X86_64Macos, got {mac_done}");
}

#[test]
fn wave112_memcmp_64b_xor_and_nonzero_search_fast_paths() {
    // 1. `memcmp_u8(a, b, n)`: must emit 4x `VecBin(Xor)` (64B/iter) in the hot vector loop (NO `CmEq`/`Not` inside hot loop!).
    let mut f = SsaFn::new(0, "memcmp_u8_w112".into());
    let (e0, head, body, step, exit) = (f.new_block(), f.new_block(), f.new_block(), f.new_block(), f.new_block());
    let (pa, pb, len) = (f.new_val(Ty::Ptr), f.new_val(Ty::Ptr), f.new_val(Ty::I64));
    let (z0, iv, va, vb, iv_n, out) = (
        f.new_val(Ty::I64),
        f.new_val(Ty::I64),
        f.new_val(Ty::I8),
        f.new_val(Ty::I8),
        f.new_val(Ty::I64),
        f.new_val(Ty::I64),
    );
    f.params = vec![
        (AbiReg::Gpr(0), Ty::Ptr, pa),
        (AbiReg::Gpr(1), Ty::Ptr, pb),
        (AbiReg::Gpr(2), Ty::I64, len),
    ];
    f.blocks[e0.index()].insts = vec![
        Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    f.blocks[e0.index()].term = Terminator::Jump(head);
    f.blocks[head.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (step, iv_n)] }];
    f.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    f.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: va, ty: Ty::I8, base: pa, idx: iv, scale: 0 },
        Inst::LoadIdx { dst: vb, ty: Ty::I8, base: pb, idx: iv, scale: 0 },
    ];
    f.blocks[body.index()].term =
        Terminator::BrICmp { ty: Ty::I8, op: ICmpOp::Ne, lhs: va, rhs: vb, then_bb: exit, else_bb: step };
    f.blocks[step.index()].insts = vec![Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
    f.blocks[step.index()].term = Terminator::Jump(head);
    f.blocks[exit.index()].phis = vec![Phi { dst: out, ty: Ty::I64, args: vec![(head, len), (body, iv)] }];
    f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
    f.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let mut v = f.clone();
        assert_eq!(vectorize_loops(&mut v, target, None, &mut |_, _, _| ()), 1, "memcmp_u8 {target:?}");
        v.verify().unwrap();
        let want_xors = if target.is_x86_64() { 4 } else { 8 };
        let xor_blk = v
            .blocks
            .iter()
            .find(|b| b.insts.iter().filter(|i| matches!(i, Inst::VecBin { op: VecBinOp::Xor, .. })).count() == want_xors);
        assert!(
            xor_blk.is_some(),
            "memcmp_u8 must emit {want_xors}x VecBin(Xor) ({}B/iter) on {target:?}:\n{}",
            want_xors * 16,
            crate::dump::text(&v)
        );
        let xb = xor_blk.unwrap();
        assert!(
            !xb.insts.iter().any(|i| matches!(i, Inst::VecBin { op: VecBinOp::CmEq, .. } | Inst::VecUn { op: VecUnOp::Not, .. })),
            "memcmp_u8 hot loop must not emit CmEq/Not on {target:?}:\n{}",
            crate::dump::text(&v)
        );
        // Differential check across edge lengths & page boundaries (`0..4096+128`).
        for &(n, diff_at) in &[(0usize, 0usize), (15, 7), (64, 63), (129, 97), (200, 200), (4120, 4091), (4120, 4119)] {
            let da: Vec<u8> = (0..n).map(|i| (i * 37 + 11) as u8).collect();
            let mut db = da.clone();
            if diff_at < n {
                db[diff_at] ^= 0x5A;
            }
            let args = [0x10_0003u128, 0x20_0FE0u128, n as u128];
            let [ea, eb] = [&f, &v].map(|func| {
                let mut mem = Mem::new(vec![
                    Region { base: 0x10_0003, data: da.clone(), writable: false },
                    Region { base: 0x20_0FE0, data: db.clone(), writable: false },
                ]);
                run(func, &args, &mut mem, 200_000).unwrap().end
            });
            assert_eq!(ea, eb, "memcmp_u8 mismatch {target:?} n={n} diff_at={diff_at}");
            assert_eq!(ea, End::Ret(vec![diff_at.min(n) as u128]));
        }
    }

    // 2. Single-array `first_nonzero(a, n)`: `a[i] != 0` emits 0 `Xor`/`CmEq`/`Not` inside the hot loop (pure `VecLoad + Or + VecAnyTrue`!).
    let mut fz = SsaFn::new(0, "first_nonzero_w112".into());
    let (e0, head, body, step, exit) = (fz.new_block(), fz.new_block(), fz.new_block(), fz.new_block(), fz.new_block());
    let (pa, len) = (fz.new_val(Ty::Ptr), fz.new_val(Ty::I64));
    let (z0, iv, va, iv_n, out) = (
        fz.new_val(Ty::I64),
        fz.new_val(Ty::I64),
        fz.new_val(Ty::I8),
        fz.new_val(Ty::I64),
        fz.new_val(Ty::I64),
    );
    fz.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pa), (AbiReg::Gpr(1), Ty::I64, len)];
    fz.blocks[e0.index()].insts = vec![
        Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    fz.blocks[e0.index()].term = Terminator::Jump(head);
    fz.blocks[head.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (step, iv_n)] }];
    fz.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    fz.blocks[body.index()].insts = vec![Inst::LoadIdx { dst: va, ty: Ty::I8, base: pa, idx: iv, scale: 0 }];
    fz.blocks[body.index()].term =
        Terminator::BrICmpImm { ty: Ty::I8, op: ICmpOp::Ne, lhs: va, imm: 0, then_bb: exit, else_bb: step };
    fz.blocks[step.index()].insts = vec![Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
    fz.blocks[step.index()].term = Terminator::Jump(head);
    fz.blocks[exit.index()].phis = vec![Phi { dst: out, ty: Ty::I64, args: vec![(head, len), (body, iv)] }];
    fz.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
    fz.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let mut vz = fz.clone();
        assert_eq!(vectorize_loops(&mut vz, target, None, &mut |_, _, _| ()), 1, "first_nonzero {target:?}");
        vz.verify().unwrap();
        let want_loads = if matches!(target, OptTarget::Arm64Macos) { 8 } else { 4 };
        let hot = vz
            .blocks
            .iter()
            .find(|b| b.insts.iter().filter(|i| matches!(i, Inst::VecLoad { .. })).count() == want_loads && b.phis.len() == 2);
        assert!(
            hot.is_some(),
            "first_nonzero must have {}B/iter vector loop on {target:?}:\n{}",
            want_loads * 16,
            crate::dump::text(&vz)
        );
        let hb = hot.unwrap();
        assert!(
            !hb.insts.iter().any(|i| matches!(
                i,
                Inst::VecBin { op: VecBinOp::CmEq | VecBinOp::Xor, .. } | Inst::VecUn { op: VecUnOp::Not, .. }
            )),
            "first_nonzero hot loop must emit zero CmEq/Xor/Not on {target:?}:\n{}",
            crate::dump::text(&vz)
        );
        for &(n, hit_at) in &[(0usize, 0usize), (17, 16), (64, 63), (130, 81), (200, 200)] {
            let mut da = vec![0u8; n];
            if hit_at < n {
                da[hit_at] = 0x80;
            }
            // Widen readable backing to 128B alignment as single-array search reads aligned blocks.
            let mut backing = vec![0x77u8; 256 + n + 256];
            backing[135..135 + n].copy_from_slice(&da);
            let args = [0x10_0000u128 + 135, n as u128];
            let [ea, eb] = [&fz, &vz].map(|func| {
                let mut mem = Mem::new(vec![Region { base: 0x10_0000, data: backing.clone(), writable: false }]);
                run(func, &args, &mut mem, 200_000).unwrap().end
            });
            assert_eq!(ea, eb, "first_nonzero mismatch {target:?} n={n} hit_at={hit_at}");
            assert_eq!(ea, End::Ret(vec![hit_at.min(n) as u128]));
        }
    }

    // 3. Live Apple Silicon MAP_JIT verification on `memcmp_u8` (`64B/iter` `Xor` path)!
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        let mut v_arm = f.clone();
        assert_eq!(vectorize_loops(&mut v_arm, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
        let c0 = crate::emit_a64::compile_fn(&f).expect("compile memcmp scalar");
        let c1 = crate::emit_a64::compile_fn(&v_arm).expect("compile memcmp vec");
        let j = jit(vec![c0, c1]);
        let a: Vec<u8> = (0..4096).map(|i| (i * 37 + 11) as u8).collect();
        let mut b = a.clone();
        b[4091] ^= 1;
        // 3-arg call via raw function pointer from JitImage (`extern "C" fn(*const u8, *const u8, usize) -> usize`).
        let f0: extern "C" fn(*const u8, *const u8, usize) -> usize =
            unsafe { std::mem::transmute(j.fn_addr(concorde_codegen::patch::sym_hash("_f0")).unwrap() as usize) };
        let f1: extern "C" fn(*const u8, *const u8, usize) -> usize =
            unsafe { std::mem::transmute(j.fn_addr(concorde_codegen::patch::sym_hash("_f1")).unwrap() as usize) };
        for n in [0usize, 1, 7, 16, 63, 64, 65, 129, 4091, 4092, 4096] {
            assert_eq!(f0(a.as_ptr(), b.as_ptr(), n), f1(a.as_ptr(), b.as_ptr(), n), "live JIT mismatch n={n}");
        }
    }

    // 4. Overlapping final-vector zero-mask tail on `minmax_i32` (`vf = 4`!): zero `VecBsl`, zero scalar epilogue for `n >= 4`!
    let mut fm = SsaFn::new(0, "minmax_i32_overlap_tail".into());
    let (e0, head, body, exit) = (fm.new_block(), fm.new_block(), fm.new_block(), fm.new_block());
    let (pa, len) = (fm.new_val(Ty::Ptr), fm.new_val(Ty::I64));
    let (z0, mn0, mx0, iv, mn, mx, v, c_lt, mn_n, c_gt, mx_n, iv_n, mn64, mx64, ret_v) = (
        fm.new_val(Ty::I64),
        fm.new_val(Ty::I32),
        fm.new_val(Ty::I32),
        fm.new_val(Ty::I64),
        fm.new_val(Ty::I32),
        fm.new_val(Ty::I32),
        fm.new_val(Ty::I32),
        fm.new_val(Ty::I8),
        fm.new_val(Ty::I32),
        fm.new_val(Ty::I8),
        fm.new_val(Ty::I32),
        fm.new_val(Ty::I64),
        fm.new_val(Ty::I64),
        fm.new_val(Ty::I64),
        fm.new_val(Ty::I64),
    );
    fm.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pa), (AbiReg::Gpr(1), Ty::I64, len)];
    fm.blocks[e0.index()].insts = vec![
        Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        Inst::Const { dst: mn0, ty: Ty::I32, val: i32::MAX as u64 },
        Inst::Const { dst: mx0, ty: Ty::I32, val: (i32::MIN as u32) as u64 },
    ];
    fm.blocks[e0.index()].term = Terminator::Jump(head);
    fm.blocks[head.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
        Phi { dst: mn, ty: Ty::I32, args: vec![(e0, mn0), (body, mn_n)] },
        Phi { dst: mx, ty: Ty::I32, args: vec![(e0, mx0), (body, mx_n)] },
    ];
    fm.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    fm.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: v, ty: Ty::I32, base: pa, idx: iv, scale: 2 },
        Inst::ICmp { dst: c_lt, ty: Ty::I32, op: ICmpOp::SLt, lhs: v, rhs: mn },
        Inst::Select { dst: mn_n, ty: Ty::I32, cond: c_lt, tval: v, fval: mn },
        Inst::ICmp { dst: c_gt, ty: Ty::I32, op: ICmpOp::SGt, lhs: v, rhs: mx },
        Inst::Select { dst: mx_n, ty: Ty::I32, cond: c_gt, tval: v, fval: mx },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    fm.blocks[body.index()].term = Terminator::Jump(head);
    fm.blocks[exit.index()].insts = vec![
        Inst::SExt { dst: mn64, dst_ty: Ty::I64, src_ty: Ty::I32, src: mn },
        Inst::SExt { dst: mx64, dst_ty: Ty::I64, src_ty: Ty::I32, src: mx },
        Inst::IntBin { dst: ret_v, ty: Ty::I64, op: IntBinOp::Xor, lhs: mn64, rhs: mx64 },
    ];
    fm.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret_v)]);
    fm.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let mut vm = fm.clone();
        assert_eq!(vectorize_loops(&mut vm, target, None, &mut |_, _, _| ()), 1, "minmax_i32 {target:?}");
        vm.verify().unwrap();
        // Zero `VecBsl` anywhere: overlapping final-vector tail needs no lane mask!
        assert!(
            !vm.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::VecBsl { .. })),
            "minmax_i32 overlapping tail must NOT emit VecBsl on {target:?}:\n{}",
            crate::dump::text(&vm)
        );
        for n in [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 33, 65] {
            let data: Vec<u8> = (0..n)
                .flat_map(|i| (((i as i32).wrapping_mul(1103515245).wrapping_add(12345)) >> 5).to_le_bytes())
                .collect();
            let args = [0x10_0000u128, n as u128];
            let [ea, eb] = [&fm, &vm].map(|func| {
                let mut mem = Mem::new(vec![Region { base: 0x10_0000, data: data.clone(), writable: false }]);
                run(func, &args, &mut mem, 200_000).unwrap().end
            });
            assert_eq!(ea, eb, "minmax_i32 overlap tail mismatch {target:?} n={n}");
        }
    }

    // 5. `X86_64Macos` & `X86_64Linux` `MulWideLoU`/`MulWideHiU(I32)` (`multi_cond_filter` widening `u32*u32->u64` + `I64` `Mul`)!
    let mut fw = SsaFn::new(0, "x64_mulwide_filter_w112".into());
    let (e0, head, body, exit) = (fw.new_block(), fw.new_block(), fw.new_block(), fw.new_block());
    let (pa, pb, len) = (fw.new_val(Ty::Ptr), fw.new_val(Ty::Ptr), fw.new_val(Ty::I64));
    let (z0, iv, acc, a32, b32, a64, b64, prod, cond, prod_m, acc_n, iv_n) = (
        fw.new_val(Ty::I64),
        fw.new_val(Ty::I64),
        fw.new_val(Ty::I64),
        fw.new_val(Ty::I32),
        fw.new_val(Ty::I32),
        fw.new_val(Ty::I64),
        fw.new_val(Ty::I64),
        fw.new_val(Ty::I64),
        fw.new_val(Ty::I8),
        fw.new_val(Ty::I64),
        fw.new_val(Ty::I64),
        fw.new_val(Ty::I64),
    );
    fw.params = vec![
        (AbiReg::Gpr(0), Ty::Ptr, pa),
        (AbiReg::Gpr(1), Ty::Ptr, pb),
        (AbiReg::Gpr(2), Ty::I64, len),
    ];
    fw.blocks[e0.index()].insts = vec![
        Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    fw.blocks[e0.index()].term = Terminator::Jump(head);
    fw.blocks[head.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
        Phi { dst: acc, ty: Ty::I64, args: vec![(e0, z0), (body, acc_n)] },
    ];
    fw.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    fw.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: a32, ty: Ty::I32, base: pa, idx: iv, scale: 2 },
        Inst::LoadIdx { dst: b32, ty: Ty::I32, base: pb, idx: iv, scale: 2 },
        Inst::ZExt { dst: a64, dst_ty: Ty::I64, src_ty: Ty::I32, src: a32 },
        Inst::ZExt { dst: b64, dst_ty: Ty::I64, src_ty: Ty::I32, src: b32 },
        Inst::IntBin { dst: prod, ty: Ty::I64, op: IntBinOp::Mul, lhs: a64, rhs: b64 },
        Inst::ICmpImm { dst: cond, ty: Ty::I32, op: ICmpOp::UGt, lhs: a32, imm: 10 },
        Inst::Select { dst: prod_m, ty: Ty::I64, cond, tval: prod, fval: z0 },
        Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: prod_m },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    fw.blocks[body.index()].term = Terminator::Jump(head);
    fw.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
    fw.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let mut vw = fw.clone();
        let mut why = None;
        assert_eq!(
            vectorize_loops(&mut vw, target, None, &mut |_, _, w| why = w),
            1,
            "widening u32*u32->u64 filter must vectorize on {target:?} (why={why:?})"
        );
        vw.verify().unwrap();
        assert!(
            vw.blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i, Inst::VecBin { elem: VecElem::I32, op: VecBinOp::MulWideLoU, .. })),
            "widening filter must emit MulWideLoU(I32) on {target:?}:\n{}",
            crate::dump::text(&vw)
        );
        for n in [0usize, 1, 3, 4, 7, 8, 17, 33] {
            let da: Vec<u8> = (0..n).flat_map(|i| (((i * 29 + 3) % 256) as u32).to_le_bytes()).collect();
            let db: Vec<u8> = (0..n).flat_map(|i| (((i * 41 + 1) % 256) as u32).to_le_bytes()).collect();
            let args = [0x10_0000u128, 0x20_0000, n as u128];
            let [ea, eb] = [&fw, &vw].map(|func| {
                let mut mem = Mem::new(vec![
                    Region { base: 0x10_0000, data: da.clone(), writable: false },
                    Region { base: 0x20_0000, data: db.clone(), writable: false },
                ]);
                run(func, &args, &mut mem, 200_000).unwrap().end
            });
            assert_eq!(ea, eb, "widening filter mismatch {target:?} n={n}");
        }
    }
}

#[test]
fn wave113_mulhu_mulhs_and_switch_range_byte_set_vectbl_dfa() {
    // 1. `MulHU(I32)` fixed-point / Lemire fast-range loop: `out[i] = mulhu(a[i], k)` -> `MulWideLoU/HiU + UnzipOdd`!
    let mut fm = SsaFn::new(0, "mulhu_i32_w113".into());
    let (e0, head, body, exit) = (fm.new_block(), fm.new_block(), fm.new_block(), fm.new_block());
    let (po, pa, len) = (fm.new_val(Ty::Ptr), fm.new_val(Ty::Ptr), fm.new_val(Ty::I64));
    let (z0, k32, iv, x, hi, iv_n) = (
        fm.new_val(Ty::I64),
        fm.new_val(Ty::I32),
        fm.new_val(Ty::I64),
        fm.new_val(Ty::I32),
        fm.new_val(Ty::I32),
        fm.new_val(Ty::I64),
    );
    fm.params = vec![
        (AbiReg::Gpr(0), Ty::Ptr, po),
        (AbiReg::Gpr(1), Ty::Ptr, pa),
        (AbiReg::Gpr(2), Ty::I64, len),
    ];
    fm.blocks[e0.index()].insts = vec![
        Inst::Param { dst: po, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        Inst::Const { dst: k32, ty: Ty::I32, val: 0x9E37_79B9 },
    ];
    fm.blocks[e0.index()].term = Terminator::Jump(head);
    fm.blocks[head.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] }];
    fm.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    fm.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: x, ty: Ty::I32, base: pa, idx: iv, scale: 2 },
        Inst::IntBin { dst: hi, ty: Ty::I32, op: IntBinOp::MulHU, lhs: x, rhs: k32 },
        Inst::StoreIdx { ty: Ty::I32, base: po, idx: iv, scale: 2, val: hi },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    fm.blocks[body.index()].term = Terminator::Jump(head);
    fm.blocks[exit.index()].term = Terminator::Ret(vec![]);
    fm.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let mut vm = fm.clone();
        assert_eq!(vectorize_loops(&mut vm, target, None, &mut |_, _, _| ()), 1, "mulhu_i32 {target:?}");
        vm.verify().unwrap();
        assert!(
            vm.blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i, Inst::VecBin { elem: VecElem::I32, op: VecBinOp::MulWideLoU, .. })),
            "mulhu_i32 must emit MulWideLoU(I32) on {target:?}:\n{}",
            crate::dump::text(&vm)
        );
        for n in [0usize, 1, 3, 4, 7, 8, 17, 33] {
            let da: Vec<u8> = (0..n).flat_map(|i| ((i as u32).wrapping_mul(0x1234_5678).wrapping_add(7)).to_le_bytes()).collect();
            let args = [0x20_0000u128, 0x10_0000, n as u128];
            let [ma, mb] = [&fm, &vm].map(|func| {
                let mut mem = Mem::new(vec![
                    Region { base: 0x10_0000, data: da.clone(), writable: false },
                    Region { base: 0x20_0000, data: vec![0u8; n * 4], writable: true },
                ]);
                run(func, &args, &mut mem, 200_000).unwrap();
                mem.0[1].data.clone()
            });
            assert_eq!(ma, mb, "mulhu_i32 mismatch {target:?} n={n}");
        }
    }

    // 2. Widened `ZExt(I8 -> I64)` `Switch` + range-fused hex-digit byte-set search (`0..=9 | a..=f | A..=F`):
    //    must collapse into 32B/iter (`uf = 2`) 2-nibble `VecTbl` SIMD DFA on BOTH `Arm64Macos` & `X86_64Macos`!
    let mut fs = SsaFn::new(0, "hex_switch_dfa_w113".into());
    let (e0, head, body, step, exit) = (fs.new_block(), fs.new_block(), fs.new_block(), fs.new_block(), fs.new_block());
    let (pa, len) = (fs.new_val(Ty::Ptr), fs.new_val(Ty::I64));
    let (z0, iv, b8, b64, iv_n, out) = (
        fs.new_val(Ty::I64),
        fs.new_val(Ty::I64),
        fs.new_val(Ty::I8),
        fs.new_val(Ty::I64),
        fs.new_val(Ty::I64),
        fs.new_val(Ty::I64),
    );
    fs.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pa), (AbiReg::Gpr(1), Ty::I64, len)];
    fs.blocks[e0.index()].insts = vec![
        Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    fs.blocks[e0.index()].term = Terminator::Jump(head);
    fs.blocks[head.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (step, iv_n)] }];
    fs.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    fs.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: b8, ty: Ty::I8, base: pa, idx: iv, scale: 0 },
        Inst::ZExt { dst: b64, dst_ty: Ty::I64, src_ty: Ty::I8, src: b8 },
    ];
    let mut cases = Vec::new();
    for ch in (b'0'..=b'9').chain(b'a'..=b'f').chain(b'A'..=b'F') {
        cases.push((ch as u64, exit));
    }
    fs.blocks[body.index()].term = Terminator::Switch { val: b64, ty: Ty::I64, default: step, cases };
    fs.blocks[step.index()].insts = vec![Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
    fs.blocks[step.index()].term = Terminator::Jump(head);
    fs.blocks[exit.index()].phis = vec![Phi { dst: out, ty: Ty::I64, args: vec![(head, len), (body, iv)] }];
    fs.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
    fs.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let mut vs = fs.clone();
        assert_eq!(vectorize_loops(&mut vs, target, None, &mut |_, _, _| ()), 1, "hex_switch_dfa {target:?}");
        vs.verify().unwrap();
        let tbls = vs.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::VecTbl { .. })).count();
        assert!(tbls >= 4, "ZExt(I8) Switch hex search must synthesize 2-nibble VecTbl DFA on {target:?}: {}", crate::dump::text(&vs));
        // Exhaustively test all 256 byte values at offset 73!
        for b in [0u8, b'/', b'0', b'9', b':', b'@', b'A', b'F', b'G', b'`', b'a', b'f', b'g', 0xFF] {
            let mut backing = vec![b'.'; 512];
            backing[135 + 73] = b;
            let args = [0x10_0000u128 + 135, 200];
            let [ea, eb] = [&fs, &vs].map(|func| {
                let mut mem = Mem::new(vec![Region { base: 0x10_0000, data: backing.clone(), writable: false }]);
                run(func, &args, &mut mem, 200_000).unwrap().end
            });
            assert_eq!(ea, eb, "hex_switch_dfa mismatch {target:?} byte={b:#x}");
        }
    }
}

#[test]
fn wave114_pipelined_dot_f32_saxpy_and_struct32_eq_scan_and_search() {
    // 1. Strict IEEE-754 `dot_f32`: must unroll `uf = 8` (32 f32/iter) on ARM64 and `uf = 4` (16 f32/iter) on x86_64
    //    with 1-ahead software-pipelined loads/FMuls and 100% bit-exact IEEE-754 accumulation!
    let mut df = SsaFn::new(0, "dot_f32_w114".into());
    let (e0, head, body, exit) = (df.new_block(), df.new_block(), df.new_block(), df.new_block());
    let (pa, pb, len) = (df.new_val(Ty::Ptr), df.new_val(Ty::Ptr), df.new_val(Ty::I64));
    let (z0, f0, iv, acc, va, vb, prod, acc_n, iv_n) = (
        df.new_val(Ty::I64),
        df.new_val(Ty::F32),
        df.new_val(Ty::I64),
        df.new_val(Ty::F32),
        df.new_val(Ty::F32),
        df.new_val(Ty::F32),
        df.new_val(Ty::F32),
        df.new_val(Ty::F32),
        df.new_val(Ty::I64),
    );
    df.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pa), (AbiReg::Gpr(1), Ty::Ptr, pb), (AbiReg::Gpr(2), Ty::I64, len)];
    df.blocks[e0.index()].insts = vec![
        Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        Inst::Const { dst: f0, ty: Ty::F32, val: 0.0f32.to_bits() as u64 },
    ];
    df.blocks[e0.index()].term = Terminator::Jump(head);
    df.blocks[head.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
        Phi { dst: acc, ty: Ty::F32, args: vec![(e0, f0), (body, acc_n)] },
    ];
    df.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    df.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: va, ty: Ty::F32, base: pa, idx: iv, scale: 2 },
        Inst::LoadIdx { dst: vb, ty: Ty::F32, base: pb, idx: iv, scale: 2 },
        Inst::FltBin { dst: prod, ty: Ty::F32, op: FltBinOp::FMul, lhs: va, rhs: vb },
        Inst::FltBin { dst: acc_n, ty: Ty::F32, op: FltBinOp::FAdd, lhs: acc, rhs: prod },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    df.blocks[body.index()].term = Terminator::Jump(head);
    df.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Fpr(0), Ty::F32, acc)]);
    df.verify().unwrap();

    for (target, want_fmuls) in [(OptTarget::Arm64Macos, 8usize), (OptTarget::X86_64Macos, 4usize)] {
        let mut dv = df.clone();
        assert_eq!(vectorize_loops(&mut dv, target, None, &mut |_, _, _| ()), 1, "dot_f32 {target:?}");
        dv.verify().unwrap();
        let main = dv
            .blocks
            .iter()
            .max_by_key(|b| b.insts.iter().filter(|i| matches!(i, Inst::VecBin { op: VecBinOp::FMul, .. })).count())
            .unwrap();
        let fmuls = main.insts.iter().filter(|i| matches!(i, Inst::VecBin { op: VecBinOp::FMul, .. })).count();
        assert!(fmuls >= want_fmuls, "dot_f32 {target:?} expected >={want_fmuls} FMuls, got {fmuls}");
        // Verify 1-ahead pipelining: first scalar `FAdd` must occur BEFORE the last `VecLoad`!
        let first_fadd = main.insts.iter().position(|i| matches!(i, Inst::FltBin { op: FltBinOp::FAdd, .. })).unwrap();
        let last_vload = main.insts.iter().rposition(|i| matches!(i, Inst::VecLoad { .. })).unwrap();
        assert!(first_fadd < last_vload, "dot_f32 {target:?} loads must pipeline across FAdd chain");
    }

    // 2. `saxpy_f32`: `y[i] += alpha * x[i]` -> `uf = 8` (128B/iter) on ARM64, `uf = 4` (64B/iter) on x86_64.
    let mut sf = SsaFn::new(0, "saxpy_f32_w114".into());
    let (e0, head, body, exit) = (sf.new_block(), sf.new_block(), sf.new_block(), sf.new_block());
    let (py, px, alpha, len) = (sf.new_val(Ty::Ptr), sf.new_val(Ty::Ptr), sf.new_val(Ty::F32), sf.new_val(Ty::I64));
    let (z0, iv, vx, vy, prod, sum, iv_n) = (
        sf.new_val(Ty::I64),
        sf.new_val(Ty::I64),
        sf.new_val(Ty::F32),
        sf.new_val(Ty::F32),
        sf.new_val(Ty::F32),
        sf.new_val(Ty::F32),
        sf.new_val(Ty::I64),
    );
    sf.params = vec![
        (AbiReg::Gpr(0), Ty::Ptr, py),
        (AbiReg::Gpr(1), Ty::Ptr, px),
        (AbiReg::Fpr(0), Ty::F32, alpha),
        (AbiReg::Gpr(2), Ty::I64, len),
    ];
    sf.blocks[e0.index()].insts = vec![
        Inst::Param { dst: py, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: px, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: alpha, ty: Ty::F32, reg: AbiReg::Fpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    sf.blocks[e0.index()].term = Terminator::Jump(head);
    sf.blocks[head.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] }];
    sf.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    sf.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: vx, ty: Ty::F32, base: px, idx: iv, scale: 2 },
        Inst::LoadIdx { dst: vy, ty: Ty::F32, base: py, idx: iv, scale: 2 },
        Inst::FltBin { dst: prod, ty: Ty::F32, op: FltBinOp::FMul, lhs: alpha, rhs: vx },
        Inst::FltBin { dst: sum, ty: Ty::F32, op: FltBinOp::FAdd, lhs: vy, rhs: prod },
        Inst::StoreIdx { base: py, idx: iv, scale: 2, ty: Ty::F32, val: sum },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    sf.blocks[body.index()].term = Terminator::Jump(head);
    sf.blocks[exit.index()].term = Terminator::Ret(vec![]);
    sf.verify().unwrap();

    for (target, want_fadds) in [(OptTarget::Arm64Macos, 8usize), (OptTarget::X86_64Macos, 4usize)] {
        let mut sv = sf.clone();
        assert_eq!(vectorize_loops(&mut sv, target, None, &mut |_, _, _| ()), 1, "saxpy_f32 {target:?}");
        sv.verify().unwrap();
        let fadds = sv
            .blocks
            .iter()
            .map(|b| b.insts.iter().filter(|i| matches!(i, Inst::VecBin { op: VecBinOp::FAdd, .. })).count())
            .max()
            .unwrap_or(0);
        assert!(fadds >= want_fadds, "saxpy_f32 {target:?} expected >={want_fadds} FAdds, got {fadds}");
    }

    // 3. `struct32_eq_scan` accumulating scan (`items[i] == *target` short-circuit &&) -> `bundle_eq_mask` (`Xor + Or`!).
    let mut sc = SsaFn::new(0, "struct32_eq_scan_w114".into());
    let (e0, head, c0, c1, c2, c3, hit_bb, latch, exit) = (
        sc.new_block(),
        sc.new_block(),
        sc.new_block(),
        sc.new_block(),
        sc.new_block(),
        sc.new_block(),
        sc.new_block(),
        sc.new_block(),
        sc.new_block(),
    );
    let (items, len, tgt) = (sc.new_val(Ty::Ptr), sc.new_val(Ty::I64), sc.new_val(Ty::Ptr));
    let (z0, iv, hits, off, base_p, hits_hit, hits_m, iv_n) = (
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::Ptr),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
    );
    let ip1 = sc.new_val(Ty::I64);
    sc.params = vec![(AbiReg::Gpr(0), Ty::Ptr, items), (AbiReg::Gpr(1), Ty::I64, len), (AbiReg::Gpr(2), Ty::Ptr, tgt)];
    sc.blocks[e0.index()].insts = vec![
        Inst::Param { dst: items, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: tgt, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    sc.blocks[e0.index()].term = Terminator::Jump(head);
    sc.blocks[head.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (latch, iv_n)] },
        Phi { dst: hits, ty: Ty::I64, args: vec![(e0, z0), (latch, hits_m)] },
    ];
    sc.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: c0, else_bb: exit };
    let bbs = [c0, c1, c2, c3];
    for (k, &bb) in bbs.iter().enumerate() {
        let a_v = sc.new_val(Ty::I64);
        let t_v = sc.new_val(Ty::I64);
        if k == 0 {
            sc.blocks[bb.index()].insts.push(Inst::IntBinImm { dst: off, ty: Ty::I64, op: IntBinOp::Shl, lhs: iv, imm: 5 });
            sc.blocks[bb.index()].insts.push(Inst::IntBin { dst: base_p, ty: Ty::I64, op: IntBinOp::Add, lhs: items, rhs: off });
        }
        sc.blocks[bb.index()].insts.push(Inst::Load { dst: a_v, ty: Ty::I64, ptr: base_p, off: (k * 8) as i32 });
        sc.blocks[bb.index()].insts.push(Inst::Load { dst: t_v, ty: Ty::I64, ptr: tgt, off: (k * 8) as i32 });
        let next_yes = if k == 3 { hit_bb } else { bbs[k + 1] };
        sc.blocks[bb.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: a_v, rhs: t_v, then_bb: next_yes, else_bb: latch };
    }
    sc.blocks[hit_bb.index()].insts = vec![
        Inst::IntBinImm { dst: ip1, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        Inst::IntBin { dst: hits_hit, ty: Ty::I64, op: IntBinOp::Add, lhs: hits, rhs: ip1 },
    ];
    sc.blocks[hit_bb.index()].term = Terminator::Jump(latch);
    sc.blocks[latch.index()].phis = vec![Phi {
        dst: hits_m,
        ty: Ty::I64,
        args: vec![(c0, hits), (c1, hits), (c2, hits), (c3, hits), (hit_bb, hits_hit)],
    }];
    sc.blocks[latch.index()].insts = vec![Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
    sc.blocks[latch.index()].term = Terminator::Jump(head);
    sc.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, hits)]);
    sc.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let mut scv = sc.clone();
        assert_eq!(vectorize_loops(&mut scv, target, None, &mut |_, _, _| ()), 1, "struct32_eq_scan {target:?}");
        scv.verify().unwrap();
        let xors = scv.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::VecBin { op: VecBinOp::Xor, .. })).count();
        assert!(xors >= 4, "struct32_eq_scan must use raw-vector bundle_eq_mask Xor on {target:?}: {}", crate::dump::text(&scv));
        for n in [0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 40] {
            let target_rec = [0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888, 0x9999_aaaa_bbbb_cccc, 0xdddd_eeee_ffff_0001];
            let mut data = Vec::with_capacity(n * 32);
            for i in 0..n {
                let rec = if i == 0 || i == 5 || i == n.saturating_sub(1) {
                    target_rec
                } else if i % 3 == 0 {
                    // 3 of 4 fields match, 1 differs!
                    [target_rec[0], target_rec[1], target_rec[2], target_rec[3] ^ 1]
                } else {
                    [i as u64, (i * 7) as u64, (i * 13) as u64, (i * 19) as u64]
                };
                for w in rec {
                    data.extend_from_slice(&w.to_le_bytes());
                }
            }
            let tgt_bytes: Vec<u8> = target_rec.iter().flat_map(|w| w.to_le_bytes()).collect();
            let args = [0x10_0000u128, n as u128, 0x20_0000u128];
            let [ra, rb] = [&sc, &scv].map(|func| {
                let mut mem = Mem::new(vec![
                    Region { base: 0x10_0000, data: data.clone(), writable: false },
                    Region { base: 0x20_0000, data: tgt_bytes.clone(), writable: false },
                ]);
                run(func, &args, &mut mem, 200_000).unwrap().end
            });
            assert_eq!(ra, rb, "struct32_eq_scan mismatch {target:?} n={n}");
        }
    }

    // 4. Early-exit fixed-stride `Rec32` struct-array search (`items.iter().position(|r| *r == *target)`):
    //    must vectorize in `emit/search.rs` with 4 KiB page-boundary safety AND `bundle_eq_mask`!
    let mut sr = SsaFn::new(0, "struct32_find_w114".into());
    let (e0, head, c0, c1, c2, c3, latch, exit) = (
        sr.new_block(),
        sr.new_block(),
        sr.new_block(),
        sr.new_block(),
        sr.new_block(),
        sr.new_block(),
        sr.new_block(),
        sr.new_block(),
    );
    let (items, len, tgt) = (sr.new_val(Ty::Ptr), sr.new_val(Ty::I64), sr.new_val(Ty::Ptr));
    let (z0, iv, off, base_p, iv_n, res) = (
        sr.new_val(Ty::I64),
        sr.new_val(Ty::I64),
        sr.new_val(Ty::I64),
        sr.new_val(Ty::Ptr),
        sr.new_val(Ty::I64),
        sr.new_val(Ty::I64),
    );
    sr.params = vec![(AbiReg::Gpr(0), Ty::Ptr, items), (AbiReg::Gpr(1), Ty::I64, len), (AbiReg::Gpr(2), Ty::Ptr, tgt)];
    sr.blocks[e0.index()].insts = vec![
        Inst::Param { dst: items, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: tgt, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    sr.blocks[e0.index()].term = Terminator::Jump(head);
    sr.blocks[head.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (latch, iv_n)] }];
    sr.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: c0, else_bb: exit };
    let bbs = [c0, c1, c2, c3];
    for (k, &bb) in bbs.iter().enumerate() {
        let a_v = sr.new_val(Ty::I64);
        let t_v = sr.new_val(Ty::I64);
        if k == 0 {
            sr.blocks[bb.index()].insts.push(Inst::IntBinImm { dst: off, ty: Ty::I64, op: IntBinOp::Shl, lhs: iv, imm: 5 });
            sr.blocks[bb.index()].insts.push(Inst::IntBin { dst: base_p, ty: Ty::I64, op: IntBinOp::Add, lhs: items, rhs: off });
        }
        sr.blocks[bb.index()].insts.push(Inst::Load { dst: a_v, ty: Ty::I64, ptr: base_p, off: (k * 8) as i32 });
        sr.blocks[bb.index()].insts.push(Inst::Load { dst: t_v, ty: Ty::I64, ptr: tgt, off: (k * 8) as i32 });
        let next_yes = if k == 3 { exit } else { bbs[k + 1] };
        sr.blocks[bb.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: a_v, rhs: t_v, then_bb: next_yes, else_bb: latch };
    }
    sr.blocks[latch.index()].insts = vec![Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
    sr.blocks[latch.index()].term = Terminator::Jump(head);
    sr.blocks[exit.index()].phis = vec![Phi { dst: res, ty: Ty::I64, args: vec![(head, len), (c3, iv)] }];
    sr.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
    sr.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let mut srv = sr.clone();
        assert_eq!(vectorize_loops(&mut srv, target, None, &mut |_, _, _| ()), 1, "struct32_find {target:?}");
        srv.verify().unwrap();
        assert!(
            srv.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::VecAnyTrue { .. }))
                && srv.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::VecBin { op: VecBinOp::Xor, .. })),
            "struct32_find must emit VecAnyTrue + bundle_eq_mask Xor on {target:?}: {}",
            crate::dump::text(&srv)
        );
        // Place the slice ending EXACTLY at a 4 KiB page boundary so any page over-read faults!
        let target_rec = [0xCAFE_BABEu64, 0xDEAD_BEEF, 0x1234_5678, 0x9ABC_DEF0];
        let tgt_bytes: Vec<u8> = target_rec.iter().flat_map(|w| w.to_le_bytes()).collect();
        for n in [0usize, 1, 2, 3, 7, 16, 17, 130] {
            let hits_to_test: Vec<Option<usize>> = if n == 0 {
                vec![None]
            } else {
                vec![None, Some(0), Some(1), Some(n / 2), Some(n - 1)]
            };
            for hit_pos in hits_to_test {
                let mut data = Vec::with_capacity(n * 32);
                for i in 0..n {
                    let rec = if hit_pos == Some(i) {
                        target_rec
                    } else {
                        [target_rec[0], target_rec[1], target_rec[2], i as u64]
                    };
                    for w in rec {
                        data.extend_from_slice(&w.to_le_bytes());
                    }
                }
                let base = 0x11_0000u64 - (n as u64 * 32);
                let args = [base as u128, n as u128, 0x20_0000u128];
                let [ra, rb] = [&sr, &srv].map(|func| {
                    let mut mem = Mem::new(vec![
                        Region { base, data: data.clone(), writable: false },
                        Region { base: 0x20_0000, data: tgt_bytes.clone(), writable: false },
                    ]);
                    run(func, &args, &mut mem, 200_000).unwrap().end
                });
                assert_eq!(ra, rb, "struct32_find mismatch {target:?} n={n} hit={hit_pos:?}");
            }
        }
    }

    // 5. Live Apple Silicon MAP_JIT verification for `dot_f32` (with NaN/-0.0/cancellation!), `struct32_eq_scan`,
    //    AND early-exit `struct32_find`!
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        use concorde_codegen::patch::sym_hash;
        let mut dv = df.clone();
        assert_eq!(vectorize_loops(&mut dv, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
        let mut scv = sc.clone();
        assert_eq!(vectorize_loops(&mut scv, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
        let mut srv = sr.clone();
        assert_eq!(vectorize_loops(&mut srv, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
        let jit = super::neon_tests::jit(vec![
            crate::emit_a64::compile_fn(&df).expect("compile df"),
            crate::emit_a64::compile_fn(&dv).expect("compile dv"),
            crate::emit_a64::compile_fn(&sc).expect("compile sc"),
            crate::emit_a64::compile_fn(&scv).expect("compile scv"),
            crate::emit_a64::compile_fn(&sr).expect("compile sr"),
            crate::emit_a64::compile_fn(&srv).expect("compile srv"),
        ]);
        let f_dot_s: extern "C" fn(*const f32, *const f32, usize) -> f32 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
        let f_dot_v: extern "C" fn(*const f32, *const f32, usize) -> f32 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f1")).unwrap()) };
        let f_scan_s: extern "C" fn(*const [u64; 4], usize, *const [u64; 4]) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f2")).unwrap()) };
        let f_scan_v: extern "C" fn(*const [u64; 4], usize, *const [u64; 4]) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f3")).unwrap()) };
        let f_find_s: extern "C" fn(*const [u64; 4], usize, *const [u64; 4]) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f4")).unwrap()) };
        let f_find_v: extern "C" fn(*const [u64; 4], usize, *const [u64; 4]) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f5")).unwrap()) };

        for n in [0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 65, 129] {
            let a: Vec<f32> = (0..n)
                .map(|i| match i % 7 {
                    0 => 1e7f32,
                    1 => 0.125f32,
                    2 => -1e7f32,
                    3 => -0.0f32,
                    _ => (i as f32) * 0.37 - 4.25,
                })
                .collect();
            let b: Vec<f32> = (0..n).map(|i| if i % 7 == 3 { 1.0 } else { ((i * 5 + 3) as f32) * 0.11 - 2.0 }).collect();
            assert_eq!(
                f_dot_s(a.as_ptr(), b.as_ptr(), n).to_bits(),
                f_dot_v(a.as_ptr(), b.as_ptr(), n).to_bits(),
                "live ARM64 MAP_JIT dot_f32 bit-exact IEEE-754 mismatch n={n}"
            );
        }

        let target_rec = [0x11u64, 0x22, 0x33, 0x44];
        for n in [0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 33, 129] {
            let mut recs: Vec<[u64; 4]> = (0..n).map(|i| [0x11, 0x22, 0x33, i as u64]).collect();
            if n > 0 {
                recs[n - 1] = target_rec;
            }
            if n > 19 {
                recs[19] = target_rec;
            }
            assert_eq!(
                f_scan_s(recs.as_ptr(), n, &target_rec),
                f_scan_v(recs.as_ptr(), n, &target_rec),
                "live ARM64 MAP_JIT struct32_eq_scan mismatch n={n}"
            );
            assert_eq!(
                f_find_s(recs.as_ptr(), n, &target_rec),
                f_find_v(recs.as_ptr(), n, &target_rec),
                "live ARM64 MAP_JIT struct32_find mismatch n={n}"
            );
        }
    }
}

#[test]
fn wave115_widening_sums_and_quantized_dot_products() {
    // 1. `u8 -> u64` widening sum (`for &b in a { sum += b as u64; }`):
    //    `live_pressure` must eliminate peeled-ZExt over-counting so ARM64 gets `uf=8` (128B/iter) and x86_64 gets `uf=4` (64B/iter)!
    let mut su8 = SsaFn::new(0, "sum_u8_to_u64_w115".into());
    let (e0, head, body, exit) = (su8.new_block(), su8.new_block(), su8.new_block(), su8.new_block());
    let (pa, len, z0, iv, acc, b8, b64, acc_n, iv_n) = (
        su8.new_val(Ty::Ptr),
        su8.new_val(Ty::I64),
        su8.new_val(Ty::I64),
        su8.new_val(Ty::I64),
        su8.new_val(Ty::I64),
        su8.new_val(Ty::I8),
        su8.new_val(Ty::I64),
        su8.new_val(Ty::I64),
        su8.new_val(Ty::I64),
    );
    su8.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pa), (AbiReg::Gpr(1), Ty::I64, len)];
    su8.blocks[e0.index()].insts = vec![
        Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    su8.blocks[e0.index()].term = Terminator::Jump(head);
    su8.blocks[head.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
        Phi { dst: acc, ty: Ty::I64, args: vec![(e0, z0), (body, acc_n)] },
    ];
    su8.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    su8.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: b8, ty: Ty::I8, base: pa, idx: iv, scale: 0 },
        Inst::ZExt { dst: b64, dst_ty: Ty::I64, src_ty: Ty::I8, src: b8 },
        Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: b64 },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    su8.blocks[body.index()].term = Terminator::Jump(head);
    su8.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
    su8.verify().unwrap();

    for (target, min_vloads) in
        [(OptTarget::Arm64Macos, 8usize), (OptTarget::X86_64Macos, 2usize), (OptTarget::X86_64Linux, 2usize)]
    {
        let mut v = su8.clone();
        assert_eq!(vectorize_loops(&mut v, target, None, &mut |_, _, _| ()), 1, "sum_u8_to_u64 {target:?}");
        v.verify().unwrap();
        let max_vloads = v
            .blocks
            .iter()
            .map(|b| b.insts.iter().filter(|i| matches!(i, Inst::VecLoad { .. })).count())
            .max()
            .unwrap_or(0);
        assert!(max_vloads >= min_vloads, "sum_u8_to_u64 {target:?} expected >={min_vloads} VecLoads, got {max_vloads}");
        if target == OptTarget::Arm64Macos {
            assert!(
                v.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::VecUn { op: VecUnOp::AddPairsWideU, .. })),
                "ARM64 sum_u8_to_u64 must emit AddPairsWideU (uaddlp)"
            );
        }
        for n in [0usize, 1, 7, 15, 16, 17, 63, 64, 65, 129, 257] {
            let data: Vec<u8> = (0..n).map(|i| if i % 5 == 0 { 255 } else { (i * 37 + 13) as u8 }).collect();
            let args = [0x10_0000u128, n as u128];
            let [ra, rb] = [&su8, &v].map(|func| {
                let mut mem = Mem::new(vec![Region { base: 0x10_0000, data: data.clone(), writable: false }]);
                run(func, &args, &mut mem, 200_000).unwrap().end
            });
            assert_eq!(ra, rb, "sum_u8_to_u64 mismatch {target:?} n={n}");
        }
    }

    // 2. Mixed-sign quantized `u8 * i8 -> i32` dot product (`acc += (a[i] as u8 as i32) * (b[i] as i8 as i32)`):
    //    must vectorize on ALL 3 targets (incl. pure-SSE2 `X86_64Linux`!) with exact signed `i16` intermediate!
    let mut dot8 = SsaFn::new(0, "dot_u8_i8_to_i32_w115".into());
    let (e0, head, body, exit) = (dot8.new_block(), dot8.new_block(), dot8.new_block(), dot8.new_block());
    let (pa, pb, len, z0, z32, iv, acc, va, vb, wa, wb, prod, acc_n, iv_n) = (
        dot8.new_val(Ty::Ptr),
        dot8.new_val(Ty::Ptr),
        dot8.new_val(Ty::I64),
        dot8.new_val(Ty::I64),
        dot8.new_val(Ty::I32),
        dot8.new_val(Ty::I64),
        dot8.new_val(Ty::I32),
        dot8.new_val(Ty::I8),
        dot8.new_val(Ty::I8),
        dot8.new_val(Ty::I32),
        dot8.new_val(Ty::I32),
        dot8.new_val(Ty::I32),
        dot8.new_val(Ty::I32),
        dot8.new_val(Ty::I64),
    );
    dot8.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pa), (AbiReg::Gpr(1), Ty::Ptr, pb), (AbiReg::Gpr(2), Ty::I64, len)];
    dot8.blocks[e0.index()].insts = vec![
        Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        Inst::Const { dst: z32, ty: Ty::I32, val: 0 },
    ];
    dot8.blocks[e0.index()].term = Terminator::Jump(head);
    dot8.blocks[head.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
        Phi { dst: acc, ty: Ty::I32, args: vec![(e0, z32), (body, acc_n)] },
    ];
    dot8.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    dot8.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: va, ty: Ty::I8, base: pa, idx: iv, scale: 0 },
        Inst::LoadIdx { dst: vb, ty: Ty::I8, base: pb, idx: iv, scale: 0 },
        Inst::ZExt { dst: wa, dst_ty: Ty::I32, src_ty: Ty::I8, src: va },
        Inst::SExt { dst: wb, dst_ty: Ty::I32, src_ty: Ty::I8, src: vb },
        Inst::IntBin { dst: prod, ty: Ty::I32, op: IntBinOp::Mul, lhs: wa, rhs: wb },
        Inst::IntBin { dst: acc_n, ty: Ty::I32, op: IntBinOp::Add, lhs: acc, rhs: prod },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    dot8.blocks[body.index()].term = Terminator::Jump(head);
    dot8.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, acc)]);
    dot8.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let mut v = dot8.clone();
        assert_eq!(vectorize_loops(&mut v, target, None, &mut |_, _, _| ()), 1, "dot_u8_i8 {target:?}");
        v.verify().unwrap();
        for n in [0usize, 1, 7, 15, 16, 17, 33, 65, 130] {
            let da: Vec<u8> = (0..n).map(|i| match i % 4 { 0 => 255, 1 => 0, 2 => 255, _ => (i * 29) as u8 }).collect();
            let db: Vec<u8> = (0..n).map(|i| match i % 4 { 0 => (-128i8) as u8, 1 => 127u8, 2 => 127u8, _ => ((i as i8).wrapping_mul(-13)) as u8 }).collect();
            let args = [0x10_0000u128, 0x20_0000u128, n as u128];
            let [ra, rb] = [&dot8, &v].map(|func| {
                let mut mem = Mem::new(vec![
                    Region { base: 0x10_0000, data: da.clone(), writable: false },
                    Region { base: 0x20_0000, data: db.clone(), writable: false },
                ]);
                run(func, &args, &mut mem, 200_000).unwrap().end
            });
            assert_eq!(ra, rb, "dot_u8_i8 mismatch {target:?} n={n}");
        }
    }

    // 3. Widening `i16 * i16 -> i64` dot product (`MulWideLoS/Hi(I16)` + `AddPairsWideS(I32 -> I64)`):
    //    must vectorize on ALL 3 targets (incl. pure-SSE2 `X86_64Linux`!)!
    let mut dot16 = SsaFn::new(0, "dot_i16_to_i64_w115".into());
    let (e0, head, body, exit) = (dot16.new_block(), dot16.new_block(), dot16.new_block(), dot16.new_block());
    let (pa, pb, len, z0, iv, acc, va, vb, wa, wb, prod, acc_n, iv_n) = (
        dot16.new_val(Ty::Ptr),
        dot16.new_val(Ty::Ptr),
        dot16.new_val(Ty::I64),
        dot16.new_val(Ty::I64),
        dot16.new_val(Ty::I64),
        dot16.new_val(Ty::I64),
        dot16.new_val(Ty::I16),
        dot16.new_val(Ty::I16),
        dot16.new_val(Ty::I64),
        dot16.new_val(Ty::I64),
        dot16.new_val(Ty::I64),
        dot16.new_val(Ty::I64),
        dot16.new_val(Ty::I64),
    );
    dot16.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pa), (AbiReg::Gpr(1), Ty::Ptr, pb), (AbiReg::Gpr(2), Ty::I64, len)];
    dot16.blocks[e0.index()].insts = vec![
        Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    dot16.blocks[e0.index()].term = Terminator::Jump(head);
    dot16.blocks[head.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
        Phi { dst: acc, ty: Ty::I64, args: vec![(e0, z0), (body, acc_n)] },
    ];
    dot16.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    dot16.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: va, ty: Ty::I16, base: pa, idx: iv, scale: 1 },
        Inst::LoadIdx { dst: vb, ty: Ty::I16, base: pb, idx: iv, scale: 1 },
        Inst::SExt { dst: wa, dst_ty: Ty::I64, src_ty: Ty::I16, src: va },
        Inst::SExt { dst: wb, dst_ty: Ty::I64, src_ty: Ty::I16, src: vb },
        Inst::IntBin { dst: prod, ty: Ty::I64, op: IntBinOp::Mul, lhs: wa, rhs: wb },
        Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: prod },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    dot16.blocks[body.index()].term = Terminator::Jump(head);
    dot16.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
    dot16.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let mut v = dot16.clone();
        assert_eq!(vectorize_loops(&mut v, target, None, &mut |_, _, _| ()), 1, "dot_i16_to_i64 {target:?}");
        v.verify().unwrap();
        assert!(
            v.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::VecBin { elem: VecElem::I16, op: VecBinOp::MulWideLoS, .. })),
            "dot_i16_to_i64 must emit MulWideLoS(I16) on {target:?}: {}",
            crate::dump::text(&v)
        );
        for n in [0usize, 1, 7, 8, 9, 15, 16, 17, 65] {
            let da: Vec<u8> = (0..n).flat_map(|i| match i % 4 { 0 => i16::MIN, 1 => i16::MAX, _ => (i as i16).wrapping_mul(1021) }.to_le_bytes()).collect();
            let db: Vec<u8> = (0..n).flat_map(|i| match i % 4 { 0 => i16::MIN, 1 => -i16::MAX, _ => (i as i16).wrapping_mul(-733) }.to_le_bytes()).collect();
            let args = [0x10_0000u128, 0x20_0000u128, n as u128];
            let [ra, rb] = [&dot16, &v].map(|func| {
                let mut mem = Mem::new(vec![
                    Region { base: 0x10_0000, data: da.clone(), writable: false },
                    Region { base: 0x20_0000, data: db.clone(), writable: false },
                ]);
                run(func, &args, &mut mem, 200_000).unwrap().end
            });
            assert_eq!(ra, rb, "dot_i16_to_i64 mismatch {target:?} n={n}");
        }
    }

    // Live Apple Silicon MAP_JIT verification for ALL 3 widening kernels!
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        use concorde_codegen::patch::sym_hash;
        let mut su8_v = su8.clone();
        let mut dot8_v = dot8.clone();
        let mut dot16_v = dot16.clone();
        assert_eq!(vectorize_loops(&mut su8_v, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
        assert_eq!(vectorize_loops(&mut dot8_v, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
        assert_eq!(vectorize_loops(&mut dot16_v, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
        let jit = super::neon_tests::jit(vec![
            crate::emit_a64::compile_fn(&su8).expect("su8"),
            crate::emit_a64::compile_fn(&su8_v).expect("su8_v"),
            crate::emit_a64::compile_fn(&dot8).expect("dot8"),
            crate::emit_a64::compile_fn(&dot8_v).expect("dot8_v"),
            crate::emit_a64::compile_fn(&dot16).expect("dot16"),
            crate::emit_a64::compile_fn(&dot16_v).expect("dot16_v"),
        ]);
        let f_su8_s: extern "C" fn(*const u8, usize) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
        let f_su8_v: extern "C" fn(*const u8, usize) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f1")).unwrap()) };
        let f_d8_s: extern "C" fn(*const u8, *const i8, usize) -> i32 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f2")).unwrap()) };
        let f_d8_v: extern "C" fn(*const u8, *const i8, usize) -> i32 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f3")).unwrap()) };
        let f_d16_s: extern "C" fn(*const i16, *const i16, usize) -> i64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f4")).unwrap()) };
        let f_d16_v: extern "C" fn(*const i16, *const i16, usize) -> i64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f5")).unwrap()) };
        for n in [0usize, 1, 7, 15, 16, 17, 63, 64, 65, 129, 257] {
            let a8: Vec<u8> = (0..n).map(|i| if i % 3 == 0 { 255 } else { (i * 41) as u8 }).collect();
            let b8: Vec<i8> = (0..n).map(|i| if i % 3 == 0 { -128 } else { (i as i8).wrapping_mul(17) }).collect();
            let a16: Vec<i16> = (0..n).map(|i| if i % 4 == 0 { i16::MIN } else { (i as i16).wrapping_mul(311) }).collect();
            let b16: Vec<i16> = (0..n).map(|i| if i % 4 == 0 { i16::MIN } else { (i as i16).wrapping_mul(-257) }).collect();
            assert_eq!(f_su8_s(a8.as_ptr(), n), f_su8_v(a8.as_ptr(), n), "live JIT sum_u8_to_u64 n={n}");
            assert_eq!(f_d8_s(a8.as_ptr(), b8.as_ptr(), n), f_d8_v(a8.as_ptr(), b8.as_ptr(), n), "live JIT dot_u8_i8 n={n}");
            assert_eq!(f_d16_s(a16.as_ptr(), b16.as_ptr(), n), f_d16_v(a16.as_ptr(), b16.as_ptr(), n), "live JIT dot_i16 n={n}");
        }
    }
}

#[test]
fn wave116_branchless_count_if_and_tightened_alias_checks() {
    // 1. Branchless `count_if` (`sum += (a[i] == k) as u64` AND `sum += (a[i] != k) as u64` on `u8`):
    //    must get `uf=8` (128B/iter) on ARM64 and `uf=4` (64B/iter) on x86_64!
    let make_count_u8 = |op: ICmpOp, name: &str| {
        let mut f = SsaFn::new(0, name.into());
        let (e0, head, body, exit) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
        let (pa, len, key, z0, iv, acc, b8, c, c64, acc_n, iv_n) = (
            f.new_val(Ty::Ptr),
            f.new_val(Ty::I64),
            f.new_val(Ty::I8),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I8),
            f.new_val(Ty::I8),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
        );
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, pa),
            (AbiReg::Gpr(1), Ty::I64, len),
            (AbiReg::Gpr(2), Ty::I8, key),
        ];
        f.blocks[e0.index()].insts = vec![
            Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: key, ty: Ty::I8, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ];
        f.blocks[e0.index()].term = Terminator::Jump(head);
        f.blocks[head.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(e0, z0), (body, acc_n)] },
        ];
        f.blocks[head.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
        f.blocks[body.index()].insts = vec![
            Inst::LoadIdx { dst: b8, ty: Ty::I8, base: pa, idx: iv, scale: 0 },
            Inst::ICmp { dst: c, ty: Ty::I8, op, lhs: b8, rhs: key },
            Inst::ZExt { dst: c64, dst_ty: Ty::I64, src_ty: Ty::I8, src: c },
            Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: c64 },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[body.index()].term = Terminator::Jump(head);
        f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        f.verify().unwrap();
        f
    };

    let cnt_eq = make_count_u8(ICmpOp::Eq, "count_eq_u8_w116");
    let cnt_ne = make_count_u8(ICmpOp::Ne, "count_ne_u8_w116");

    for (f, label) in [(&cnt_eq, "eq"), (&cnt_ne, "ne")] {
        for (target, min_vloads) in
            [(OptTarget::Arm64Macos, 8usize), (OptTarget::X86_64Macos, 4usize), (OptTarget::X86_64Linux, 4usize)]
        {
            let mut v = f.clone();
            assert_eq!(vectorize_loops(&mut v, target, None, &mut |_, _, _| ()), 1, "count_{label} {target:?}");
            v.verify().unwrap();
            let max_vloads = v
                .blocks
                .iter()
                .map(|b| b.insts.iter().filter(|i| matches!(i, Inst::VecLoad { .. })).count())
                .max()
                .unwrap_or(0);
            assert!(
                max_vloads >= min_vloads,
                "count_{label} {target:?} expected >={min_vloads} VecLoads, got {max_vloads}:\n{}",
                crate::dump::text(&v)
            );
            for n in [0usize, 1, 7, 15, 16, 17, 63, 64, 65, 127, 128, 129, 257] {
                let data: Vec<u8> = (0..n).map(|i| if i % 7 == 0 { b'\n' } else { (i * 19 + 3) as u8 }).collect();
                let args = [0x10_0000u128, n as u128, b'\n' as u128];
                let [ra, rb] = [f, &v].map(|func| {
                    let mut mem = Mem::new(vec![Region { base: 0x10_0000, data: data.clone(), writable: false }]);
                    run(func, &args, &mut mem, 200_000).unwrap().end
                });
                assert_eq!(ra, rb, "count_{label} mismatch {target:?} n={n}");
            }
        }
    }

    // 2. Dynamic stride-1 transform `dst[i] = src[i] ^ 0x5A` with tightened `Check::Distance` (`vf` span when `n < vl`!)
    //    tested across adjacent (`dst = src + 32, n = 24`), in-place (`dst == src`), backward (`dst = src - 4`),
    //    AND overlapping forward (`dst = src + 1`, `+4`, `+15`) aliases!
    let mut xf = SsaFn::new(0, "xor_copy_u8_w116".into());
    let (e0, head, body, exit) = (xf.new_block(), xf.new_block(), xf.new_block(), xf.new_block());
    let (dst_p, src_p, len, z0, iv, b, xb, iv_n) = (
        xf.new_val(Ty::Ptr),
        xf.new_val(Ty::Ptr),
        xf.new_val(Ty::I64),
        xf.new_val(Ty::I64),
        xf.new_val(Ty::I64),
        xf.new_val(Ty::I8),
        xf.new_val(Ty::I8),
        xf.new_val(Ty::I64),
    );
    xf.params = vec![
        (AbiReg::Gpr(0), Ty::Ptr, dst_p),
        (AbiReg::Gpr(1), Ty::Ptr, src_p),
        (AbiReg::Gpr(2), Ty::I64, len),
    ];
    xf.blocks[e0.index()].insts = vec![
        Inst::Param { dst: dst_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: src_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    xf.blocks[e0.index()].term = Terminator::Jump(head);
    xf.blocks[head.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] }];
    xf.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    xf.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: b, ty: Ty::I8, base: src_p, idx: iv, scale: 0 },
        Inst::IntBinImm { dst: xb, ty: Ty::I8, op: IntBinOp::Xor, lhs: b, imm: 0x5A },
        Inst::StoreIdx { base: dst_p, idx: iv, scale: 0, ty: Ty::I8, val: xb },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    xf.blocks[body.index()].term = Terminator::Jump(head);
    xf.blocks[exit.index()].term = Terminator::Ret(vec![]);
    xf.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let mut xv = xf.clone();
        assert_eq!(vectorize_loops(&mut xv, target, None, &mut |_, _, _| ()), 1, "xor_copy {target:?}");
        xv.verify().unwrap();
        // Verify tightened `Select(n < vl, span_vf, span_vl)` exists in the preheader check!
        assert!(
            xv.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::Select { ty: Ty::I64, .. })),
            "xor_copy must emit tightened vf/vl Select alias check on {target:?}"
        );
        for (src_off, dst_off, n) in [
            (64usize, 96usize, 24usize),   // adjacent 32B apart, n=24 < vl=128 -> vectorizes safely!
            (64, 64, 140),                 // exact in-place dst == src
            (64, 60, 140),                 // backward overlap dst = src - 4
            (64, 65, 48),                  // forward overlap +1 (must bail to scalar!)
            (64, 68, 140),                 // forward overlap +4 (must bail to scalar!)
            (64, 79, 48),                  // forward overlap +15 (must bail to scalar!)
            (64, 80, 24),                  // dst = src + 16, n = 24 -> safe at vf=16!
            (64, 192, 200),                // dst = src + 128, n = 200 -> full main vl=128 loop!
        ] {
            let init: Vec<u8> = (0..512).map(|i| (i * 31 + 7) as u8).collect();
            let args = [(0x10_0000 + dst_off) as u128, (0x10_0000 + src_off) as u128, n as u128];
            let [ma, mb] = [&xf, &xv].map(|func| {
                let mut mem = Mem::new(vec![Region { base: 0x10_0000, data: init.clone(), writable: true }]);
                run(func, &args, &mut mem, 200_000).unwrap();
                mem.0[0].data.clone()
            });
            assert_eq!(ma, mb, "xor_copy alias mismatch {target:?} src={src_off} dst={dst_off} n={n}");
        }
    }

    // 3. `.rodata` `static_apart`: reading `GlobalAddr(Rodata)` and writing `Param` must need ZERO runtime alias checks!
    let mut rf = SsaFn::new(0, "rodata_xor_w116".into());
    let (e0, head, body, exit) = (rf.new_block(), rf.new_block(), rf.new_block(), rf.new_block());
    let (dst_p, len, ro_p, z0, iv, b, xb, iv_n) = (
        rf.new_val(Ty::Ptr),
        rf.new_val(Ty::I64),
        rf.new_val(Ty::Ptr),
        rf.new_val(Ty::I64),
        rf.new_val(Ty::I64),
        rf.new_val(Ty::I8),
        rf.new_val(Ty::I8),
        rf.new_val(Ty::I64),
    );
    rf.params = vec![(AbiReg::Gpr(0), Ty::Ptr, dst_p), (AbiReg::Gpr(1), Ty::I64, len)];
    rf.blocks[e0.index()].insts = vec![
        Inst::Param { dst: dst_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::GlobalAddr { dst: ro_p, kind: GlobalKind::Rodata(0) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    rf.blocks[e0.index()].term = Terminator::Jump(head);
    rf.blocks[head.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] }];
    rf.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    rf.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: b, ty: Ty::I8, base: ro_p, idx: iv, scale: 0 },
        Inst::IntBinImm { dst: xb, ty: Ty::I8, op: IntBinOp::Xor, lhs: b, imm: 0x3C },
        Inst::StoreIdx { base: dst_p, idx: iv, scale: 0, ty: Ty::I8, val: xb },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    rf.blocks[body.index()].term = Terminator::Jump(head);
    rf.blocks[exit.index()].term = Terminator::Ret(vec![]);
    rf.verify().unwrap();
    let (dom, preds) = DomTree::compute_with_preds(&rf);
    let forest = crate::loops::LoopForest::build(&rf, &dom, &preds);
    let defs = crate::scev::Defs::new(&rf);
    let plan = super::legal::analyze(&rf, &dom, &forest, &defs, 0).expect("rodata_xor plan");
    assert!(plan.checks.is_empty(), "GlobalKind::Rodata vs Param store must require 0 alias checks: {:?}", plan.checks);

    // 4. Live Apple Silicon MAP_JIT verification on BOTH `count_eq_u8` AND `count_ne_u8`!
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        use concorde_codegen::patch::sym_hash;
        let mut eq_v = cnt_eq.clone();
        let mut ne_v = cnt_ne.clone();
        assert_eq!(vectorize_loops(&mut eq_v, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
        assert_eq!(vectorize_loops(&mut ne_v, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
        let jit = super::neon_tests::jit(vec![
            crate::emit_a64::compile_fn(&cnt_eq).expect("cnt_eq"),
            crate::emit_a64::compile_fn(&eq_v).expect("eq_v"),
            crate::emit_a64::compile_fn(&cnt_ne).expect("cnt_ne"),
            crate::emit_a64::compile_fn(&ne_v).expect("ne_v"),
        ]);
        let f_eq_s: extern "C" fn(*const u8, usize, u8) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
        let f_eq_v: extern "C" fn(*const u8, usize, u8) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f1")).unwrap()) };
        let f_ne_s: extern "C" fn(*const u8, usize, u8) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f2")).unwrap()) };
        let f_ne_v: extern "C" fn(*const u8, usize, u8) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f3")).unwrap()) };
        for n in [0usize, 1, 7, 15, 16, 17, 63, 64, 65, 127, 128, 129, 257] {
            let data: Vec<u8> = (0..n).map(|i| if i % 5 == 0 { b'A' } else { (i * 23) as u8 }).collect();
            assert_eq!(f_eq_s(data.as_ptr(), n, b'A'), f_eq_v(data.as_ptr(), n, b'A'), "live JIT count_eq n={n}");
            assert_eq!(f_ne_s(data.as_ptr(), n, b'A'), f_ne_v(data.as_ptr(), n, b'A'), "live JIT count_ne n={n}");
        }
    }
}

#[test]
fn wave117_fold_eq_chains_struct32_bundle_eq_and_slice_iter_pred_loops() {
    // 1. Exact post-`gvn::fold_eq_chains` `struct32_eq_scan` shape from `#2852`:
    //    field `a` checked first (`a == ta`), fields `b, c, d` folded into `((b^tb)|(c^tc)|(d^td)) == 0`!
    //    `bundle_eq_mask` must unwrap the `Or-of-Xor == 0` and emit raw-vector XOR+OR (<= 2 Unzips per 2 structs, ZERO 8x unweave!)
    let mut sc = SsaFn::new(0, "struct32_folded_eq_w117".into());
    let (e0, head, c0, c1, hit_bb, latch, exit) = (
        sc.new_block(),
        sc.new_block(),
        sc.new_block(),
        sc.new_block(),
        sc.new_block(),
        sc.new_block(),
        sc.new_block(),
    );
    let (items, len, tgt) = (sc.new_val(Ty::Ptr), sc.new_val(Ty::I64), sc.new_val(Ty::Ptr));
    let (z0, iv, hits, off, base_p, a0, t0, b0, tb, c0v, tc, d0, td, xb, xc, xd, o1, o2, ip1, hits_hit, hits_m, iv_n) = (
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::Ptr),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
    );
    sc.params = vec![(AbiReg::Gpr(0), Ty::Ptr, items), (AbiReg::Gpr(1), Ty::I64, len), (AbiReg::Gpr(2), Ty::Ptr, tgt)];
    sc.blocks[e0.index()].insts = vec![
        Inst::Param { dst: items, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: tgt, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    sc.blocks[e0.index()].term = Terminator::Jump(head);
    sc.blocks[head.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (latch, iv_n)] },
        Phi { dst: hits, ty: Ty::I64, args: vec![(e0, z0), (latch, hits_m)] },
    ];
    sc.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: c0, else_bb: exit };
    sc.blocks[c0.index()].insts = vec![
        Inst::IntBinImm { dst: off, ty: Ty::I64, op: IntBinOp::Shl, lhs: iv, imm: 5 },
        Inst::IntBin { dst: base_p, ty: Ty::I64, op: IntBinOp::Add, lhs: items, rhs: off },
        Inst::Load { dst: a0, ty: Ty::I64, ptr: base_p, off: 0 },
        Inst::Load { dst: t0, ty: Ty::I64, ptr: tgt, off: 0 },
    ];
    sc.blocks[c0.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: a0, rhs: t0, then_bb: c1, else_bb: latch };
    sc.blocks[c1.index()].insts = vec![
        Inst::Load { dst: b0, ty: Ty::I64, ptr: base_p, off: 8 },
        Inst::Load { dst: tb, ty: Ty::I64, ptr: tgt, off: 8 },
        Inst::Load { dst: c0v, ty: Ty::I64, ptr: base_p, off: 16 },
        Inst::Load { dst: tc, ty: Ty::I64, ptr: tgt, off: 16 },
        Inst::Load { dst: d0, ty: Ty::I64, ptr: base_p, off: 24 },
        Inst::Load { dst: td, ty: Ty::I64, ptr: tgt, off: 24 },
        Inst::IntBin { dst: xb, ty: Ty::I64, op: IntBinOp::Xor, lhs: b0, rhs: tb },
        Inst::IntBin { dst: xc, ty: Ty::I64, op: IntBinOp::Xor, lhs: c0v, rhs: tc },
        Inst::IntBin { dst: xd, ty: Ty::I64, op: IntBinOp::Xor, lhs: d0, rhs: td },
        Inst::IntBin { dst: o1, ty: Ty::I64, op: IntBinOp::Or, lhs: xb, rhs: xc },
        Inst::IntBin { dst: o2, ty: Ty::I64, op: IntBinOp::Or, lhs: o1, rhs: xd },
    ];
    sc.blocks[c1.index()].term =
        Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: o2, imm: 0, then_bb: hit_bb, else_bb: latch };
    sc.blocks[hit_bb.index()].insts = vec![
        Inst::IntBinImm { dst: ip1, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        Inst::IntBin { dst: hits_hit, ty: Ty::I64, op: IntBinOp::Add, lhs: hits, rhs: ip1 },
    ];
    sc.blocks[hit_bb.index()].term = Terminator::Jump(latch);
    sc.blocks[latch.index()].phis = vec![Phi {
        dst: hits_m,
        ty: Ty::I64,
        args: vec![(c0, hits), (c1, hits), (hit_bb, hits_hit)],
    }];
    sc.blocks[latch.index()].insts = vec![Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
    sc.blocks[latch.index()].term = Terminator::Jump(head);
    sc.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, hits)]);
    sc.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let mut scv = sc.clone();
        assert_eq!(vectorize_loops(&mut scv, target, None, &mut |_, _, _| ()), 1, "folded struct32 {target:?}");
        scv.verify().unwrap();
        // Verify raw-vector `bundle_eq_mask` fired: `VecBin(Xor)` >= 4 and NO 8-unzip unweave per 2 structs!
        let main = scv
            .blocks
            .iter()
            .max_by_key(|b| b.insts.iter().filter(|i| matches!(i, Inst::VecLoad { .. })).count())
            .unwrap();
        let vloads = main.insts.iter().filter(|i| matches!(i, Inst::VecLoad { .. })).count();
        let unzips = main
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::VecBin { op: VecBinOp::UnzipEven | VecBinOp::UnzipOdd, .. }))
            .count();
        let xors = main.insts.iter().filter(|i| matches!(i, Inst::VecBin { op: VecBinOp::Xor, .. })).count();
        let nots = main.insts.iter().filter(|i| matches!(i, Inst::VecUn { op: VecUnOp::Not, .. })).count();
        assert!(xors >= vloads, "folded struct32 {target:?} must use bundle_eq_mask Xor: {}", crate::dump::text(&scv));
        assert!(unzips * 2 <= vloads, "folded struct32 {target:?} must NOT emit 8x unweave Unzips (vloads={vloads}, unzips={unzips})");
        assert_eq!(nots, 0, "folded struct32 {target:?} must emit ZERO VecUn(Not) double-negations!");
        for n in [0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 40] {
            let target_rec = [0x1111_2222u64, 0x3333_4444, 0x5555_6666, 0x7777_8888];
            let mut data = Vec::with_capacity(n * 32);
            for i in 0..n {
                let rec = if i == 0 || i == 7 || i == n.saturating_sub(1) {
                    target_rec
                } else if i % 2 == 0 {
                    [target_rec[0], target_rec[1], target_rec[2], target_rec[3] ^ 2]
                } else {
                    [i as u64, 1, 2, 3]
                };
                for w in rec {
                    data.extend_from_slice(&w.to_le_bytes());
                }
            }
            let tgt_bytes: Vec<u8> = target_rec.iter().flat_map(|w| w.to_le_bytes()).collect();
            let args = [0x10_0000u128, n as u128, 0x20_0000u128];
            let [ra, rb] = [&sc, &scv].map(|func| {
                let mut mem = Mem::new(vec![
                    Region { base: 0x10_0000, data: data.clone(), writable: false },
                    Region { base: 0x20_0000, data: tgt_bytes.clone(), writable: false },
                ]);
                run(func, &args, &mut mem, 200_000).unwrap().end
            });
            assert_eq!(ra, rb, "folded struct32 mismatch {target:?} n={n}");
        }
    }

    // 2. `@lower-slayer` Wave 123 2-pointer `slice.iter().position(|&b| b == key)` loop:
    //    `cur = ptr; end = ptr + len; pos = 0; while cur != end { elem = *cur; cur += 1; if elem == key { return pos } pos += 1 }`
    let mut sp = SsaFn::new(0, "slice_iter_position_w117".into());
    let (e0, head, body, step, exit) = (sp.new_block(), sp.new_block(), sp.new_block(), sp.new_block(), sp.new_block());
    let (ptr, len, key, end_p, z0, cur, pos, cur_n, b8, pos_n, out) = (
        sp.new_val(Ty::Ptr),
        sp.new_val(Ty::I64),
        sp.new_val(Ty::I8),
        sp.new_val(Ty::Ptr),
        sp.new_val(Ty::I64),
        sp.new_val(Ty::Ptr),
        sp.new_val(Ty::I64),
        sp.new_val(Ty::Ptr),
        sp.new_val(Ty::I8),
        sp.new_val(Ty::I64),
        sp.new_val(Ty::I64),
    );
    sp.params = vec![
        (AbiReg::Gpr(0), Ty::Ptr, ptr),
        (AbiReg::Gpr(1), Ty::I64, len),
        (AbiReg::Gpr(2), Ty::I8, key),
    ];
    sp.blocks[e0.index()].insts = vec![
        Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: key, ty: Ty::I8, reg: AbiReg::Gpr(2) },
        Inst::IntBin { dst: end_p, ty: Ty::I64, op: IntBinOp::Add, lhs: ptr, rhs: len },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    sp.blocks[e0.index()].term = Terminator::Jump(head);
    sp.blocks[head.index()].phis = vec![
        Phi { dst: cur, ty: Ty::Ptr, args: vec![(e0, ptr), (step, cur_n)] },
        Phi { dst: pos, ty: Ty::I64, args: vec![(e0, z0), (step, pos_n)] },
    ];
    sp.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: cur, rhs: end_p, then_bb: exit, else_bb: body };
    sp.blocks[body.index()].insts = vec![
        Inst::IntBinImm { dst: cur_n, ty: Ty::I64, op: IntBinOp::Add, lhs: cur, imm: 1 },
        Inst::Load { dst: b8, ty: Ty::I8, ptr: cur, off: 0 },
    ];
    sp.blocks[body.index()].term =
        Terminator::BrICmp { ty: Ty::I8, op: ICmpOp::Eq, lhs: b8, rhs: key, then_bb: exit, else_bb: step };
    sp.blocks[step.index()].insts = vec![Inst::IntBinImm { dst: pos_n, ty: Ty::I64, op: IntBinOp::Add, lhs: pos, imm: 1 }];
    sp.blocks[step.index()].term = Terminator::Jump(head);
    sp.blocks[exit.index()].phis = vec![Phi { dst: out, ty: Ty::I64, args: vec![(head, len), (body, pos)] }];
    sp.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
    sp.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let mut spv = sp.clone();
        assert_eq!(vectorize_loops(&mut spv, target, None, &mut |_, _, _| ()), 1, "slice_iter_position {target:?}");
        spv.verify().unwrap();
        assert!(
            spv.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::VecAnyTrue { .. })),
            "2-pointer slice.iter().position must emit VecAnyTrue search on {target:?}"
        );
        for n in [0usize, 1, 15, 16, 17, 40, 41, 128, 257] {
            for hit in [None, Some(0), Some(15), Some(16), Some(n / 2), n.checked_sub(1)] {
                if hit.is_some_and(|h| h >= n) {
                    continue;
                }
                let mut data = vec![b'.'; n];
                if let Some(h) = hit {
                    data[h] = b'X';
                }
                let base = 0x11_0000u64 - n as u64;
                let lo = base & !(PAGE - 1);
                let hi = (base + n.max(1) as u64).div_ceil(PAGE) * PAGE;
                let mut full = vec![0xAAu8; (hi - lo) as usize];
                full[(base - lo) as usize..(base - lo) as usize + n].copy_from_slice(&data);
                let regions = vec![Region { base: lo, data: full, writable: false }];
                let args = [base as u128, n as u128, b'X' as u128];
                let mut ma = Mem::new(regions.clone());
                let ra = run(&sp, &args, &mut ma, 200_000).unwrap().end;
                let mut mb = Mem::new(needed(&regions, &ma.1, PAGE));
                let rb = run(&spv, &args, &mut mb, 200_000)
                    .unwrap_or_else(|e| panic!("page fault {target:?} n={n} hit={hit:?}: {e}"))
                    .end;
                assert_eq!(ra, rb, "slice_iter_position mismatch {target:?} n={n} hit={hit:?}");
            }
        }
    }
}

#[test]
fn wave118_bundle_eq_zero_fields_and_slice_iter_fold_rev_zip() {
    // 1. `struct32_eq_scan` with GVN-simplified constant-0 upper fields `((a^ta)|(b^tb)|c|d) == 0`:
    //    must match `bundle_eq_mask` AND skip `Xor` on the all-zero upper 128-bit target half!
    let mut sc = SsaFn::new(0, "struct32_zero_half_w118".into());
    let (e0, head, body, exit) = (sc.new_block(), sc.new_block(), sc.new_block(), sc.new_block());
    let (items, len, ta, tb, z0, iv, hits, off, base_p, a0, b0, c0, d0, xa, xb, o1, o2, o3, eq, sel, hits_n, iv_n) = (
        sc.new_val(Ty::Ptr),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::Ptr),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I8),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
        sc.new_val(Ty::I64),
    );
    let one = sc.new_val(Ty::I64);
    sc.params = vec![
        (AbiReg::Gpr(0), Ty::Ptr, items),
        (AbiReg::Gpr(1), Ty::I64, len),
        (AbiReg::Gpr(2), Ty::I64, ta),
        (AbiReg::Gpr(3), Ty::I64, tb),
    ];
    sc.blocks[e0.index()].insts = vec![
        Inst::Param { dst: items, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: ta, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        Inst::Param { dst: tb, ty: Ty::I64, reg: AbiReg::Gpr(3) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        Inst::Const { dst: one, ty: Ty::I64, val: 1 },
    ];
    sc.blocks[e0.index()].term = Terminator::Jump(head);
    sc.blocks[head.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
        Phi { dst: hits, ty: Ty::I64, args: vec![(e0, z0), (body, hits_n)] },
    ];
    sc.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    sc.blocks[body.index()].insts = vec![
        Inst::IntBinImm { dst: off, ty: Ty::I64, op: IntBinOp::Shl, lhs: iv, imm: 5 },
        Inst::IntBin { dst: base_p, ty: Ty::I64, op: IntBinOp::Add, lhs: items, rhs: off },
        Inst::Load { dst: a0, ty: Ty::I64, ptr: base_p, off: 0 },
        Inst::Load { dst: b0, ty: Ty::I64, ptr: base_p, off: 8 },
        Inst::Load { dst: c0, ty: Ty::I64, ptr: base_p, off: 16 },
        Inst::Load { dst: d0, ty: Ty::I64, ptr: base_p, off: 24 },
        Inst::IntBin { dst: xa, ty: Ty::I64, op: IntBinOp::Xor, lhs: a0, rhs: ta },
        Inst::IntBin { dst: xb, ty: Ty::I64, op: IntBinOp::Xor, lhs: b0, rhs: tb },
        Inst::IntBin { dst: o1, ty: Ty::I64, op: IntBinOp::Or, lhs: xa, rhs: xb },
        Inst::IntBin { dst: o2, ty: Ty::I64, op: IntBinOp::Or, lhs: o1, rhs: c0 },
        Inst::IntBin { dst: o3, ty: Ty::I64, op: IntBinOp::Or, lhs: o2, rhs: d0 },
        Inst::ICmpImm { dst: eq, ty: Ty::I64, op: ICmpOp::Eq, lhs: o3, imm: 0 },
        Inst::Select { dst: sel, ty: Ty::I64, cond: eq, tval: one, fval: z0 },
        Inst::IntBin { dst: hits_n, ty: Ty::I64, op: IntBinOp::Add, lhs: hits, rhs: sel },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    sc.blocks[body.index()].term = Terminator::Jump(head);
    sc.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, hits)]);
    sc.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let mut scv = sc.clone();
        assert_eq!(vectorize_loops(&mut scv, target, None, &mut |_, _, _| ()), 1, "zero-half struct32 {target:?}");
        scv.verify().unwrap();
        let main = scv
            .blocks
            .iter()
            .max_by_key(|b| b.insts.iter().filter(|i| matches!(i, Inst::VecLoad { .. })).count())
            .unwrap();
        let vloads = main.insts.iter().filter(|i| matches!(i, Inst::VecLoad { .. })).count();
        let xors = main.insts.iter().filter(|i| matches!(i, Inst::VecBin { op: VecBinOp::Xor, .. })).count();
        assert_eq!(xors * 2, vloads, "all-zero upper half must skip half the Xors on {target:?}: {}", crate::dump::text(&scv));
        for n in [0usize, 1, 2, 3, 7, 8, 17] {
            let mut data = Vec::with_capacity(n * 32);
            for i in 0..n {
                let rec = if i % 3 == 0 { [0x11u64, 0x22, 0, 0] } else { [0x11, 0x22, 0, i as u64] };
                for w in rec {
                    data.extend_from_slice(&w.to_le_bytes());
                }
            }
            let args = [0x10_0000u128, n as u128, 0x11, 0x22];
            let [ra, rb] = [&sc, &scv].map(|func| {
                let mut mem = Mem::new(vec![Region { base: 0x10_0000, data: data.clone(), writable: false }]);
                run(func, &args, &mut mem, 200_000).unwrap().end
            });
            assert_eq!(ra, rb, "zero-half struct32 mismatch {target:?} n={n}");
        }
    }

    // 2. `@lower-slayer` Wave 124 2-pointer `.rev().fold(0, |acc, &x| acc + x)` AND `.zip().fold` loops:
    let mut rev = SsaFn::new(0, "slice_rev_fold_i32_w118".into());
    let (e0, head, body, exit) = (rev.new_block(), rev.new_block(), rev.new_block(), rev.new_block());
    let (ptr, len, bytes, end_p, z0, cur, acc, cur_n, x, acc_n) = (
        rev.new_val(Ty::Ptr),
        rev.new_val(Ty::I64),
        rev.new_val(Ty::I64),
        rev.new_val(Ty::Ptr),
        rev.new_val(Ty::I32),
        rev.new_val(Ty::Ptr),
        rev.new_val(Ty::I32),
        rev.new_val(Ty::Ptr),
        rev.new_val(Ty::I32),
        rev.new_val(Ty::I32),
    );
    rev.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr), (AbiReg::Gpr(1), Ty::I64, len)];
    rev.blocks[e0.index()].insts = vec![
        Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::IntBinImm { dst: bytes, ty: Ty::I64, op: IntBinOp::Shl, lhs: len, imm: 2 },
        Inst::IntBin { dst: end_p, ty: Ty::I64, op: IntBinOp::Add, lhs: ptr, rhs: bytes },
        Inst::Const { dst: z0, ty: Ty::I32, val: 0 },
    ];
    rev.blocks[e0.index()].term = Terminator::Jump(head);
    rev.blocks[head.index()].phis = vec![
        Phi { dst: cur, ty: Ty::Ptr, args: vec![(e0, end_p), (body, cur_n)] },
        Phi { dst: acc, ty: Ty::I32, args: vec![(e0, z0), (body, acc_n)] },
    ];
    rev.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: cur, rhs: ptr, then_bb: exit, else_bb: body };
    rev.blocks[body.index()].insts = vec![
        Inst::IntBinImm { dst: cur_n, ty: Ty::I64, op: IntBinOp::Sub, lhs: cur, imm: 4 },
        Inst::Load { dst: x, ty: Ty::I32, ptr: cur_n, off: 0 },
        Inst::IntBin { dst: acc_n, ty: Ty::I32, op: IntBinOp::Add, lhs: acc, rhs: x },
    ];
    rev.blocks[body.index()].term = Terminator::Jump(head);
    rev.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, acc)]);
    rev.verify().unwrap();

    // 3. Paired 2-pointer `.zip().fold(0, |acc, (&a, &b)| acc + a * b)`:
    let mut zp = SsaFn::new(0, "slice_zip_dot_i32_w118".into());
    let (e0, head, body, exit) = (zp.new_block(), zp.new_block(), zp.new_block(), zp.new_block());
    let (pa, pb, len, bytes, end_a, z0, ca, cb, acc, ca_n, cb_n, va, vb, pr, acc_n) = (
        zp.new_val(Ty::Ptr),
        zp.new_val(Ty::Ptr),
        zp.new_val(Ty::I64),
        zp.new_val(Ty::I64),
        zp.new_val(Ty::Ptr),
        zp.new_val(Ty::I32),
        zp.new_val(Ty::Ptr),
        zp.new_val(Ty::Ptr),
        zp.new_val(Ty::I32),
        zp.new_val(Ty::Ptr),
        zp.new_val(Ty::Ptr),
        zp.new_val(Ty::I32),
        zp.new_val(Ty::I32),
        zp.new_val(Ty::I32),
        zp.new_val(Ty::I32),
    );
    zp.params = vec![
        (AbiReg::Gpr(0), Ty::Ptr, pa),
        (AbiReg::Gpr(1), Ty::Ptr, pb),
        (AbiReg::Gpr(2), Ty::I64, len),
    ];
    zp.blocks[e0.index()].insts = vec![
        Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        Inst::IntBinImm { dst: bytes, ty: Ty::I64, op: IntBinOp::Shl, lhs: len, imm: 2 },
        Inst::IntBin { dst: end_a, ty: Ty::I64, op: IntBinOp::Add, lhs: pa, rhs: bytes },
        Inst::Const { dst: z0, ty: Ty::I32, val: 0 },
    ];
    zp.blocks[e0.index()].term = Terminator::Jump(head);
    zp.blocks[head.index()].phis = vec![
        Phi { dst: ca, ty: Ty::Ptr, args: vec![(e0, pa), (body, ca_n)] },
        Phi { dst: cb, ty: Ty::Ptr, args: vec![(e0, pb), (body, cb_n)] },
        Phi { dst: acc, ty: Ty::I32, args: vec![(e0, z0), (body, acc_n)] },
    ];
    zp.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: ca, rhs: end_a, then_bb: exit, else_bb: body };
    zp.blocks[body.index()].insts = vec![
        Inst::Load { dst: va, ty: Ty::I32, ptr: ca, off: 0 },
        Inst::Load { dst: vb, ty: Ty::I32, ptr: cb, off: 0 },
        Inst::IntBinImm { dst: ca_n, ty: Ty::I64, op: IntBinOp::Add, lhs: ca, imm: 4 },
        Inst::IntBinImm { dst: cb_n, ty: Ty::I64, op: IntBinOp::Add, lhs: cb, imm: 4 },
        Inst::IntBin { dst: pr, ty: Ty::I32, op: IntBinOp::Mul, lhs: va, rhs: vb },
        Inst::IntBin { dst: acc_n, ty: Ty::I32, op: IntBinOp::Add, lhs: acc, rhs: pr },
    ];
    zp.blocks[body.index()].term = Terminator::Jump(head);
    zp.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, acc)]);
    zp.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        // Commutative reverse-stride `.rev().fold()` skips `VecUnOp::Reverse` completely and vectorizes on ALL 3 targets!
        let mut rev_v = rev.clone();
        assert_eq!(vectorize_loops(&mut rev_v, target, None, &mut |_, _, _| ()), 1, "rev().fold() {target:?}");
        rev_v.verify().unwrap();
        assert!(
            !rev_v.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::VecUn { op: VecUnOp::Reverse, .. })),
            "commutative rev().fold() must emit ZERO VecUn(Reverse) on {target:?}: {}",
            crate::dump::text(&rev_v)
        );
        let mut zp_v = zp.clone();
        assert_eq!(vectorize_loops(&mut zp_v, target, None, &mut |_, _, _| ()), 1, "zip().fold() {target:?}");
        zp_v.verify().unwrap();
        for n in [0usize, 1, 3, 4, 7, 8, 15, 16, 33] {
            let da: Vec<u8> = (0..n).flat_map(|i| ((i as i32).wrapping_mul(17).wrapping_sub(5)).to_le_bytes()).collect();
            let db: Vec<u8> = (0..n).flat_map(|i| ((i as i32).wrapping_mul(31).wrapping_add(9)).to_le_bytes()).collect();
            let [r0, r1] = [&rev, &rev_v].map(|func| {
                let mut mem = Mem::new(vec![Region { base: 0x10_0000, data: da.clone(), writable: false }]);
                run(func, &[0x10_0000, n as u128], &mut mem, 200_000).unwrap().end
            });
            assert_eq!(r0, r1, "rev().fold() mismatch {target:?} n={n}");
            let [z0, z1] = [&zp, &zp_v].map(|func| {
                let mut mem = Mem::new(vec![
                    Region { base: 0x10_0000, data: da.clone(), writable: false },
                    Region { base: 0x20_0000, data: db.clone(), writable: false },
                ]);
                run(func, &[0x10_0000, 0x20_0000, n as u128], &mut mem, 200_000).unwrap().end
            });
            assert_eq!(z0, z1, "zip().fold() mismatch {target:?} n={n}");
        }
    }

    // 4. Reverse `u8 -> u64` sum (`vf = 16 >= 8`, exercises masked `tail()` with `unordered_rev` -> ZERO `Reverse`!):
    let mut rev8 = SsaFn::new(0, "slice_rev_sum_u8_w120".into());
    let (e0, head, body, exit) = (rev8.new_block(), rev8.new_block(), rev8.new_block(), rev8.new_block());
    let (ptr, len, end_p, z0, cur, acc, cur_n, b8, x64, acc_n) = (
        rev8.new_val(Ty::Ptr),
        rev8.new_val(Ty::I64),
        rev8.new_val(Ty::Ptr),
        rev8.new_val(Ty::I64),
        rev8.new_val(Ty::Ptr),
        rev8.new_val(Ty::I64),
        rev8.new_val(Ty::Ptr),
        rev8.new_val(Ty::I8),
        rev8.new_val(Ty::I64),
        rev8.new_val(Ty::I64),
    );
    rev8.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr), (AbiReg::Gpr(1), Ty::I64, len)];
    rev8.blocks[e0.index()].insts = vec![
        Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::IntBin { dst: end_p, ty: Ty::I64, op: IntBinOp::Add, lhs: ptr, rhs: len },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    rev8.blocks[e0.index()].term = Terminator::Jump(head);
    rev8.blocks[head.index()].phis = vec![
        Phi { dst: cur, ty: Ty::Ptr, args: vec![(e0, end_p), (body, cur_n)] },
        Phi { dst: acc, ty: Ty::I64, args: vec![(e0, z0), (body, acc_n)] },
    ];
    rev8.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: cur, rhs: ptr, then_bb: exit, else_bb: body };
    rev8.blocks[body.index()].insts = vec![
        Inst::IntBinImm { dst: cur_n, ty: Ty::I64, op: IntBinOp::Sub, lhs: cur, imm: 1 },
        Inst::Load { dst: b8, ty: Ty::I8, ptr: cur_n, off: 0 },
        Inst::ZExt { dst: x64, dst_ty: Ty::I64, src_ty: Ty::I8, src: b8 },
        Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: x64 },
    ];
    rev8.blocks[body.index()].term = Terminator::Jump(head);
    rev8.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
    rev8.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let mut rev8_v = rev8.clone();
        assert_eq!(vectorize_loops(&mut rev8_v, target, None, &mut |_, _, _| ()), 1, "rev_sum_u8 {target:?}");
        rev8_v.verify().unwrap();
        assert!(
            !rev8_v.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::VecUn { op: VecUnOp::Reverse, .. })),
            "rev_sum_u8 must emit ZERO VecUn(Reverse) even in masked tail on {target:?}"
        );
        for n in [0usize, 1, 2, 3, 15, 16, 17, 31, 32, 33, 65, 129] {
            let da: Vec<u8> = (0..n).map(|i| ((i * 41 + 7) & 0xFF) as u8).collect();
            let [r0, r1] = [&rev8, &rev8_v].map(|func| {
                let mut mem = Mem::new(vec![Region { base: 0x10_0000, data: da.clone(), writable: false }]);
                run(func, &[0x10_0000, n as u128], &mut mem, 200_000).unwrap().end
            });
            assert_eq!(r0, r1, "rev_sum_u8 masked-tail mismatch {target:?} n={n}");
        }
    }
}

#[test]
fn wave119_clamp_f32_f64_i32_u8_and_3input_fma_loops() {
    // 1. Branchless `clamp(x, lo, hi)` across `f32`, `f64`, `i32`, `u8`:
    //    ARM64 hits `uf=8` (128B/iter!), x86_64 hits `uf=4` (64B/iter!) AND emits `FMax+FMin` (0 `VecBsl`) for floats!
    let build_clamp_flt = |ty: Ty, scale: u8| {
        let mut f = SsaFn::new(0, format!("clamp_{ty:?}_w119"));
        let (e0, head, body, exit) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
        let (dst, src, len, lo, hi, z0, iv, x, c1, y, c2, z, iv_n) = (
            f.new_val(Ty::Ptr),
            f.new_val(Ty::Ptr),
            f.new_val(Ty::I64),
            f.new_val(ty),
            f.new_val(ty),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(ty),
            f.new_val(Ty::I8),
            f.new_val(ty),
            f.new_val(Ty::I8),
            f.new_val(ty),
            f.new_val(Ty::I64),
        );
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, dst),
            (AbiReg::Gpr(1), Ty::Ptr, src),
            (AbiReg::Gpr(2), Ty::I64, len),
            (AbiReg::Fpr(0), ty, lo),
            (AbiReg::Fpr(1), ty, hi),
        ];
        f.blocks[e0.index()].insts = vec![
            Inst::Param { dst, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: src, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: lo, ty, reg: AbiReg::Fpr(0) },
            Inst::Param { dst: hi, ty, reg: AbiReg::Fpr(1) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ];
        f.blocks[e0.index()].term = Terminator::Jump(head);
        f.blocks[head.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] }];
        f.blocks[head.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
        f.blocks[body.index()].insts = vec![
            Inst::LoadIdx { dst: x, ty, base: src, idx: iv, scale },
            Inst::FCmp { dst: c1, ty, op: FCmpOp::Lt, lhs: x, rhs: lo },
            Inst::Select { dst: y, ty, cond: c1, tval: lo, fval: x },
            Inst::FCmp { dst: c2, ty, op: FCmpOp::Gt, lhs: y, rhs: hi },
            Inst::Select { dst: z, ty, cond: c2, tval: hi, fval: y },
            Inst::StoreIdx { ty, base: dst, idx: iv, scale, val: z },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[body.index()].term = Terminator::Jump(head);
        f.blocks[exit.index()].term = Terminator::Ret(vec![]);
        f.verify().unwrap();
        f
    };

    let build_clamp_int = |ty: Ty, scale: u8, signed: bool| {
        let mut f = SsaFn::new(0, format!("clamp_{ty:?}_w119"));
        let (e0, head, body, exit) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
        let (dst, src, len, lo, hi, z0, iv, x, c1, y, c2, z, iv_n) = (
            f.new_val(Ty::Ptr),
            f.new_val(Ty::Ptr),
            f.new_val(Ty::I64),
            f.new_val(ty),
            f.new_val(ty),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(ty),
            f.new_val(Ty::I8),
            f.new_val(ty),
            f.new_val(Ty::I8),
            f.new_val(ty),
            f.new_val(Ty::I64),
        );
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, dst),
            (AbiReg::Gpr(1), Ty::Ptr, src),
            (AbiReg::Gpr(2), Ty::I64, len),
            (AbiReg::Gpr(3), ty, lo),
            (AbiReg::Gpr(4), ty, hi),
        ];
        f.blocks[e0.index()].insts = vec![
            Inst::Param { dst, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: src, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: lo, ty, reg: AbiReg::Gpr(3) },
            Inst::Param { dst: hi, ty, reg: AbiReg::Gpr(4) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ];
        f.blocks[e0.index()].term = Terminator::Jump(head);
        f.blocks[head.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] }];
        f.blocks[head.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
        let (lt, gt) = if signed { (ICmpOp::SLt, ICmpOp::SGt) } else { (ICmpOp::ULt, ICmpOp::UGt) };
        f.blocks[body.index()].insts = vec![
            Inst::LoadIdx { dst: x, ty, base: src, idx: iv, scale },
            Inst::ICmp { dst: c1, ty, op: lt, lhs: x, rhs: lo },
            Inst::Select { dst: y, ty, cond: c1, tval: lo, fval: x },
            Inst::ICmp { dst: c2, ty, op: gt, lhs: y, rhs: hi },
            Inst::Select { dst: z, ty, cond: c2, tval: hi, fval: y },
            Inst::StoreIdx { ty, base: dst, idx: iv, scale, val: z },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[body.index()].term = Terminator::Jump(head);
        f.blocks[exit.index()].term = Terminator::Ret(vec![]);
        f.verify().unwrap();
        f
    };

    let cf32 = build_clamp_flt(Ty::F32, 2);
    let cf64 = build_clamp_flt(Ty::F64, 3);
    let ci32 = build_clamp_int(Ty::I32, 2, true);
    let cu8 = build_clamp_int(Ty::I8, 0, false);

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let want_uf = if target.is_x86_64() { 4usize } else { 8 };
        for (name, orig, is_flt) in [("f32", &cf32, true), ("f64", &cf64, true), ("i32", &ci32, false), ("u8", &cu8, false)] {
            let mut fv = orig.clone();
            assert_eq!(vectorize_loops(&mut fv, target, None, &mut |_, _, _| ()), 1, "clamp_{name} {target:?}");
            fv.verify().unwrap();
            let main_bb = fv
                .blocks
                .iter()
                .max_by_key(|b| b.insts.iter().filter(|i| matches!(i, Inst::VecLoad { .. })).count())
                .unwrap();
            let main_loads = main_bb.insts.iter().filter(|i| matches!(i, Inst::VecLoad { .. })).count();
            assert!(
                main_loads >= want_uf,
                "clamp_{name} {target:?} expected >= {want_uf} VecLoads, got {main_loads}:\n{}",
                crate::dump::text(&fv)
            );
            if !is_flt {
                let has_bsl = main_bb.insts.iter().any(|i| matches!(i, Inst::VecBsl { .. }));
                assert!(!has_bsl, "integer clamp_{name} main loop must use Min/Max with ZERO VecBsl on {target:?}!");
            }
        }
        // Differential bit-exact IEEE-754 check on `clamp_f32` (including `-0.0`, `+0.0`, `NaN`, `-Inf`, `+Inf`!).
        let mut cf32_v = cf32.clone();
        assert_eq!(vectorize_loops(&mut cf32_v, target, None, &mut |_, _, _| ()), 1);
        let special = [
            -0.0f32, 0.0, f32::NAN, f32::NEG_INFINITY, f32::INFINITY, -10.0, -1.0, 0.5, 1.0, 10.0,
        ];
        for n in [0usize, 1, 3, 4, 7, 15, 16, 33, 41] {
            let mut src_bytes = Vec::with_capacity(n * 4);
            for i in 0..n {
                src_bytes.extend_from_slice(&special[i % special.len()].to_le_bytes());
            }
            let args = [
                0x20_0000u128,
                0x10_0000u128,
                n as u128,
                0.0f32.to_bits() as u128,
                1.0f32.to_bits() as u128,
            ];
            let run_one = |func: &SsaFn| {
                let mut mem = Mem::new(vec![
                    Region { base: 0x10_0000, data: src_bytes.clone(), writable: false },
                    Region { base: 0x20_0000, data: vec![0xCCu8; n * 4], writable: true },
                ]);
                run(func, &args, &mut mem, 200_000).unwrap();
                mem.0[1].data.clone()
            };
            assert_eq!(run_one(&cf32), run_one(&cf32_v), "clamp_f32 IEEE-754 mismatch {target:?} n={n}");
        }
    }

    // 2. 3-input FMA-style loop `a[i] = b[i] * c[i] + d[i]` (`f32`):
    //    hits `uf=8` (24 VecLoads = 128B/iter) on ARM64, `uf=4` (12 VecLoads = 64B/iter) on x86_64!
    let mut fma = SsaFn::new(0, "fma3_f32_w119".into());
    let (e0, head, body, exit) = (fma.new_block(), fma.new_block(), fma.new_block(), fma.new_block());
    let (pa, pb, pc, pd, len, z0, iv, vb, vc, vd, prod, sum, iv_n) = (
        fma.new_val(Ty::Ptr),
        fma.new_val(Ty::Ptr),
        fma.new_val(Ty::Ptr),
        fma.new_val(Ty::Ptr),
        fma.new_val(Ty::I64),
        fma.new_val(Ty::I64),
        fma.new_val(Ty::I64),
        fma.new_val(Ty::F32),
        fma.new_val(Ty::F32),
        fma.new_val(Ty::F32),
        fma.new_val(Ty::F32),
        fma.new_val(Ty::F32),
        fma.new_val(Ty::I64),
    );
    fma.params = vec![
        (AbiReg::Gpr(0), Ty::Ptr, pa),
        (AbiReg::Gpr(1), Ty::Ptr, pb),
        (AbiReg::Gpr(2), Ty::Ptr, pc),
        (AbiReg::Gpr(3), Ty::Ptr, pd),
        (AbiReg::Gpr(4), Ty::I64, len),
    ];
    fma.blocks[e0.index()].insts = vec![
        Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: pc, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
        Inst::Param { dst: pd, ty: Ty::Ptr, reg: AbiReg::Gpr(3) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(4) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    fma.blocks[e0.index()].term = Terminator::Jump(head);
    fma.blocks[head.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] }];
    fma.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    fma.blocks[body.index()].insts = vec![
        Inst::LoadIdx { dst: vb, ty: Ty::F32, base: pb, idx: iv, scale: 2 },
        Inst::LoadIdx { dst: vc, ty: Ty::F32, base: pc, idx: iv, scale: 2 },
        Inst::LoadIdx { dst: vd, ty: Ty::F32, base: pd, idx: iv, scale: 2 },
        Inst::FltBin { dst: prod, ty: Ty::F32, op: FltBinOp::FMul, lhs: vb, rhs: vc },
        Inst::FltBin { dst: sum, ty: Ty::F32, op: FltBinOp::FAdd, lhs: prod, rhs: vd },
        Inst::StoreIdx { ty: Ty::F32, base: pa, idx: iv, scale: 2, val: sum },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    fma.blocks[body.index()].term = Terminator::Jump(head);
    fma.blocks[exit.index()].term = Terminator::Ret(vec![]);
    fma.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let mut fmav = fma.clone();
        assert_eq!(vectorize_loops(&mut fmav, target, None, &mut |_, _, _| ()), 1, "fma3 {target:?}");
        fmav.verify().unwrap();
        let want_loads = if target.is_x86_64() { 12usize } else { 24 };
        let main_loads = fmav
            .blocks
            .iter()
            .map(|b| b.insts.iter().filter(|i| matches!(i, Inst::VecLoad { .. })).count())
            .max()
            .unwrap_or(0);
        assert!(main_loads >= want_loads, "fma3 {target:?} expected >= {want_loads} VecLoads, got {main_loads}");
        let brifs = fmav.blocks.iter().filter(|b| matches!(b.term, Terminator::BrIf { .. })).count();
        assert_eq!(brifs, 1, "fma3 3-way alias checks must fuse into 1 single BrIf on {target:?}");
        for &(n, alias_off) in &[(0usize, 1024usize), (17, 1024), (35, 1024), (35, 0), (35, 4)] {
            let mut buf = Vec::with_capacity(2048 * 4);
            for i in 0..2048usize {
                buf.extend_from_slice(&(((i as f32) * 0.25) - 7.5).to_le_bytes());
            }
            let args = [
                (0x10_0000 + alias_off) as u128,
                0x10_0000u128,
                0x20_0000u128,
                0x30_0000u128,
                n as u128,
            ];
            let run_one = |func: &SsaFn| {
                let mut mem = Mem::new(vec![
                    Region { base: 0x10_0000, data: buf.clone(), writable: true },
                    Region { base: 0x20_0000, data: buf.clone(), writable: false },
                    Region { base: 0x30_0000, data: buf.clone(), writable: false },
                ]);
                run(func, &args, &mut mem, 200_000).unwrap();
                mem.0[0].data.clone()
            };
            assert_eq!(run_one(&fma), run_one(&fmav), "fma3 mismatch {target:?} n={n} off={alias_off}");
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        use concorde_codegen::patch::sym_hash;
        let mut cf32_v = cf32.clone();
        assert_eq!(vectorize_loops(&mut cf32_v, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
        let mut fmav = fma.clone();
        assert_eq!(vectorize_loops(&mut fmav, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
        let jit = super::neon_tests::jit(vec![
            crate::emit_a64::compile_fn(&cf32).expect("cf32"),
            crate::emit_a64::compile_fn(&cf32_v).expect("cf32_v"),
            crate::emit_a64::compile_fn(&fma).expect("fma"),
            crate::emit_a64::compile_fn(&fmav).expect("fmav"),
        ]);
        let g_s: extern "C" fn(*mut f32, *const f32, usize, f32, f32) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
        let g_v: extern "C" fn(*mut f32, *const f32, usize, f32, f32) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f1")).unwrap()) };
        let inp = [
            -0.0f32, 0.0, f32::NAN, -5.0, 0.25, 2.5, f32::NEG_INFINITY, f32::INFINITY,
            -1.0, 0.0, 1.0, 0.5, -0.0, 0.75, 1.5, -0.25, 0.125, -0.0, 3.0, 0.9,
            -2.0, 0.0, 0.4, 0.6, 0.8, 1.0, 1.2, -0.1, 0.3, 0.7, 0.2, 0.99, 1.01,
        ];
        let (mut o0, mut o1) = ([0f32; 33], [0f32; 33]);
        g_s(o0.as_mut_ptr(), inp.as_ptr(), inp.len(), 0.0, 1.0);
        g_v(o1.as_mut_ptr(), inp.as_ptr(), inp.len(), 0.0, 1.0);
        assert_eq!(o0.map(f32::to_bits), o1.map(f32::to_bits), "live ARM64 MAP_JIT clamp_f32 mismatch!");

        let m_s: extern "C" fn(*mut f32, *const f32, *const f32, *const f32, usize) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f2")).unwrap()) };
        let m_v: extern "C" fn(*mut f32, *const f32, *const f32, *const f32, usize) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f3")).unwrap()) };
        let b: Vec<f32> = (0..67).map(|i| i as f32 * 0.5 - 10.0).collect();
        let c: Vec<f32> = (0..67).map(|i| (i as f32 * 1.25).sin()).collect();
        let d: Vec<f32> = (0..67).map(|i| i as f32 * -0.125).collect();
        let (mut a0, mut a1) = (vec![0f32; 67], vec![0f32; 67]);
        m_s(a0.as_mut_ptr(), b.as_ptr(), c.as_ptr(), d.as_ptr(), b.len());
        m_v(a1.as_mut_ptr(), b.as_ptr(), c.as_ptr(), d.as_ptr(), b.len());
        assert_eq!(
            a0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            a1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "live ARM64 MAP_JIT fma3 mismatch!"
        );
    }

    // 3. SIMD `slice == slice` (`&[u16]`, `&[u32]`, `&[u64]`) across ALL 3 targets (incl. baseline SSE2 `X86_64Linux`!)
    //    with strict 4 KiB OS page-boundary safety!
    for (ty, scale, name) in [(Ty::I16, 1u8, "u16"), (Ty::I32, 2u8, "u32"), (Ty::I64, 3u8, "u64")] {
        let mut eqf = SsaFn::new(0, format!("slice_eq_{name}_w119"));
        let (e0, head, body, step, exit) =
            (eqf.new_block(), eqf.new_block(), eqf.new_block(), eqf.new_block(), eqf.new_block());
        let (pa, pb, len, z0, t1, f0, iv, va, vb, iv_n, res) = (
            eqf.new_val(Ty::Ptr),
            eqf.new_val(Ty::Ptr),
            eqf.new_val(Ty::I64),
            eqf.new_val(Ty::I64),
            eqf.new_val(Ty::I8),
            eqf.new_val(Ty::I8),
            eqf.new_val(Ty::I64),
            eqf.new_val(ty),
            eqf.new_val(ty),
            eqf.new_val(Ty::I64),
            eqf.new_val(Ty::I8),
        );
        eqf.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, pa),
            (AbiReg::Gpr(1), Ty::Ptr, pb),
            (AbiReg::Gpr(2), Ty::I64, len),
        ];
        eqf.blocks[e0.index()].insts = vec![
            Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: t1, ty: Ty::I8, val: 1 },
            Inst::Const { dst: f0, ty: Ty::I8, val: 0 },
        ];
        eqf.blocks[e0.index()].term = Terminator::Jump(head);
        eqf.blocks[head.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (step, iv_n)] }];
        eqf.blocks[head.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
        eqf.blocks[body.index()].insts = vec![
            Inst::LoadIdx { dst: va, ty, base: pa, idx: iv, scale },
            Inst::LoadIdx { dst: vb, ty, base: pb, idx: iv, scale },
        ];
        eqf.blocks[body.index()].term =
            Terminator::BrICmp { ty, op: ICmpOp::Ne, lhs: va, rhs: vb, then_bb: exit, else_bb: step };
        eqf.blocks[step.index()].insts =
            vec![Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
        eqf.blocks[step.index()].term = Terminator::Jump(head);
        eqf.blocks[exit.index()].phis = vec![Phi { dst: res, ty: Ty::I8, args: vec![(head, t1), (body, f0)] }];
        eqf.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, res)]);
        eqf.verify().unwrap();

        let elem_bytes = ty.bytes() as usize;
        for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
            let mut eqv = eqf.clone();
            assert_eq!(vectorize_loops(&mut eqv, target, None, &mut |_, _, _| ()), 1, "slice_eq_{name} {target:?}");
            eqv.verify().unwrap();
            assert!(
                eqv.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::VecBin { op: VecBinOp::Xor, .. })),
                "slice_eq_{name} {target:?} must emit Xor+VecAnyTrue search"
            );
            for n in [0usize, 1, 7, 16, 33, 65] {
                for diff_at in [None, Some(0), Some(n / 2), n.checked_sub(1)] {
                    if diff_at.is_some_and(|d| d >= n) {
                        continue;
                    }
                    let mut da: Vec<u8> = (0..n * elem_bytes).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();
                    let mut db = da.clone();
                    if let Some(d) = diff_at {
                        db[d * elem_bytes] ^= 1;
                    }
                    let base_a = 0x11_0000u64 - (n * elem_bytes) as u64;
                    let base_b = 0x21_0000u64 - (n * elem_bytes) as u64;
                    let pad = |base: u64, d: &mut Vec<u8>| {
                        let lo = base & !(PAGE - 1);
                        let hi = (base + d.len().max(1) as u64).div_ceil(PAGE) * PAGE;
                        let mut full = vec![0xAAu8; (hi - lo) as usize];
                        full[(base - lo) as usize..(base - lo) as usize + d.len()].copy_from_slice(d);
                        Region { base: lo, data: full, writable: false }
                    };
                    let regions = vec![pad(base_a, &mut da), pad(base_b, &mut db)];
                    let args = [base_a as u128, base_b as u128, n as u128];
                    let mut ma = Mem::new(regions.clone());
                    let ra = run(&eqf, &args, &mut ma, 200_000).unwrap().end;
                    let mut mb = Mem::new(needed(&regions, &ma.1, PAGE));
                    let rb = run(&eqv, &args, &mut mb, 200_000)
                        .unwrap_or_else(|e| panic!("page fault slice_eq_{name} {target:?} n={n}: {e}"))
                        .end;
                    assert_eq!(ra, rb, "slice_eq_{name} mismatch {target:?} n={n} diff={diff_at:?}");
                }
            }
        }
    }
}

#[test]
fn wave121_argmax_argmin_all_types_ties_nans_and_live_jit() {
    #[derive(Clone, Copy)]
    enum CmpSpec {
        Int(ICmpOp),
        Flt(FCmpOp),
    }
    let build_argext = |name: &str, ty: Ty, scale: u8, cmp: CmpSpec, diamond: bool, init_bits: u64, init_idx: u64, start_i: u64| {
        let mut f = SsaFn::new(0, name.into());
        let (e0, head, body, exit) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
        let (pa, n, out_v, out_i) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::Ptr), f.new_val(Ty::Ptr));
        let (c_start, c_iv, c_ii) = (f.new_val(Ty::I64), f.new_val(ty), f.new_val(Ty::I64));
        let (iv, best, bi) = (f.new_val(Ty::I64), f.new_val(ty), f.new_val(Ty::I64));
        let (x, cond, best_n, bi_n, iv_n) =
            (f.new_val(ty), f.new_val(Ty::I8), f.new_val(ty), f.new_val(Ty::I64), f.new_val(Ty::I64));
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, pa),
            (AbiReg::Gpr(1), Ty::I64, n),
            (AbiReg::Gpr(2), Ty::Ptr, out_v),
            (AbiReg::Gpr(3), Ty::Ptr, out_i),
        ];
        f.blocks[e0.index()].insts = vec![
            Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: out_v, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: out_i, ty: Ty::Ptr, reg: AbiReg::Gpr(3) },
            Inst::Const { dst: c_start, ty: Ty::I64, val: start_i },
            Inst::Const { dst: c_iv, ty, val: init_bits },
            Inst::Const { dst: c_ii, ty: Ty::I64, val: init_idx },
        ];
        f.blocks[e0.index()].term = Terminator::Jump(head);
        f.blocks[head.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n, then_bb: body, else_bb: exit };
        let cmp_inst = match cmp {
            CmpSpec::Int(op) => Inst::ICmp { dst: cond, ty, op, lhs: x, rhs: best },
            CmpSpec::Flt(op) => Inst::FCmp { dst: cond, ty, op, lhs: x, rhs: best },
        };
        if diamond {
            let (take, latch) = (f.new_block(), f.new_block());
            f.blocks[head.index()].phis = vec![
                Phi { dst: iv, ty: Ty::I64, args: vec![(e0, c_start), (latch, iv_n)] },
                Phi { dst: best, ty, args: vec![(e0, c_iv), (latch, best_n)] },
                Phi { dst: bi, ty: Ty::I64, args: vec![(e0, c_ii), (latch, bi_n)] },
            ];
            f.blocks[body.index()].insts = vec![Inst::LoadIdx { dst: x, ty, base: pa, idx: iv, scale }, cmp_inst];
            f.blocks[body.index()].term = Terminator::BrIf { cond, then_bb: take, else_bb: latch };
            f.blocks[take.index()].term = Terminator::Jump(latch);
            f.blocks[latch.index()].phis = vec![
                Phi { dst: best_n, ty, args: vec![(body, best), (take, x)] },
                Phi { dst: bi_n, ty: Ty::I64, args: vec![(body, bi), (take, iv)] },
            ];
            f.blocks[latch.index()].insts =
                vec![Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
            f.blocks[latch.index()].term = Terminator::Jump(head);
        } else {
            f.blocks[head.index()].phis = vec![
                Phi { dst: iv, ty: Ty::I64, args: vec![(e0, c_start), (body, iv_n)] },
                Phi { dst: best, ty, args: vec![(e0, c_iv), (body, best_n)] },
                Phi { dst: bi, ty: Ty::I64, args: vec![(e0, c_ii), (body, bi_n)] },
            ];
            f.blocks[body.index()].insts = vec![
                Inst::LoadIdx { dst: x, ty, base: pa, idx: iv, scale },
                cmp_inst,
                Inst::Select { dst: best_n, ty, cond, tval: x, fval: best },
                Inst::Select { dst: bi_n, ty: Ty::I64, cond, tval: iv, fval: bi },
                Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ];
            f.blocks[body.index()].term = Terminator::Jump(head);
        }
        f.blocks[exit.index()].insts = vec![
            Inst::Store { ty, ptr: out_v, off: 0, val: best },
            Inst::Store { ty: Ty::I64, ptr: out_i, off: 0, val: bi },
        ];
        f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, bi)]);
        f.verify().unwrap();
        f
    };

    let all3 = [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux];
    let arm_and_mac = [OptTarget::Arm64Macos, OptTarget::X86_64Macos];
    let lens = [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129];

    // 1. i32 (strict > and non-strict >=, Select and diamond if, plus start_i = 1)
    for (name, op, diamond, init, init_idx, start_i) in [
        ("argmax_i32_gt", CmpSpec::Int(ICmpOp::SGt), false, i32::MIN as u32 as u64, 999u64, 0u64),
        ("argmax_i32_ge_diamond", CmpSpec::Int(ICmpOp::SGe), true, 0u64, 777u64, 0u64),
        ("argmax_i32_start1", CmpSpec::Int(ICmpOp::SGt), false, 10u64, 0u64, 1u64),
    ] {
        let f = build_argext(name, Ty::I32, 2, op, diamond, init, init_idx, start_i);
        for target in all3 {
            let mut v = f.clone();
            assert_eq!(vectorize_loops(&mut v, target, None, &mut |_, _, _| ()), 1, "{name} {target:?}");
            v.verify().unwrap();
            assert!(
                v.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::VecBsl { .. })),
                "{name} {target:?} must emit VecBsl"
            );
            for &n in &lens {
                let mut bytes = Vec::with_capacity(n * 4);
                for i in 0..n {
                    // Mix negative, positive, repeated max ties across lanes!
                    let val: i32 = match i % 11 {
                        0 => 0,
                        3 => 50,
                        7 => 50,
                        9 => -100,
                        _ => ((i as i32 * 37) % 51) - 20,
                    };
                    bytes.extend_from_slice(&val.to_le_bytes());
                }
                let regs = vec![
                    Region { base: 0x10000, data: bytes, writable: false },
                    Region { base: 0x20000, data: vec![0; 8], writable: true },
                    Region { base: 0x30000, data: vec![0; 8], writable: true },
                ];
                let args = [0x10000u128, n as u128, 0x20000u128, 0x30000u128];
                let mut m0 = Mem::new(regs.clone());
                let mut m1 = Mem::new(regs);
                let r0 = run(&f, &args, &mut m0, 200_000).unwrap().end;
                let r1 = run(&v, &args, &mut m1, 200_000).unwrap().end;
                assert_eq!(r0, r1, "{name} {target:?} n={n} ret");
                assert_eq!(m0.0[1].data, m1.0[1].data, "{name} {target:?} n={n} best_val");
                assert_eq!(m0.0[2].data, m1.0[2].data, "{name} {target:?} n={n} best_idx");
            }
        }
    }

    // 2. u32 argmin (< and <=)
    for (name, op) in [("argmin_u32_lt", CmpSpec::Int(ICmpOp::ULt)), ("argmin_u32_le", CmpSpec::Int(ICmpOp::ULe))] {
        let f = build_argext(name, Ty::I32, 2, op, false, u32::MAX as u64, 555, 0);
        for target in all3 {
            let mut v = f.clone();
            assert_eq!(vectorize_loops(&mut v, target, None, &mut |_, _, _| ()), 1, "{name} {target:?}");
            v.verify().unwrap();
            for &n in &lens {
                let mut bytes = Vec::with_capacity(n * 4);
                for i in 0..n {
                    let val: u32 = if i % 13 == 4 { 7 } else { 100 + ((i as u32 * 53) % 900) };
                    bytes.extend_from_slice(&val.to_le_bytes());
                }
                let regs = vec![
                    Region { base: 0x10000, data: bytes, writable: false },
                    Region { base: 0x20000, data: vec![0; 8], writable: true },
                    Region { base: 0x30000, data: vec![0; 8], writable: true },
                ];
                let args = [0x10000u128, n as u128, 0x20000u128, 0x30000u128];
                let mut m0 = Mem::new(regs.clone());
                let mut m1 = Mem::new(regs);
                assert_eq!(run(&f, &args, &mut m0, 200_000).unwrap().end, run(&v, &args, &mut m1, 200_000).unwrap().end);
                assert_eq!(m0.0[1].data, m1.0[1].data, "{name} {target:?} n={n} best_val");
                assert_eq!(m0.0[2].data, m1.0[2].data, "{name} {target:?} n={n} best_idx");
            }
        }
    }

    // 3. f32 argmax & argmin (>, >=, <, <=) — bit-exact on NaN, -0.0 vs +0.0 ties, init=NaN, init=-0.0!
    for (name, op, init_f) in [
        ("argmax_f32_gt", CmpSpec::Flt(FCmpOp::Gt), f32::NEG_INFINITY),
        ("argmax_f32_ge_negzero", CmpSpec::Flt(FCmpOp::Ge), -0.0f32),
        ("argmin_f32_lt", CmpSpec::Flt(FCmpOp::Lt), f32::INFINITY),
        ("argmin_f32_le_nan", CmpSpec::Flt(FCmpOp::Le), f32::NAN),
    ] {
        let f = build_argext(name, Ty::F32, 2, op, false, init_f.to_bits() as u64, 42, 0);
        for target in all3 {
            let mut v = f.clone();
            assert_eq!(vectorize_loops(&mut v, target, None, &mut |_, _, _| ()), 1, "{name} {target:?}");
            v.verify().unwrap();
            for &n in &lens {
                let mut bytes = Vec::with_capacity(n * 4);
                for i in 0..n {
                    let x: f32 = match i % 10 {
                        0 => f32::NAN,
                        2 => -0.0,
                        5 => 0.0,
                        7 => 12.5,
                        8 => -12.5,
                        _ => ((i as i32 * 19) % 25 - 12) as f32 * 0.5,
                    };
                    bytes.extend_from_slice(&x.to_bits().to_le_bytes());
                }
                let regs = vec![
                    Region { base: 0x10000, data: bytes, writable: false },
                    Region { base: 0x20000, data: vec![0; 8], writable: true },
                    Region { base: 0x30000, data: vec![0; 8], writable: true },
                ];
                let args = [0x10000u128, n as u128, 0x20000u128, 0x30000u128];
                let mut m0 = Mem::new(regs.clone());
                let mut m1 = Mem::new(regs);
                assert_eq!(run(&f, &args, &mut m0, 200_000).unwrap().end, run(&v, &args, &mut m1, 200_000).unwrap().end);
                assert_eq!(m0.0[1].data, m1.0[1].data, "{name} {target:?} n={n} best_val bits");
                assert_eq!(m0.0[2].data, m1.0[2].data, "{name} {target:?} n={n} best_idx");
            }
        }
    }

    // 4. f64 & i64 (64-bit `k_elem = I64`) and u8 (narrow `I8 -> I32` widening + masked tail!)
    let f_f64 = build_argext("argmax_f64_gt", Ty::F64, 3, CmpSpec::Flt(FCmpOp::Gt), false, f64::NEG_INFINITY.to_bits(), 88, 0);
    let f_i64 = build_argext("argmin_i64_lt", Ty::I64, 3, CmpSpec::Int(ICmpOp::SLt), false, i64::MAX as u64, 77, 0);
    let f_u8 = build_argext("argmax_u8_ge", Ty::I8, 0, CmpSpec::Int(ICmpOp::UGe), false, 0, 66, 0);
    for target in all3 {
        let mut vf64 = f_f64.clone();
        assert_eq!(vectorize_loops(&mut vf64, target, None, &mut |_, _, _| ()), 1, "f64 {target:?}");
        vf64.verify().unwrap();
        let mut vi64 = f_i64.clone();
        assert_eq!(vectorize_loops(&mut vi64, target, None, &mut |_, _, _| ()), 1, "i64 {target:?}");
        vi64.verify().unwrap();
        for &n in &[0usize, 1, 2, 3, 7, 16, 33, 65] {
            let df64: Vec<u8> = (0..n).flat_map(|i| {
                let x = if i % 9 == 4 { f64::NAN } else { ((i as i64 * 17) % 31 - 15) as f64 };
                x.to_bits().to_le_bytes()
            }).collect();
            let regs = vec![
                Region { base: 0x10000, data: df64, writable: false },
                Region { base: 0x20000, data: vec![0; 8], writable: true },
                Region { base: 0x30000, data: vec![0; 8], writable: true },
            ];
            let args = [0x10000u128, n as u128, 0x20000u128, 0x30000u128];
            let (mut m0, mut m1) = (Mem::new(regs.clone()), Mem::new(regs));
            assert_eq!(run(&f_f64, &args, &mut m0, 200_000).unwrap().end, run(&vf64, &args, &mut m1, 200_000).unwrap().end);
            assert_eq!(m0.0[1].data, m1.0[1].data, "f64 {target:?} n={n} best");
            assert_eq!(m0.0[2].data, m1.0[2].data, "f64 {target:?} n={n} idx");

            let di64: Vec<u8> = (0..n).flat_map(|i| (((i as i64 * 23) % 41 - 20) * 1000).to_le_bytes()).collect();
            let regs = vec![
                Region { base: 0x10000, data: di64, writable: false },
                Region { base: 0x20000, data: vec![0; 8], writable: true },
                Region { base: 0x30000, data: vec![0; 8], writable: true },
            ];
            let (mut m0, mut m1) = (Mem::new(regs.clone()), Mem::new(regs));
            assert_eq!(run(&f_i64, &args, &mut m0, 200_000).unwrap().end, run(&vi64, &args, &mut m1, 200_000).unwrap().end);
            assert_eq!(m0.0[1].data, m1.0[1].data, "i64 {target:?} n={n} best");
            assert_eq!(m0.0[2].data, m1.0[2].data, "i64 {target:?} n={n} idx");
        }
    }
    for target in arm_and_mac {
        let mut vu8 = f_u8.clone();
        assert_eq!(vectorize_loops(&mut vu8, target, None, &mut |_, _, _| ()), 1, "u8 {target:?}");
        vu8.verify().unwrap();
        for &n in &lens {
            let du8: Vec<u8> = (0..n).map(|i| if i % 19 == 7 { 250 } else { ((i * 31 + 5) % 240) as u8 }).collect();
            let regs = vec![
                Region { base: 0x10000, data: du8, writable: false },
                Region { base: 0x20000, data: vec![0; 8], writable: true },
                Region { base: 0x30000, data: vec![0; 8], writable: true },
            ];
            let args = [0x10000u128, n as u128, 0x20000u128, 0x30000u128];
            let (mut m0, mut m1) = (Mem::new(regs.clone()), Mem::new(regs));
            assert_eq!(run(&f_u8, &args, &mut m0, 200_000).unwrap().end, run(&vu8, &args, &mut m1, 200_000).unwrap().end);
            assert_eq!(m0.0[1].data, m1.0[1].data, "u8 {target:?} n={n} best");
            assert_eq!(m0.0[2].data, m1.0[2].data, "u8 {target:?} n={n} idx");
        }
    }

    // 5. Live Apple Silicon ARM64 MAP_JIT verification for f32 and u8 argmax!
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use concorde_codegen::patch::sym_hash;
        let f_f32 = build_argext("argmax_f32_jit", Ty::F32, 2, CmpSpec::Flt(FCmpOp::Gt), false, f32::NEG_INFINITY.to_bits() as u64, 42, 0);
        let mut vf32 = f_f32.clone();
        assert_eq!(vectorize_loops(&mut vf32, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
        let mut vu8 = f_u8.clone();
        assert_eq!(vectorize_loops(&mut vu8, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
        let jit = super::neon_tests::jit(vec![
            crate::emit_a64::compile_fn(&f_f32).expect("compile scalar f32 argmax"),
            crate::emit_a64::compile_fn(&vf32).expect("compile vec f32 argmax"),
            crate::emit_a64::compile_fn(&f_u8).expect("compile scalar u8 argmax"),
            crate::emit_a64::compile_fn(&vu8).expect("compile vec u8 argmax"),
        ]);
        let fn0: extern "C" fn(*const f32, u64, *mut f32, *mut u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
        let fn1: extern "C" fn(*const f32, u64, *mut f32, *mut u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f1")).unwrap()) };
        for &n in &lens {
            let a: Vec<f32> = (0..n).map(|i| match i % 10 { 0 => f32::NAN, 3 => 77.5, 8 => 77.5, _ => (i as f32 * 0.37).sin() * 50.0 }).collect();
            let (mut bv0, mut bi0, mut bv1, mut bi1) = (0.0f32, 0u64, 0.0f32, 0u64);
            let r0 = fn0(a.as_ptr(), n as u64, &mut bv0, &mut bi0);
            let r1 = fn1(a.as_ptr(), n as u64, &mut bv1, &mut bi1);
            assert_eq!((r0, bv0.to_bits(), bi0), (r1, bv1.to_bits(), bi1), "JIT f32 argmax n={n}");
        }

        let fu0: extern "C" fn(*const u8, u64, *mut u8, *mut u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f2")).unwrap()) };
        let fu1: extern "C" fn(*const u8, u64, *mut u8, *mut u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f3")).unwrap()) };
        for &n in &lens {
            let a: Vec<u8> = (0..n).map(|i| if i % 17 == 5 { 244 } else { ((i * 29 + 3) % 240) as u8 }).collect();
            let (mut bv0, mut bi0, mut bv1, mut bi1) = (0u8, 0u64, 0u8, 0u64);
            let r0 = fu0(a.as_ptr(), n as u64, &mut bv0, &mut bi0);
            let r1 = fu1(a.as_ptr(), n as u64, &mut bv1, &mut bi1);
            assert_eq!((r0, bv0, bi0), (r1, bv1, bi1), "JIT u8 argmax n={n}");
        }
    }
}

#[test]
fn wave121_slice_eq_memcmp_64b_uf4_and_16b_tail_page_safe_live_jit() {
    for (ty, scale, name, vf) in [
        (Ty::I8, 0u8, "u8", 16usize),
        (Ty::I16, 1u8, "u16", 8usize),
        (Ty::I32, 2u8, "u32", 4usize),
        (Ty::I64, 3u8, "u64", 2usize),
    ] {
        let mut f = SsaFn::new(0, format!("slice_eq_{name}_w121"));
        let (e0, head, body, step, exit) = (f.new_block(), f.new_block(), f.new_block(), f.new_block(), f.new_block());
        let (pa, pb, len, z0, t1, f0, iv, va, vb, iv_n, res) = (
            f.new_val(Ty::Ptr),
            f.new_val(Ty::Ptr),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I8),
            f.new_val(Ty::I8),
            f.new_val(Ty::I64),
            f.new_val(ty),
            f.new_val(ty),
            f.new_val(Ty::I64),
            f.new_val(Ty::I8),
        );
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, pa),
            (AbiReg::Gpr(1), Ty::Ptr, pb),
            (AbiReg::Gpr(2), Ty::I64, len),
        ];
        f.blocks[e0.index()].insts = vec![
            Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: t1, ty: Ty::I8, val: 1 },
            Inst::Const { dst: f0, ty: Ty::I8, val: 0 },
        ];
        f.blocks[e0.index()].term = Terminator::Jump(head);
        f.blocks[head.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (step, iv_n)] }];
        f.blocks[head.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
        f.blocks[body.index()].insts = vec![
            Inst::LoadIdx { dst: va, ty, base: pa, idx: iv, scale },
            Inst::LoadIdx { dst: vb, ty, base: pb, idx: iv, scale },
        ];
        f.blocks[body.index()].term =
            Terminator::BrICmp { ty, op: ICmpOp::Ne, lhs: va, rhs: vb, then_bb: exit, else_bb: step };
        f.blocks[step.index()].insts =
            vec![Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
        f.blocks[step.index()].term = Terminator::Jump(head);
        f.blocks[exit.index()].phis = vec![Phi { dst: res, ty: Ty::I8, args: vec![(head, t1), (body, f0)] }];
        f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, res)]);
        f.verify().unwrap();

        let elem_bytes = ty.bytes() as usize;
        for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
            let mut v = f.clone();
            assert_eq!(vectorize_loops(&mut v, target, None, &mut |_, _, _| ()), 1, "slice_eq_{name} {target:?}");
            v.verify().unwrap();
            // Must have BOTH a wide (`uf=8` 128B/iter on ARM64, `uf=4` 64B/iter on x86_64) hot loop AND a 16B/iter SIMD tail!
            let want_xors = if target.is_x86_64() { 4 } else { 8 };
            let has_wide = v.blocks.iter().any(|b| {
                b.insts.iter().filter(|i| matches!(i, Inst::VecBin { op: VecBinOp::Xor, .. })).count() == want_xors
            });
            let has_tail16 = v.blocks.iter().any(|b| {
                b.insts.iter().filter(|i| matches!(i, Inst::VecBin { op: VecBinOp::Xor, .. })).count() == 1
            });
            assert!(has_wide, "slice_eq_{name} {target:?} must emit {}B/iter (uf={want_xors}) Xor loop", want_xors * 16);
            assert!(has_tail16, "slice_eq_{name} {target:?} must emit 16B/iter (vf) Xor tail loop");
            // Entry enters SIMD directly at `n >= vf` (`16B`) for `u8`/`u16`/`u32`, and `n >= 8` (`64B`) for
            // 8B `u64` slices (skipping 4 KiB page-math on short `len < 8` `GenericArgs` comparisons!).
            let want_entry = if vf <= 2 { (vf * 4) as u64 } else { vf as u64 };
            let has_direct_vf = v.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                matches!(i, Inst::ICmpImm { op: ICmpOp::UGe, imm, .. } if *imm == want_entry)
            });
            assert!(has_direct_vf, "slice_eq_{name} {target:?} must enter SIMD at n >= {want_entry}");
            // Same-shift 4 KiB page-boundary checks must coalesce to a single `4096 - max(within_a, within_b)`!
            let n_page_subs = v
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter(|i| matches!(i, Inst::IntBin { op: IntBinOp::Sub, .. }))
                .count();
            assert!(n_page_subs <= 2, "slice_eq_{name} {target:?} should coalesce same-shift page-math (got {n_page_subs} Subs)");

            for n in [0usize, 1, 2, 7, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 72, 100, 128, 129] {
                for diff_at in [None, Some(0), Some(1), Some(vf.saturating_sub(1)), Some(vf), Some(n / 2), n.checked_sub(1)] {
                    if diff_at.is_some_and(|d| d >= n) {
                        continue;
                    }
                    let da: Vec<u8> = (0..n * elem_bytes).map(|i| ((i * 31 + 11) & 0xFF) as u8).collect();
                    let mut db = da.clone();
                    if let Some(d) = diff_at {
                        db[d * elem_bytes] ^= 0x80;
                    }
                    // Test BOTH right up against a 4 KiB page boundary AND straddling a 4 KiB page boundary!
                    for (base_a, base_b) in [
                        (0x11_0000u64 - (n * elem_bytes) as u64, 0x21_0000u64 - (n * elem_bytes) as u64),
                        (0x11_0000u64 - 20, 0x21_0000u64 - 36),
                    ] {
                        let pad = |base: u64, d: &[u8]| {
                            let lo = base & !(PAGE - 1);
                            let hi = (base + d.len().max(1) as u64).div_ceil(PAGE) * PAGE;
                            let mut full = vec![0xCCu8; (hi - lo) as usize];
                            full[(base - lo) as usize..(base - lo) as usize + d.len()].copy_from_slice(d);
                            Region { base: lo, data: full, writable: false }
                        };
                        let regions = vec![pad(base_a, &da), pad(base_b, &db)];
                        let args = [base_a as u128, base_b as u128, n as u128];
                        let mut ma = Mem::new(regions.clone());
                        let ra = run(&f, &args, &mut ma, 200_000).unwrap().end;
                        let mut mb = Mem::new(needed(&regions, &ma.1, PAGE));
                        let rb = run(&v, &args, &mut mb, 200_000)
                            .unwrap_or_else(|e| panic!("page fault slice_eq_{name} {target:?} n={n}: {e}"))
                            .end;
                        assert_eq!(ra, rb, "slice_eq_{name} mismatch {target:?} n={n} diff={diff_at:?}");
                    }
                }
            }
        }

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        if ty == Ty::I8 || ty == Ty::I32 {
            use concorde_codegen::patch::sym_hash;
            let mut va = f.clone();
            assert_eq!(vectorize_loops(&mut va, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
            let jit = super::neon_tests::jit(vec![
                crate::emit_a64::compile_fn(&f).expect("compile scalar slice_eq"),
                crate::emit_a64::compile_fn(&va).expect("compile vec slice_eq"),
            ]);
            let fn0: extern "C" fn(*const u8, *const u8, u64) -> u8 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
            let fn1: extern "C" fn(*const u8, *const u8, u64) -> u8 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f1")).unwrap()) };
            for n in [0usize, 1, 15, 16, 17, 32, 48, 63, 64, 65, 96, 128, 135] {
                let da: Vec<u8> = (0..n * elem_bytes).map(|i| ((i * 19 + 5) & 0xFF) as u8).collect();
                for diff_at in [None, Some(0), Some(n / 2), n.checked_sub(1)] {
                    if diff_at.is_some_and(|d| d >= n) {
                        continue;
                    }
                    let mut db = da.clone();
                    if let Some(d) = diff_at {
                        db[d * elem_bytes] ^= 1;
                    }
                    assert_eq!(
                        fn0(da.as_ptr(), db.as_ptr(), n as u64),
                        fn1(da.as_ptr(), db.as_ptr(), n as u64),
                        "JIT slice_eq_{name} n={n} diff={diff_at:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn wave122_widening_i8_u8_mixed_dot_products_and_live_jit() {
    let build_dot = |name: &str, out_ty: Ty, sa: bool, sb: bool| {
        let mut f = SsaFn::new(0, name.into());
        let (e0, head, body, exit) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
        let (pa, pb, n, z0, zacc, iv, acc) = (
            f.new_val(Ty::Ptr),
            f.new_val(Ty::Ptr),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(out_ty),
            f.new_val(Ty::I64),
            f.new_val(out_ty),
        );
        let (a8, b8, aw, bw, prod, acc_n, iv_n) = (
            f.new_val(Ty::I8),
            f.new_val(Ty::I8),
            f.new_val(out_ty),
            f.new_val(out_ty),
            f.new_val(out_ty),
            f.new_val(out_ty),
            f.new_val(Ty::I64),
        );
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, pa),
            (AbiReg::Gpr(1), Ty::Ptr, pb),
            (AbiReg::Gpr(2), Ty::I64, n),
        ];
        f.blocks[e0.index()].insts = vec![
            Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: zacc, ty: out_ty, val: 0 },
        ];
        f.blocks[e0.index()].term = Terminator::Jump(head);
        f.blocks[head.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
            Phi { dst: acc, ty: out_ty, args: vec![(e0, zacc), (body, acc_n)] },
        ];
        f.blocks[head.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n, then_bb: body, else_bb: exit };
        let ext = |dst, src, signed| {
            if signed {
                Inst::SExt { dst, dst_ty: out_ty, src_ty: Ty::I8, src }
            } else {
                Inst::ZExt { dst, dst_ty: out_ty, src_ty: Ty::I8, src }
            }
        };
        f.blocks[body.index()].insts = vec![
            Inst::LoadIdx { dst: a8, ty: Ty::I8, base: pa, idx: iv, scale: 0 },
            Inst::LoadIdx { dst: b8, ty: Ty::I8, base: pb, idx: iv, scale: 0 },
            ext(aw, a8, sa),
            ext(bw, b8, sb),
            Inst::IntBin { dst: prod, ty: out_ty, op: IntBinOp::Mul, lhs: aw, rhs: bw },
            Inst::IntBin { dst: acc_n, ty: out_ty, op: IntBinOp::Add, lhs: acc, rhs: prod },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[body.index()].term = Terminator::Jump(head);
        f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), out_ty, acc)]);
        f.verify().unwrap();
        f
    };

    let cases = [
        ("dot_u8_u8_u32", Ty::I32, false, false),
        ("dot_i8_i8_i32", Ty::I32, true, true),
        ("dot_u8_i8_i32", Ty::I32, false, true),
        ("dot_u8_u8_u64", Ty::I64, false, false),
        ("dot_u8_i8_i64", Ty::I64, false, true),
    ];
    let lens = [0usize, 1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 257];
    let extreme_a: [u8; 8] = [0, 1, 127, 128, 129, 254, 255, 64];
    let extreme_b: [u8; 8] = [0x80, 0xFF, 0, 1, 0x7F, 0x80, 0x7F, 0xC0];

    for (name, out_ty, sa, sb) in cases {
        let f = build_dot(name, out_ty, sa, sb);
        for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
            let mut v = f.clone();
            assert_eq!(vectorize_loops(&mut v, target, None, &mut |_, _, _| ()), 1, "{name} {target:?}");
            v.verify().unwrap();
            if target == OptTarget::Arm64Macos {
                let has_mw = v.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                    matches!(i, Inst::VecBin { elem: VecElem::I8, op: VecBinOp::MulWideLoU | VecBinOp::MulWideLoS, .. })
                });
                let has_apw = v.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                    matches!(i, Inst::VecUn { elem: VecElem::I16, op: VecUnOp::AddPairsWideU | VecUnOp::AddPairsWideS, .. })
                });
                assert!(has_mw && has_apw, "{name} on ARM64 must emit MulWide(I8) + AddPairsWide(I16)");
            }
            for &n in &lens {
                let da: Vec<u8> = (0..n).map(|i| if i < 16 { extreme_a[i % 8] } else { ((i * 53 + 17) & 0xFF) as u8 }).collect();
                let db: Vec<u8> = (0..n).map(|i| if i < 16 { extreme_b[(i / 2) % 8] } else { ((i * 97 + 131) & 0xFF) as u8 }).collect();
                let regs = vec![
                    Region { base: 0x10000, data: da, writable: false },
                    Region { base: 0x20000, data: db, writable: false },
                ];
                let args = [0x10000u128, 0x20000u128, n as u128];
                let (mut m0, mut m1) = (Mem::new(regs.clone()), Mem::new(regs));
                let r0 = run(&f, &args, &mut m0, 200_000).unwrap().end;
                let r1 = run(&v, &args, &mut m1, 200_000).unwrap().end;
                assert_eq!(r0, r1, "{name} {target:?} n={n}");
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use concorde_codegen::patch::sym_hash;
        let f_uu = build_dot("dot_uu_jit", Ty::I32, false, false);
        let f_ui = build_dot("dot_ui_jit", Ty::I32, false, true);
        let (mut v_uu, mut v_ui) = (f_uu.clone(), f_ui.clone());
        assert_eq!(vectorize_loops(&mut v_uu, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
        assert_eq!(vectorize_loops(&mut v_ui, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
        let jit = super::neon_tests::jit(vec![
            crate::emit_a64::compile_fn(&f_uu).expect("f_uu"),
            crate::emit_a64::compile_fn(&v_uu).expect("v_uu"),
            crate::emit_a64::compile_fn(&f_ui).expect("f_ui"),
            crate::emit_a64::compile_fn(&v_ui).expect("v_ui"),
        ]);
        let uu0: extern "C" fn(*const u8, *const u8, u64) -> u32 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
        let uu1: extern "C" fn(*const u8, *const u8, u64) -> u32 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f1")).unwrap()) };
        let ui0: extern "C" fn(*const u8, *const i8, u64) -> i32 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f2")).unwrap()) };
        let ui1: extern "C" fn(*const u8, *const i8, u64) -> i32 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f3")).unwrap()) };
        for &n in &lens {
            let da: Vec<u8> = (0..n).map(|i| ((i * 73 + 255) & 0xFF) as u8).collect();
            let db: Vec<u8> = (0..n).map(|i| ((i * 101 + 128) & 0xFF) as u8).collect();
            assert_eq!(uu0(da.as_ptr(), db.as_ptr(), n as u64), uu1(da.as_ptr(), db.as_ptr(), n as u64), "JIT u8*u8 n={n}");
            assert_eq!(ui0(da.as_ptr(), db.as_ptr() as *const i8, n as u64), ui1(da.as_ptr(), db.as_ptr() as *const i8, n as u64), "JIT u8*i8 n={n}");
        }
    }
}

#[test]
fn wave122_strided_row_column_gather_scatter_and_live_jit() {
    // 1. Runtime-strided matrix column in-place AXPY:
    //    `for r in 0..rows { mat[r * stride] = mat[r * stride] * alpha + beta; }` (`Check::MinStride`!)
    let mut f_axpy = SsaFn::new(0, "col_axpy_f32_w122".into());
    {
        let (e0, head, body, exit) = (f_axpy.new_block(), f_axpy.new_block(), f_axpy.new_block(), f_axpy.new_block());
        let (mat, rows, stride, alpha, beta) = (
            f_axpy.new_val(Ty::Ptr),
            f_axpy.new_val(Ty::I64),
            f_axpy.new_val(Ty::I64),
            f_axpy.new_val(Ty::F32),
            f_axpy.new_val(Ty::F32),
        );
        let (z0, iv, ptr, x, m, y, ptr_n, iv_n) = (
            f_axpy.new_val(Ty::I64),
            f_axpy.new_val(Ty::I64),
            f_axpy.new_val(Ty::Ptr),
            f_axpy.new_val(Ty::F32),
            f_axpy.new_val(Ty::F32),
            f_axpy.new_val(Ty::F32),
            f_axpy.new_val(Ty::Ptr),
            f_axpy.new_val(Ty::I64),
        );
        f_axpy.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, mat),
            (AbiReg::Gpr(1), Ty::I64, rows),
            (AbiReg::Gpr(2), Ty::I64, stride),
            (AbiReg::Fpr(0), Ty::F32, alpha),
            (AbiReg::Fpr(1), Ty::F32, beta),
        ];
        f_axpy.blocks[e0.index()].insts = vec![
            Inst::Param { dst: mat, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: rows, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: stride, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: alpha, ty: Ty::F32, reg: AbiReg::Fpr(0) },
            Inst::Param { dst: beta, ty: Ty::F32, reg: AbiReg::Fpr(1) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ];
        f_axpy.blocks[e0.index()].term = Terminator::Jump(head);
        f_axpy.blocks[head.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
            Phi { dst: ptr, ty: Ty::Ptr, args: vec![(e0, mat), (body, ptr_n)] },
        ];
        f_axpy.blocks[head.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: rows, then_bb: body, else_bb: exit };
        f_axpy.blocks[body.index()].insts = vec![
            Inst::Load { dst: x, ty: Ty::F32, ptr, off: 0 },
            Inst::FltBin { dst: m, ty: Ty::F32, op: FltBinOp::FMul, lhs: x, rhs: alpha },
            Inst::FltBin { dst: y, ty: Ty::F32, op: FltBinOp::FAdd, lhs: m, rhs: beta },
            Inst::Store { ty: Ty::F32, ptr, off: 0, val: y },
            Inst::IntBin { dst: ptr_n, ty: Ty::I64, op: IntBinOp::Add, lhs: ptr, rhs: stride },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f_axpy.blocks[body.index()].term = Terminator::Jump(head);
        f_axpy.blocks[exit.index()].term = Terminator::Ret(vec![]);
        f_axpy.verify().unwrap();
    }

    // 2. Runtime-strided matrix column gather-to-contiguous scaled copy (`Check::Apart` with `step_lin`!):
    //    `for r in 0..rows { dst[r] = mat[r * stride] * alpha + beta; }`
    let mut f_gather = SsaFn::new(0, "col_gather_f64_w122".into());
    {
        let (e0, head, body, exit) =
            (f_gather.new_block(), f_gather.new_block(), f_gather.new_block(), f_gather.new_block());
        let (dst, mat, rows, stride, alpha) = (
            f_gather.new_val(Ty::Ptr),
            f_gather.new_val(Ty::Ptr),
            f_gather.new_val(Ty::I64),
            f_gather.new_val(Ty::I64),
            f_gather.new_val(Ty::F64),
        );
        let (z0, iv, ptr, x, y, ptr_n, iv_n) = (
            f_gather.new_val(Ty::I64),
            f_gather.new_val(Ty::I64),
            f_gather.new_val(Ty::Ptr),
            f_gather.new_val(Ty::F64),
            f_gather.new_val(Ty::F64),
            f_gather.new_val(Ty::Ptr),
            f_gather.new_val(Ty::I64),
        );
        f_gather.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, dst),
            (AbiReg::Gpr(1), Ty::Ptr, mat),
            (AbiReg::Gpr(2), Ty::I64, rows),
            (AbiReg::Gpr(3), Ty::I64, stride),
            (AbiReg::Fpr(0), Ty::F64, alpha),
        ];
        f_gather.blocks[e0.index()].insts = vec![
            Inst::Param { dst, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: mat, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: rows, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: stride, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Param { dst: alpha, ty: Ty::F64, reg: AbiReg::Fpr(0) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ];
        f_gather.blocks[e0.index()].term = Terminator::Jump(head);
        f_gather.blocks[head.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
            Phi { dst: ptr, ty: Ty::Ptr, args: vec![(e0, mat), (body, ptr_n)] },
        ];
        f_gather.blocks[head.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: rows, then_bb: body, else_bb: exit };
        f_gather.blocks[body.index()].insts = vec![
            Inst::Load { dst: x, ty: Ty::F64, ptr, off: 0 },
            Inst::FltBin { dst: y, ty: Ty::F64, op: FltBinOp::FMul, lhs: x, rhs: alpha },
            Inst::StoreIdx { ty: Ty::F64, base: dst, idx: iv, scale: 3, val: y },
            Inst::IntBin { dst: ptr_n, ty: Ty::I64, op: IntBinOp::Add, lhs: ptr, rhs: stride },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f_gather.blocks[body.index()].term = Terminator::Jump(head);
        f_gather.blocks[exit.index()].term = Terminator::Ret(vec![]);
        f_gather.verify().unwrap();
    }

    // 3. Large constant-stride (48-byte struct!) reduction: `for p in structs48 { acc += p.a * p.a + p.b * p.b; }`
    let mut f_aos48 = SsaFn::new(0, "aos48_norm_i32_w122".into());
    {
        let (e0, head, body, exit) =
            (f_aos48.new_block(), f_aos48.new_block(), f_aos48.new_block(), f_aos48.new_block());
        let (base, n, z0, z32, iv, ptr, acc) = (
            f_aos48.new_val(Ty::Ptr),
            f_aos48.new_val(Ty::I64),
            f_aos48.new_val(Ty::I64),
            f_aos48.new_val(Ty::I32),
            f_aos48.new_val(Ty::I64),
            f_aos48.new_val(Ty::Ptr),
            f_aos48.new_val(Ty::I32),
        );
        let (x, y, xx, yy, s, acc_n, ptr_n, iv_n) = (
            f_aos48.new_val(Ty::I32),
            f_aos48.new_val(Ty::I32),
            f_aos48.new_val(Ty::I32),
            f_aos48.new_val(Ty::I32),
            f_aos48.new_val(Ty::I32),
            f_aos48.new_val(Ty::I32),
            f_aos48.new_val(Ty::Ptr),
            f_aos48.new_val(Ty::I64),
        );
        f_aos48.params = vec![(AbiReg::Gpr(0), Ty::Ptr, base), (AbiReg::Gpr(1), Ty::I64, n)];
        f_aos48.blocks[e0.index()].insts = vec![
            Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: z32, ty: Ty::I32, val: 0 },
        ];
        f_aos48.blocks[e0.index()].term = Terminator::Jump(head);
        f_aos48.blocks[head.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
            Phi { dst: ptr, ty: Ty::Ptr, args: vec![(e0, base), (body, ptr_n)] },
            Phi { dst: acc, ty: Ty::I32, args: vec![(e0, z32), (body, acc_n)] },
        ];
        f_aos48.blocks[head.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n, then_bb: body, else_bb: exit };
        f_aos48.blocks[body.index()].insts = vec![
            Inst::Load { dst: x, ty: Ty::I32, ptr, off: 0 },
            Inst::Load { dst: y, ty: Ty::I32, ptr, off: 16 },
            Inst::IntBin { dst: xx, ty: Ty::I32, op: IntBinOp::Mul, lhs: x, rhs: x },
            Inst::IntBin { dst: yy, ty: Ty::I32, op: IntBinOp::Mul, lhs: y, rhs: y },
            Inst::IntBin { dst: s, ty: Ty::I32, op: IntBinOp::Add, lhs: xx, rhs: yy },
            Inst::IntBin { dst: acc_n, ty: Ty::I32, op: IntBinOp::Add, lhs: acc, rhs: s },
            Inst::IntBinImm { dst: ptr_n, ty: Ty::I64, op: IntBinOp::Add, lhs: ptr, imm: 48 },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f_aos48.blocks[body.index()].term = Terminator::Jump(head);
        f_aos48.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, acc)]);
        f_aos48.verify().unwrap();
    }

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let mut v_axpy = f_axpy.clone();
        assert_eq!(vectorize_loops(&mut v_axpy, target, None, &mut |_, _, _| ()), 1, "col_axpy {target:?}");
        v_axpy.verify().unwrap();
        let mut v_gather = f_gather.clone();
        assert_eq!(vectorize_loops(&mut v_gather, target, None, &mut |_, _, _| ()), 1, "col_gather {target:?}");
        v_gather.verify().unwrap();
        let mut v_aos = f_aos48.clone();
        assert_eq!(vectorize_loops(&mut v_aos, target, None, &mut |_, _, _| ()), 1, "aos48 {target:?}");
        v_aos.verify().unwrap();

        // Differential check `col_axpy`: valid positive stride, negative stride, AND aliasing stride=0 (fallback!)
        for &(rows, stride_elems) in &[(0usize, 8isize), (1, 8), (5, 8), (16, 12), (33, 7), (16, -8), (10, 0)] {
            let stride_bytes = (stride_elems * 4) as i64;
            let buf_elems = 512usize;
            let start_elem = if stride_elems < 0 { buf_elems - 1 } else { 0 };
            let data: Vec<u8> = (0..buf_elems).flat_map(|i| ((i as f32 * 0.25) - 3.0).to_bits().to_le_bytes()).collect();
            let regs = vec![Region { base: 0x10000, data, writable: true }];
            let args = [
                (0x10000 + start_elem * 4) as u128,
                rows as u128,
                stride_bytes as u64 as u128,
                2.5f32.to_bits() as u128,
                (-1.25f32).to_bits() as u128,
            ];
            let (mut m0, mut m1) = (Mem::new(regs.clone()), Mem::new(regs));
            run(&f_axpy, &args, &mut m0, 200_000).unwrap();
            run(&v_axpy, &args, &mut m1, 200_000).unwrap();
            assert_eq!(m0.0[0].data, m1.0[0].data, "col_axpy {target:?} rows={rows} stride={stride_elems}");
        }

        // Differential check `col_gather`: disjoint + overlapping (fallback!) + negative stride
        for &(rows, stride_elems, alias) in &[(0usize, 5isize, false), (7, 5, false), (17, 9, false), (12, -5, false), (12, 2, true)] {
            let stride_bytes = (stride_elems * 8) as i64;
            let buf_elems = 256usize;
            let start_elem = if stride_elems < 0 { buf_elems - 1 } else { 0 };
            let data: Vec<u8> = (0..buf_elems).flat_map(|i| (i as f64 * 1.5 - 10.0).to_bits().to_le_bytes()).collect();
            let (regs, dst_addr, mat_addr) = if alias {
                (vec![Region { base: 0x10000, data, writable: true }], 0x10000u64, 0x10000u64)
            } else {
                (
                    vec![
                        Region { base: 0x10000, data, writable: false },
                        Region { base: 0x20000, data: vec![0u8; buf_elems * 8], writable: true },
                    ],
                    0x20000u64,
                    0x10000u64 + (start_elem * 8) as u64,
                )
            };
            let args = [dst_addr as u128, mat_addr as u128, rows as u128, stride_bytes as u64 as u128, 3.25f64.to_bits() as u128];
            let (mut m0, mut m1) = (Mem::new(regs.clone()), Mem::new(regs));
            run(&f_gather, &args, &mut m0, 200_000).unwrap();
            run(&v_gather, &args, &mut m1, 200_000).unwrap();
            assert_eq!(m0.0[m0.0.len() - 1].data, m1.0[m1.0.len() - 1].data, "col_gather {target:?} rows={rows} alias={alias}");
        }

        // Differential check `aos48`
        for &n in &[0usize, 1, 3, 4, 7, 16, 33] {
            let data: Vec<u8> = (0..n * 12).flat_map(|i| (((i as i32 * 13) % 41) - 20).to_le_bytes()).collect();
            let regs = vec![Region { base: 0x10000, data, writable: false }];
            let args = [0x10000u128, n as u128];
            let (mut m0, mut m1) = (Mem::new(regs.clone()), Mem::new(regs));
            assert_eq!(
                run(&f_aos48, &args, &mut m0, 200_000).unwrap().end,
                run(&v_aos, &args, &mut m1, 200_000).unwrap().end,
                "aos48 {target:?} n={n}"
            );
        }
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use concorde_codegen::patch::sym_hash;
        let (mut v_axpy, mut v_aos) = (f_axpy.clone(), f_aos48.clone());
        assert_eq!(vectorize_loops(&mut v_axpy, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
        assert_eq!(vectorize_loops(&mut v_aos, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
        let jit = super::neon_tests::jit(vec![
            crate::emit_a64::compile_fn(&f_axpy).expect("f_axpy"),
            crate::emit_a64::compile_fn(&v_axpy).expect("v_axpy"),
            crate::emit_a64::compile_fn(&f_aos48).expect("f_aos48"),
            crate::emit_a64::compile_fn(&v_aos).expect("v_aos"),
        ]);
        let ax0: extern "C" fn(*mut f32, u64, i64, f32, f32) = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
        let ax1: extern "C" fn(*mut f32, u64, i64, f32, f32) = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f1")).unwrap()) };
        let ao0: extern "C" fn(*const u8, u64) -> i32 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f2")).unwrap()) };
        let ao1: extern "C" fn(*const u8, u64) -> i32 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f3")).unwrap()) };
        for &(rows, stride_elems) in &[(17usize, 9isize), (32, 8), (10, 0)] {
            let mut b0: Vec<f32> = (0..400).map(|i| i as f32 * 0.5 - 4.0).collect();
            let mut b1 = b0.clone();
            ax0(b0.as_mut_ptr(), rows as u64, (stride_elems * 4) as i64, 1.5, 0.75);
            ax1(b1.as_mut_ptr(), rows as u64, (stride_elems * 4) as i64, 1.5, 0.75);
            assert_eq!(
                b0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                b1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "JIT col_axpy rows={rows} stride={stride_elems}"
            );
        }
        let buf: Vec<u8> = (0..65 * 12).flat_map(|i| (((i as i32 * 19) % 50) - 25).to_le_bytes()).collect();
        for &n in &[0usize, 1, 7, 16, 33, 65] {
            assert_eq!(ao0(buf.as_ptr(), n as u64), ao1(buf.as_ptr(), n as u64), "JIT aos48 n={n}");
        }
    }
}

#[test]
fn wave123_nushell_filter_sum_srem_pow2_and_128b_contains_live_jit() {
    // 1. Nushell `i64` `filter(|&x| x > 0 && x % 2 == 0).sum()` (2-pointer `cur != end` loop with signed `SRem(x, 2)`!):
    //    Must collapse `SRem(x, 2) == 0` -> `(x & 1) == 0` (ZERO `SShrImm`/`UShrImm`), and hit `uf=8` (128B/iter,
    //    8x `VecLoad`) on ARM64 NEON and `uf=4` (64B/iter, 4x `VecLoad`) on x86_64 SSE!
    let mut f_nu = SsaFn::new(0, "nu_filter_sum_i64_w123".into());
    {
        let (e0, head, body, exit) = (f_nu.new_block(), f_nu.new_block(), f_nu.new_block(), f_nu.new_block());
        let (base, len, z0, bytes, end, ptr, acc, x, gt0, rem, eq0, ok, sum, acc_n, ptr_n) = (
            f_nu.new_val(Ty::Ptr),
            f_nu.new_val(Ty::I64),
            f_nu.new_val(Ty::I64),
            f_nu.new_val(Ty::I64),
            f_nu.new_val(Ty::Ptr),
            f_nu.new_val(Ty::Ptr),
            f_nu.new_val(Ty::I64),
            f_nu.new_val(Ty::I64),
            f_nu.new_val(Ty::I8),
            f_nu.new_val(Ty::I64),
            f_nu.new_val(Ty::I8),
            f_nu.new_val(Ty::I8),
            f_nu.new_val(Ty::I64),
            f_nu.new_val(Ty::I64),
            f_nu.new_val(Ty::Ptr),
        );
        f_nu.params = vec![(AbiReg::Gpr(0), Ty::Ptr, base), (AbiReg::Gpr(1), Ty::I64, len)];
        f_nu.blocks[e0.index()].insts = vec![
            Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::IntBinImm { dst: bytes, ty: Ty::I64, op: IntBinOp::Shl, lhs: len, imm: 3 },
            Inst::IntBin { dst: end, ty: Ty::I64, op: IntBinOp::Add, lhs: base, rhs: bytes },
        ];
        f_nu.blocks[e0.index()].term = Terminator::Jump(head);
        f_nu.blocks[head.index()].phis = vec![
            Phi { dst: ptr, ty: Ty::Ptr, args: vec![(e0, base), (body, ptr_n)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(e0, z0), (body, acc_n)] },
        ];
        f_nu.blocks[head.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Ne, lhs: ptr, rhs: end, then_bb: body, else_bb: exit };
        f_nu.blocks[body.index()].insts = vec![
            Inst::Load { dst: x, ty: Ty::I64, ptr, off: 0 },
            Inst::ICmpImm { dst: gt0, ty: Ty::I64, op: ICmpOp::SGt, lhs: x, imm: 0 },
            Inst::IntBinImm { dst: rem, ty: Ty::I64, op: IntBinOp::SRem, lhs: x, imm: 2 },
            Inst::ICmpImm { dst: eq0, ty: Ty::I64, op: ICmpOp::Eq, lhs: rem, imm: 0 },
            Inst::IntBin { dst: ok, ty: Ty::I8, op: IntBinOp::And, lhs: gt0, rhs: eq0 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: x },
            Inst::Select { dst: acc_n, ty: Ty::I64, cond: ok, tval: sum, fval: acc },
            Inst::IntBinImm { dst: ptr_n, ty: Ty::I64, op: IntBinOp::Add, lhs: ptr, imm: 8 },
        ];
        f_nu.blocks[body.index()].term = Terminator::Jump(head);
        f_nu.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        f_nu.verify().unwrap();
    }

    // 2. Inverted filter (`if x <= k { continue } sum += x` -> `Select(Cmp(Ge, k, x), 0, x)`): must emit ZERO `VecUn(Not)`!
    let mut f_inv = SsaFn::new(0, "inv_filter_sum_i64_w123".into());
    {
        let (e0, head, body, exit) = (f_inv.new_block(), f_inv.new_block(), f_inv.new_block(), f_inv.new_block());
        let (base, len, k_val, z0, iv, acc, x, le_k, sum, acc_n, iv_n) = (
            f_inv.new_val(Ty::Ptr),
            f_inv.new_val(Ty::I64),
            f_inv.new_val(Ty::I64),
            f_inv.new_val(Ty::I64),
            f_inv.new_val(Ty::I64),
            f_inv.new_val(Ty::I64),
            f_inv.new_val(Ty::I64),
            f_inv.new_val(Ty::I8),
            f_inv.new_val(Ty::I64),
            f_inv.new_val(Ty::I64),
            f_inv.new_val(Ty::I64),
        );
        f_inv.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, base),
            (AbiReg::Gpr(1), Ty::I64, len),
            (AbiReg::Gpr(2), Ty::I64, k_val),
        ];
        f_inv.blocks[e0.index()].insts = vec![
            Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: k_val, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ];
        f_inv.blocks[e0.index()].term = Terminator::Jump(head);
        f_inv.blocks[head.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(e0, z0), (body, acc_n)] },
        ];
        f_inv.blocks[head.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
        f_inv.blocks[body.index()].insts = vec![
            Inst::LoadIdx { dst: x, ty: Ty::I64, base, idx: iv, scale: 3 },
            Inst::ICmp { dst: le_k, ty: Ty::I64, op: ICmpOp::SLe, lhs: x, rhs: k_val },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: x },
            Inst::Select { dst: acc_n, ty: Ty::I64, cond: le_k, tval: acc, fval: sum },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f_inv.blocks[body.index()].term = Terminator::Jump(head);
        f_inv.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        f_inv.verify().unwrap();
    }

    let all3 = [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux];
    for target in all3 {
        let mut v_nu = f_nu.clone();
        assert_eq!(vectorize_loops(&mut v_nu, target, None, &mut |_, _, _| ()), 1, "nu_filter_sum {target:?}");
        v_nu.verify().unwrap();
        let has_shift = v_nu.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(i, Inst::VecUn { op: VecUnOp::SShrImm(_) | VecUnOp::UShrImm(_), .. })
        });
        assert!(!has_shift, "SRem(x, 2) == 0 must collapse to And(x, 1) without shifts on {target:?}");
        let max_loads = v_nu
            .blocks
            .iter()
            .map(|b| b.insts.iter().filter(|i| matches!(i, Inst::VecLoad { .. })).count())
            .max()
            .unwrap_or(0);
        let want_loads = 4;
        assert_eq!(max_loads, want_loads, "nu_filter_sum {target:?} must hit spill-free uf={want_loads} ({}B/iter)", want_loads * 16);

        let mut v_inv = f_inv.clone();
        assert_eq!(vectorize_loops(&mut v_inv, target, None, &mut |_, _, _| ()), 1, "inv_filter_sum {target:?}");
        v_inv.verify().unwrap();
        let has_not = v_inv.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::VecUn { op: VecUnOp::Not, .. }));
        assert!(!has_not, "inv_filter_sum {target:?} must invert CmGeS -> CmGtS with ZERO VecUn(Not)");

        for &n in &[0usize, 1, 2, 3, 7, 8, 15, 16, 17, 33, 65] {
            let data: Vec<u8> = (0..n)
                .flat_map(|i| {
                    let v: i64 = match i % 7 {
                        0 => i64::MIN,
                        1 => -3,
                        2 => -4,
                        3 => 0,
                        4 => i64::MAX,
                        _ => (i as i64 * 17) - 40,
                    };
                    v.to_le_bytes()
                })
                .collect();
            let regs = vec![Region { base: 0x10000, data, writable: false }];
            let (mut m0, mut m1) = (Mem::new(regs.clone()), Mem::new(regs.clone()));
            assert_eq!(
                run(&f_nu, &[0x10000, n as u128], &mut m0, 200_000).unwrap().end,
                run(&v_nu, &[0x10000, n as u128], &mut m1, 200_000).unwrap().end,
                "nu_filter_sum {target:?} n={n}"
            );
            let (mut m2, mut m3) = (Mem::new(regs.clone()), Mem::new(regs));
            assert_eq!(
                run(&f_inv, &[0x10000, n as u128, 10], &mut m2, 200_000).unwrap().end,
                run(&v_inv, &[0x10000, n as u128, 10], &mut m3, 200_000).unwrap().end,
                "inv_filter_sum {target:?} n={n}"
            );
        }
    }

    // 3. 2-pointer `slice::contains` / `str::bytes().position()` at 128B/iter (`uf=8`) on ARM64 NEON & 64B/iter on x86_64!
    //    Specifically verifies lane-127 (`0x80` unsigned `CmGtU`) for `u8` AND scaled `u64` entry at `n = 16`!
    for (ty, shift, step_b, name) in [(Ty::I8, 0u64, 1u64, "u8"), (Ty::I32, 2, 4, "u32"), (Ty::I64, 3, 8, "u64")] {
        let mut fc = SsaFn::new(0, format!("contains_{name}_w123"));
        let (e0, head, body, step, exit) =
            (fc.new_block(), fc.new_block(), fc.new_block(), fc.new_block(), fc.new_block());
        let (base, len, needle, bytes, end, ptr, x, ptr_n, f0, t1, res) = (
            fc.new_val(Ty::Ptr),
            fc.new_val(Ty::I64),
            fc.new_val(ty),
            fc.new_val(Ty::I64),
            fc.new_val(Ty::Ptr),
            fc.new_val(Ty::Ptr),
            fc.new_val(ty),
            fc.new_val(Ty::Ptr),
            fc.new_val(Ty::I8),
            fc.new_val(Ty::I8),
            fc.new_val(Ty::I8),
        );
        fc.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, base),
            (AbiReg::Gpr(1), Ty::I64, len),
            (AbiReg::Gpr(2), ty, needle),
        ];
        fc.blocks[e0.index()].insts = vec![
            Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: needle, ty, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: f0, ty: Ty::I8, val: 0 },
            Inst::Const { dst: t1, ty: Ty::I8, val: 1 },
            Inst::IntBinImm { dst: bytes, ty: Ty::I64, op: IntBinOp::Shl, lhs: len, imm: shift },
            Inst::IntBin { dst: end, ty: Ty::I64, op: IntBinOp::Add, lhs: base, rhs: bytes },
        ];
        fc.blocks[e0.index()].term = Terminator::Jump(head);
        fc.blocks[head.index()].phis = vec![Phi { dst: ptr, ty: Ty::Ptr, args: vec![(e0, base), (step, ptr_n)] }];
        fc.blocks[head.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Ne, lhs: ptr, rhs: end, then_bb: body, else_bb: exit };
        fc.blocks[body.index()].insts = vec![Inst::Load { dst: x, ty, ptr, off: 0 }];
        fc.blocks[body.index()].term =
            Terminator::BrICmp { ty, op: ICmpOp::Eq, lhs: x, rhs: needle, then_bb: exit, else_bb: step };
        fc.blocks[step.index()].insts =
            vec![Inst::IntBinImm { dst: ptr_n, ty: Ty::I64, op: IntBinOp::Add, lhs: ptr, imm: step_b }];
        fc.blocks[step.index()].term = Terminator::Jump(head);
        fc.blocks[exit.index()].phis = vec![Phi { dst: res, ty: Ty::I8, args: vec![(head, f0), (body, t1)] }];
        fc.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, res)]);
        fc.verify().unwrap();

        for target in all3 {
            let mut vc = fc.clone();
            assert_eq!(vectorize_loops(&mut vc, target, None, &mut |_, _, _| ()), 1, "contains_{name} {target:?}");
            vc.verify().unwrap();
            let max_loads = vc
                .blocks
                .iter()
                .map(|b| b.insts.iter().filter(|i| matches!(i, Inst::VecLoad { .. })).count())
                .max()
                .unwrap_or(0);
            let want = if target.is_x86_64() { 4 } else { 8 };
            assert_eq!(max_loads, want, "contains_{name} {target:?} must emit {want}x VecLoad ({}B/iter)", want * 16);

            let elem_b = step_b as usize;
            for &n in &[0usize, 1, 12, 16, 41, 127, 128, 129, 260] {
                for hit_at in [None, Some(0), Some(15), Some(16), Some(126), Some(127), Some(128), n.checked_sub(1)] {
                    if hit_at.is_some_and(|h| h >= n) {
                        continue;
                    }
                    let mut d = vec![0x33u8; n * elem_b];
                    if let Some(h) = hit_at {
                        d[h * elem_b] = 0x7F;
                        for b in 1..elem_b {
                            d[h * elem_b + b] = 0;
                        }
                    }
                    // Align base to 128B - 16*elem_b so element 127 lands right on lane 127 of the first aligned block!
                    let base_addr = 0x10_0000u64 + 128 - (16 * elem_b) as u64;
                    let lo = base_addr & !(PAGE - 1);
                    let hi = (base_addr + d.len().max(1) as u64).div_ceil(PAGE) * PAGE;
                    let mut full = vec![0x7Fu8; (hi - lo) as usize]; // Poison bytes OUTSIDE array with needle `0x7F`!
                    full[(base_addr - lo) as usize..(base_addr - lo) as usize + d.len()].copy_from_slice(&d);
                    let regs = vec![Region { base: lo, data: full, writable: false }];
                    let args = [base_addr as u128, n as u128, 0x7Fu128];
                    let (mut m0, mut m1) = (Mem::new(regs.clone()), Mem::new(regs));
                    let r0 = run(&fc, &args, &mut m0, 200_000).unwrap().end;
                    let r1 = run(&vc, &args, &mut m1, 200_000).unwrap().end;
                    assert_eq!(r0, r1, "contains_{name} {target:?} n={n} hit={hit_at:?}");
                }
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use concorde_codegen::patch::sym_hash;
        let mut v_nu = f_nu.clone();
        assert_eq!(vectorize_loops(&mut v_nu, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
        let jit = super::neon_tests::jit(vec![
            crate::emit_a64::compile_fn(&f_nu).expect("f_nu"),
            crate::emit_a64::compile_fn(&v_nu).expect("v_nu"),
        ]);
        let g0: extern "C" fn(*const i64, u64) -> i64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
        let g1: extern "C" fn(*const i64, u64) -> i64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f1")).unwrap()) };
        for &n in &[0usize, 1, 7, 16, 17, 64, 129, 1000] {
            let a: Vec<i64> = (0..n).map(|i| if i % 11 == 0 { i64::MIN } else { (i as i64 * 37) - 500 }).collect();
            assert_eq!(g0(a.as_ptr(), n as u64), g1(a.as_ptr(), n as u64), "JIT nu_filter_sum n={n}");
        }
    }
}

#[test]
fn wave126_gvn_v128_struct32_eq_scan_keeps_unroll4x_fast_path_live_jit() {
    // Regression guard: `gvn`-folded `struct32_eq_scan` (`VecLoad(ptr,0)^t0 | VecLoad(ptr,16)^t1 -> VecAnyTrue == 0 ->
    // hits += i + 1`) already runs at 4 NEON ops / 32B struct (`16` NEON ops / 128B) with GPR `csel+add` in parallel
    // under `unroll 4x` (~601ns on Apple Silicon vs 791ns if predicated into `I64` `UnzipEven/Odd` SIMD lanes!).
    // Verify `vectorize_loops` leaves it untouched so `unroll::partial` handles it at 4x with bit-exact live JIT.
    let mut f32 = SsaFn::new(0, "struct32_v128_eq_w126".into());
    let (e0, head, body, exit) = (f32.new_block(), f32.new_block(), f32.new_block(), f32.new_block());
    let (items, len, tgt, t0, t1, z0, iv, hits, off, ptr, v0, v1, x0, x1, bor, any, eq, iv1, sum, hits_n, iv_n) = (
        f32.new_val(Ty::Ptr),
        f32.new_val(Ty::I64),
        f32.new_val(Ty::Ptr),
        f32.new_val(Ty::V128),
        f32.new_val(Ty::V128),
        f32.new_val(Ty::I64),
        f32.new_val(Ty::I64),
        f32.new_val(Ty::I64),
        f32.new_val(Ty::I64),
        f32.new_val(Ty::Ptr),
        f32.new_val(Ty::V128),
        f32.new_val(Ty::V128),
        f32.new_val(Ty::V128),
        f32.new_val(Ty::V128),
        f32.new_val(Ty::V128),
        f32.new_val(Ty::I64),
        f32.new_val(Ty::I8),
        f32.new_val(Ty::I64),
        f32.new_val(Ty::I64),
        f32.new_val(Ty::I64),
        f32.new_val(Ty::I64),
    );
    f32.params = vec![
        (AbiReg::Gpr(0), Ty::Ptr, items),
        (AbiReg::Gpr(1), Ty::I64, len),
        (AbiReg::Gpr(2), Ty::Ptr, tgt),
    ];
    f32.blocks[e0.index()].insts = vec![
        Inst::Param { dst: items, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: tgt, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
        Inst::VecLoad { dst: t0, ptr: tgt, off: 0 },
        Inst::VecLoad { dst: t1, ptr: tgt, off: 16 },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
    ];
    f32.blocks[e0.index()].term = Terminator::Jump(head);
    f32.blocks[head.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
        Phi { dst: hits, ty: Ty::I64, args: vec![(e0, z0), (body, hits_n)] },
    ];
    f32.blocks[head.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
    f32.blocks[body.index()].insts = vec![
        Inst::IntBinImm { dst: off, ty: Ty::I64, op: IntBinOp::Shl, lhs: iv, imm: 5 },
        Inst::IntBin { dst: ptr, ty: Ty::I64, op: IntBinOp::Add, lhs: items, rhs: off },
        Inst::VecLoad { dst: v0, ptr, off: 0 },
        Inst::VecLoad { dst: v1, ptr, off: 16 },
        Inst::VecBin { dst: x0, elem: VecElem::I64, op: VecBinOp::Xor, lhs: v0, rhs: t0 },
        Inst::VecBin { dst: x1, elem: VecElem::I64, op: VecBinOp::Xor, lhs: v1, rhs: t1 },
        Inst::VecBin { dst: bor, elem: VecElem::I64, op: VecBinOp::Or, lhs: x0, rhs: x1 },
        Inst::VecAnyTrue { dst: any, vec: bor },
        Inst::ICmpImm { dst: eq, ty: Ty::I64, op: ICmpOp::Eq, lhs: any, imm: 0 },
        Inst::IntBinImm { dst: iv1, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: hits, rhs: iv1 },
        Inst::Select { dst: hits_n, ty: Ty::I64, cond: eq, tval: sum, fval: hits },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    f32.blocks[body.index()].term = Terminator::Jump(head);
    f32.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, hits)]);
    f32.verify().unwrap();

    let mut v32 = f32.clone();
    assert_eq!(
        vectorize_loops(&mut v32, OptTarget::Arm64Macos, None, &mut |_, _, _| ()),
        0,
        "gvn V128 struct32_eq_scan must defer to unroll 4x (not bloat NEON ALU with UnzipEven/Odd)"
    );
    let mut done = Vec::new();
    assert_eq!(crate::unroll::partial(&mut v32, 3, &mut done), 1, "unroll 4x handles struct32_eq_scan");
    v32.verify().unwrap();
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use concorde_codegen::patch::sym_hash;
        let jit = super::neon_tests::jit(vec![
            crate::emit_a64::compile_fn(&f32).expect("f32"),
            crate::emit_a64::compile_fn(&v32).expect("v32"),
        ]);
        let s32: extern "C" fn(*const u64, u64, *const u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
        let u32_fn: extern "C" fn(*const u64, u64, *const u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f1")).unwrap()) };
        let target_rec = [0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888, 0x9999_AAAA_BBBB_CCCC, 0xDDDD_EEEE_FFFF_0001];
        for &n in &[0usize, 1, 2, 3, 4, 7, 16, 17, 65, 257, 2048] {
            let mut recs = vec![[0u64; 4]; n];
            for i in 0..n {
                recs[i] = target_rec;
                if i % 13 != 5 {
                    recs[i][i % 4] ^= (i as u64) + 1;
                }
            }
            assert_eq!(
                s32(recs.as_ptr() as *const u64, n as u64, target_rec.as_ptr()),
                u32_fn(recs.as_ptr() as *const u64, n as u64, target_rec.as_ptr()),
                "JIT struct32 unroll4x n={n}"
            );
        }
    }
}

/// Wave 124 (`#3529` P0 self-host `-O2`/`-O3` regression): Single-load strided bundle searches
/// (`Vec<(u32, usize)>::iter().find(|(k, _)| *k == key)`, `step = 16, elem = I32`, AND `(u64, u64)` `step = 16,
/// elem = I64` right up to a 4 KiB page boundary!) MUST route to `generate_multi` (never single-load `generate()`,
/// which used `elem.bytes()` instead of `group.step`!) and match scalar bit-for-bit across all lengths, hit
/// indices, and pages!
#[test]
fn wave124_strided_single_load_bundle_search_and_non_pow2_page_safety_live_jit() {
    let build_strided_find = |stride: u64, key_ty: Ty| -> SsaFn {
        let mut f = SsaFn::new(0, format!("find_s{stride}_{key_ty:?}"));
        let e0 = f.new_block();
        let head = f.new_block();
        let body = f.new_block();
        let step_bb = f.new_block();
        let hit_bb = f.new_block();
        let miss_bb = f.new_block();
        let (ptr, len, key) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(key_ty));
        let (span, end) = (f.new_val(Ty::I64), f.new_val(Ty::Ptr));
        let (cur, cur_n, k) = (f.new_val(Ty::Ptr), f.new_val(Ty::Ptr), f.new_val(key_ty));
        let miss_val = f.new_val(Ty::Ptr);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, ptr),
            (AbiReg::Gpr(1), Ty::I64, len),
            (AbiReg::Gpr(2), key_ty, key),
        ];
        f.blocks[e0.index()].insts = vec![
            Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: key, ty: key_ty, reg: AbiReg::Gpr(2) },
            Inst::IntBinImm { dst: span, ty: Ty::I64, op: IntBinOp::Shl, lhs: len, imm: stride.trailing_zeros() as u64 },
            Inst::IntBin { dst: end, ty: Ty::Ptr, op: IntBinOp::Add, lhs: ptr, rhs: span },
            Inst::Const { dst: miss_val, ty: Ty::Ptr, val: 0 },
        ];
        f.blocks[e0.index()].term = Terminator::Jump(head);
        f.blocks[head.index()].phis = vec![Phi { dst: cur, ty: Ty::Ptr, args: vec![(e0, ptr), (step_bb, cur_n)] }];
        f.blocks[head.index()].term =
            Terminator::BrICmp { ty: Ty::Ptr, op: ICmpOp::Ne, lhs: cur, rhs: end, then_bb: body, else_bb: miss_bb };
        f.blocks[body.index()].insts = vec![Inst::Load { dst: k, ty: key_ty, ptr: cur, off: 0 }];
        f.blocks[body.index()].term =
            Terminator::BrICmp { ty: key_ty, op: ICmpOp::Eq, lhs: k, rhs: key, then_bb: hit_bb, else_bb: step_bb };
        f.blocks[step_bb.index()].insts =
            vec![Inst::IntBinImm { dst: cur_n, ty: Ty::Ptr, op: IntBinOp::Add, lhs: cur, imm: stride }];
        f.blocks[step_bb.index()].term = Terminator::Jump(head);
        f.blocks[hit_bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, cur)]);
        f.blocks[miss_bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, miss_val)]);
        f.verify().unwrap();
        f
    };

    for (stride, key_ty, ksz) in [(16u64, Ty::I32, 4usize), (16u64, Ty::I64, 8usize)] {
        let f = build_strided_find(stride, key_ty);
        for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
            for force in [None, Some(1)] {
                let mut fv = f.clone();
                let mut why = None;
                let hits = vectorize_loops(&mut fv, target, force, &mut |_, _, w| why = Some(w));
                if force.is_some() {
                    assert_eq!(hits, 1, "forced strided search stride={stride} {key_ty:?} failed on {target:?}: {why:?}");
                }
                fv.verify().unwrap();
                for &n in &[0usize, 1, 3, 4, 7, 8, 15, 16, 24, 33, 64] {
                    let total_bytes = n * stride as usize;
                    // Place the end of the array EXACTLY on a 4 KiB page boundary so any page overrun faults!
                    let base = 0x10_1000u64 - total_bytes as u64;
                    for target_idx in [0usize, 5, n / 2, n.saturating_sub(1), usize::MAX] {
                        let mut data = vec![0u8; total_bytes];
                        for i in 0..n {
                            let bytes = (i as u64).to_le_bytes();
                            data[i * stride as usize..i * stride as usize + ksz].copy_from_slice(&bytes[..ksz]);
                        }
                        let want_key = if target_idx < n { target_idx as u64 } else { 9999u64 };
                        let args = [base as u128, n as u128, want_key as u128];
                        let [ra, rb] = [&f, &fv].map(|func| {
                            let mut mem = Mem::new(vec![Region { base, data: data.clone(), writable: false }]);
                            run(func, &args, &mut mem, 200_000).unwrap().end
                        });
                        assert_eq!(
                            ra, rb,
                            "strided search mismatch target={target:?} force={force:?} stride={stride} {key_ty:?} n={n} target_idx={target_idx}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use concorde_codegen::patch::sym_hash;
        let f32 = build_strided_find(16, Ty::I32);
        let mut f32v = f32.clone();
        assert_eq!(vectorize_loops(&mut f32v, OptTarget::Arm64Macos, Some(1), &mut |_, _, _| ()), 1);
        let f64 = build_strided_find(16, Ty::I64);
        let mut f64v = f64.clone();
        assert_eq!(vectorize_loops(&mut f64v, OptTarget::Arm64Macos, Some(1), &mut |_, _, _| ()), 1);
        let jit = super::neon_tests::jit(vec![
            crate::emit_a64::compile_fn(&f32).unwrap(),
            crate::emit_a64::compile_fn(&f32v).unwrap(),
            crate::emit_a64::compile_fn(&f64).unwrap(),
            crate::emit_a64::compile_fn(&f64v).unwrap(),
        ]);
        let s32: extern "C" fn(*const u8, u64, u32) -> *const u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
        let v32: extern "C" fn(*const u8, u64, u32) -> *const u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f1")).unwrap()) };
        let s64: extern "C" fn(*const u8, u64, u64) -> *const u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f2")).unwrap()) };
        let v64: extern "C" fn(*const u8, u64, u64) -> *const u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f3")).unwrap()) };
        let buf32: Vec<(u32, usize)> = (0..64u32).map(|i| (i, i as usize * 10)).collect();
        let p32 = buf32.as_ptr() as *const u8;
        for len in [0usize, 1, 5, 8, 16, 24, 33, 64] {
            for key in [0u32, 5, 7, 8, 23, 31, 63, 999] {
                assert_eq!(s32(p32, len as u64, key), v32(p32, len as u64, key), "JIT SmallMap stride=16 u32 len={len} key={key}");
            }
        }
        let buf64: Vec<(u64, u64)> = (0..64u64).map(|i| (i, i * 10)).collect();
        let p64 = buf64.as_ptr() as *const u8;
        for len in [0usize, 1, 5, 8, 16, 24, 33, 64] {
            for key in [0u64, 5, 7, 8, 23, 31, 63, 999] {
                assert_eq!(s64(p64, len as u64, key), v64(p64, len as u64, key), "JIT stride=16 u64 len={len} key={key}");
            }
        }
    }
}

#[test]
fn wave127_p0_bottom_tested_5_elem_contains_never_skips_last_elem_live_jit() {
    // Regression test for Wave 127 P0 `rustc_attr_parsing/src/validate_attr.rs:42` (`lint_attrs.contains(name)`):
    // `[u32; 5]` (`vf = 4`) rotated into a bottom-tested loop has `scev::Count::konst == Some(4)` (backedge count,
    // NOT iteration count `5`!). Vectorization MUST NEVER skip element 4 (`sym::expect`)!
    let mut f = SsaFn::new(0, "_f0".into());
    let (b0, hdr, latch, ret_true, ret_false) =
        (f.new_block(), f.new_block(), f.new_block(), f.new_block(), f.new_block());
    let p = f.new_val(Ty::Ptr);
    let needle = f.new_val(Ty::I32);
    let z = f.new_val(Ty::I64);
    let iv = f.new_val(Ty::I64);
    let v = f.new_val(Ty::I32);
    let iv_n = f.new_val(Ty::I64);
    let t1 = f.new_val(Ty::I8);
    let t0 = f.new_val(Ty::I8);
    f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I32, needle)];
    f.blocks[b0.index()].insts = vec![
        Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: needle, ty: Ty::I32, reg: AbiReg::Gpr(1) },
        Inst::Const { dst: z, ty: Ty::I64, val: 0 },
    ];
    f.blocks[b0.index()].term = Terminator::Jump(hdr);
    f.blocks[hdr.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z), (latch, iv_n)] }];
    f.blocks[hdr.index()].insts = vec![Inst::LoadIdx { dst: v, ty: Ty::I32, base: p, idx: iv, scale: 2 }];
    f.blocks[hdr.index()].term =
        Terminator::BrICmp { ty: Ty::I32, op: ICmpOp::Eq, lhs: v, rhs: needle, then_bb: ret_true, else_bb: latch };
    f.blocks[latch.index()].insts = vec![Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
    f.blocks[latch.index()].term =
        Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv_n, imm: 5, then_bb: hdr, else_bb: ret_false };
    f.blocks[ret_true.index()].insts = vec![Inst::Const { dst: t1, ty: Ty::I8, val: 1 }];
    f.blocks[ret_true.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, t1)]);
    f.blocks[ret_false.index()].insts = vec![Inst::Const { dst: t0, ty: Ty::I8, val: 0 }];
    f.blocks[ret_false.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, t0)]);
    f.verify().unwrap();

    let mut fv = f.clone();
    let _ = vectorize_loops(&mut fv, OptTarget::Arm64Macos, None, &mut |_, _, _| ());
    fv.verify().unwrap();

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use concorde_codegen::patch::sym_hash;
        let jit = crate::vectorize::neon_tests::jit(vec![crate::emit_a64::compile_fn(&fv).unwrap()]);
        let j: extern "C" fn(*const u32, u32) -> u8 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
        let arr: [u32; 5] = [101, 202, 303, 404, 505];
        for k in [101u32, 202, 303, 404, 505, 0, 999] {
            let expected = u8::from(arr.contains(&k));
            assert_eq!(j(arr.as_ptr(), k), expected, "bottom-tested [u32; 5] contains mismatch for needle={k}");
        }
    }
}

#[test]
fn wave128_bottom_tested_is_ascii_16b_and_basic_latin_32b_direct_hit_live_jit() {
    // Models `encoding_rs::ascii::is_ascii(&[u8; 16])` and `is_basic_latin(&[u16; 16])` as rotated bottom-tested
    // pointer-pair loops (`c.konst == 15`, `bottom == true` -> `total_iters == 16`)!
    // Must vectorize with direct hit exit (zero scalar fallback on either hit or miss except at 4 KiB page edge!)
    // AND keep `unroll::full == 0` on the fallback scalar loop.
    let build = |name: &str, ty: Ty, scale: u8| -> SsaFn {
        let mut f = SsaFn::new(0, name.into());
        let (b0, hdr, latch, ret_true, ret_false) =
            (f.new_block(), f.new_block(), f.new_block(), f.new_block(), f.new_block());
        let p = f.new_val(Ty::Ptr);
        let z = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let v = f.new_val(ty);
        let iv_n = f.new_val(Ty::I64);
        let t1 = f.new_val(Ty::I8);
        let t0 = f.new_val(Ty::I8);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
        ];
        f.blocks[b0.index()].term = Terminator::Jump(hdr);
        f.blocks[hdr.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z), (latch, iv_n)] }];
        f.blocks[hdr.index()].insts = vec![Inst::LoadIdx { dst: v, ty, base: p, idx: iv, scale }];
        f.blocks[hdr.index()].term =
            Terminator::BrICmpImm { ty, op: ICmpOp::ULt, lhs: v, imm: 0x80, then_bb: latch, else_bb: ret_false };
        f.blocks[latch.index()].insts =
            vec![Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
        f.blocks[latch.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv_n, imm: 16, then_bb: hdr, else_bb: ret_true };
        f.blocks[ret_true.index()].insts = vec![Inst::Const { dst: t1, ty: Ty::I8, val: 1 }];
        f.blocks[ret_true.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, t1)]);
        f.blocks[ret_false.index()].insts = vec![Inst::Const { dst: t0, ty: Ty::I8, val: 0 }];
        f.blocks[ret_false.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, t0)]);
        f.verify().unwrap();
        f
    };

    let f8 = build("is_ascii_bottom_16", Ty::I8, 0);
    let f16 = build("is_basic_latin_bottom_16", Ty::I16, 1);
    let mut v8 = f8.clone();
    let mut v16 = f16.clone();
    assert_eq!(vectorize_loops(&mut v8, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
    assert_eq!(vectorize_loops(&mut v16, OptTarget::Arm64Macos, None, &mut |_, _, _| ()), 1);
    v8.verify().unwrap();
    v16.verify().unwrap();
    assert!(v8.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::VecLoad { .. }))));
    assert!(v16.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::VecLoad { .. }))));
    assert_eq!(crate::unroll::full(&mut v8, 3), 0, "vec_done must keep fallback scalar loop un-unrolled");

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use concorde_codegen::patch::sym_hash;
        let jit = crate::vectorize::neon_tests::jit(vec![
            crate::emit_a64::compile_fn(&f8).unwrap(),
            crate::emit_a64::compile_fn(&v8).unwrap(),
            crate::emit_a64::compile_fn(&f16).unwrap(),
            crate::emit_a64::compile_fn(&v16).unwrap(),
        ]);
        let s8: extern "C" fn(*const u8) -> u8 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f0")).unwrap()) };
        let j8: extern "C" fn(*const u8) -> u8 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f1")).unwrap()) };
        let s16: extern "C" fn(*const u16) -> u8 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f2")).unwrap()) };
        let j16: extern "C" fn(*const u16) -> u8 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_f3")).unwrap()) };
        let mut b8 = [b'a'; 16];
        assert_eq!(s8(b8.as_ptr()), 1);
        assert_eq!(j8(b8.as_ptr()), 1);
        for pos in 0..16 {
            b8.fill(b'z');
            b8[pos] = 0x80;
            assert_eq!(s8(b8.as_ptr()), 0);
            assert_eq!(j8(b8.as_ptr()), 0, "bottom is_ascii fail at pos={pos}");
        }
        let mut b16 = [65u16; 16];
        assert_eq!(s16(b16.as_ptr()), 1);
        assert_eq!(j16(b16.as_ptr()), 1);
        for pos in 0..16 {
            b16.fill(0x7F);
            b16[pos] = 0x0080 + pos as u16;
            assert_eq!(s16(b16.as_ptr()), 0);
            assert_eq!(j16(b16.as_ptr()), 0, "bottom is_basic_latin fail at pos={pos}");
        }
    }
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
