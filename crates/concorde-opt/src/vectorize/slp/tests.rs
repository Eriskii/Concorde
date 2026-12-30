//! Random straight-line code: what it does with vectors must be what it did without.

use super::*;
use crate::ir::*;
use crate::runcheck::{Ran, World, differs};
use crate::testgen::Rng;
use crate::vectorize::target::{VecOp, supports};

struct Code {
    f: SsaFn,
    b: BlockId,
    r: Rng,
}

impl Code {
    fn new(seed: u64, params: &[Ty]) -> (Code, Vec<Val>) {
        let mut f = SsaFn::new(0, "straight".into());
        let b = f.new_block();
        let mut out = Vec::new();
        let (mut g, mut v) = (0, 0);
        for &ty in params {
            let n = if ty.is_float() { &mut v } else { &mut g };
            let reg = if ty.is_float() { AbiReg::Fpr(*n) } else { AbiReg::Gpr(*n) };
            *n += 1;
            let dst = f.new_val(ty);
            f.params.push((reg, ty, dst));
            f.blocks[0].insts.push(Inst::Param { dst, ty, reg });
            out.push(dst);
        }
        (Code { f, b, r: Rng(seed) }, out)
    }

    fn put(&mut self, i: Inst) {
        self.f.blocks[self.b.index()].insts.push(i);
    }

    fn def(&mut self, ty: Ty, make: impl FnOnce(Val) -> Inst) -> Val {
        let dst = self.f.new_val(ty);
        self.put(make(dst));
        dst
    }

    fn load(&mut self, ty: Ty, ptr: Val, off: i32) -> Val {
        self.def(ty, |dst| Inst::Load { dst, ty, ptr, off })
    }

    fn store(&mut self, ty: Ty, ptr: Val, off: i32, val: Val) {
        self.put(Inst::Store { ty, ptr, off, val });
    }

    fn end(mut self) -> SsaFn {
        self.f.blocks[self.b.index()].term = Terminator::Ret(Vec::new());
        assert_eq!(self.f.verify(), Ok(()));
        self.f
    }
}

/// Whether every step along a pointer in `f`, which says that it stays inside of an object, is one that `before` takes or
/// an address that it reads or writes.
fn stays_inside(before: &SsaFn, f: &SsaFn) -> bool {
    let steps = |f: &SsaFn, reached: bool| -> Vec<(Val, Val, u8)> {
        let i = f.blocks.iter().flat_map(|b| &b.insts);
        i.filter_map(|i| match *i {
            Inst::PtrIdx { base, idx, scale, .. } => Some((base, idx, scale)),
            Inst::LoadIdx { base, idx, scale, .. } | Inst::StoreIdx { base, idx, scale, .. } if reached => {
                Some((base, idx, scale))
            }
            // (By an amount: the value and the amount.)
            Inst::IntBinImm { ty: Ty::Ptr, lhs, imm, .. } => Some((lhs, Val(imm as u32), 255)),
            Inst::IntBin { ty: Ty::Ptr, lhs, rhs, .. } => Some((lhs, rhs, 254)),
            _ => None,
        })
        .collect()
    };
    let old = steps(before, true);
    steps(f, false).iter().all(|s| old.contains(s))
}

/// Vectorizes with trees that save `least`, compares and returns how many there were.
fn check(before: &SsaFn, target: OptTarget, least: i32, inputs: std::ops::Range<u64>) -> (SsaFn, usize, u64) {
    let mut f = before.clone();
    let n = straight(&mut f, target, least, &mut |_, _, _, _| {});
    crate::gvn::dce(&mut f);
    assert_eq!(f.verify(), Ok(()), "{}", crate::dump::text(&f));
    assert!(stays_inside(before, &f), "{}\n{}", crate::dump::text(before), crate::dump::text(&f));
    for i in f.blocks.iter().flat_map(|b| &b.insts) {
        let op = match *i {
            Inst::VecBin { elem, op, .. } => (VecOp::Bin(op), elem),
            Inst::VecUn { elem, op, .. } => (VecOp::Un(op), elem),
            Inst::VecReduce { elem, op, .. } => (VecOp::Reduce(op), elem),
            Inst::VecConst { .. } => (VecOp::Const, VecElem::I8),
            Inst::VecTbl { .. } => (VecOp::Tbl, VecElem::I8),
            Inst::VecExt { .. } => (VecOp::Ext, VecElem::I8),
            _ => continue,
        };
        assert!(supports(target, op.0, op.1), "{target:?} has no {i:?}");
    }
    let mut ran = Ran::default();
    if let Some(why) = differs(&World::default(), before, &f, inputs, &mut ran) {
        panic!("{why}\nbefore: {}\nafter: {}", crate::dump::text(before), crate::dump::text(&f));
    }
    (f, n, ran.inputs)
}

const FLOATS: [Ty; 2] = [Ty::F32, Ty::F64];
const INTS: [Ty; 4] = [Ty::I8, Ty::I16, Ty::I32, Ty::I64];

#[test]
fn three_floats_added_to_three() {
    for ty in FLOATS {
        let (mut c, p) = Code::new(1, &[Ty::Ptr, Ty::Ptr, Ty::Ptr]);
        let s = ty.bytes() as i32;
        let v: Vec<Val> = (0..3)
            .map(|k| {
                let (a, b) = (c.load(ty, p[0], k * s), c.load(ty, p[1], k * s));
                c.def(ty, |dst| Inst::FltBin { dst, ty, op: FltBinOp::FAdd, lhs: a, rhs: b })
            })
            .collect();
        (0..3).for_each(|k| c.store(ty, p[2], k * s, v[k as usize]));
        let f = c.end();
        for t in [OptTarget::Arm64Macos, OptTarget::X86_64Linux] {
            assert_eq!(check(&f, t, 2, 0..64).1, 1);
        }
    }
}

#[test]
fn elements_before_an_index_past_the_end() {
    // `a[i - 4] += x`, .., `a[i - 1] += x`, where nobody says that `a + i` is in `a`.
    let (mut c, p) = Code::new(1, &[Ty::Ptr, Ty::I64, Ty::F32]);
    let (ty, scale) = (Ty::F32, 2);
    for k in (1..=4u64).rev() {
        let (lhs, imm) = (p[1], k.wrapping_neg());
        let idx = c.def(Ty::I64, |dst| Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Add, lhs, imm });
        let v = c.def(ty, |dst| Inst::LoadIdx { dst, ty, base: p[0], idx, scale });
        let val = c.def(ty, |dst| Inst::FltBin { dst, ty, op: FltBinOp::FAdd, lhs: v, rhs: p[2] });
        c.put(Inst::StoreIdx { ty, base: p[0], idx, scale, val });
    }
    let (f, n, _) = check(&c.end(), OptTarget::Arm64Macos, 1, 0..4);
    assert_eq!((n, vector_stores(&f)), (1, 1), "{}", crate::dump::text(&f));
}

#[test]
fn a_store_between_that_may_hit_keeps_the_loads_apart() {
    // o[k] = a[k] + b[k] one after the other: `o` may be `a` moved by one element.
    let (mut c, p) = Code::new(1, &[Ty::Ptr, Ty::Ptr, Ty::Ptr]);
    let ty = Ty::F64;
    for k in 0..2 {
        let (a, b) = (c.load(ty, p[0], k * 8), c.load(ty, p[1], k * 8));
        let v = c.def(ty, |dst| Inst::FltBin { dst, ty, op: FltBinOp::FAdd, lhs: a, rhs: b });
        c.store(ty, p[2], k * 8, v);
    }
    assert_eq!(check(&c.end(), OptTarget::Arm64Macos, 2, 0..64).1, 0);
}

#[test]
fn a_lane_that_a_vector_in_another_order_leaves_out_is_there_for_others() {
    // `[a * a, b * a, c * b, d * b]`, and one of `a` to `d` alone.
    for ty in [Ty::F32, Ty::I32, Ty::I16] {
        for alone in 0..4 {
            let (mut c, p) = Code::new(1, &[Ty::Ptr, Ty::Ptr]);
            let v: Vec<Val> = (0..4).map(|k| c.load(ty, p[0], k * ty.bytes() as i32)).collect();
            for k in 0..4 {
                let (lhs, rhs) = (v[k], v[k / 2]);
                let val = c.def(ty, |dst| match ty.is_float() {
                    true => Inst::FltBin { dst, ty, op: FltBinOp::FMul, lhs, rhs },
                    false => Inst::IntBin { dst, ty, op: IntBinOp::Mul, lhs, rhs },
                });
                c.store(ty, p[1], k as i32 * ty.bytes() as i32, val);
            }
            c.store(ty, p[1], 64, v[alone]);
            let f = c.end();
            let trees = [OptTarget::Arm64Macos, OptTarget::X86_64Linux].map(|t| check(&f, t, -1000, 0..64).1);
            assert!(trees[0] > 0, "{ty:?}");
        }
    }
}

const PARAMS: [Ty; 6] = [Ty::Ptr, Ty::Ptr, Ty::Ptr, Ty::I64, Ty::F64, Ty::F32];

/// One function: a few places to read from, values built from them in lanes that often do the same, and stores.
/// With `packed` it has one parameter, which points to what the others would be.
fn random(seed: u64, packed: bool) -> SsaFn {
    let (mut c, mut p) = Code::new(seed, if packed { &[Ty::Ptr] } else { &PARAMS });
    if packed {
        p = (0..6).map(|i| c.load(PARAMS[i], p[0], i as i32 * 8)).collect();
    }
    let slot = c.f.new_slot(192, 16, 0);
    c.f.slots[slot.index()].escaped = true;
    let at = c.def(Ty::Ptr, |dst| Inst::StackAddr { dst, slot, off: 0 });
    let i = c.def(Ty::I64, |dst| Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::And, lhs: p[3], imm: 7 });
    let far = c.def(Ty::Ptr, |dst| Inst::PtrIdx { dst, base: p[0], idx: i, scale: 3 });
    let zero = c.def(Ty::I64, |dst| Inst::Const { dst, ty: Ty::I64, val: 0 });
    for k in 0..24 {
        c.store(Ty::I64, at, k * 8, if k % 3 == 0 { p[3] } else { zero });
    }
    let bases = [p[0], p[1], p[2], far, at];
    for _ in 0..1 + c.r.below(3) {
        let ty = if c.r.one_in(2) { c.r.pick(&FLOATS) } else { c.r.pick(&INTS) };
        let most = 16 / ty.bytes() as usize;
        let lanes = [2, 3, 4, most, 5][c.r.below(5)].min(most.max(3));
        let out = c.r.pick(&bases);
        let from = c.r.below(3) as i32 * ty.bytes() as i32;
        // All values first, or each one stored at once.
        let late = !c.r.one_in(4);
        let shape = c.r.next();
        let mut vals = Vec::new();
        for k in 0..lanes {
            // The same choices in every lane, but for a few.
            let keep = c.r.next();
            c.r = Rng(shape);
            let v = lane(&mut c, ty, k as i32, &bases, &p, 0, keep);
            c.r = Rng(keep);
            c.r.next();
            if late {
                vals.push(v);
            } else {
                c.store(ty, out, from + k as i32 * ty.bytes() as i32, v);
            }
        }
        let turn = if c.r.one_in(6) { 1 } else { 0 };
        for (k, &v) in vals.iter().enumerate() {
            let k = (k + turn) % lanes;
            c.store(ty, out, from + k as i32 * ty.bytes() as i32, v);
        }
        if c.r.one_in(4) && !vals.is_empty() {
            // One of them is also needed alone.
            let k = c.r.below(vals.len());
            c.store(ty, p[2], 80, vals[k]);
        }
        if c.r.one_in(3) {
            // Or something that has been loaded for them.
            let loads: Vec<Val> = c.f.blocks[c.b.index()]
                .insts
                .iter()
                .rev()
                .take(40)
                .filter_map(|i| match *i {
                    Inst::Load { dst, ty: t, .. } if t == ty => Some(dst),
                    _ => None,
                })
                .collect();
            if !loads.is_empty() {
                let v = c.r.pick(&loads);
                c.store(ty, p[2], 88, v);
            }
        }
    }
    let mut f = c.end();
    if seed % 3 != 0 {
        // As in a program: what is loaded or computed twice is one value.
        crate::gvn::run(&mut f, 3);
        assert_eq!(f.verify(), Ok(()));
    }
    f
}

/// A value of type `ty` for lane `k`. `own` differs between lanes.
fn lane(c: &mut Code, ty: Ty, k: i32, bases: &[Val], p: &[Val], deep: u32, own: u64) -> Val {
    let size = ty.bytes() as i32;
    let odd = own.is_multiple_of(23) && deep > 0;
    let kind = if deep >= 3 { c.r.below(4) } else { c.r.below(22) };
    let sub = |c: &mut Code, ty: Ty| lane(c, ty, k, bases, p, deep + 1, own / 23);
    match kind {
        0 | 4 | 5 | 6 => {
            let (base, off) = (c.r.pick(bases), c.r.below(4) as i32);
            let k = match c.r.below(8) {
                0 => k ^ 1,
                1 => 0,
                2 => k / 2,
                _ => k,
            };
            c.load(ty, base, (off + k + odd as i32) * size)
        }
        1 => {
            let val = if c.r.one_in(2) { 3 } else { k as u64 + 1 };
            let val = match ty {
                Ty::F32 => (val as f32).to_bits() as u64,
                Ty::F64 => (val as f64).to_bits(),
                _ => val & ty.mask_u64(),
            };
            c.def(ty, |dst| Inst::Const { dst, ty, val })
        }
        2 | 3 => match ty {
            Ty::F64 => p[4],
            Ty::F32 => p[5],
            Ty::I64 => p[3],
            _ => c.def(ty, |dst| Inst::Trunc { dst, dst_ty: ty, src_ty: Ty::I64, src: p[3] }),
        },
        7..=13 if ty.is_float() => {
            let mut op = c.r.pick(&[FltBinOp::FAdd, FltBinOp::FMul, FltBinOp::FSub, FltBinOp::FAdd, FltBinOp::FDiv]);
            if op == FltBinOp::FAdd && c.r.one_in(3) && k % 2 == 1 {
                op = FltBinOp::FSub;
            }
            let (mut lhs, mut rhs) = (sub(c, ty), sub(c, ty));
            if odd && matches!(op, FltBinOp::FAdd | FltBinOp::FMul) {
                (lhs, rhs) = (rhs, lhs);
            }
            c.def(ty, |dst| Inst::FltBin { dst, ty, op, lhs, rhs })
        }
        7..=10 => {
            use IntBinOp::*;
            let mut op = c.r.pick(&[Add, Sub, Mul, And, Or, Xor, Shl, LShr, AShr]);
            if op == Add && c.r.one_in(3) && k % 2 == 1 {
                op = Sub;
            }
            let (mut lhs, mut rhs) = (sub(c, ty), sub(c, ty));
            if odd && matches!(op, Add | Mul | And | Or | Xor) {
                (lhs, rhs) = (rhs, lhs);
            }
            if matches!(op, Shl | LShr | AShr) && ty.bits() < 32 {
                // By its bits or more a narrow value cannot be shifted.
                let (lhs, imm) = (rhs, ty.bits() as u64 - 1);
                rhs = c.def(ty, |dst| Inst::IntBinImm { dst, ty, op: And, lhs, imm });
            }
            c.def(ty, |dst| Inst::IntBin { dst, ty, op, lhs, rhs })
        }
        11..=13 => {
            use IntBinOp::*;
            let op = c.r.pick(&[Add, Sub, Mul, And, Or, Xor, Shl, LShr, AShr]);
            let mut imm = c.r.below(ty.bits() as usize) as u64;
            if c.r.one_in(3) && !matches!(op, Shl | LShr | AShr) {
                imm = imm.wrapping_mul(k as u64 + 77) & ty.mask_u64();
            }
            let lhs = sub(c, ty);
            c.def(ty, |dst| Inst::IntBinImm { dst, ty, op, lhs, imm })
        }
        14 | 15 if ty.is_float() => {
            let op = c.r.pick(&[FltUnOp::FNeg, FltUnOp::FSqrt]);
            let src = sub(c, ty);
            c.def(ty, |dst| Inst::FltUn { dst, ty, op, src })
        }
        14 => {
            let op = c.r.pick(&[IntUnOp::Neg, IntUnOp::Not]);
            let src = sub(c, ty);
            c.def(ty, |dst| Inst::IntUn { dst, ty, op, src })
        }
        15 => {
            let (lhs, rhs, acc, is_sub) = (sub(c, ty), sub(c, ty), sub(c, ty), c.r.one_in(2));
            c.def(ty, |dst| Inst::MAdd { dst, ty, lhs, rhs, acc, is_sub })
        }
        16 | 17 => {
            let (lhs, rhs) = (sub(c, ty), sub(c, ty));
            let cond = if ty.is_float() {
                let op = c.r.pick(&[FCmpOp::Eq, FCmpOp::Ne, FCmpOp::Lt, FCmpOp::Le, FCmpOp::Gt, FCmpOp::Ge]);
                c.def(Ty::I8, |dst| Inst::FCmp { dst, ty, op, lhs, rhs })
            } else {
                use ICmpOp::*;
                let op = c.r.pick(&[Eq, Ne, ULt, ULe, UGt, UGe, SLt, SLe, SGt, SGe]);
                c.def(Ty::I8, |dst| Inst::ICmp { dst, ty, op, lhs, rhs })
            };
            let (tval, fval) = if c.r.one_in(2) { (lhs, rhs) } else { (sub(c, ty), rhs) };
            c.def(ty, |dst| Inst::Select { dst, ty, cond, tval, fval })
        }
        _ => {
            // From another type.
            let signed = c.r.one_in(2);
            match ty {
                Ty::F64 if signed => {
                    let src = sub(c, Ty::F32);
                    c.def(ty, |dst| Inst::FpExt { dst, src })
                }
                Ty::F32 if signed => {
                    let src = sub(c, Ty::F64);
                    c.def(ty, |dst| Inst::FpTrunc { dst, src })
                }
                Ty::F32 | Ty::F64 => {
                    let src_ty = c.r.pick(&INTS[..if ty == Ty::F32 { 3 } else { 4 }]);
                    let (src, signed) = (sub(c, src_ty), c.r.one_in(2));
                    c.def(ty, |dst| Inst::IntToFlt { dst, dst_ty: ty, src_ty, signed, src })
                }
                Ty::I32 | Ty::I64 if c.r.one_in(4) => {
                    let src_ty = if ty == Ty::I32 { Ty::F32 } else { Ty::F64 };
                    let src = sub(c, src_ty);
                    if c.r.one_in(2) {
                        c.def(ty, |dst| Inst::Bitcast { dst, dst_ty: ty, src })
                    } else {
                        c.def(ty, |dst| Inst::FltToInt { dst, dst_ty: ty, src_ty, signed, src })
                    }
                }
                _ => {
                    let src_ty = c.r.pick(&INTS);
                    let src = sub(c, src_ty);
                    match src_ty.bits().cmp(&ty.bits()) {
                        std::cmp::Ordering::Less if signed => {
                            c.def(ty, |dst| Inst::SExt { dst, dst_ty: ty, src_ty, src })
                        }
                        std::cmp::Ordering::Less => c.def(ty, |dst| Inst::ZExt { dst, dst_ty: ty, src_ty, src }),
                        std::cmp::Ordering::Equal => src,
                        std::cmp::Ordering::Greater => c.def(ty, |dst| Inst::Trunc { dst, dst_ty: ty, src_ty, src }),
                    }
                }
            }
        }
    }
}

fn number(name: &str, or: u64) -> u64 {
    std::env::var(name).ok().map_or(or, |s| s.parse().expect(name))
}

#[test]
fn random_code_does_the_same() {
    let cases = 3000 * number("CASES", 1);
    let from = number("SEED", 1) * 1_000_000;
    let (mut done, mut inputs) = ([0; 2], 0);
    let mut kinds = std::collections::BTreeMap::new();
    for seed in from..from + cases {
        if let Ok(only) = std::env::var("CASE")
            && only.parse() != Ok(seed)
        {
            continue;
        }
        let f = random(seed, false);
        for (t, target) in [OptTarget::Arm64Macos, OptTarget::X86_64Linux].into_iter().enumerate() {
            // Also where it does not pay.
            let least = if seed % 2 == 0 { -1000 } else { 1 };
            let r = std::panic::catch_unwind(|| check(&f, target, least, 0..24));
            let (after, n, ran) = r.unwrap_or_else(|_| panic!("CASE={seed}, {target:?}"));
            done[t] += n;
            inputs += ran;
            for i in after.blocks[0].insts.iter() {
                let name = match i {
                    Inst::VecBin { op, .. } => format!("{op:?}"),
                    Inst::VecUn { op, .. } => format!("{op:?}").split('(').next().unwrap().to_string(),
                    Inst::VecTbl { .. } => "Tbl".into(),
                    Inst::VecExt { .. } => "Ext".into(),
                    Inst::VecBsl { .. } => "Bsl".into(),
                    _ => continue,
                };
                *kinds.entry(name).or_insert(0) += 1;
            }
        }
    }
    println!("{done:?} trees, {inputs} inputs of {}; {kinds:?}", cases * 48);
    if std::env::var("CASE").is_err() {
        assert!(done[0] > 1000 && done[1] > 500 && inputs > cases * 20, "{done:?}, {inputs}");
    }
}

/// The machine code with and without vectors, on places that may overlap.
#[test]
fn random_code_does_the_same_on_arm64() {
    use crate::vectorize::neon_tests::jit;
    let cases = 600 * number("CASES", 1);
    let from = number("SEED", 1) * 1_000_000 + 500_000;
    let (mut trees, mut runs, mut nans) = (0, 0, 0);
    for first in (from..from + cases).step_by(100) {
        let mut code = Vec::new();
        for seed in first..first + 100 {
            let f = random(seed, true);
            let mut g = f.clone();
            trees +=
                straight(&mut g, OptTarget::Arm64Macos, if seed % 2 == 0 { -1000 } else { 1 }, &mut |_, _, _, _| {});
            crate::gvn::dce(&mut g);
            for (k, f) in [f, g].into_iter().enumerate() {
                // (What it returns keeps the linker from merging equal functions.)
                let mut f = f;
                let id = f.new_val(Ty::I64);
                f.blocks[0].insts.push(Inst::Const { dst: id, ty: Ty::I64, val: (seed - first) * 2 + k as u64 });
                f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, id)]);
                code.push(
                    crate::emit_a64::compile_fn(&f)
                        .unwrap_or_else(|| panic!("CASE={seed}: no code for {k}\n{}", crate::dump::text(&f))),
                );
            }
        }
        let mut j = jit(code);
        for seed in first..first + 100 {
            for input in 0..8 {
                let mut r = Rng(seed * 8 + input);
                let data: Vec<u64> = (0..48)
                    .map(|_| match r.below(4) {
                        0 => r.next(),
                        1 => ((r.below(4000) as f64 - 2000.0) / 16.0).to_bits(),
                        2 => {
                            let mut half = || (((r.below(4000) as f32) - 2000.0) / 16.0).to_bits() as u64;
                            half() | half() << 32
                        }
                        _ => r.below(9) as u64,
                    })
                    .collect();
                let at: Vec<u64> = (0..3).map(|_| r.below(if input % 2 == 0 { 9 } else { 65 }) as u64).collect();
                let step = if input % 2 == 0 { 8 } else { 1 };
                let (int, d, s) = (r.next(), 1.5f64, 0.75f32);
                let mut results = [0, 1].map(|k| {
                    let mut mem = data.clone();
                    let base = mem.as_mut_ptr() as u64;
                    let mut args = [0u64; 6];
                    (0..3).for_each(|i| args[i] = base + at[i] * step);
                    (args[3], args[4], args[5]) = (int, d.to_bits(), s.to_bits() as u64);
                    let id = (seed - first) * 2 + k;
                    let name = concorde_codegen::patch::sym_hash(&format!("_f{id}"));
                    assert_eq!(j.call_i64(name, args.as_mut_ptr() as i64, 0).unwrap(), id as i64);
                    // Addresses do not get into the data.
                    mem
                });
                runs += 1;
                if results[0] != results[1] {
                    // Which NaN an operation returns is open.
                    let nan = |m: &[u64]| {
                        let bytes: Vec<u8> = m.iter().flat_map(|x| x.to_le_bytes()).collect();
                        bytes.windows(4).any(|w| f32::from_le_bytes(w.try_into().unwrap()).is_nan())
                            || bytes.windows(8).any(|w| f64::from_le_bytes(w.try_into().unwrap()).is_nan())
                    };
                    let new = std::mem::take(&mut results[1]);
                    assert!(
                        nan(&results[0]),
                        "CASE={seed}, input {input}: {:x?}\n{}",
                        results[0].iter().zip(&new).enumerate().filter(|(_, (a, b))| a != b).collect::<Vec<_>>(),
                        crate::dump::text(&random(seed, true))
                    );
                    nans += 1;
                }
            }
        }
    }
    println!("{trees} trees, {runs} runs, {nans} with another NaN");
    assert!(trees > 200 && nans < runs / 10, "{trees} trees, {nans} of {runs} with another NaN");
}

/// `[x; n]` as it is lowered: a store and copies, of a constant or a parameter, at a pointer or in a stack slot.
fn repeated(ty: Ty, n: u32, constant: bool, slot: bool) -> (Code, Val, Val) {
    let (mut c, p) = Code::new(1, &[Ty::Ptr, ty]);
    let val = if constant {
        c.def(ty, |dst| Inst::Const { dst, ty, val: 0x40a1_b2c3_d4e5_f607 & ty.mask_u64() })
    } else {
        p[1]
    };
    let len = n * ty.bytes();
    let to = if slot {
        let slot = c.f.new_slot(len, 8, u32::MAX);
        c.f.slots[slot.index()].escaped = true;
        let to = c.def(Ty::Ptr, |dst| Inst::StackAddr { dst, slot, off: 0 });
        c.put(Inst::SlotStore { ty, slot, off: 0, val });
        to
    } else {
        c.store(ty, p[0], 0, val);
        p[0]
    };
    let mut done = ty.bytes();
    while done < len {
        let k = done.min(len - done);
        let dst =
            c.def(Ty::Ptr, |dst| Inst::IntBinImm { dst, ty: Ty::Ptr, op: IntBinOp::Add, lhs: to, imm: done as u64 });
        c.put(Inst::MemCpy { dst, src: to, len: k });
        done += k;
    }
    (c, to, p[0])
}

fn copies(f: &SsaFn) -> usize {
    f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::MemCpy { .. })).count()
}

fn vector_stores(f: &SsaFn) -> usize {
    f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::VecStore { .. })).count()
}

#[test]
fn arrays_are_filled_with_vectors() {
    for ty in INTS.into_iter().chain(FLOATS) {
        for (n, how) in (9..=80).flat_map(|n| (0..4).map(move |how| (n, how))) {
            let (constant, slot) = (how & 1 != 0, how & 2 != 0);
            let (mut c, from, out) = repeated(ty, n, constant, slot);
            let len = n * ty.bytes();
            if slot {
                c.put(Inst::MemCpy { dst: out, src: from, len });
            }
            let f = c.end();
            for target in [OptTarget::Arm64Macos, OptTarget::X86_64Linux] {
                let mut g = f.clone();
                let done = fill::run(&mut g, target);
                assert_eq!(g.verify(), Ok(()), "{}", crate::dump::text(&g));
                let mut ran = Ran::default();
                if let Some(why) = differs(&World::default(), &f, &g, 0..4, &mut ran) {
                    panic!("{ty:?} {n} {how}: {why}\n{}\n{}", crate::dump::text(&f), crate::dump::text(&g));
                }
                assert_eq!(done, (len >= 16) as usize, "{ty:?} {n} {how}");
                if (16..=256).contains(&len) {
                    let left = (copies(&g), vector_stores(&g));
                    assert_eq!(left, (slot as usize, len.div_ceil(16) as usize), "{ty:?} {n} {how}");
                }
            }
        }
    }
}

#[test]
fn other_copies_stay() {
    // The first 256 bytes in vectors, the others copied from there.
    let mut f = repeated(Ty::I32, 1000, true, false).0.end();
    let before = f.clone();
    assert_eq!(fill::run(&mut f, OptTarget::Arm64Macos), 1);
    assert_eq!((copies(&f), vector_stores(&f)), (4, 16));
    assert!(differs(&World::default(), &before, &f, 0..8, &mut Ran::default()).is_none());
    // Something reads the array, or may write to it, before it is complete.
    for write in [false, true] {
        let (mut c, p) = Code::new(1, &[Ty::Ptr, Ty::Ptr, Ty::F64]);
        c.store(Ty::F64, p[0], 0, p[2]);
        if write {
            c.store(Ty::F64, p[1], 0, p[2]);
        } else {
            c.load(Ty::F64, p[0], 0);
        }
        let dst = c.def(Ty::Ptr, |dst| Inst::IntBinImm { dst, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p[0], imm: 8 });
        c.put(Inst::MemCpy { dst, src: p[0], len: 8 });
        let mut f = c.end();
        assert_eq!((fill::run(&mut f, OptTarget::Arm64Macos), copies(&f)), (0, 1));
    }
    // Copies from elsewhere, to elsewhere, and of half a value.
    for (from, to, len) in [(8, 16, 16), (0, 24, 16), (0, 16, 12)] {
        let (mut c, p) = Code::new(1, &[Ty::Ptr, Ty::F64]);
        c.store(Ty::F64, p[0], 0, p[1]);
        let mut at =
            |k: u64| c.def(Ty::Ptr, |dst| Inst::IntBinImm { dst, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p[0], imm: k });
        let (a, src, dst) = (at(8), at(from), at(to));
        c.put(Inst::MemCpy { dst: a, src: p[0], len: 8 });
        c.put(Inst::MemCpy { dst, src, len });
        let mut f = c.end();
        let before = f.clone();
        fill::run(&mut f, OptTarget::Arm64Macos);
        assert_eq!((copies(&f), vector_stores(&f)), (1, 1));
        assert!(differs(&World::default(), &before, &f, 0..8, &mut Ran::default()).is_none());
    }
}

#[test]
fn horizontal_reduction_trees_vectorize_and_match_scalar() {
    // 1. 4x i32 dot product: `a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3]` -> `VecLoad` + `VecBin(Mul)` + `VecReduceAdd`!
    let (mut c, p) = Code::new(1, &[Ty::Ptr, Ty::Ptr]);
    let mut prods = Vec::new();
    for k in 0..4i32 {
        let a = c.load(Ty::I32, p[0], k * 4);
        let b = c.load(Ty::I32, p[1], k * 4);
        prods.push(c.def(Ty::I32, |dst| Inst::IntBin { dst, ty: Ty::I32, op: IntBinOp::Mul, lhs: a, rhs: b }));
    }
    let s01 = c.def(Ty::I32, |dst| Inst::IntBin { dst, ty: Ty::I32, op: IntBinOp::Add, lhs: prods[0], rhs: prods[1] });
    let s23 = c.def(Ty::I32, |dst| Inst::IntBin { dst, ty: Ty::I32, op: IntBinOp::Add, lhs: prods[2], rhs: prods[3] });
    let sum = c.def(Ty::I32, |dst| Inst::IntBin { dst, ty: Ty::I32, op: IntBinOp::Add, lhs: s01, rhs: s23 });
    c.f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, sum)]);
    let dot4 = c.f;
    dot4.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Linux] {
        let (f, n, _) = check(&dot4, target, 1, 0..64);
        assert_eq!(n, 1, "dot4 should SLP-vectorize on {target:?}");
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecReduceAdd { elem: VecElem::I32, .. })),
            "dot4 should emit VecReduceAdd on {target:?}: {}",
            crate::dump::text(&f)
        );
    }

    // 2. 4x i32 XOR-OR equality reduction: `(a[0]^b[0]) | (a[1]^b[1]) | (a[2]^b[2]) | (a[3]^b[3])`.
    let (mut c, p) = Code::new(2, &[Ty::Ptr, Ty::Ptr]);
    let mut xors = Vec::new();
    for k in [3i32, 1, 0, 2] {
        let a = c.load(Ty::I32, p[0], k * 4);
        let b = c.load(Ty::I32, p[1], k * 4);
        xors.push(c.def(Ty::I32, |dst| Inst::IntBin { dst, ty: Ty::I32, op: IntBinOp::Xor, lhs: a, rhs: b }));
    }
    let o01 = c.def(Ty::I32, |dst| Inst::IntBin { dst, ty: Ty::I32, op: IntBinOp::Or, lhs: xors[0], rhs: xors[1] });
    let o012 = c.def(Ty::I32, |dst| Inst::IntBin { dst, ty: Ty::I32, op: IntBinOp::Or, lhs: o01, rhs: xors[2] });
    let all = c.def(Ty::I32, |dst| Inst::IntBin { dst, ty: Ty::I32, op: IntBinOp::Or, lhs: o012, rhs: xors[3] });
    c.f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, all)]);
    let eq4 = c.f;
    eq4.verify().unwrap();

    let (f, n, _) = check(&eq4, OptTarget::Arm64Macos, 1, 0..64);
    assert_eq!(n, 1, "out-of-order 16B XOR-OR should SLP-vectorize on ARM64");
    assert!(
        f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBin { op: VecBinOp::Xor, .. })),
        "eq4 should emit VecBin(Xor): {}",
        crate::dump::text(&f)
    );

    // 3. 32B (`4x u64`, `2x V128`) XOR-OR struct comparison (`I-12a`): out-of-order & flipped commutative operands!
    let (mut c, p) = Code::new(3, &[Ty::Ptr, Ty::Ptr]);
    let mut x64 = Vec::new();
    for (idx, k) in [2i32, 0, 3, 1].into_iter().enumerate() {
        let a = c.load(Ty::I64, p[0], k * 8);
        let b = c.load(Ty::I64, p[1], k * 8);
        let (lhs, rhs) = if idx & 1 == 1 { (b, a) } else { (a, b) };
        x64.push(c.def(Ty::I64, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Xor, lhs, rhs }));
    }
    let o01 = c.def(Ty::I64, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Or, lhs: x64[0], rhs: x64[1] });
    let o23 = c.def(Ty::I64, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Or, lhs: x64[2], rhs: x64[3] });
    let all32 = c.def(Ty::I64, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Or, lhs: o01, rhs: o23 });
    c.f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, all32)]);
    let eq32 = c.f;
    eq32.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
        let (f, n, _) = check(&eq32, target, 1, 0..64);
        assert_eq!(n, 1, "32B 4x u64 XOR-OR should SLP-vectorize on {target:?}");
        let xors = f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::VecBin { op: VecBinOp::Xor, .. })).count();
        let ors = f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::VecBin { op: VecBinOp::Or, .. })).count();
        assert!(
            xors == 2 && ors >= 1,
            "32B XOR-OR must emit 2x VecXor + VecOr on {target:?}: {}",
            crate::dump::text(&f)
        );
    }

    // 4. 8x i32 (`2x V128`) dot product: `a[0]*b[0] + ... + a[7]*b[7]` -> `2x VecMul + VecAdd + VecReduceAdd`!
    let (mut c, p) = Code::new(4, &[Ty::Ptr, Ty::Ptr]);
    let mut prods8 = Vec::new();
    for k in 0..8i32 {
        let a = c.load(Ty::I32, p[0], k * 4);
        let b = c.load(Ty::I32, p[1], k * 4);
        prods8.push(c.def(Ty::I32, |dst| Inst::IntBin { dst, ty: Ty::I32, op: IntBinOp::Mul, lhs: a, rhs: b }));
    }
    let mut cur = prods8[0];
    for &pr in &prods8[1..] {
        let prev = cur;
        cur = c.def(Ty::I32, |dst| Inst::IntBin { dst, ty: Ty::I32, op: IntBinOp::Add, lhs: prev, rhs: pr });
    }
    c.f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, cur)]);
    let dot8 = c.f;
    dot8.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Linux] {
        let (f, n, _) = check(&dot8, target, 1, 0..64);
        assert_eq!(n, 1, "8x i32 dot product should SLP-vectorize on {target:?}");
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecReduceAdd { elem: VecElem::I32, .. })),
            "dot8 must emit VecReduceAdd on {target:?}: {}",
            crate::dump::text(&f)
        );
    }
}

#[test]
fn wave109_stride2_and_stride4_aos_deinterleave_slp() {
    // 1. Stride-2 AoS (`4x Point2D<f32>`): `out[k] = pts[k].x * scale + pts[k].y` -> 2x VecLoad + UnzipEven/UnzipOdd!
    let (mut c, p) = Code::new(10, &[Ty::Ptr, Ty::Ptr, Ty::F32]);
    let mut res = Vec::new();
    for k in 0..4i32 {
        let x = c.load(Ty::F32, p[0], k * 8);
        let y = c.load(Ty::F32, p[0], k * 8 + 4);
        let m = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: x, rhs: p[2] });
        res.push(c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FAdd, lhs: m, rhs: y }));
    }
    for (k, &v) in res.iter().enumerate() {
        c.store(Ty::F32, p[1], k as i32 * 4, v);
    }
    let pt2 = c.end();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let (f, n, _) = check(&pt2, target, 1, 0..64);
        assert_eq!(n, 1, "stride-2 Point2D<f32> should SLP-vectorize on {target:?}");
        let has_deint = f.blocks[0].insts.iter().any(|i| {
            matches!(i, Inst::VecBin { op: VecBinOp::UnzipEven | VecBinOp::UnzipOdd, .. } | Inst::VecTbl { .. })
        });
        assert!(has_deint, "stride-2 AoS must emit Unzip/VecTbl on {target:?}: {}", crate::dump::text(&f));
    }

    // 2. Stride-4 AoS (`4x Vec4<f32>` length-squared): `out[k] = x*x + y*y + z*z + w*w` -> 4-way Unzip deinterleave!
    let (mut c, p) = Code::new(11, &[Ty::Ptr, Ty::Ptr]);
    let mut res4 = Vec::new();
    for k in 0..4i32 {
        let x = c.load(Ty::F32, p[0], k * 16);
        let y = c.load(Ty::F32, p[0], k * 16 + 4);
        let z = c.load(Ty::F32, p[0], k * 16 + 8);
        let w = c.load(Ty::F32, p[0], k * 16 + 12);
        let xx = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: x, rhs: x });
        let yy = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: y, rhs: y });
        let zz = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: z, rhs: z });
        let ww = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: w, rhs: w });
        let a = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FAdd, lhs: xx, rhs: yy });
        let b = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FAdd, lhs: zz, rhs: ww });
        res4.push(c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FAdd, lhs: a, rhs: b }));
    }
    for (k, &v) in res4.iter().enumerate() {
        c.store(Ty::F32, p[1], k as i32 * 4, v);
    }
    let vec4_aos = c.end();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let (f, n, _) = check(&vec4_aos, target, 1, 0..64);
        assert_eq!(n, 1, "stride-4 Vec4<f32> AoS should SLP-vectorize on {target:?}");
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBin { op: VecBinOp::FMul, .. })),
            "stride-4 AoS must emit VecBin(FMul) on {target:?}: {}",
            crate::dump::text(&f)
        );
    }

    // Live Apple Silicon MAP_JIT verification for stride-4 Vec4<f32> AoS deinterleave!
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        let mut f_vec = vec4_aos.clone();
        assert_eq!(straight(&mut f_vec, OptTarget::Arm64Macos, 1, &mut |_, _, _, _| {}), 1);
        crate::gvn::dce(&mut f_vec);
        let code: Vec<_> = [vec4_aos.clone(), f_vec]
            .into_iter()
            .enumerate()
            .map(|(k, mut f)| {
                let id = f.new_val(Ty::I64);
                f.blocks[0].insts.push(Inst::Const { dst: id, ty: Ty::I64, val: k as u64 });
                f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, id)]);
                crate::emit_a64::compile_fn(&f).expect("compile vec4_aos")
            })
            .collect();
        let mut j = jit(code);
        let mut src = [0.0f32; 16];
        for (i, s) in src.iter_mut().enumerate() {
            *s = (i as f32 - 7.5) * 0.625;
        }
        let mut out_scalar = [0u32; 4];
        let mut out_vec = [0u32; 4];
        assert_eq!(
            j.call_i64(concorde_codegen::patch::sym_hash("_f0"), src.as_ptr() as i64, out_scalar.as_mut_ptr() as i64,)
                .unwrap(),
            0
        );
        assert_eq!(
            j.call_i64(concorde_codegen::patch::sym_hash("_f1"), src.as_ptr() as i64, out_vec.as_mut_ptr() as i64,)
                .unwrap(),
            1
        );
        assert_eq!(out_scalar, out_vec, "live ARM64 MAP_JIT mismatch on stride-4 Vec4<f32> AoS!");
    }

    // 3. Memory-safety negative check: stride-2 loads of `.x` ONLY (`0, 8, 16, 24`, no access covering `28..32`!)
    //    must NEVER speculatively emit `VecLoad` reading past byte 28!
    let (mut c, p) = Code::new(12, &[Ty::Ptr, Ty::Ptr, Ty::F32]);
    let mut res_u = Vec::new();
    for k in 0..4i32 {
        let x = c.load(Ty::F32, p[0], k * 8);
        res_u.push(c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: x, rhs: p[2] }));
    }
    for (k, &v) in res_u.iter().enumerate() {
        c.store(Ty::F32, p[1], k as i32 * 4, v);
    }
    let unsafe_stride = c.end();
    let mut f = unsafe_stride.clone();
    super::run(&mut f, OptTarget::Arm64Macos);
    f.verify().unwrap();
    assert!(
        !f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecLoad { .. })),
        "unbracketed stride-2 load must NOT over-read past byte 28: {}",
        crate::dump::text(&f)
    );

    // 4. Reversed-order load on `X86_64Macos`: `Kind::Perm` must emit `VecTbl` (NEVER unsupported `Reverse` / `VecExt`)!
    let (mut c, p) = Code::new(13, &[Ty::Ptr, Ty::Ptr]);
    let mut res_r = Vec::new();
    for k in 0..4i32 {
        let a = c.load(Ty::I32, p[0], (3 - k) * 4);
        res_r.push(c.def(Ty::I32, |dst| Inst::IntBinImm { dst, ty: Ty::I32, op: IntBinOp::Add, lhs: a, imm: 7 }));
    }
    for (k, &v) in res_r.iter().enumerate() {
        c.store(Ty::I32, p[1], k as i32 * 4, v);
    }
    let rev4 = c.end();
    let (f, n, _) = check(&rev4, OptTarget::X86_64Macos, 1, 0..64);
    assert_eq!(n, 1, "reversed 4x i32 load should SLP-vectorize on X86_64Macos via VecTbl");
    assert!(
        f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecTbl { .. })),
        "X86_64Macos reversed perm must use VecTbl: {}",
        crate::dump::text(&f)
    );
    assert!(
        !f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecUn { op: VecUnOp::Reverse, .. } | Inst::VecExt { .. })),
        "X86_64Macos must NEVER emit unsupported Reverse/VecExt: {}",
        crate::dump::text(&f)
    );
}

#[test]
fn wave110_aos_to_aos_complex_and_point2d_interleave_stores() {
    // 1. Full AoS -> AoS `4x Complex<f32>` multiply:
    //    `out[k].re = a[k].re * b[k].re - a[k].im * b[k].im`
    //    `out[k].im = a[k].re * b[k].im + a[k].im * b[k].re`
    //    Exercises Wave 109 `LoadStride(2)` + Wave 110 `StoreInterleave2` (`ZipLo`/`ZipHi` on ARM64, `VecTbl` on x64)!
    let (mut c, p) = Code::new(20, &[Ty::Ptr, Ty::Ptr, Ty::Ptr]);
    let mut res = Vec::new();
    for k in 0..4i32 {
        let ar = c.load(Ty::F32, p[0], k * 8);
        let ai = c.load(Ty::F32, p[0], k * 8 + 4);
        let br = c.load(Ty::F32, p[1], k * 8);
        let bi = c.load(Ty::F32, p[1], k * 8 + 4);
        let t0 = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: ar, rhs: br });
        let t1 = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: ai, rhs: bi });
        let re = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FSub, lhs: t0, rhs: t1 });
        let t2 = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: ar, rhs: bi });
        let t3 = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: ai, rhs: br });
        let im = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FAdd, lhs: t2, rhs: t3 });
        res.push((re, im));
    }
    for (k, &(re, im)) in res.iter().enumerate() {
        c.store(Ty::F32, p[2], k as i32 * 8, re);
        c.store(Ty::F32, p[2], k as i32 * 8 + 4, im);
    }
    let complex_mul = c.end();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let (f, n, _) = check(&complex_mul, target, 1, 0..64);
        assert!(n >= 1, "4x Complex<f32> AoS->AoS multiply should SLP-vectorize on {target:?}");
        assert_eq!(
            vector_stores(&f),
            2,
            "4x Complex<f32> must emit 2x VecStore on {target:?}: {}",
            crate::dump::text(&f)
        );
        if target == OptTarget::Arm64Macos {
            assert_eq!(n, 1, "ARM64 4x Complex<f32> must fuse into 1 StoreInterleave2 tree");
            assert!(
                f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBin { op: VecBinOp::ZipLo, .. }))
                    && f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBin { op: VecBinOp::ZipHi, .. })),
                "ARM64 Complex<f32> must emit ZipLo & ZipHi: {}",
                crate::dump::text(&f)
            );
        }
    }

    // 2. Full AoS -> AoS `4x Point2D<f32>` affine transform:
    //    `out[k].x = pts[k].x * scale`, `out[k].y = pts[k].y + bias` (different ops per field!).
    let (mut c, p) = Code::new(21, &[Ty::Ptr, Ty::Ptr, Ty::F32, Ty::F32]);
    let mut pts = Vec::new();
    for k in 0..4i32 {
        let x = c.load(Ty::F32, p[0], k * 8);
        let y = c.load(Ty::F32, p[0], k * 8 + 4);
        let nx = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: x, rhs: p[2] });
        let ny = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FAdd, lhs: y, rhs: p[3] });
        pts.push((nx, ny));
    }
    for (k, &(nx, ny)) in pts.iter().enumerate() {
        c.store(Ty::F32, p[1], k as i32 * 8, nx);
        c.store(Ty::F32, p[1], k as i32 * 8 + 4, ny);
    }
    let pt2_affine = c.end();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let (f, n, _) = check(&pt2_affine, target, 1, 0..64);
        assert_eq!(n, 1, "4x Point2D<f32> AoS->AoS affine should SLP-vectorize on {target:?}");
        assert_eq!(vector_stores(&f), 2, "4x Point2D<f32> must emit 2x VecStore on {target:?}");
    }

    // 3. Live Apple Silicon MAP_JIT verification for 4x Complex<f32> (in-place `a == a`, distinct `out`)!
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        // 2-pointer square kernel (`out[k] = a[k] * a[k]`) so `call_i64(src, dst)` tests ZipLo/ZipHi live!
        let (mut c, p) = Code::new(22, &[Ty::Ptr, Ty::Ptr]);
        let mut sq = Vec::new();
        for k in 0..4i32 {
            let ar = c.load(Ty::F32, p[0], k * 8);
            let ai = c.load(Ty::F32, p[0], k * 8 + 4);
            let rr = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: ar, rhs: ar });
            let ii = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: ai, rhs: ai });
            let re = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FSub, lhs: rr, rhs: ii });
            let ri = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: ar, rhs: ai });
            let im = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FAdd, lhs: ri, rhs: ri });
            sq.push((re, im));
        }
        for (k, &(re, im)) in sq.iter().enumerate() {
            c.store(Ty::F32, p[1], k as i32 * 8, re);
            c.store(Ty::F32, p[1], k as i32 * 8 + 4, im);
        }
        let csq = c.end();
        let mut f_vec = csq.clone();
        assert_eq!(straight(&mut f_vec, OptTarget::Arm64Macos, 1, &mut |_, _, _, _| {}), 1);
        crate::gvn::dce(&mut f_vec);
        let code: Vec<_> = [csq, f_vec]
            .into_iter()
            .enumerate()
            .map(|(k, mut f)| {
                let id = f.new_val(Ty::I64);
                f.blocks[0].insts.push(Inst::Const { dst: id, ty: Ty::I64, val: k as u64 });
                f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, id)]);
                crate::emit_a64::compile_fn(&f).expect("compile complex_sq")
            })
            .collect();
        let mut j = jit(code);
        let src: [f32; 8] = [-3.5, 1.25, 2.0, -4.5, 0.5, 0.75, -1.5, 6.25];
        let mut out_scalar = [0u32; 8];
        let mut out_vec = [0u32; 8];
        assert_eq!(
            j.call_i64(concorde_codegen::patch::sym_hash("_f0"), src.as_ptr() as i64, out_scalar.as_mut_ptr() as i64)
                .unwrap(),
            0
        );
        assert_eq!(
            j.call_i64(concorde_codegen::patch::sym_hash("_f1"), src.as_ptr() as i64, out_vec.as_mut_ptr() as i64)
                .unwrap(),
            1
        );
        assert_eq!(out_scalar, out_vec, "live ARM64 MAP_JIT mismatch on Complex<f32> AoS->AoS!");
    }
}

#[test]
fn wave111_slp_minmax_clamp_and_horizontal_minmax_reductions() {
    // 1. `4x i32` clamp: `out[k] = a[k].max(-100).min(255)` -> `VecBin(MaxS)` + `VecBin(MinS)` (ZERO `VecBsl`!).
    let (mut c, p) = Code::new(30, &[Ty::Ptr, Ty::Ptr]);
    let lo_c = c.def(Ty::I32, |dst| Inst::Const { dst, ty: Ty::I32, val: (-100i32 as u32) as u64 });
    let hi_c = c.def(Ty::I32, |dst| Inst::Const { dst, ty: Ty::I32, val: 255 });
    let mut clamped = Vec::new();
    for k in 0..4i32 {
        let x = c.load(Ty::I32, p[0], k * 4);
        let c1 = c.def(Ty::I8, |dst| Inst::ICmpImm {
            dst,
            ty: Ty::I32,
            op: ICmpOp::SGt,
            lhs: x,
            imm: (-100i32 as u32) as u64,
        });
        let y = c.def(Ty::I32, |dst| Inst::Select { dst, ty: Ty::I32, cond: c1, tval: x, fval: lo_c });
        let c2 = c.def(Ty::I8, |dst| Inst::ICmpImm { dst, ty: Ty::I32, op: ICmpOp::SLt, lhs: y, imm: 255 });
        let z = c.def(Ty::I32, |dst| Inst::Select { dst, ty: Ty::I32, cond: c2, tval: y, fval: hi_c });
        clamped.push(z);
    }
    for (k, &v) in clamped.iter().enumerate() {
        c.store(Ty::I32, p[1], k as i32 * 4, v);
    }
    let clamp4 = c.end();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let (f, n, _) = check(&clamp4, target, 1, 0..64);
        assert_eq!(n, 1, "4x i32 clamp should SLP-vectorize on {target:?}");
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBin { op: VecBinOp::MaxS, .. }))
                && f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBin { op: VecBinOp::MinS, .. })),
            "4x i32 clamp must emit VecBin(MaxS) + VecBin(MinS) on {target:?}: {}",
            crate::dump::text(&f)
        );
        assert!(
            !f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBsl { .. })),
            "4x i32 clamp must NOT fall back to VecBsl on {target:?}: {}",
            crate::dump::text(&f)
        );
    }

    // 2. `8x i32` (`2x V128`) horizontal signed `min` reduction -> `VecBin(MinS) + VecReduce(MinS)` on ARM64,
    //    `VecBin(MinS) + VecTbl` log2 fold on X86_64Macos, `VecBin(MinS)` + extract fold on X86_64Linux!
    let (mut c, p) = Code::new(31, &[Ty::Ptr]);
    let mut vals = Vec::new();
    for k in 0..8i32 {
        vals.push(c.load(Ty::I32, p[0], k * 4));
    }
    let mut cur = vals[0];
    for &v in &vals[1..] {
        let prev = cur;
        let cmp = c.def(Ty::I8, |dst| Inst::ICmp { dst, ty: Ty::I32, op: ICmpOp::SLt, lhs: prev, rhs: v });
        cur = c.def(Ty::I32, |dst| Inst::Select { dst, ty: Ty::I32, cond: cmp, tval: prev, fval: v });
    }
    c.f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, cur)]);
    let min8 = c.f;
    min8.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let (f, n, _) = check(&min8, target, 1, 0..64);
        assert_eq!(n, 1, "8x i32 horizontal min should SLP-vectorize on {target:?}");
        if target == OptTarget::Arm64Macos {
            assert!(
                f.blocks[0]
                    .insts
                    .iter()
                    .any(|i| matches!(i, Inst::VecReduce { elem: VecElem::I32, op: VecRedOp::MinS, .. })),
                "ARM64 8x i32 min must emit VecReduce(MinS): {}",
                crate::dump::text(&f)
            );
        } else if target == OptTarget::X86_64Macos {
            assert!(
                f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecTbl { .. })),
                "X86_64Macos 8x i32 min must use VecTbl log2 fold: {}",
                crate::dump::text(&f)
            );
        }
    }

    // 3. `16x u8` horizontal unsigned `max` reduction -> `VecReduce(MaxU)` (`umaxv`) on ARM64!
    let (mut c, p) = Code::new(32, &[Ty::Ptr]);
    let mut bs = Vec::new();
    for k in 0..16i32 {
        bs.push(c.load(Ty::I8, p[0], k));
    }
    let mut cur = bs[0];
    for &v in &bs[1..] {
        let prev = cur;
        let cmp = c.def(Ty::I8, |dst| Inst::ICmp { dst, ty: Ty::I8, op: ICmpOp::UGt, lhs: prev, rhs: v });
        cur = c.def(Ty::I8, |dst| Inst::Select { dst, ty: Ty::I8, cond: cmp, tval: prev, fval: v });
    }
    c.f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, cur)]);
    let max16 = c.f;
    max16.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let (f, n, _) = check(&max16, target, 1, 0..64);
        assert_eq!(n, 1, "16x u8 horizontal max should SLP-vectorize on {target:?}");
        if target == OptTarget::Arm64Macos {
            assert!(
                f.blocks[0]
                    .insts
                    .iter()
                    .any(|i| matches!(i, Inst::VecReduce { elem: VecElem::I8, op: VecRedOp::MaxU, .. })),
                "ARM64 16x u8 max must emit VecReduce(MaxU): {}",
                crate::dump::text(&f)
            );
        }
    }

    // 4. Live Apple Silicon MAP_JIT verification on `clamp4` and `min8` across signed edge cases!
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        let mut clamp_v = clamp4.clone();
        assert_eq!(straight(&mut clamp_v, OptTarget::Arm64Macos, 1, &mut |_, _, _, _| {}), 1);
        crate::gvn::dce(&mut clamp_v);
        let mut min8_v = min8.clone();
        assert_eq!(straight(&mut min8_v, OptTarget::Arm64Macos, 1, &mut |_, _, _, _| {}), 1);
        crate::gvn::dce(&mut min8_v);

        let mut fns = Vec::new();
        for (k, mut f) in [clamp4, clamp_v].into_iter().enumerate() {
            let id = f.new_val(Ty::I64);
            f.blocks[0].insts.push(Inst::Const { dst: id, ty: Ty::I64, val: k as u64 });
            f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, id)]);
            fns.push(crate::emit_a64::compile_fn(&f).expect("compile clamp4"));
        }
        fns.push(crate::emit_a64::compile_fn(&min8).expect("compile min8 scalar"));
        fns.push(crate::emit_a64::compile_fn(&min8_v).expect("compile min8 vec"));

        let mut j = jit(fns);
        let clamp_in: [i32; 4] = [i32::MIN, -100, 42, i32::MAX];
        let mut out0 = [0i32; 4];
        let mut out1 = [0i32; 4];
        j.call_i64(concorde_codegen::patch::sym_hash("_f0"), clamp_in.as_ptr() as i64, out0.as_mut_ptr() as i64)
            .unwrap();
        j.call_i64(concorde_codegen::patch::sym_hash("_f1"), clamp_in.as_ptr() as i64, out1.as_mut_ptr() as i64)
            .unwrap();
        assert_eq!(out0, [-100, -100, 42, 255]);
        assert_eq!(out0, out1, "live ARM64 MAP_JIT mismatch on clamp4!");

        for case in [
            [7i32, -5, 100, i32::MIN, 0, -1, i32::MAX, 42],
            [i32::MAX, i32::MAX, 10, 20, 30, 40, 50, -999],
            [-1, -2, -3, -4, -5, -6, -7, -8],
        ] {
            let r0 = j.call_i64(concorde_codegen::patch::sym_hash("_f2"), case.as_ptr() as i64, 0).unwrap() as i32;
            let r1 = j.call_i64(concorde_codegen::patch::sym_hash("_f3"), case.as_ptr() as i64, 0).unwrap() as i32;
            assert_eq!(r0, *case.iter().min().unwrap());
            assert_eq!(r0, r1, "live ARM64 MAP_JIT mismatch on min8 for {case:?}!");
        }
    }
}

#[test]
fn wave112_chacha20_quarter_round_rotate_slp() {
    // 4-column ChaCha20 quarter-round on `[u32; 4]` rows `(a, b, c, d)` stored in a 64B state buffer:
    //   a += b; d ^= a; d = d.rotate_right(16);  // byte-multiple -> 1-insn VecTbl (tbl / pshufb)!
    //   c += d; b ^= c; b = b.rotate_right(20);  // non-byte -> UShrImm(20) | ShlImm(12)!
    //   a += b; d ^= a; d = d.rotate_right(24);  // byte-multiple -> 1-insn VecTbl!
    //   c += d; b ^= c; b = b.rotate_right(25);  // non-byte -> UShrImm(25) | ShlImm(7)!
    let (mut c, p) = Code::new(40, &[Ty::Ptr, Ty::Ptr]);
    let mut a = [Val::INVALID; 4];
    let mut b = [Val::INVALID; 4];
    let mut cv = [Val::INVALID; 4];
    let mut d = [Val::INVALID; 4];
    for k in 0..4usize {
        a[k] = c.load(Ty::I32, p[0], k as i32 * 4);
        b[k] = c.load(Ty::I32, p[0], 16 + k as i32 * 4);
        cv[k] = c.load(Ty::I32, p[0], 32 + k as i32 * 4);
        d[k] = c.load(Ty::I32, p[0], 48 + k as i32 * 4);
    }
    for k in 0..4usize {
        a[k] = c.def(Ty::I32, |dst| Inst::IntBin { dst, ty: Ty::I32, op: IntBinOp::Add, lhs: a[k], rhs: b[k] });
        d[k] = c.def(Ty::I32, |dst| Inst::IntBin { dst, ty: Ty::I32, op: IntBinOp::Xor, lhs: d[k], rhs: a[k] });
        d[k] = c.def(Ty::I32, |dst| Inst::IntBinImm { dst, ty: Ty::I32, op: IntBinOp::Ror, lhs: d[k], imm: 16 });
        cv[k] = c.def(Ty::I32, |dst| Inst::IntBin { dst, ty: Ty::I32, op: IntBinOp::Add, lhs: cv[k], rhs: d[k] });
        b[k] = c.def(Ty::I32, |dst| Inst::IntBin { dst, ty: Ty::I32, op: IntBinOp::Xor, lhs: b[k], rhs: cv[k] });
        b[k] = c.def(Ty::I32, |dst| Inst::IntBinImm { dst, ty: Ty::I32, op: IntBinOp::Ror, lhs: b[k], imm: 20 });
        a[k] = c.def(Ty::I32, |dst| Inst::IntBin { dst, ty: Ty::I32, op: IntBinOp::Add, lhs: a[k], rhs: b[k] });
        d[k] = c.def(Ty::I32, |dst| Inst::IntBin { dst, ty: Ty::I32, op: IntBinOp::Xor, lhs: d[k], rhs: a[k] });
        d[k] = c.def(Ty::I32, |dst| Inst::IntBinImm { dst, ty: Ty::I32, op: IntBinOp::Ror, lhs: d[k], imm: 24 });
        cv[k] = c.def(Ty::I32, |dst| Inst::IntBin { dst, ty: Ty::I32, op: IntBinOp::Add, lhs: cv[k], rhs: d[k] });
        b[k] = c.def(Ty::I32, |dst| Inst::IntBin { dst, ty: Ty::I32, op: IntBinOp::Xor, lhs: b[k], rhs: cv[k] });
        b[k] = c.def(Ty::I32, |dst| Inst::IntBinImm { dst, ty: Ty::I32, op: IntBinOp::Ror, lhs: b[k], imm: 25 });
    }
    for k in 0..4usize {
        c.store(Ty::I32, p[1], k as i32 * 4, a[k]);
        c.store(Ty::I32, p[1], 16 + k as i32 * 4, b[k]);
        c.store(Ty::I32, p[1], 32 + k as i32 * 4, cv[k]);
        c.store(Ty::I32, p[1], 48 + k as i32 * 4, d[k]);
    }
    let chacha = c.end();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let (f, n, _) = check(&chacha, target, 1, 0..64);
        assert!(n >= 1, "4-column ChaCha20 quarter-round should SLP-vectorize on {target:?}");
        assert_eq!(
            vector_stores(&f),
            4,
            "ChaCha20 must pack all 4 rows into 4x VecStore on {target:?}: {}",
            crate::dump::text(&f)
        );
        if matches!(target, OptTarget::Arm64Macos | OptTarget::X86_64Macos) {
            assert!(
                f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecTbl { .. })),
                "ChaCha20 ror(16)/ror(24) must use 1-insn VecTbl on {target:?}: {}",
                crate::dump::text(&f)
            );
        }
    }

    // Live Apple Silicon MAP_JIT verification on ChaCha20 4-column quarter-round!
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        let mut f_vec = chacha.clone();
        assert!(straight(&mut f_vec, OptTarget::Arm64Macos, 1, &mut |_, _, _, _| {}) >= 1);
        crate::gvn::dce(&mut f_vec);
        let code: Vec<_> = [chacha, f_vec]
            .into_iter()
            .enumerate()
            .map(|(k, mut f)| {
                let id = f.new_val(Ty::I64);
                f.blocks[0].insts.push(Inst::Const { dst: id, ty: Ty::I64, val: k as u64 });
                f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, id)]);
                crate::emit_a64::compile_fn(&f).expect("compile chacha")
            })
            .collect();
        let mut j = jit(code);
        let src: [u32; 16] = [
            0x6170_7865,
            0x3320_646e,
            0x7962_2d32,
            0x6b20_6574,
            0x0302_0100,
            0x0706_0504,
            0x0b0a_0908,
            0x0f0e_0d0c,
            0x1312_1110,
            0x1716_1514,
            0x1b1a_1918,
            0x1f1e_1d1c,
            0x0000_0001,
            0x0900_0000,
            0x4a00_0000,
            0x0000_0000,
        ];
        let mut out0 = [0u32; 16];
        let mut out1 = [0u32; 16];
        j.call_i64(concorde_codegen::patch::sym_hash("_f0"), src.as_ptr() as i64, out0.as_mut_ptr() as i64).unwrap();
        j.call_i64(concorde_codegen::patch::sym_hash("_f1"), src.as_ptr() as i64, out1.as_mut_ptr() as i64).unwrap();
        assert_eq!(out0, out1, "live ARM64 MAP_JIT mismatch on ChaCha20 quarter-round!");
    }
}

#[test]
fn wave113_slp_abs_and_stride4_aos_interleave_stores() {
    // 1. `4x i32` `wrapping_abs()`: `Select(ICmpImm(SLt, x, 0), Neg(x), x)` -> 1-insn `VecUn(Abs)` (ZERO `VecBsl`!).
    let (mut c, p) = Code::new(50, &[Ty::Ptr, Ty::Ptr]);
    let mut res = Vec::new();
    for k in 0..4i32 {
        let x = c.load(Ty::I32, p[0], k * 4);
        let cond = c.def(Ty::I8, |dst| Inst::ICmpImm { dst, ty: Ty::I32, op: ICmpOp::SLt, lhs: x, imm: 0 });
        let neg = c.def(Ty::I32, |dst| Inst::IntUn { dst, ty: Ty::I32, op: IntUnOp::Neg, src: x });
        res.push(c.def(Ty::I32, |dst| Inst::Select { dst, ty: Ty::I32, cond, tval: neg, fval: x }));
    }
    for (k, &v) in res.iter().enumerate() {
        c.store(Ty::I32, p[1], k as i32 * 4, v);
    }
    let abs4 = c.end();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let (f, n, _) = check(&abs4, target, 1, 0..64);
        assert_eq!(n, 1, "4x i32 abs should SLP-vectorize on {target:?}");
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecUn { elem: VecElem::I32, op: VecUnOp::Abs, .. })),
            "4x i32 abs must emit VecUn(Abs) on {target:?}: {}",
            crate::dump::text(&f)
        );
        assert!(
            !f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBsl { .. })),
            "4x i32 abs must NOT emit VecBsl on {target:?}: {}",
            crate::dump::text(&f)
        );
    }

    // 2. Full AoS -> AoS `4x Vec4<f32>` channel-mixing transform (`LoadStride(4)` + `StoreInterleave4` 4x4 transpose!):
    //    out[k].x = v[k].x * 2.0 + v[k].y
    //    out[k].y = v[k].y - v[k].z * 3.0
    //    out[k].z = v[k].z * v[k].w + v[k].x
    //    out[k].w = v[k].w * 0.5 - v[k].y
    let (mut c, p) = Code::new(51, &[Ty::Ptr, Ty::Ptr]);
    let c2 = c.def(Ty::F32, |dst| Inst::Const { dst, ty: Ty::F32, val: 2.0f32.to_bits() as u64 });
    let c3 = c.def(Ty::F32, |dst| Inst::Const { dst, ty: Ty::F32, val: 3.0f32.to_bits() as u64 });
    let ch = c.def(Ty::F32, |dst| Inst::Const { dst, ty: Ty::F32, val: 0.5f32.to_bits() as u64 });
    let mut rows = Vec::new();
    for k in 0..4i32 {
        let x = c.load(Ty::F32, p[0], k * 16);
        let y = c.load(Ty::F32, p[0], k * 16 + 4);
        let z = c.load(Ty::F32, p[0], k * 16 + 8);
        let w = c.load(Ty::F32, p[0], k * 16 + 12);
        let x2 = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: x, rhs: c2 });
        let ox = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FAdd, lhs: x2, rhs: y });
        let z3 = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: z, rhs: c3 });
        let oy = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FSub, lhs: y, rhs: z3 });
        let zw = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: z, rhs: w });
        let oz = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FAdd, lhs: zw, rhs: x });
        let wh = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: w, rhs: ch });
        let ow = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FSub, lhs: wh, rhs: y });
        rows.push([ox, oy, oz, ow]);
    }
    for (k, r) in rows.iter().enumerate() {
        for j in 0..4 {
            c.store(Ty::F32, p[1], k as i32 * 16 + j as i32 * 4, r[j]);
        }
    }
    let aos4 = c.end();

    let (f_arm, n_arm, _) = check(&aos4, OptTarget::Arm64Macos, 1, 0..64);
    assert_eq!(n_arm, 1, "4x Vec4<f32> AoS->AoS channel-mix should fuse into 1 StoreInterleave4 tree on ARM64");
    assert_eq!(vector_stores(&f_arm), 4, "StoreInterleave4 must emit 4x VecStore: {}", crate::dump::text(&f_arm));

    // Live Apple Silicon MAP_JIT verification on BOTH `abs4` (incl. `i32::MIN`!) AND `aos4`!
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        let mut abs_v = abs4.clone();
        assert_eq!(straight(&mut abs_v, OptTarget::Arm64Macos, 1, &mut |_, _, _, _| {}), 1);
        crate::gvn::dce(&mut abs_v);
        let mut aos_v = aos4.clone();
        assert_eq!(straight(&mut aos_v, OptTarget::Arm64Macos, 1, &mut |_, _, _, _| {}), 1);
        crate::gvn::dce(&mut aos_v);
        let fns: Vec<_> = [abs4, abs_v, aos4, aos_v]
            .into_iter()
            .enumerate()
            .map(|(k, mut f)| {
                let id = f.new_val(Ty::I64);
                f.blocks[0].insts.push(Inst::Const { dst: id, ty: Ty::I64, val: k as u64 });
                f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, id)]);
                crate::emit_a64::compile_fn(&f).expect("compile w113")
            })
            .collect();
        let mut j = jit(fns);
        let ain: [i32; 4] = [i32::MIN, -42, 0, i32::MAX];
        let (mut a0, mut a1) = ([0i32; 4], [0i32; 4]);
        j.call_i64(concorde_codegen::patch::sym_hash("_f0"), ain.as_ptr() as i64, a0.as_mut_ptr() as i64).unwrap();
        j.call_i64(concorde_codegen::patch::sym_hash("_f1"), ain.as_ptr() as i64, a1.as_mut_ptr() as i64).unwrap();
        assert_eq!(a0, a1, "live ARM64 MAP_JIT mismatch on abs4!");

        let vin: [f32; 16] = [1.0, -2.5, 3.25, 4.5, -1.5, 0.25, 2.0, -3.0, 5.0, 6.0, -7.0, 8.0, 0.5, -0.5, 1.25, 2.75];
        let (mut o0, mut o1) = ([0u32; 16], [0u32; 16]);
        j.call_i64(concorde_codegen::patch::sym_hash("_f2"), vin.as_ptr() as i64, o0.as_mut_ptr() as i64).unwrap();
        j.call_i64(concorde_codegen::patch::sym_hash("_f3"), vin.as_ptr() as i64, o1.as_mut_ptr() as i64).unwrap();
        assert_eq!(o0, o1, "live ARM64 MAP_JIT mismatch on 4x Vec4<f32> StoreInterleave4!");
    }
}

#[test]
fn wave114_slp_vecbsl_compound_bool_fcmge_and_narrow_mask_select() {
    // 1. Compound boolean `Select`: `out[k] = if (a[k] > 0) && (a[k] < 100) { x[k] } else { y[k] }`
    //    -> `VecBin(CmGtS)` + `VecBin(And)` + `VecBsl` across ALL 3 targets!
    let (mut c, p) = Code::new(60, &[Ty::Ptr, Ty::Ptr, Ty::Ptr, Ty::Ptr]);
    let mut outs = Vec::new();
    for k in 0..4i32 {
        let a = c.load(Ty::I32, p[0], k * 4);
        let x = c.load(Ty::I32, p[1], k * 4);
        let y = c.load(Ty::I32, p[2], k * 4);
        let gt0 = c.def(Ty::I8, |dst| Inst::ICmpImm { dst, ty: Ty::I32, op: ICmpOp::SGt, lhs: a, imm: 0 });
        let lt100 = c.def(Ty::I8, |dst| Inst::ICmpImm { dst, ty: Ty::I32, op: ICmpOp::SLt, lhs: a, imm: 100 });
        let both = c.def(Ty::I8, |dst| Inst::IntBin { dst, ty: Ty::I8, op: IntBinOp::And, lhs: gt0, rhs: lt100 });
        outs.push(c.def(Ty::I32, |dst| Inst::Select { dst, ty: Ty::I32, cond: both, tval: x, fval: y }));
    }
    for (k, &v) in outs.iter().enumerate() {
        c.store(Ty::I32, p[3], k as i32 * 4, v);
    }
    let compound = c.end();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let (f, n, _) = check(&compound, target, 1, 0..64);
        assert_eq!(n, 1, "4x compound bool Select should SLP-vectorize on {target:?}");
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBsl { .. }))
                && f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBin { op: VecBinOp::And, .. })),
            "compound bool Select must emit VecBin(And) + VecBsl on {target:?}: {}",
            crate::dump::text(&f)
        );
    }

    // 2. Float `FCmp(Ge)` + `Select` (`f32`) on BOTH ARM64 AND x86_64 (`CmGeS` emulation on x86_64, NaN-exact!):
    let (mut c, p) = Code::new(61, &[Ty::Ptr, Ty::Ptr, Ty::Ptr, Ty::Ptr]);
    let mut outs = Vec::new();
    for k in 0..4i32 {
        let a = c.load(Ty::F32, p[0], k * 4);
        let b = c.load(Ty::F32, p[1], k * 4);
        let alt = c.load(Ty::F32, p[2], k * 4);
        let ge = c.def(Ty::I8, |dst| Inst::FCmp { dst, ty: Ty::F32, op: FCmpOp::Ge, lhs: a, rhs: b });
        outs.push(c.def(Ty::F32, |dst| Inst::Select { dst, ty: Ty::F32, cond: ge, tval: a, fval: alt }));
    }
    for (k, &v) in outs.iter().enumerate() {
        c.store(Ty::F32, p[3], k as i32 * 4, v);
    }
    let fge4 = c.end();
    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let (f, n, _) = check(&fge4, target, 1, 0..64);
        assert_eq!(n, 1, "4x f32 FCmp(Ge) Select should SLP-vectorize on {target:?}");
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBsl { .. })),
            "fge4 must emit VecBsl on {target:?}: {}",
            crate::dump::text(&f)
        );
    }

    // 3. Unsigned 64-bit `ICmp(UGt)` + `Select` (`2x u64`) across ALL 3 targets (incl. x86_64 sign-flip emulation!):
    let (mut c, p) = Code::new(62, &[Ty::Ptr, Ty::Ptr, Ty::Ptr, Ty::Ptr]);
    let mut outs = Vec::new();
    for k in 0..2i32 {
        let a = c.load(Ty::I64, p[0], k * 8);
        let b = c.load(Ty::I64, p[1], k * 8);
        let alt = c.load(Ty::I64, p[2], k * 8);
        let ugt = c.def(Ty::I8, |dst| Inst::ICmp { dst, ty: Ty::I64, op: ICmpOp::UGt, lhs: a, rhs: b });
        outs.push(c.def(Ty::I64, |dst| Inst::Select { dst, ty: Ty::I64, cond: ugt, tval: a, fval: alt }));
    }
    for (k, &v) in outs.iter().enumerate() {
        c.store(Ty::I64, p[3], k as i32 * 8, v);
    }
    let ugt64 = c.end();
    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let (f, n, _) = check(&ugt64, target, 1, 0..64);
        assert_eq!(n, 1, "2x u64 ICmp(UGt) Select should SLP-vectorize on {target:?}");
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBsl { .. })),
            "ugt64 must emit VecBsl on {target:?}: {}",
            crate::dump::text(&f)
        );
    }

    // 4. Bare `bool` (`I8`) slice condition selecting `4x f32` -> `MaskNonZero + MaskWiden(I8 -> F32) + VecBsl`!
    let (mut c, p) = Code::new(63, &[Ty::Ptr, Ty::Ptr, Ty::Ptr, Ty::Ptr]);
    let mut outs = Vec::new();
    for k in 0..4i32 {
        let flag = c.load(Ty::I8, p[0], k);
        let x = c.load(Ty::F32, p[1], k * 4);
        let y = c.load(Ty::F32, p[2], k * 4);
        outs.push(c.def(Ty::F32, |dst| Inst::Select { dst, ty: Ty::F32, cond: flag, tval: x, fval: y }));
    }
    for (k, &v) in outs.iter().enumerate() {
        c.store(Ty::F32, p[3], k as i32 * 4, v);
    }
    let bool_sel = c.end();
    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let (f, n, _) = check(&bool_sel, target, 1, 0..64);
        assert_eq!(n, 1, "4x f32 Select on I8 flags should SLP-vectorize on {target:?}");
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBsl { .. })),
            "bool_sel must emit VecBsl on {target:?}: {}",
            crate::dump::text(&f)
        );
    }

    // Live Apple Silicon MAP_JIT verification on `compound` AND `bool_sel` (incl. non-0/1 bytes 0, 1, 2, 255)!
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        use concorde_codegen::patch::sym_hash;
        let mut comp_v = compound.clone();
        assert_eq!(straight(&mut comp_v, OptTarget::Arm64Macos, 1, &mut |_, _, _, _| {}), 1);
        crate::gvn::dce(&mut comp_v);
        let mut bsel_v = bool_sel.clone();
        assert_eq!(straight(&mut bsel_v, OptTarget::Arm64Macos, 1, &mut |_, _, _, _| {}), 1);
        crate::gvn::dce(&mut bsel_v);
        let fns: Vec<_> = [compound, comp_v, bool_sel, bsel_v]
            .into_iter()
            .map(|f| crate::emit_a64::compile_fn(&f).expect("compile w114 slp"))
            .collect();
        let j = jit(fns);
        let f_cs: extern "C" fn(*const i32, *const i32, *const i32, *mut i32) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
        let f_cv: extern "C" fn(*const i32, *const i32, *const i32, *mut i32) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
        let a = [-5i32, 0, 42, 100];
        let x = [10i32, 20, 30, 40];
        let y = [1000i32, 2000, 3000, 4000];
        let (mut o0, mut o1) = ([0i32; 4], [0i32; 4]);
        f_cs(a.as_ptr(), x.as_ptr(), y.as_ptr(), o0.as_mut_ptr());
        f_cv(a.as_ptr(), x.as_ptr(), y.as_ptr(), o1.as_mut_ptr());
        assert_eq!(o0, [1000, 2000, 30, 4000]);
        assert_eq!(o0, o1, "live ARM64 MAP_JIT mismatch on compound bool Select!");

        let f_bs: extern "C" fn(*const u8, *const f32, *const f32, *mut f32) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f2")).unwrap()) };
        let f_bv: extern "C" fn(*const u8, *const f32, *const f32, *mut f32) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f3")).unwrap()) };
        let flags: [u8; 4] = [0, 1, 2, 255];
        let fx = [1.5f32, 2.5, 3.5, 4.5];
        let fy = [-1.0f32, -2.0, -3.0, -4.0];
        let (mut bo0, mut bo1) = ([0f32; 4], [0f32; 4]);
        f_bs(flags.as_ptr(), fx.as_ptr(), fy.as_ptr(), bo0.as_mut_ptr());
        f_bv(flags.as_ptr(), fx.as_ptr(), fy.as_ptr(), bo1.as_mut_ptr());
        assert_eq!(bo0.map(f32::to_bits), bo1.map(f32::to_bits), "live ARM64 MAP_JIT mismatch on bool_sel!");
    }
}

#[test]
fn wave116_slp_4xf64_4xi64_dual_vec_and_2xu64_copy_widening() {
    // 1. `4x f64` (`2x V128`) with a shared 64-bit constant `out[k] = a[k] + 3.141592653589793`:
    //    must form ONE unified `StoreWide2` tree sharing the constant across both `V128`s on ALL 3 targets!
    let (mut c, p) = Code::new(70, &[Ty::Ptr, Ty::Ptr]);
    let pi = c.def(Ty::F64, |dst| Inst::Const { dst, ty: Ty::F64, val: std::f64::consts::PI.to_bits() });
    let mut vals = Vec::new();
    for k in 0..4i32 {
        let x = c.load(Ty::F64, p[0], k * 8);
        vals.push(c.def(Ty::F64, |dst| Inst::FltBin { dst, ty: Ty::F64, op: FltBinOp::FAdd, lhs: x, rhs: pi }));
    }
    for (k, &v) in vals.iter().enumerate() {
        c.store(Ty::F64, p[1], k as i32 * 8, v);
    }
    let add4_f64 = c.end();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let (f, n, _) = check(&add4_f64, target, 1, 0..64);
        assert_eq!(n, 1, "4x f64 + PI should form 1 unified StoreWide2 tree on {target:?}");
        assert_eq!(
            vector_stores(&f),
            2,
            "4x f64 StoreWide2 must emit 2x VecStore on {target:?}: {}",
            crate::dump::text(&f)
        );
        let fadds = f.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::VecBin { elem: VecElem::F64, op: VecBinOp::FAdd, .. }))
            .count();
        assert_eq!(fadds, 2, "4x f64 StoreWide2 must emit 2x VecBin(FAdd) on {target:?}");
    }

    // 2. `4x i64` (`2x V128`) `out[k] = (a[k] ^ mask) + b[k]` -> 1 unified `StoreWide2` tree sharing `VecSplat(mask)`!
    let (mut c, p) = Code::new(71, &[Ty::Ptr, Ty::Ptr, Ty::Ptr, Ty::I64]);
    let mut vals = Vec::new();
    for k in 0..4i32 {
        let a = c.load(Ty::I64, p[0], k * 8);
        let b = c.load(Ty::I64, p[1], k * 8);
        let x = c.def(Ty::I64, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Xor, lhs: a, rhs: p[3] });
        vals.push(c.def(Ty::I64, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Add, lhs: x, rhs: b }));
    }
    for (k, &v) in vals.iter().enumerate() {
        c.store(Ty::I64, p[2], k as i32 * 8, v);
    }
    let xor_add4_i64 = c.end();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let (f, n, _) = check(&xor_add4_i64, target, 1, 0..64);
        assert_eq!(n, 1, "4x i64 xor+add should form 1 unified StoreWide2 tree on {target:?}");
        assert_eq!(vector_stores(&f), 2, "4x i64 StoreWide2 must emit 2x VecStore on {target:?}");
        let splats = f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::VecSplat { .. })).count();
        assert_eq!(
            splats,
            1,
            "4x i64 StoreWide2 must share 1 single VecSplat on {target:?}: {}",
            crate::dump::text(&f)
        );
    }

    // 3. `2x u64` -> `1x V128` 16B load/store copy widening (`out[0] = src[0]; out[1] = src[1]`):
    let (mut c, p) = Code::new(72, &[Ty::Ptr, Ty::Ptr]);
    let a0 = c.load(Ty::I64, p[0], 0);
    let a1 = c.load(Ty::I64, p[0], 8);
    c.store(Ty::I64, p[1], 0, a0);
    c.store(Ty::I64, p[1], 8, a1);
    let copy16 = c.end();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let (f, n, _) = check(&copy16, target, 1, 0..64);
        assert_eq!(n, 1, "2x u64 16B copy should widen into 1x V128 on {target:?}");
        assert_eq!(vector_stores(&f), 1, "2x u64 copy must emit 1x VecStore on {target:?}: {}", crate::dump::text(&f));
    }

    // Live Apple Silicon MAP_JIT verification on ALL 3 (`add4_f64`, `xor_add4_i64`, `copy16`)!
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        use concorde_codegen::patch::sym_hash;
        let mut f1 = add4_f64.clone();
        assert_eq!(straight(&mut f1, OptTarget::Arm64Macos, 1, &mut |_, _, _, _| {}), 1);
        crate::gvn::dce(&mut f1);
        let mut f2 = copy16.clone();
        assert_eq!(straight(&mut f2, OptTarget::Arm64Macos, 1, &mut |_, _, _, _| {}), 1);
        crate::gvn::dce(&mut f2);
        let j = jit(vec![
            crate::emit_a64::compile_fn(&add4_f64).expect("add4_f64"),
            crate::emit_a64::compile_fn(&f1).expect("add4_f64_v"),
            crate::emit_a64::compile_fn(&copy16).expect("copy16"),
            crate::emit_a64::compile_fn(&f2).expect("copy16_v"),
        ]);
        let g_s: extern "C" fn(*const f64, *mut f64) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
        let g_v: extern "C" fn(*const f64, *mut f64) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
        let fin = [-1.5f64, 0.0, 42.25, 1e12];
        let (mut o0, mut o1) = ([0f64; 4], [0f64; 4]);
        g_s(fin.as_ptr(), o0.as_mut_ptr());
        g_v(fin.as_ptr(), o1.as_mut_ptr());
        assert_eq!(o0.map(f64::to_bits), o1.map(f64::to_bits), "live ARM64 MAP_JIT mismatch on 4x f64 StoreWide2!");

        let c_s: extern "C" fn(*const u64, *mut u64) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f2")).unwrap()) };
        let c_v: extern "C" fn(*const u64, *mut u64) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f3")).unwrap()) };
        let cin = [0xDEAD_BEEF_CAFE_BABEu64, 0x0123_4567_89AB_CDEF];
        let (mut co0, mut co1) = ([0u64; 2], [0u64; 2]);
        c_s(cin.as_ptr(), co0.as_mut_ptr());
        c_v(cin.as_ptr(), co1.as_mut_ptr());
        assert_eq!(co0, co1, "live ARM64 MAP_JIT mismatch on 2x u64 copy16!");
    }
}

#[test]
fn wave118_slp_ordered_float_dot_product_and_bit_exact_nan_order() {
    // 1. Out-of-order 4x f32 dot product `((a[2]*b[2] + a[0]*b[0]) + (a[3]*b[3] + a[1]*b[1]))`:
    //    must pack contiguous `2x VecLoad + 1x VecBin(FMul)` AND replay the EXACT original IEEE-754 FAdd tree!
    let (mut c, p) = Code::new(73, &[Ty::Ptr, Ty::Ptr, Ty::Ptr]);
    let mut pr = [Val::INVALID; 4];
    for k in [2usize, 0, 3, 1] {
        let a = c.load(Ty::F32, p[0], k as i32 * 4);
        let b = c.load(Ty::F32, p[1], k as i32 * 4);
        pr[k] = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: a, rhs: b });
    }
    let s0 = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FAdd, lhs: pr[2], rhs: pr[0] });
    let s1 = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FAdd, lhs: pr[3], rhs: pr[1] });
    let s = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FAdd, lhs: s0, rhs: s1 });
    c.store(Ty::F32, p[2], 0, s);
    let dot4_f32 = c.end();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let (f, n, _) = check(&dot4_f32, target, 1, 0..64);
        assert_eq!(n, 1, "dot4_f32 should vectorize via OrderedReduce on {target:?}");
        let fmuls = f.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::VecBin { elem: VecElem::F32, op: VecBinOp::FMul, .. }))
            .count();
        assert_eq!(fmuls, 1, "dot4_f32 must emit 1x VecBin(FMul) on {target:?}: {}", crate::dump::text(&f));
    }

    // 2. 4x f64 (`2x V128`) left-associated dot product `(((p0 + p1) + p2) + p3)`:
    let (mut c, p) = Code::new(74, &[Ty::Ptr, Ty::Ptr, Ty::Ptr]);
    let mut pr64 = [Val::INVALID; 4];
    for k in 0..4usize {
        let a = c.load(Ty::F64, p[0], k as i32 * 8);
        let b = c.load(Ty::F64, p[1], k as i32 * 8);
        pr64[k] = c.def(Ty::F64, |dst| Inst::FltBin { dst, ty: Ty::F64, op: FltBinOp::FMul, lhs: a, rhs: b });
    }
    let d01 = c.def(Ty::F64, |dst| Inst::FltBin { dst, ty: Ty::F64, op: FltBinOp::FAdd, lhs: pr64[0], rhs: pr64[1] });
    let d012 = c.def(Ty::F64, |dst| Inst::FltBin { dst, ty: Ty::F64, op: FltBinOp::FAdd, lhs: d01, rhs: pr64[2] });
    let d = c.def(Ty::F64, |dst| Inst::FltBin { dst, ty: Ty::F64, op: FltBinOp::FAdd, lhs: d012, rhs: pr64[3] });
    c.store(Ty::F64, p[2], 0, d);
    let dot4_f64 = c.end();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let (f, n, _) = check(&dot4_f64, target, 1, 0..64);
        assert_eq!(n, 1, "dot4_f64 should vectorize via 2x V128 OrderedReduce on {target:?}");
        let fmuls = f.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::VecBin { elem: VecElem::F64, op: VecBinOp::FMul, .. }))
            .count();
        assert_eq!(fmuls, 2, "dot4_f64 must emit 2x VecBin(FMul) on {target:?}: {}", crate::dump::text(&f));
    }

    // Live Apple Silicon MAP_JIT verification including non-associative cancellation, -0.0, and NaN!
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        use concorde_codegen::patch::sym_hash;
        let mut f1 = dot4_f32.clone();
        assert_eq!(straight(&mut f1, OptTarget::Arm64Macos, 1, &mut |_, _, _, _| {}), 1);
        crate::gvn::dce(&mut f1);
        let mut f2 = dot4_f64.clone();
        assert_eq!(straight(&mut f2, OptTarget::Arm64Macos, 1, &mut |_, _, _, _| {}), 1);
        crate::gvn::dce(&mut f2);
        let j = jit(vec![
            crate::emit_a64::compile_fn(&dot4_f32).expect("dot4_f32"),
            crate::emit_a64::compile_fn(&f1).expect("dot4_f32_v"),
            crate::emit_a64::compile_fn(&dot4_f64).expect("dot4_f64"),
            crate::emit_a64::compile_fn(&f2).expect("dot4_f64_v"),
        ]);
        let g32_s: extern "C" fn(*const f32, *const f32, *mut f32) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
        let g32_v: extern "C" fn(*const f32, *const f32, *mut f32) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
        // Non-associative cancellation: (1e30 + -1e30) + (1.0 + 1e-6) vs (1e30 + 1.0) + (-1e30 + 1e-6)!
        for (a, b) in [
            ([1.0f32, 1e-6, 1e30, -1e30], [1.0f32, 1.0, 1.0, 1.0]),
            ([-0.0f32, -0.0, -0.0, -0.0], [1.0, 1.0, 1.0, 1.0]),
            ([1.0f32, f32::NAN, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]),
        ] {
            let (mut o0, mut o1) = (0.0f32, 0.0f32);
            g32_s(a.as_ptr(), b.as_ptr(), &mut o0);
            g32_v(a.as_ptr(), b.as_ptr(), &mut o1);
            assert_eq!(o0.to_bits(), o1.to_bits(), "bit-exact IEEE-754 dot4_f32 mismatch on {a:?}!");
        }
        let g64_s: extern "C" fn(*const f64, *const f64, *mut f64) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f2")).unwrap()) };
        let g64_v: extern "C" fn(*const f64, *const f64, *mut f64) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f3")).unwrap()) };
        let (a64, b64) = ([1e16f64, 1.0, -1e16, 0.5], [1.0, 1.0, 1.0, 1.0]);
        let (mut d0, mut d1) = (0.0f64, 0.0f64);
        g64_s(a64.as_ptr(), b64.as_ptr(), &mut d0);
        g64_v(a64.as_ptr(), b64.as_ptr(), &mut d1);
        assert_eq!(d0.to_bits(), d1.to_bits(), "bit-exact IEEE-754 dot4_f64 mismatch!");
    }
}

#[test]
fn wave119_slp_horizontal_fmin_fmax_and_x64_float_clamp() {
    // 1. Out-of-order `4x f32` horizontal `FMax` of `a[k]*b[k]` (`Select(FCmp(Gt))` tree):
    let (mut c, p) = Code::new(75, &[Ty::Ptr, Ty::Ptr, Ty::Ptr]);
    let mut pr = [Val::INVALID; 4];
    for k in [3usize, 1, 2, 0] {
        let a = c.load(Ty::F32, p[0], k as i32 * 4);
        let b = c.load(Ty::F32, p[1], k as i32 * 4);
        pr[k] = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: a, rhs: b });
    }
    let gt0 = c.def(Ty::I8, |dst| Inst::FCmp { dst, ty: Ty::F32, op: FCmpOp::Gt, lhs: pr[3], rhs: pr[1] });
    let m0 = c.def(Ty::F32, |dst| Inst::Select { dst, ty: Ty::F32, cond: gt0, tval: pr[3], fval: pr[1] });
    let gt1 = c.def(Ty::I8, |dst| Inst::FCmp { dst, ty: Ty::F32, op: FCmpOp::Gt, lhs: pr[2], rhs: pr[0] });
    let m1 = c.def(Ty::F32, |dst| Inst::Select { dst, ty: Ty::F32, cond: gt1, tval: pr[2], fval: pr[0] });
    let gt2 = c.def(Ty::I8, |dst| Inst::FCmp { dst, ty: Ty::F32, op: FCmpOp::Gt, lhs: m0, rhs: m1 });
    let m = c.def(Ty::F32, |dst| Inst::Select { dst, ty: Ty::F32, cond: gt2, tval: m0, fval: m1 });
    c.store(Ty::F32, p[2], 0, m);
    let fmax4 = c.end();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let (f, n, _) = check(&fmax4, target, 1, 0..64);
        assert_eq!(n, 1, "4x f32 horizontal FMax should vectorize via OrderedReduce on {target:?}");
        let fmuls = f.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::VecBin { elem: VecElem::F32, op: VecBinOp::FMul, .. }))
            .count();
        assert_eq!(
            fmuls,
            1,
            "4x f32 horizontal FMax must emit 1x VecBin(FMul) on {target:?}: {}",
            crate::dump::text(&f)
        );
    }

    // 2. `4x f64` (`2x V128`) horizontal `FMin` of `a[k] + b[k]`:
    let (mut c, p) = Code::new(76, &[Ty::Ptr, Ty::Ptr, Ty::Ptr]);
    let mut sm = [Val::INVALID; 4];
    for k in 0..4usize {
        let a = c.load(Ty::F64, p[0], k as i32 * 8);
        let b = c.load(Ty::F64, p[1], k as i32 * 8);
        sm[k] = c.def(Ty::F64, |dst| Inst::FltBin { dst, ty: Ty::F64, op: FltBinOp::FAdd, lhs: a, rhs: b });
    }
    let c0 = c.def(Ty::I8, |dst| Inst::FCmp { dst, ty: Ty::F64, op: FCmpOp::Lt, lhs: sm[0], rhs: sm[1] });
    let r0 = c.def(Ty::F64, |dst| Inst::Select { dst, ty: Ty::F64, cond: c0, tval: sm[0], fval: sm[1] });
    let c1 = c.def(Ty::I8, |dst| Inst::FCmp { dst, ty: Ty::F64, op: FCmpOp::Lt, lhs: r0, rhs: sm[2] });
    let r1 = c.def(Ty::F64, |dst| Inst::Select { dst, ty: Ty::F64, cond: c1, tval: r0, fval: sm[2] });
    let c2 = c.def(Ty::I8, |dst| Inst::FCmp { dst, ty: Ty::F64, op: FCmpOp::Lt, lhs: r1, rhs: sm[3] });
    let r2 = c.def(Ty::F64, |dst| Inst::Select { dst, ty: Ty::F64, cond: c2, tval: r1, fval: sm[3] });
    c.store(Ty::F64, p[2], 0, r2);
    let fmin4_64 = c.end();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let (f, n, _) = check(&fmin4_64, target, 1, 0..64);
        assert_eq!(n, 1, "4x f64 horizontal FMin should vectorize on {target:?}");
        let fadds = f.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::VecBin { elem: VecElem::F64, op: VecBinOp::FAdd, .. }))
            .count();
        assert_eq!(
            fadds,
            2,
            "4x f64 horizontal FMin must emit 2x VecBin(FAdd) on {target:?}: {}",
            crate::dump::text(&f)
        );
    }

    // 3. `4x f32` straight-line `clamp(x, lo, hi)`: x86_64 emits `VecBin(FMax) + VecBin(FMin)` with ZERO `VecBsl`!
    let (mut c, p) = Code::new(77, &[Ty::Ptr, Ty::Ptr, Ty::F32, Ty::F32]);
    let (lo, hi) = (p[2], p[3]);
    let mut out_v = [Val::INVALID; 4];
    for k in 0..4usize {
        let x = c.load(Ty::F32, p[0], k as i32 * 4);
        let lt = c.def(Ty::I8, |dst| Inst::FCmp { dst, ty: Ty::F32, op: FCmpOp::Lt, lhs: x, rhs: lo });
        let y = c.def(Ty::F32, |dst| Inst::Select { dst, ty: Ty::F32, cond: lt, tval: lo, fval: x });
        let gt = c.def(Ty::I8, |dst| Inst::FCmp { dst, ty: Ty::F32, op: FCmpOp::Gt, lhs: y, rhs: hi });
        out_v[k] = c.def(Ty::F32, |dst| Inst::Select { dst, ty: Ty::F32, cond: gt, tval: hi, fval: y });
    }
    for (k, &v) in out_v.iter().enumerate() {
        c.store(Ty::F32, p[1], k as i32 * 4, v);
    }
    let clamp4_f32 = c.end();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let (f, n, _) = check(&clamp4_f32, target, 1, 0..64);
        assert_eq!(n, 1, "4x f32 clamp should vectorize on {target:?}");
        assert_eq!(vector_stores(&f), 1, "4x f32 clamp must emit 1x VecStore on {target:?}: {}", crate::dump::text(&f));
    }

    // Live Apple Silicon MAP_JIT verification including -0.0/+0.0 and NaN!
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        use concorde_codegen::patch::sym_hash;
        let mut f1 = fmax4.clone();
        assert_eq!(straight(&mut f1, OptTarget::Arm64Macos, 1, &mut |_, _, _, _| {}), 1);
        crate::gvn::dce(&mut f1);
        let mut f2 = fmin4_64.clone();
        assert_eq!(straight(&mut f2, OptTarget::Arm64Macos, 1, &mut |_, _, _, _| {}), 1);
        crate::gvn::dce(&mut f2);
        let j = jit(vec![
            crate::emit_a64::compile_fn(&fmax4).expect("fmax4"),
            crate::emit_a64::compile_fn(&f1).expect("fmax4_v"),
            crate::emit_a64::compile_fn(&fmin4_64).expect("fmin4_64"),
            crate::emit_a64::compile_fn(&f2).expect("fmin4_64_v"),
        ]);
        let g32_s: extern "C" fn(*const f32, *const f32, *mut f32) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
        let g32_v: extern "C" fn(*const f32, *const f32, *mut f32) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
        for (a, b) in [
            ([1.5f32, -0.0, 0.0, -3.5], [1.0, 1.0, 1.0, 1.0]),
            ([0.0f32, -0.0, -0.0, 0.0], [1.0, 1.0, 1.0, 1.0]),
            ([f32::NAN, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0]),
        ] {
            let (mut o0, mut o1) = (0.0f32, 0.0f32);
            g32_s(a.as_ptr(), b.as_ptr(), &mut o0);
            g32_v(a.as_ptr(), b.as_ptr(), &mut o1);
            assert_eq!(o0.to_bits(), o1.to_bits(), "bit-exact IEEE-754 fmax4 mismatch on {a:?}!");
        }
        let g64_s: extern "C" fn(*const f64, *const f64, *mut f64) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f2")).unwrap()) };
        let g64_v: extern "C" fn(*const f64, *const f64, *mut f64) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f3")).unwrap()) };
        let (a64, b64) = ([0.0f64, -0.0, 5.0, f64::NAN], [0.0, -0.0, 1.0, 1.0]);
        let (mut d0, mut d1) = (0.0f64, 0.0f64);
        g64_s(a64.as_ptr(), b64.as_ptr(), &mut d0);
        g64_v(a64.as_ptr(), b64.as_ptr(), &mut d1);
        assert_eq!(d0.to_bits(), d1.to_bits(), "bit-exact IEEE-754 fmin4_64 mismatch!");
    }
}

#[test]
fn wave125_ftlc_slp_partial_eq_ret_phi_tuple_and_wide8_live_jit() {
    // 1. `BoolCmpReduce`: out-of-order & swapped `#[derive(PartialEq)]` on `4x u32`:
    //    `(a[2] == b[2]) & (b[0] == a[0]) & (a[3] == b[3]) & (b[1] == a[1])`
    //    -> must emit `2x VecLoad + 1x VecBin(Xor) + 1x VecAnyTrue + 1x ICmpImm(Eq, 0)` on ALL 3 targets!
    let (mut c, p) = Code::new(76, &[Ty::Ptr, Ty::Ptr, Ty::Ptr]);
    let mut eqs = [Val::INVALID; 4];
    for (idx, &(k, swap)) in [(2i32, false), (0, true), (3, false), (1, true)].iter().enumerate() {
        let a = c.load(Ty::I32, p[0], k * 4);
        let b = c.load(Ty::I32, p[1], k * 4);
        let (lhs, rhs) = if swap { (b, a) } else { (a, b) };
        eqs[idx] = c.def(Ty::I8, |dst| Inst::ICmp { dst, ty: Ty::I32, op: ICmpOp::Eq, lhs, rhs });
    }
    let e01 = c.def(Ty::I8, |dst| Inst::IntBin { dst, ty: Ty::I8, op: IntBinOp::And, lhs: eqs[0], rhs: eqs[1] });
    let e23 = c.def(Ty::I8, |dst| Inst::IntBin { dst, ty: Ty::I8, op: IntBinOp::And, lhs: eqs[2], rhs: eqs[3] });
    let all_eq = c.def(Ty::I8, |dst| Inst::IntBin { dst, ty: Ty::I8, op: IntBinOp::And, lhs: e01, rhs: e23 });
    c.store(Ty::I8, p[2], 0, all_eq);
    let eq4_u32 = c.end();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let (f, n, _) = check(&eq4_u32, target, 1, 0..64);
        assert_eq!(n, 1, "4x u32 PartialEq must vectorize via BoolCmpReduce on {target:?}");
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecAnyTrue { .. }))
                && f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBin { op: VecBinOp::Xor, .. })),
            "4x u32 PartialEq must use Xor + VecAnyTrue on {target:?}:\n{}",
            crate::dump::text(&f)
        );
        assert!(
            !f.blocks[0].insts.iter().any(|i| matches!(i, Inst::ICmp { ty: Ty::I32, .. })),
            "4x u32 PartialEq must eliminate all scalar I32 ICmps on {target:?}:\n{}",
            crate::dump::text(&f)
        );
    }

    // 2. `BoolCmpReduce`: 32B (`2x V128`) `4x u64` `any(a != b)` + `4x u32` `is_all_zero` (zero-Xor!) + `4x f32` IEEE-754 `==`!
    let (mut c, p) = Code::new(77, &[Ty::Ptr, Ty::Ptr, Ty::Ptr]);
    let mut nes = [Val::INVALID; 4];
    for k in 0..4usize {
        let a = c.load(Ty::I64, p[0], k as i32 * 8);
        let b = c.load(Ty::I64, p[1], k as i32 * 8);
        nes[k] = c.def(Ty::I8, |dst| Inst::ICmp { dst, ty: Ty::I64, op: ICmpOp::Ne, lhs: a, rhs: b });
    }
    let o01 = c.def(Ty::I8, |dst| Inst::IntBin { dst, ty: Ty::I8, op: IntBinOp::Or, lhs: nes[0], rhs: nes[1] });
    let o23 = c.def(Ty::I8, |dst| Inst::IntBin { dst, ty: Ty::I8, op: IntBinOp::Or, lhs: nes[2], rhs: nes[3] });
    let any_ne = c.def(Ty::I8, |dst| Inst::IntBin { dst, ty: Ty::I8, op: IntBinOp::Or, lhs: o01, rhs: o23 });
    c.store(Ty::I8, p[2], 0, any_ne);
    let ne4_u64 = c.end();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let (f, n, _) = check(&ne4_u64, target, 1, 0..64);
        assert_eq!(n, 1, "32B 4x u64 any(a != b) must vectorize on {target:?}");
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecAnyTrue { .. })),
            "32B 4x u64 any(!=) must emit VecAnyTrue on {target:?}"
        );
    }

    let (mut c, p) = Code::new(78, &[Ty::Ptr, Ty::Ptr]);
    let mut zs = [Val::INVALID; 4];
    for k in 0..4usize {
        let a = c.load(Ty::I32, p[0], k as i32 * 4);
        zs[k] = c.def(Ty::I8, |dst| Inst::ICmpImm { dst, ty: Ty::I32, op: ICmpOp::Eq, lhs: a, imm: 0 });
    }
    let z01 = c.def(Ty::I8, |dst| Inst::IntBin { dst, ty: Ty::I8, op: IntBinOp::And, lhs: zs[0], rhs: zs[1] });
    let z23 = c.def(Ty::I8, |dst| Inst::IntBin { dst, ty: Ty::I8, op: IntBinOp::And, lhs: zs[2], rhs: zs[3] });
    let all_z = c.def(Ty::I8, |dst| Inst::IntBin { dst, ty: Ty::I8, op: IntBinOp::And, lhs: z01, rhs: z23 });
    c.store(Ty::I8, p[1], 0, all_z);
    let is_zero4 = c.end();
    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let (f, n, _) = check(&is_zero4, target, 1, 0..64);
        assert_eq!(n, 1, "4x u32 is_all_zero must vectorize on {target:?}");
        assert!(
            !f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBin { op: VecBinOp::Xor, .. })),
            "4x u32 is_all_zero must elide Xor-with-0 on {target:?}:\n{}",
            crate::dump::text(&f)
        );
    }

    let (mut c, p) = Code::new(79, &[Ty::Ptr, Ty::Ptr, Ty::Ptr]);
    let mut feqs = [Val::INVALID; 4];
    for k in 0..4usize {
        let a = c.load(Ty::F32, p[0], k as i32 * 4);
        let b = c.load(Ty::F32, p[1], k as i32 * 4);
        feqs[k] = c.def(Ty::I8, |dst| Inst::FCmp { dst, ty: Ty::F32, op: FCmpOp::Eq, lhs: a, rhs: b });
    }
    let f01 = c.def(Ty::I8, |dst| Inst::IntBin { dst, ty: Ty::I8, op: IntBinOp::And, lhs: feqs[0], rhs: feqs[1] });
    let f23 = c.def(Ty::I8, |dst| Inst::IntBin { dst, ty: Ty::I8, op: IntBinOp::And, lhs: feqs[2], rhs: feqs[3] });
    let fall = c.def(Ty::I8, |dst| Inst::IntBin { dst, ty: Ty::I8, op: IntBinOp::And, lhs: f01, rhs: f23 });
    c.store(Ty::I8, p[2], 0, fall);
    let eq4_f32 = c.end();
    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let (f, n, _) = check(&eq4_f32, target, 1, 0..64);
        assert_eq!(n, 1, "4x f32 PartialEq must vectorize via BoolCmpReduce on {target:?}");
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBin { elem: VecElem::F32, op: VecBinOp::CmEq, .. })),
            "4x f32 PartialEq must use CmEq for IEEE-754 NaN/-0.0 exactness on {target:?}"
        );
    }

    // 3. Zero-store multi-register `Ret` tuple SLP (`Shape::TupleOut`):
    //    `fn add_vec4_ret(a: &[f32; 4], b: &[f32; 4]) -> (f32, f32, f32, f32)` (0 stores!).
    let mut fret = SsaFn::new(80, "add_vec4_ret_w125".into());
    let b0 = fret.new_block();
    let pa = fret.new_val(Ty::Ptr);
    let pb = fret.new_val(Ty::Ptr);
    fret.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pa), (AbiReg::Gpr(1), Ty::Ptr, pb)];
    let mut insts = vec![
        Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
    ];
    let mut rets = Vec::new();
    for k in 0..4u8 {
        let la = fret.new_val(Ty::F32);
        let lb = fret.new_val(Ty::F32);
        let s = fret.new_val(Ty::F32);
        insts.push(Inst::Load { dst: la, ty: Ty::F32, ptr: pa, off: k as i32 * 4 });
        insts.push(Inst::Load { dst: lb, ty: Ty::F32, ptr: pb, off: k as i32 * 4 });
        insts.push(Inst::FltBin { dst: s, ty: Ty::F32, op: FltBinOp::FAdd, lhs: la, rhs: lb });
        rets.push((AbiReg::Fpr(k), Ty::F32, s));
    }
    fret.blocks[b0.index()].insts = insts;
    fret.blocks[b0.index()].term = Terminator::Ret(rets);
    fret.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let mut fv = fret.clone();
        assert_eq!(runs_of_stores(&mut fv, target), 1, "zero-store 4x f32 Ret tuple must SLP-vectorize on {target:?}");
        fv.verify().unwrap();
        assert!(
            fv.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBin { elem: VecElem::F32, op: VecBinOp::FAdd, .. })),
            "zero-store Ret tuple must emit VecBin(FAdd) on {target:?}:\n{}",
            crate::dump::text(&fv)
        );
        let mut da = [0u8; 16];
        let mut db = [0u8; 16];
        for k in 0..4 {
            da[k * 4..(k + 1) * 4].copy_from_slice(&(1.25f32 * (k as f32 + 1.0)).to_le_bytes());
            db[k * 4..(k + 1) * 4].copy_from_slice(&(-0.5f32 * (k as f32 + 2.0)).to_le_bytes());
        }
        let run_one = |f: &SsaFn| {
            use crate::vectorize::interp::{Mem, Region, run as interpret};
            let mut mem = Mem::new(vec![
                Region { base: 0x1000, data: da.to_vec(), writable: false },
                Region { base: 0x2000, data: db.to_vec(), writable: false },
            ]);
            interpret(f, &[0x1000, 0x2000], &mut mem, 10_000).unwrap().end
        };
        assert_eq!(run_one(&fret), run_one(&fv), "Ret tuple interpreter mismatch on {target:?}");
    }

    // 4. Widened 32B `StoreWide2` (`8x f32` = `2x V128`): `dst[0..8] = a[0..8] * k + b[0..8]`:
    //    must form ONE unified `StoreWide2` sharing 1 single `VecSplat(k)` across both 16B halves!
    let (mut c, p) = Code::new(81, &[Ty::Ptr, Ty::Ptr, Ty::Ptr, Ty::F32]);
    let mut vals = Vec::new();
    for k in 0..8i32 {
        let a = c.load(Ty::F32, p[0], k * 4);
        let b = c.load(Ty::F32, p[1], k * 4);
        let m = c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: a, rhs: p[3] });
        vals.push(c.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FAdd, lhs: m, rhs: b }));
    }
    for (k, &v) in vals.iter().enumerate() {
        c.store(Ty::F32, p[2], k as i32 * 4, v);
    }
    let saxpy8 = c.end();
    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos, OptTarget::X86_64Linux] {
        let (f, n, _) = check(&saxpy8, target, 1, 0..64);
        assert_eq!(n, 1, "8x f32 saxpy should form 1 unified StoreWide2 tree on {target:?}");
        assert_eq!(vector_stores(&f), 2, "8x f32 StoreWide2 must emit 2x VecStore on {target:?}");
        let splats = f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::VecSplat { .. })).count();
        assert_eq!(
            splats,
            1,
            "8x f32 StoreWide2 must share 1 single VecSplat on {target:?}:\n{}",
            crate::dump::text(&f)
        );
    }

    // 5. Loop-header `Phi` backedge tuple SLP (`Shape::TupleOut`): 4 sibling `f32` accumulators updated from memory
    //    inside a loop without any stores -> packs into `VecLoad + VecBin(FMul) + VecBin(FAdd)`!
    let mut fphi = SsaFn::new(82, "phi_tuple4_f32_w125".into());
    let pe0 = fphi.new_block();
    let phdr = fphi.new_block();
    let pexit = fphi.new_block();
    let base = fphi.new_val(Ty::Ptr);
    let n_it = fphi.new_val(Ty::I64);
    let z_i = fphi.new_val(Ty::I64);
    let z_f = fphi.new_val(Ty::F32);
    let s_k = fphi.new_val(Ty::F32);
    fphi.params =
        vec![(AbiReg::Gpr(0), Ty::Ptr, base), (AbiReg::Gpr(1), Ty::I64, n_it), (AbiReg::Fpr(0), Ty::F32, s_k)];
    fphi.blocks[pe0.index()].insts = vec![
        Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: n_it, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: s_k, ty: Ty::F32, reg: AbiReg::Fpr(0) },
        Inst::Const { dst: z_i, ty: Ty::I64, val: 0 },
        Inst::Const { dst: z_f, ty: Ty::F32, val: 0 },
    ];
    fphi.blocks[pe0.index()].term = Terminator::Jump(phdr);
    let iv = fphi.new_val(Ty::I64);
    let iv_n = fphi.new_val(Ty::I64);
    let mut acc = [Val::INVALID; 4];
    let mut acc_n = [Val::INVALID; 4];
    for k in 0..4 {
        acc[k] = fphi.new_val(Ty::F32);
        acc_n[k] = fphi.new_val(Ty::F32);
    }
    let mut phis = vec![crate::ir::Phi { dst: iv, ty: Ty::I64, args: vec![(pe0, z_i), (phdr, iv_n)] }];
    for k in 0..4 {
        phis.push(crate::ir::Phi { dst: acc[k], ty: Ty::F32, args: vec![(pe0, z_f), (phdr, acc_n[k])] });
    }
    fphi.blocks[phdr.index()].phis = phis;
    let mut linsts = Vec::new();
    for k in 0..4i32 {
        let a = fphi.new_val(Ty::F32);
        let b = fphi.new_val(Ty::F32);
        let m = fphi.new_val(Ty::F32);
        linsts.push(Inst::Load { dst: a, ty: Ty::F32, ptr: base, off: k * 4 });
        linsts.push(Inst::Load { dst: b, ty: Ty::F32, ptr: base, off: 16 + k * 4 });
        linsts.push(Inst::FltBin { dst: m, ty: Ty::F32, op: FltBinOp::FMul, lhs: a, rhs: s_k });
        linsts.push(Inst::FltBin { dst: acc_n[k as usize], ty: Ty::F32, op: FltBinOp::FAdd, lhs: m, rhs: b });
    }
    linsts.push(Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 });
    fphi.blocks[phdr.index()].insts = linsts;
    fphi.blocks[phdr.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv_n, rhs: n_it, then_bb: phdr, else_bb: pexit };
    fphi.blocks[pexit.index()].term =
        Terminator::Ret((0..4u8).map(|k| (AbiReg::Fpr(k), Ty::F32, acc_n[k as usize])).collect());
    fphi.verify().unwrap();
    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let mut fv = fphi.clone();
        assert!(runs_of_stores(&mut fv, target) >= 1, "4x f32 Phi backedge tuple must SLP-vectorize on {target:?}");
        fv.verify().unwrap();
        assert!(
            fv.blocks[phdr.index()]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::VecBin { elem: VecElem::F32, op: VecBinOp::FAdd, .. })),
            "4x f32 Phi backedge tuple must emit VecBin(FAdd) on {target:?}:\n{}",
            crate::dump::text(&fv)
        );
    }

    // Live Apple Silicon MAP_JIT verification across ALL Wave 125 shapes (incl. NaN / -0.0 / single-lane diffs)!
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        use concorde_codegen::patch::sym_hash;
        let mut v_eq4 = eq4_u32.clone();
        assert_eq!(runs_of_stores(&mut v_eq4, OptTarget::Arm64Macos), 1);
        let mut v_feq4 = eq4_f32.clone();
        assert_eq!(runs_of_stores(&mut v_feq4, OptTarget::Arm64Macos), 1);
        let mut v_sax8 = saxpy8.clone();
        assert_eq!(runs_of_stores(&mut v_sax8, OptTarget::Arm64Macos), 1);
        let j = jit(vec![
            crate::emit_a64::compile_fn(&eq4_u32).expect("eq4_u32"),
            crate::emit_a64::compile_fn(&v_eq4).expect("eq4_u32_v"),
            crate::emit_a64::compile_fn(&eq4_f32).expect("eq4_f32"),
            crate::emit_a64::compile_fn(&v_feq4).expect("eq4_f32_v"),
            crate::emit_a64::compile_fn(&saxpy8).expect("saxpy8"),
            crate::emit_a64::compile_fn(&v_sax8).expect("saxpy8_v"),
        ]);
        let u_s: extern "C" fn(*const u32, *const u32, *mut u8) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
        let u_v: extern "C" fn(*const u32, *const u32, *mut u8) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
        for (a, b, expect) in [
            ([1u32, 2, 3, 4], [1, 2, 3, 4], 1u8),
            ([1u32, 2, 3, 4], [1, 2, 3, 5], 0),
            ([1u32, 2, 3, 4], [9, 2, 3, 4], 0),
            ([0xFFFF_FFFF, 0, 0x8000_0000, 42], [0xFFFF_FFFF, 0, 0x8000_0000, 42], 1),
        ] {
            let (mut r0, mut r1) = (9u8, 9u8);
            u_s(a.as_ptr(), b.as_ptr(), &mut r0);
            u_v(a.as_ptr(), b.as_ptr(), &mut r1);
            assert_eq!((r0, r1), (expect, expect), "live JIT eq4_u32 mismatch on {a:?} vs {b:?}");
        }
        let f_s: extern "C" fn(*const f32, *const f32, *mut u8) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f2")).unwrap()) };
        let f_v: extern "C" fn(*const f32, *const f32, *mut u8) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f3")).unwrap()) };
        for (a, b, expect) in [
            ([1.0f32, -0.0, 3.5, -4.0], [1.0, 0.0, 3.5, -4.0], 1u8),
            ([1.0f32, f32::NAN, 3.5, -4.0], [1.0, f32::NAN, 3.5, -4.0], 0),
            ([1.0f32, 2.0, 3.5, -4.0], [1.0, 2.0, 3.5, -4.5], 0),
        ] {
            let (mut r0, mut r1) = (9u8, 9u8);
            f_s(a.as_ptr(), b.as_ptr(), &mut r0);
            f_v(a.as_ptr(), b.as_ptr(), &mut r1);
            assert_eq!((r0, r1), (expect, expect), "live JIT eq4_f32 mismatch on {a:?} vs {b:?}");
        }
        let s_s: extern "C" fn(*const f32, *const f32, *mut f32, f32) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f4")).unwrap()) };
        let s_v: extern "C" fn(*const f32, *const f32, *mut f32, f32) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f5")).unwrap()) };
        let xa = [1.0f32, -2.5, 3.25, 4.0, -5.5, 6.0, 7.75, -8.0];
        let xb = [0.5f32, 1.5, -2.0, 3.0, 4.5, -5.0, 6.25, 7.0];
        let (mut o0, mut o1) = ([0f32; 8], [0f32; 8]);
        s_s(xa.as_ptr(), xb.as_ptr(), o0.as_mut_ptr(), 2.25);
        s_v(xa.as_ptr(), xb.as_ptr(), o1.as_mut_ptr(), 2.25);
        assert_eq!(o0.map(f32::to_bits), o1.map(f32::to_bits), "live JIT 8x f32 StoreWide2 mismatch!");
    }
}

/// Wave 123: Packs `OP_SIMD64` (`VecExtract(I64, 0, VecBin(I8, CmEq, VecSplat(I64, _), needle_v))`) pairs +
/// `VecInsert(VecSplat(I64, lo), 1, hi)` (`Shape::VecPack`) into full 128-bit `V128` (`VecLoad` + `VecBin(CmEq)` +
/// `VecBin(Or)`), sinks cold-exit `VecExtract`s out of hot loops, and handles multi-use shared `VecSplat(I64)`s
/// (`memchr::One` / `memchr::Three` / `bstr` / `base64-simd` / `uuid-simd`) with live M5 `MAP_JIT` verification!
#[test]
fn wave123_slp_memchr_simd64_vecpack_and_cold_sink_live_jit() {
    use crate::ir::{AbiReg, Phi, VecBinOp, VecElem};

    // 1. `memchr::One` 64-byte loop: 4x16B `Load(I64)` -> `OP_SIMD64(CmEq)` -> `Or` -> `VecPack` -> `vpmaxq_u8` ->
    //    `BrICmpImm(Ne, 0, bb_match, bb_latch)`, with `bb_match` reading `eq0_lo | eq0_hi` (external uses in exit!).
    let build_memchr1 = || -> (SsaFn, BlockId, BlockId) {
        let mut f = SsaFn::new(0, "memchr1".into());
        let entry = f.new_block();
        let loop_bb = f.new_block();
        let latch_bb = f.new_block();
        let match_bb = f.new_block();
        let miss_bb = f.new_block();

        let p_in = f.new_val(Ty::Ptr);
        let end_in = f.new_val(Ty::Ptr);
        let needle_b = f.new_val(Ty::I8);
        let needle_v = f.new_val(Ty::V128);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p_in),
            (AbiReg::Gpr(1), Ty::Ptr, end_in),
            (AbiReg::Gpr(2), Ty::I8, needle_b),
        ];
        f.blocks[entry.index()].insts = vec![
            Inst::Param { dst: p_in, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: end_in, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: needle_b, ty: Ty::I8, reg: AbiReg::Gpr(2) },
            Inst::VecSplat { dst: needle_v, elem: VecElem::I8, src: needle_b },
        ];
        f.blocks[entry.index()].term = Terminator::Jump(loop_bb);

        let cur = f.new_val(Ty::Ptr);
        let next_cur = f.new_val(Ty::Ptr);
        f.blocks[loop_bb.index()].phis.push(Phi {
            dst: cur,
            ty: Ty::Ptr,
            args: vec![(entry, p_in), (latch_bb, next_cur)],
        });
        let mut insts = Vec::new();
        let mut eqs = [(Val::INVALID, Val::INVALID); 4];
        for c in 0..4usize {
            let off = (c * 16) as i32;
            let lo = f.new_val(Ty::I64);
            let hi = f.new_val(Ty::I64);
            let vlo = f.new_val(Ty::V128);
            let vhi = f.new_val(Ty::V128);
            let cmp_lo = f.new_val(Ty::V128);
            let cmp_hi = f.new_val(Ty::V128);
            let e_lo = f.new_val(Ty::I64);
            let e_hi = f.new_val(Ty::I64);
            insts.push(Inst::Load { dst: lo, ty: Ty::I64, ptr: cur, off });
            insts.push(Inst::Load { dst: hi, ty: Ty::I64, ptr: cur, off: off + 8 });
            insts.push(Inst::VecSplat { dst: vlo, elem: VecElem::I64, src: lo });
            insts.push(Inst::VecSplat { dst: vhi, elem: VecElem::I64, src: hi });
            insts.push(Inst::VecBin { dst: cmp_lo, elem: VecElem::I8, op: VecBinOp::CmEq, lhs: vlo, rhs: needle_v });
            insts.push(Inst::VecBin { dst: cmp_hi, elem: VecElem::I8, op: VecBinOp::CmEq, lhs: vhi, rhs: needle_v });
            insts.push(Inst::VecExtract { dst: e_lo, dst_ty: Ty::I64, elem: VecElem::I64, vec: cmp_lo, lane: 0 });
            insts.push(Inst::VecExtract { dst: e_hi, dst_ty: Ty::I64, elem: VecElem::I64, vec: cmp_hi, lane: 0 });
            eqs[c] = (e_lo, e_hi);
        }
        let or01_lo = f.new_val(Ty::I64);
        let or01_hi = f.new_val(Ty::I64);
        let or23_lo = f.new_val(Ty::I64);
        let or23_hi = f.new_val(Ty::I64);
        let or_lo = f.new_val(Ty::I64);
        let or_hi = f.new_val(Ty::I64);
        insts.push(Inst::IntBin { dst: or01_lo, ty: Ty::I64, op: IntBinOp::Or, lhs: eqs[0].0, rhs: eqs[1].0 });
        insts.push(Inst::IntBin { dst: or01_hi, ty: Ty::I64, op: IntBinOp::Or, lhs: eqs[0].1, rhs: eqs[1].1 });
        insts.push(Inst::IntBin { dst: or23_lo, ty: Ty::I64, op: IntBinOp::Or, lhs: eqs[2].0, rhs: eqs[3].0 });
        insts.push(Inst::IntBin { dst: or23_hi, ty: Ty::I64, op: IntBinOp::Or, lhs: eqs[2].1, rhs: eqs[3].1 });
        insts.push(Inst::IntBin { dst: or_lo, ty: Ty::I64, op: IntBinOp::Or, lhs: or01_lo, rhs: or23_lo });
        insts.push(Inst::IntBin { dst: or_hi, ty: Ty::I64, op: IntBinOp::Or, lhs: or01_hi, rhs: or23_hi });

        let vp0 = f.new_val(Ty::V128);
        let vp1 = f.new_val(Ty::V128);
        let ev = f.new_val(Ty::V128);
        let od = f.new_val(Ty::V128);
        let mx = f.new_val(Ty::V128);
        let nz = f.new_val(Ty::I64);
        insts.push(Inst::VecSplat { dst: vp0, elem: VecElem::I64, src: or_lo });
        insts.push(Inst::VecInsert { dst: vp1, elem: VecElem::I64, vec: vp0, lane: 1, val: or_hi });
        insts.push(Inst::VecBin { dst: ev, elem: VecElem::I8, op: VecBinOp::UnzipEven, lhs: vp1, rhs: vp1 });
        insts.push(Inst::VecBin { dst: od, elem: VecElem::I8, op: VecBinOp::UnzipOdd, lhs: vp1, rhs: vp1 });
        insts.push(Inst::VecBin { dst: mx, elem: VecElem::I8, op: VecBinOp::MaxU, lhs: ev, rhs: od });
        insts.push(Inst::VecExtract { dst: nz, dst_ty: Ty::I64, elem: VecElem::I64, vec: mx, lane: 0 });
        f.blocks[loop_bb.index()].insts = insts;
        f.blocks[loop_bb.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: nz,
            imm: 0,
            then_bb: match_bb,
            else_bb: latch_bb,
        };

        f.blocks[latch_bb.index()].insts =
            vec![Inst::IntBinImm { dst: next_cur, ty: Ty::Ptr, op: IntBinOp::Add, lhs: cur, imm: 64 }];
        f.blocks[latch_bb.index()].term = Terminator::BrICmp {
            ty: Ty::Ptr,
            op: ICmpOp::ULt,
            lhs: next_cur,
            rhs: end_in,
            then_bb: loop_bb,
            else_bb: miss_bb,
        };

        // Cold match block uses `eqs[0]` & `eqs[1]` externally (tests cold-exit `VecExtract` sinking!).
        let m0 = f.new_val(Ty::I64);
        let m1 = f.new_val(Ty::I64);
        let m_all = f.new_val(Ty::I64);
        let off_diff = f.new_val(Ty::I64);
        let p_i = f.new_val(Ty::I64);
        let c_i = f.new_val(Ty::I64);
        let tag = f.new_val(Ty::I64);
        let res = f.new_val(Ty::I64);
        f.blocks[match_bb.index()].insts = vec![
            Inst::IntBin { dst: m0, ty: Ty::I64, op: IntBinOp::Or, lhs: eqs[0].0, rhs: eqs[0].1 },
            Inst::IntBin { dst: m1, ty: Ty::I64, op: IntBinOp::Or, lhs: eqs[1].0, rhs: eqs[1].1 },
            Inst::IntBin { dst: m_all, ty: Ty::I64, op: IntBinOp::Xor, lhs: m0, rhs: m1 },
            Inst::Bitcast { dst: p_i, dst_ty: Ty::I64, src: p_in },
            Inst::Bitcast { dst: c_i, dst_ty: Ty::I64, src: cur },
            Inst::IntBin { dst: off_diff, ty: Ty::I64, op: IntBinOp::Sub, lhs: c_i, rhs: p_i },
            Inst::IntBinImm { dst: tag, ty: Ty::I64, op: IntBinOp::Add, lhs: off_diff, imm: 1 },
            Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Xor, lhs: tag, rhs: m_all },
        ];
        f.blocks[match_bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);

        let zero = f.new_val(Ty::I64);
        f.blocks[miss_bb.index()].insts = vec![Inst::Const { dst: zero, ty: Ty::I64, val: 0 }];
        f.blocks[miss_bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, zero)]);
        f.verify().unwrap();
        (f, loop_bb, match_bb)
    };

    let (mc1, loop_bb, match_bb) = build_memchr1();
    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let mut fv = mc1.clone();
        assert!(runs_of_stores(&mut fv, target) >= 1, "memchr1 must SLP-pack on {target:?}");
        fv.verify().unwrap();
        let l_insts = &fv.blocks[loop_bb.index()].insts;
        let vloads = l_insts.iter().filter(|i| matches!(i, Inst::VecLoad { .. })).count();
        let cmeqs =
            l_insts.iter().filter(|i| matches!(i, Inst::VecBin { elem: VecElem::I8, op: VecBinOp::CmEq, .. })).count();
        let splat64 = l_insts.iter().filter(|i| matches!(i, Inst::VecSplat { elem: VecElem::I64, .. })).count();
        let ins64 = l_insts.iter().filter(|i| matches!(i, Inst::VecInsert { elem: VecElem::I64, .. })).count();
        let exts_loop = l_insts.iter().filter(|i| matches!(i, Inst::VecExtract { .. })).count();
        let exts_match =
            fv.blocks[match_bb.index()].insts.iter().filter(|i| matches!(i, Inst::VecExtract { .. })).count();
        assert_eq!(vloads, 4, "expected 4 VecLoads in loop on {target:?}:\n{}", crate::dump::text(&fv));
        assert_eq!(cmeqs, 4, "expected 4 VecBin(CmEq) in loop on {target:?}:\n{}", crate::dump::text(&fv));
        assert_eq!(splat64, 0, "expected 0 VecSplat(I64) in loop on {target:?}:\n{}", crate::dump::text(&fv));
        assert_eq!(ins64, 0, "expected 0 VecInsert(I64) in loop on {target:?}:\n{}", crate::dump::text(&fv));
        assert_eq!(
            exts_loop,
            0,
            "vpmax exit test collapses to VecAnyTrue leaving 0 VecExtract in loop on {target:?}:\n{}",
            crate::dump::text(&fv)
        );
        assert!(
            l_insts.iter().any(|i| matches!(i, Inst::VecAnyTrue { .. })),
            "vpmax exit test must fold to VecAnyTrue on {target:?}:\n{}",
            crate::dump::text(&fv)
        );
        assert_eq!(
            exts_match,
            4,
            "4 cold-exit VecExtracts must sink to match_bb on {target:?}:\n{}",
            crate::dump::text(&fv)
        );
    }

    // 2. `memchr::Three` multi-use shared `VecSplat(I64)` + external-use soundness check on `load_lo`.
    let build_memchr3 = |extra_use_load_lo: bool| -> SsaFn {
        let mut f = SsaFn::new(0, "memchr3".into());
        let bb = f.new_block();
        let p = f.new_val(Ty::Ptr);
        let n1 = f.new_val(Ty::I8);
        let n2 = f.new_val(Ty::I8);
        let n3 = f.new_val(Ty::I8);
        let vn1 = f.new_val(Ty::V128);
        let vn2 = f.new_val(Ty::V128);
        let vn3 = f.new_val(Ty::V128);
        let lo = f.new_val(Ty::I64);
        let hi = f.new_val(Ty::I64);
        let vlo = f.new_val(Ty::V128);
        let vhi = f.new_val(Ty::V128);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p),
            (AbiReg::Gpr(1), Ty::I8, n1),
            (AbiReg::Gpr(2), Ty::I8, n2),
            (AbiReg::Gpr(3), Ty::I8, n3),
        ];
        let mut insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n1, ty: Ty::I8, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: n2, ty: Ty::I8, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: n3, ty: Ty::I8, reg: AbiReg::Gpr(3) },
            Inst::VecSplat { dst: vn1, elem: VecElem::I8, src: n1 },
            Inst::VecSplat { dst: vn2, elem: VecElem::I8, src: n2 },
            Inst::VecSplat { dst: vn3, elem: VecElem::I8, src: n3 },
            Inst::Load { dst: lo, ty: Ty::I64, ptr: p, off: 0 },
            Inst::Load { dst: hi, ty: Ty::I64, ptr: p, off: 8 },
            Inst::VecSplat { dst: vlo, elem: VecElem::I64, src: lo },
            Inst::VecSplat { dst: vhi, elem: VecElem::I64, src: hi },
        ];
        let mut res_lo = Val::INVALID;
        let mut res_hi = Val::INVALID;
        for vn in [vn1, vn2, vn3] {
            let cl = f.new_val(Ty::V128);
            let ch = f.new_val(Ty::V128);
            let el = f.new_val(Ty::I64);
            let eh = f.new_val(Ty::I64);
            insts.push(Inst::VecBin { dst: cl, elem: VecElem::I8, op: VecBinOp::CmEq, lhs: vlo, rhs: vn });
            insts.push(Inst::VecBin { dst: ch, elem: VecElem::I8, op: VecBinOp::CmEq, lhs: vhi, rhs: vn });
            insts.push(Inst::VecExtract { dst: el, dst_ty: Ty::I64, elem: VecElem::I64, vec: cl, lane: 0 });
            insts.push(Inst::VecExtract { dst: eh, dst_ty: Ty::I64, elem: VecElem::I64, vec: ch, lane: 0 });
            if res_lo == Val::INVALID {
                res_lo = el;
                res_hi = eh;
            } else {
                let nl = f.new_val(Ty::I64);
                let nh = f.new_val(Ty::I64);
                insts.push(Inst::IntBin { dst: nl, ty: Ty::I64, op: IntBinOp::Or, lhs: res_lo, rhs: el });
                insts.push(Inst::IntBin { dst: nh, ty: Ty::I64, op: IntBinOp::Or, lhs: res_hi, rhs: eh });
                res_lo = nl;
                res_hi = nh;
            }
        }
        let vp0 = f.new_val(Ty::V128);
        let vp1 = f.new_val(Ty::V128);
        let ev = f.new_val(Ty::V128);
        let od = f.new_val(Ty::V128);
        let mx = f.new_val(Ty::V128);
        let out = f.new_val(Ty::I64);
        insts.push(Inst::VecSplat { dst: vp0, elem: VecElem::I64, src: res_lo });
        insts.push(Inst::VecInsert { dst: vp1, elem: VecElem::I64, vec: vp0, lane: 1, val: res_hi });
        insts.push(Inst::VecBin { dst: ev, elem: VecElem::I8, op: VecBinOp::UnzipEven, lhs: vp1, rhs: vp1 });
        insts.push(Inst::VecBin { dst: od, elem: VecElem::I8, op: VecBinOp::UnzipOdd, lhs: vp1, rhs: vp1 });
        insts.push(Inst::VecBin { dst: mx, elem: VecElem::I8, op: VecBinOp::MaxU, lhs: ev, rhs: od });
        insts.push(Inst::VecExtract { dst: out, dst_ty: Ty::I64, elem: VecElem::I64, vec: mx, lane: 0 });
        let ret_v = if extra_use_load_lo {
            let x = f.new_val(Ty::I64);
            insts.push(Inst::IntBin { dst: x, ty: Ty::I64, op: IntBinOp::Xor, lhs: out, rhs: lo });
            x
        } else {
            out
        };
        f.blocks[bb.index()].insts = insts;
        f.blocks[bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret_v)]);
        f.verify().unwrap();
        f
    };

    let mc3_pure = build_memchr3(false);
    let mc3_ext = build_memchr3(true);
    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let mut fv = mc3_pure.clone();
        assert!(runs_of_stores(&mut fv, target) >= 1, "memchr3 must SLP-pack on {target:?}");
        fv.verify().unwrap();
        let bi = &fv.blocks[0].insts;
        assert_eq!(bi.iter().filter(|i| matches!(i, Inst::VecLoad { .. })).count(), 1);
        assert_eq!(
            bi.iter().filter(|i| matches!(i, Inst::VecBin { elem: VecElem::I8, op: VecBinOp::CmEq, .. })).count(),
            3
        );
        assert_eq!(bi.iter().filter(|i| matches!(i, Inst::VecSplat { elem: VecElem::I64, .. })).count(), 0);

        let mut fe = mc3_ext.clone();
        assert!(runs_of_stores(&mut fe, target) >= 1, "memchr3 with external load_lo must SLP-pack on {target:?}");
        fe.verify().unwrap();
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        use concorde_codegen::patch::sym_hash;
        let mut v_mc1 = mc1.clone();
        assert!(runs_of_stores(&mut v_mc1, OptTarget::Arm64Macos) >= 1);
        let mut v_mc3 = mc3_pure.clone();
        assert!(runs_of_stores(&mut v_mc3, OptTarget::Arm64Macos) >= 1);
        let mut v_mc3e = mc3_ext.clone();
        assert!(runs_of_stores(&mut v_mc3e, OptTarget::Arm64Macos) >= 1);

        let j = jit(vec![
            crate::emit_a64::compile_fn(&mc1).expect("mc1"),
            crate::emit_a64::compile_fn(&v_mc1).expect("mc1_v"),
            crate::emit_a64::compile_fn(&mc3_pure).expect("mc3"),
            crate::emit_a64::compile_fn(&v_mc3).expect("mc3_v"),
            crate::emit_a64::compile_fn(&mc3_ext).expect("mc3e"),
            crate::emit_a64::compile_fn(&v_mc3e).expect("mc3e_v"),
        ]);
        let f1_s: extern "C" fn(*const u8, *const u8, u8) -> u64 =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
        let f1_v: extern "C" fn(*const u8, *const u8, u8) -> u64 =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
        let mut hay = [b'a'; 256];
        assert_eq!(f1_s(hay.as_ptr(), unsafe { hay.as_ptr().add(256) }, b'Z'), 0);
        assert_eq!(f1_v(hay.as_ptr(), unsafe { hay.as_ptr().add(256) }, b'Z'), 0);
        for pos in [0usize, 1, 7, 8, 15, 16, 31, 47, 63, 64, 127, 199, 255] {
            hay[pos] = b'Z';
            let r_s = f1_s(hay.as_ptr(), unsafe { hay.as_ptr().add(256) }, b'Z');
            let r_v = f1_v(hay.as_ptr(), unsafe { hay.as_ptr().add(256) }, b'Z');
            assert_eq!(r_v, r_s, "live JIT memchr1 mismatch at pos={pos}");
            assert_ne!(r_v, 0, "must detect needle at pos={pos}");
            hay[pos] = b'a';
        }
        let f3_s: extern "C" fn(*const u8, u8, u8, u8) -> u64 =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f2")).unwrap()) };
        let f3_v: extern "C" fn(*const u8, u8, u8, u8) -> u64 =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f3")).unwrap()) };
        let f3e_s: extern "C" fn(*const u8, u8, u8, u8) -> u64 =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f4")).unwrap()) };
        let f3e_v: extern "C" fn(*const u8, u8, u8, u8) -> u64 =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f5")).unwrap()) };
        for sample in
            [[b'a'; 16], *b"01234567X9abcdef", *b"0123456789abcdeY", *b"Z123456789abcdef", *b"0123X56789aYcdeZ"]
        {
            assert_eq!(f3_v(sample.as_ptr(), b'X', b'Y', b'Z'), f3_s(sample.as_ptr(), b'X', b'Y', b'Z'));
            assert_eq!(f3e_v(sample.as_ptr(), b'X', b'Y', b'Z'), f3e_s(sample.as_ptr(), b'X', b'Y', b'Z'));
        }
    }
}

/// Wave 123: Split-body `glam` `Mat4 * Vec4` loop (with an inner `if` branch separating `hdr` from the latch!)
/// seeds its 4x`f32` loop-header `Phi` backedges via `tuple_out_seeds(loop_hdr)` AND hoists loop-invariant
/// `Mat4` column `Kind::Gather`s into the preheader (`0` per-iteration gather cost, live M5 `MAP_JIT` exact!).
#[test]
fn wave123_slp_glam_split_loop_preheader_gather_live_jit() {
    use crate::ir::{AbiReg, FltBinOp, Phi, VecBinOp, VecElem};

    let mut f = SsaFn::new(0, "glam_split_loop".into());
    let pre = f.new_block();
    let hdr = f.new_block();
    let branch_t = f.new_block();
    let latch = f.new_block();
    let exit = f.new_block();

    let mat = f.new_val(Ty::Ptr);
    let pts = f.new_val(Ty::Ptr);
    let n_it = f.new_val(Ty::I64);
    let out_p = f.new_val(Ty::Ptr);
    let z0 = f.new_val(Ty::I64);
    let fzero = f.new_val(Ty::F32);
    f.params = vec![
        (AbiReg::Gpr(0), Ty::Ptr, mat),
        (AbiReg::Gpr(1), Ty::Ptr, pts),
        (AbiReg::Gpr(2), Ty::I64, n_it),
        (AbiReg::Gpr(3), Ty::Ptr, out_p),
    ];
    let mut pre_insts = vec![
        Inst::Param { dst: mat, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: pts, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: n_it, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        Inst::Param { dst: out_p, ty: Ty::Ptr, reg: AbiReg::Gpr(3) },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        Inst::Const { dst: fzero, ty: Ty::F32, val: 0 },
    ];
    // 4x4 Mat4 loaded as 16 scalar f32s in the preheader (simulating LICM-hoisted Mat4 columns).
    let mut m = [[Val::INVALID; 4]; 4];
    for col in 0..4usize {
        for row in 0..4usize {
            let v = f.new_val(Ty::F32);
            pre_insts.push(Inst::Load { dst: v, ty: Ty::F32, ptr: mat, off: ((col * 4 + row) * 4) as i32 });
            m[col][row] = v;
        }
    }
    f.blocks[pre.index()].insts = pre_insts;
    f.blocks[pre.index()].term = Terminator::Jump(hdr);

    let iv = f.new_val(Ty::I64);
    let iv_next = f.new_val(Ty::I64);
    let mut acc = [Val::INVALID; 4];
    let mut acc_next = [Val::INVALID; 4];
    f.blocks[hdr.index()].phis.push(Phi { dst: iv, ty: Ty::I64, args: vec![(pre, z0), (latch, iv_next)] });
    for r in 0..4 {
        acc[r] = f.new_val(Ty::F32);
        acc_next[r] = f.new_val(Ty::F32);
        f.blocks[hdr.index()].phis.push(Phi {
            dst: acc[r],
            ty: Ty::F32,
            args: vec![(pre, fzero), (latch, acc_next[r])],
        });
    }
    let mut h_insts = Vec::new();
    let ptr_off = f.new_val(Ty::I64);
    let p_cur = f.new_val(Ty::Ptr);
    h_insts.push(Inst::IntBinImm { dst: ptr_off, ty: Ty::I64, op: IntBinOp::Shl, lhs: iv, imm: 4 });
    h_insts.push(Inst::IntBin { dst: p_cur, ty: Ty::Ptr, op: IntBinOp::Add, lhs: pts, rhs: ptr_off });
    let mut pv = [Val::INVALID; 4];
    for c in 0..4 {
        pv[c] = f.new_val(Ty::F32);
        h_insts.push(Inst::Load { dst: pv[c], ty: Ty::F32, ptr: p_cur, off: (c * 4) as i32 });
    }
    // `acc_next = acc + m.col0*p.x + m.col1*p.y + m.col2*p.z + m.col3*p.w`
    for r in 0..4 {
        let mut cur = acc[r];
        for c in 0..4 {
            let prod = f.new_val(Ty::F32);
            let sum = if c == 3 { acc_next[r] } else { f.new_val(Ty::F32) };
            h_insts.push(Inst::FltBin { dst: prod, ty: Ty::F32, op: FltBinOp::FMul, lhs: m[c][r], rhs: pv[c] });
            h_insts.push(Inst::FltBin { dst: sum, ty: Ty::F32, op: FltBinOp::FAdd, lhs: cur, rhs: prod });
            cur = sum;
        }
    }
    // Inner conditional branch splitting `hdr` from `latch` (like `Vec3A::normalize_or_zero()`!).
    let bit0 = f.new_val(Ty::I64);
    h_insts.push(Inst::IntBinImm { dst: bit0, ty: Ty::I64, op: IntBinOp::And, lhs: iv, imm: 1 });
    f.blocks[hdr.index()].insts = h_insts;
    f.blocks[hdr.index()].term =
        Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: bit0, imm: 0, then_bb: branch_t, else_bb: latch };

    f.blocks[branch_t.index()].term = Terminator::Jump(latch);
    f.blocks[latch.index()].insts =
        vec![Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
    f.blocks[latch.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv_next, rhs: n_it, then_bb: hdr, else_bb: exit };

    f.blocks[exit.index()].insts =
        (0..4).map(|r| Inst::Store { ty: Ty::F32, ptr: out_p, off: (r * 4) as i32, val: acc_next[r] }).collect();
    f.blocks[exit.index()].term = Terminator::Ret(vec![]);
    f.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let mut fv = f.clone();
        assert!(runs_of_stores(&mut fv, target) >= 1, "glam split loop must SLP-vectorize on {target:?}");
        fv.verify().unwrap();
        let hdr_fmuls = fv.blocks[hdr.index()]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::VecBin { elem: VecElem::F32, op: VecBinOp::FMul, .. }))
            .count();
        let hdr_fadds = fv.blocks[hdr.index()]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::VecBin { elem: VecElem::F32, op: VecBinOp::FAdd, .. }))
            .count();
        let pre_vloads = fv.blocks[pre.index()].insts.iter().filter(|i| matches!(i, Inst::VecLoad { .. })).count();
        let pre_inserts = fv.blocks[pre.index()]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::VecInsert { elem: VecElem::F32, .. }))
            .count();
        assert_eq!(
            hdr_fmuls,
            4,
            "expected 4 VecBin(FMul) in split-loop hdr on {target:?}:\n{}",
            crate::dump::text(&fv)
        );
        assert_eq!(
            hdr_fadds,
            4,
            "expected 4 VecBin(FAdd) in split-loop hdr on {target:?}:\n{}",
            crate::dump::text(&fv)
        );
        assert!(
            pre_vloads >= 4 || pre_inserts >= 12,
            "Mat4 column gathers/loads must hoist into preheader on {target:?}:\n{}",
            crate::dump::text(&fv)
        );
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        use concorde_codegen::patch::sym_hash;
        let mut fv = f.clone();
        assert!(runs_of_stores(&mut fv, OptTarget::Arm64Macos) >= 1);
        let j = jit(vec![
            crate::emit_a64::compile_fn(&f).expect("glam_s"),
            crate::emit_a64::compile_fn(&fv).expect("glam_v"),
        ]);
        let gs: extern "C" fn(*const f32, *const f32, u64, *mut f32) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
        let gv: extern "C" fn(*const f32, *const f32, u64, *mut f32) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
        let mat_data: [f32; 16] =
            [1.5, -0.25, 0.5, 0.0, 0.75, 2.0, -0.5, 0.0, -0.25, 0.5, 0.75, 0.0, 10.0, -5.0, 3.0, 1.0];
        let pts_data: Vec<f32> = (0..64).map(|i| (i as f32) * 0.25 - 4.0).collect();
        let (mut o0, mut o1) = ([0f32; 4], [0f32; 4]);
        gs(mat_data.as_ptr(), pts_data.as_ptr(), 16, o0.as_mut_ptr());
        gv(mat_data.as_ptr(), pts_data.as_ptr(), 16, o1.as_mut_ptr());
        assert_eq!(o0.map(f32::to_bits), o1.map(f32::to_bits), "live JIT glam split-loop mismatch!");
    }
}

/// Wave 124: Verifies (1) `glam_loop` bit-packed 2x`F32`-in-`I64` loop-header `Phi` backedge unwrapping
/// (`Or(ZExt(Bitcast(I32, f0)), Shl(ZExt(Bitcast(I32, f1)), 32))`) into 4x`F32` `TupleOut` SLP + preheader
/// Mat4 gather hoisting, AND (2) cross-block `VecPack` (`VecInsert(VecSplat(I64, VecExtract(0, v)), 1, VecExtract(1, v))`)
/// folding directly to `Copy(v)` with live M5 `MAP_JIT` bit-exact verification!
#[test]
fn wave124_slp_glam_packed_i64_f32_phis_and_cross_block_vecpack_live_jit() {
    use crate::ir::{AbiReg, Phi, VecBinOp, VecElem};

    // Part 1: Split-body `glam_loop` where `acc: Vec4` is carried as TWO `I64` phis (`acc_lo`, `acc_hi`),
    // unpacked via `Bitcast(F32, Trunc(I32, _))` / `LShr(_, 32)` and repacked via `Or(ZExt(Bitcast), Shl(32))`.
    let mut f = SsaFn::new(0, "glam_packed".into());
    let pre = f.new_block();
    let hdr = f.new_block();
    let branch_t = f.new_block();
    let latch = f.new_block();
    let exit = f.new_block();

    let mat_p = f.new_val(Ty::Ptr);
    let pts_p = f.new_val(Ty::Ptr);
    let n_it = f.new_val(Ty::I64);
    let out_p = f.new_val(Ty::Ptr);
    f.params = vec![
        (AbiReg::Gpr(0), Ty::Ptr, mat_p),
        (AbiReg::Gpr(1), Ty::Ptr, pts_p),
        (AbiReg::Gpr(2), Ty::I64, n_it),
        (AbiReg::Gpr(3), Ty::Ptr, out_p),
    ];
    let z64 = f.new_val(Ty::I64);
    let mut m = [[Val::INVALID; 4]; 4];
    let mut pre_insts = vec![
        Inst::Param { dst: mat_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: pts_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: n_it, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        Inst::Param { dst: out_p, ty: Ty::Ptr, reg: AbiReg::Gpr(3) },
        Inst::Const { dst: z64, ty: Ty::I64, val: 0 },
    ];
    for c in 0..4 {
        for r in 0..4 {
            let v = f.new_val(Ty::F32);
            m[c][r] = v;
            pre_insts.push(Inst::Load { dst: v, ty: Ty::F32, ptr: mat_p, off: ((c * 4 + r) * 4) as i32 });
        }
    }
    f.blocks[pre.index()].insts = pre_insts;
    f.blocks[pre.index()].term = Terminator::Jump(hdr);

    let iv = f.new_val(Ty::I64);
    let iv_next = f.new_val(Ty::I64);
    let acc_lo = f.new_val(Ty::I64);
    let acc_hi = f.new_val(Ty::I64);
    let pack_lo = f.new_val(Ty::I64);
    let pack_hi = f.new_val(Ty::I64);
    f.blocks[hdr.index()].phis = vec![
        Phi { dst: iv, ty: Ty::I64, args: vec![(pre, z64), (latch, iv_next)] },
        Phi { dst: acc_lo, ty: Ty::I64, args: vec![(pre, z64), (latch, pack_lo)] },
        Phi { dst: acc_hi, ty: Ty::I64, args: vec![(pre, z64), (latch, pack_hi)] },
    ];

    let mut h_insts = Vec::new();
    let off = f.new_val(Ty::I64);
    let p_cur = f.new_val(Ty::Ptr);
    h_insts.push(Inst::IntBinImm { dst: off, ty: Ty::I64, op: IntBinOp::Shl, lhs: iv, imm: 4 });
    h_insts.push(Inst::IntBin { dst: p_cur, ty: Ty::Ptr, op: IntBinOp::Add, lhs: pts_p, rhs: off });
    let pv: [Val; 4] = std::array::from_fn(|c| {
        let v = f.new_val(Ty::F32);
        h_insts.push(Inst::Load { dst: v, ty: Ty::F32, ptr: p_cur, off: (c * 4) as i32 });
        v
    });
    // Unpack 4 `f32` accumulators from `(acc_lo, acc_hi)`
    let mut unpack2 = |src: Val| -> (Val, Val) {
        let t0 = f.new_val(Ty::I32);
        let f0 = f.new_val(Ty::F32);
        let hi_sh = f.new_val(Ty::I64);
        let t1 = f.new_val(Ty::I32);
        let f1 = f.new_val(Ty::F32);
        h_insts.push(Inst::Trunc { dst: t0, src_ty: Ty::I64, dst_ty: Ty::I32, src });
        h_insts.push(Inst::Bitcast { dst: f0, dst_ty: Ty::F32, src: t0 });
        h_insts.push(Inst::IntBinImm { dst: hi_sh, ty: Ty::I64, op: IntBinOp::LShr, lhs: src, imm: 32 });
        h_insts.push(Inst::Trunc { dst: t1, src_ty: Ty::I64, dst_ty: Ty::I32, src: hi_sh });
        h_insts.push(Inst::Bitcast { dst: f1, dst_ty: Ty::F32, src: t1 });
        (f0, f1)
    };
    let (a0, a1) = unpack2(acc_lo);
    let (a2, a3) = unpack2(acc_hi);
    let acc = [a0, a1, a2, a3];
    let mut acc_next = [Val::INVALID; 4];
    for r in 0..4 {
        let mut cur = acc[r];
        for c in 0..4 {
            let prod = f.new_val(Ty::F32);
            let sum = f.new_val(Ty::F32);
            h_insts.push(Inst::FltBin { dst: prod, ty: Ty::F32, op: FltBinOp::FMul, lhs: m[c][r], rhs: pv[c] });
            h_insts.push(Inst::FltBin { dst: sum, ty: Ty::F32, op: FltBinOp::FAdd, lhs: cur, rhs: prod });
            cur = sum;
        }
        acc_next[r] = cur;
    }
    // Repack 4 `f32` results back into `I64` pairs `(pack_lo, pack_hi)`
    let mut pack2 = |f0: Val, f1: Val, dst: Val| {
        let b0 = f.new_val(Ty::I32);
        let z0 = f.new_val(Ty::I64);
        let b1 = f.new_val(Ty::I32);
        let z1 = f.new_val(Ty::I64);
        let s1 = f.new_val(Ty::I64);
        h_insts.push(Inst::Bitcast { dst: b0, dst_ty: Ty::I32, src: f0 });
        h_insts.push(Inst::ZExt { dst: z0, src_ty: Ty::I32, dst_ty: Ty::I64, src: b0 });
        h_insts.push(Inst::Bitcast { dst: b1, dst_ty: Ty::I32, src: f1 });
        h_insts.push(Inst::ZExt { dst: z1, src_ty: Ty::I32, dst_ty: Ty::I64, src: b1 });
        h_insts.push(Inst::IntBinImm { dst: s1, ty: Ty::I64, op: IntBinOp::Shl, lhs: z1, imm: 32 });
        h_insts.push(Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Or, lhs: z0, rhs: s1 });
    };
    pack2(acc_next[0], acc_next[1], pack_lo);
    pack2(acc_next[2], acc_next[3], pack_hi);
    let bit0 = f.new_val(Ty::I64);
    h_insts.push(Inst::IntBinImm { dst: bit0, ty: Ty::I64, op: IntBinOp::And, lhs: iv, imm: 1 });
    f.blocks[hdr.index()].insts = h_insts;
    f.blocks[hdr.index()].term =
        Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: bit0, imm: 0, then_bb: branch_t, else_bb: latch };
    f.blocks[branch_t.index()].term = Terminator::Jump(latch);
    f.blocks[latch.index()].insts =
        vec![Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
    f.blocks[latch.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv_next, rhs: n_it, then_bb: hdr, else_bb: exit };
    f.blocks[exit.index()].insts = vec![
        Inst::Store { ty: Ty::I64, ptr: out_p, off: 0, val: pack_lo },
        Inst::Store { ty: Ty::I64, ptr: out_p, off: 8, val: pack_hi },
    ];
    f.blocks[exit.index()].term = Terminator::Ret(vec![]);
    f.verify().unwrap();

    // Part 2: Cross-block `VecPack`: `v = VecLoad` + `lo/hi = VecExtract(0/1, v)` in `bb0`, repacked in `bb1`!
    let mut fp = SsaFn::new(1, "xblk_pack".into());
    let b0 = fp.new_block();
    let b1 = fp.new_block();
    let pin = fp.new_val(Ty::Ptr);
    let pout = fp.new_val(Ty::Ptr);
    let v_in = fp.new_val(Ty::V128);
    let elo = fp.new_val(Ty::I64);
    let ehi = fp.new_val(Ty::I64);
    fp.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pin), (AbiReg::Gpr(1), Ty::Ptr, pout)];
    fp.blocks[b0.index()].insts = vec![
        Inst::Param { dst: pin, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: pout, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::VecLoad { dst: v_in, ptr: pin, off: 0 },
        Inst::VecExtract { dst: elo, dst_ty: Ty::I64, elem: VecElem::I64, vec: v_in, lane: 0 },
        Inst::VecExtract { dst: ehi, dst_ty: Ty::I64, elem: VecElem::I64, vec: v_in, lane: 1 },
    ];
    fp.blocks[b0.index()].term = Terminator::Jump(b1);
    let sp = fp.new_val(Ty::V128);
    let ins = fp.new_val(Ty::V128);
    fp.blocks[b1.index()].insts = vec![
        Inst::VecSplat { dst: sp, elem: VecElem::I64, src: elo },
        Inst::VecInsert { dst: ins, elem: VecElem::I64, vec: sp, lane: 1, val: ehi },
        Inst::VecStore { ptr: pout, off: 0, val: ins },
    ];
    fp.blocks[b1.index()].term = Terminator::Ret(vec![]);
    fp.verify().unwrap();

    for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let mut fv = f.clone();
        assert!(runs_of_stores(&mut fv, target) >= 1, "glam packed I64 loop must SLP-vectorize on {target:?}");
        fv.verify().unwrap();
        let hdr_fmuls = fv.blocks[hdr.index()]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::VecBin { elem: VecElem::F32, op: VecBinOp::FMul, .. }))
            .count();
        let hdr_fadds = fv.blocks[hdr.index()]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::VecBin { elem: VecElem::F32, op: VecBinOp::FAdd, .. }))
            .count();
        assert_eq!(hdr_fmuls, 4, "expected 4 VecBin(FMul) in packed glam hdr on {target:?}");
        assert_eq!(hdr_fadds, 4, "expected 4 VecBin(FAdd) in packed glam hdr on {target:?}");

        let mut fpv = fp.clone();
        assert!(runs_of_stores(&mut fpv, target) >= 1, "cross-block VecPack must fold on {target:?}");
        fpv.verify().unwrap();
        assert!(
            !fpv.blocks[b1.index()].insts.iter().any(|i| matches!(i, Inst::VecSplat { .. } | Inst::VecInsert { .. })),
            "cross-block VecPack must eliminate VecSplat+VecInsert on {target:?}:\n{}",
            crate::dump::text(&fpv)
        );
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        use concorde_codegen::patch::sym_hash;
        let mut fv = f.clone();
        assert!(runs_of_stores(&mut fv, OptTarget::Arm64Macos) >= 1);
        let mut fpv = fp.clone();
        assert!(runs_of_stores(&mut fpv, OptTarget::Arm64Macos) >= 1);
        let j = jit(vec![
            crate::emit_a64::compile_fn(&f).expect("gs"),
            crate::emit_a64::compile_fn(&fv).expect("gv"),
            crate::emit_a64::compile_fn(&fpv).expect("xp"),
        ]);
        let gs: extern "C" fn(*const f32, *const f32, u64, *mut f32) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
        let gv: extern "C" fn(*const f32, *const f32, u64, *mut f32) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
        let xp: extern "C" fn(*const u8, *mut u8) = unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f2")).unwrap()) };
        let mat_data: [f32; 16] =
            [1.5, -0.25, 0.5, 0.0, 0.75, 2.0, -0.5, 0.0, -0.25, 0.5, 0.75, 0.0, 10.0, -5.0, 3.0, 1.0];
        let pts_data: Vec<f32> = (0..64).map(|i| (i as f32) * 0.25 - 4.0).collect();
        let (mut o0, mut o1) = ([0f32; 4], [0f32; 4]);
        gs(mat_data.as_ptr(), pts_data.as_ptr(), 16, o0.as_mut_ptr());
        gv(mat_data.as_ptr(), pts_data.as_ptr(), 16, o1.as_mut_ptr());
        assert_eq!(o0.map(f32::to_bits), o1.map(f32::to_bits), "live JIT glam packed I64 mismatch!");

        let src_b: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let mut dst_b = [0u8; 16];
        xp(src_b.as_ptr(), dst_b.as_mut_ptr());
        assert_eq!(dst_b, src_b, "live JIT cross-block VecPack mismatch!");
    }
}

/// Wave 125: Verifies O(N) `fold_vec_packs` eliminates (1) `VecInsert(VecSplat(Const), 1, Const)` -> `VecConst`,
/// (2) `VecInsert(VecSplat(VecExtract(0, VecSplat(I8, x))), 1, same)` -> `Copy(VecSplat(I8, x))`, and
/// (3) adjacent `Load(I64, p, 0) + Load(I64, p, 8)` -> `VecLoad` with live M5 `MAP_JIT` verification!
#[test]
fn wave125_fold_vec_packs_const_splat_and_load_live_jit() {
    use crate::ir::{AbiReg, VecBinOp, VecElem};

    let mut f = SsaFn::new(0, "fold_packs".into());
    let b0 = f.new_block();
    let pin = f.new_val(Ty::Ptr);
    let pout = f.new_val(Ty::Ptr);
    let needle = f.new_val(Ty::I8);
    f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pin), (AbiReg::Gpr(1), Ty::Ptr, pout), (AbiReg::Gpr(2), Ty::I8, needle)];
    let clo = f.new_val(Ty::I64);
    let chi = f.new_val(Ty::I64);
    let sp_c = f.new_val(Ty::V128);
    let vc = f.new_val(Ty::V128);
    let sp_n = f.new_val(Ty::V128);
    let ex_n = f.new_val(Ty::I64);
    let sp_n2 = f.new_val(Ty::V128);
    let vn = f.new_val(Ty::V128);
    let l0 = f.new_val(Ty::I64);
    let l1 = f.new_val(Ty::I64);
    let sp_l = f.new_val(Ty::V128);
    let vl = f.new_val(Ty::V128);
    let x1 = f.new_val(Ty::V128);
    let x2 = f.new_val(Ty::V128);
    f.blocks[b0.index()].insts = vec![
        Inst::Param { dst: pin, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: pout, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: needle, ty: Ty::I8, reg: AbiReg::Gpr(2) },
        Inst::Const { dst: clo, ty: Ty::I64, val: 0x0706_0504_0302_0100 },
        Inst::Const { dst: chi, ty: Ty::I64, val: 0x0F0E_0D0C_0B0A_0908 },
        Inst::VecSplat { dst: sp_c, elem: VecElem::I64, src: clo },
        Inst::VecInsert { dst: vc, elem: VecElem::I64, vec: sp_c, lane: 1, val: chi },
        Inst::VecSplat { dst: sp_n, elem: VecElem::I8, src: needle },
        Inst::VecExtract { dst: ex_n, dst_ty: Ty::I64, elem: VecElem::I64, vec: sp_n, lane: 0 },
        Inst::VecSplat { dst: sp_n2, elem: VecElem::I64, src: ex_n },
        Inst::VecInsert { dst: vn, elem: VecElem::I64, vec: sp_n2, lane: 1, val: ex_n },
        Inst::Load { dst: l0, ty: Ty::I64, ptr: pin, off: 0 },
        Inst::Load { dst: l1, ty: Ty::I64, ptr: pin, off: 8 },
        Inst::VecSplat { dst: sp_l, elem: VecElem::I64, src: l0 },
        Inst::VecInsert { dst: vl, elem: VecElem::I64, vec: sp_l, lane: 1, val: l1 },
        Inst::VecBin { dst: x1, elem: VecElem::I8, op: VecBinOp::Xor, lhs: vl, rhs: vc },
        Inst::VecBin { dst: x2, elem: VecElem::I8, op: VecBinOp::Add, lhs: x1, rhs: vn },
        Inst::VecStore { ptr: pout, off: 0, val: x2 },
    ];
    f.blocks[b0.index()].term = Terminator::Ret(vec![]);
    f.verify().unwrap();

    let mut fv = f.clone();
    assert!(runs_of_stores(&mut fv, OptTarget::Arm64Macos) >= 3);
    fv.verify().unwrap();
    let insts = &fv.blocks[b0.index()].insts;
    assert!(
        insts.iter().any(|i| matches!(i, Inst::VecConst { lo: 0x0706_0504_0302_0100, hi: 0x0F0E_0D0C_0B0A_0908, .. })),
        "must fold Const pair -> VecConst"
    );
    assert!(insts.iter().any(|i| matches!(i, Inst::VecLoad { .. })), "must fold adjacent Load(I64) -> VecLoad");
    assert!(
        !insts.iter().any(|i| matches!(i, Inst::VecInsert { .. } | Inst::VecExtract { .. } | Inst::Load { .. })),
        "must eliminate all VecInsert/VecExtract/Load(I64):\n{}",
        crate::dump::text(&fv)
    );

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        use concorde_codegen::patch::sym_hash;
        let j = jit(vec![crate::emit_a64::compile_fn(&f).unwrap(), crate::emit_a64::compile_fn(&fv).unwrap()]);
        let fs: extern "C" fn(*const u8, *mut u8, u8) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
        let fv_fn: extern "C" fn(*const u8, *mut u8, u8) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
        let inp: [u8; 16] = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160];
        let (mut o0, mut o1) = ([0u8; 16], [0u8; 16]);
        fs(inp.as_ptr(), o0.as_mut_ptr(), 7);
        fv_fn(inp.as_ptr(), o1.as_mut_ptr(), 7);
        assert_eq!(o0, o1, "live JIT fold_vec_packs mismatch!");
    }
}

#[test]
fn wave126_promote_vec_phis_uniform_shift_and_vec_store_live_jit() {
    // Models a `glam` + `base64-simd` + `encoding_rs` loop:
    // - Loop-carried paired `(Phi<I64>, Phi<I64>)` accumulator initialized to `(0, 0)` and updated by `VecBin(Add)`
    // - `VecBin(LShr, I32, v, VecConst(3, 3, 3, 3))` -> folds to 1-insn `VecUn(UShrImm(3))`
    // - Redundant `VecInsert(VecConst(0x8f..), 1, VecExtract(0, same))` -> folds to `Copy(VecConst)`
    // - Adjacent `Store(I64, out, 0, VecExtract(0, acc))` + `Store(I64, out, 8, VecExtract(1, acc))` -> `VecStore`!
    let mut f = SsaFn::new(0, "_f0".into());
    let b0 = f.new_block();
    let b1 = f.new_block();
    let b2 = f.new_block();
    let pin = f.new_val(Ty::Ptr);
    let pout = f.new_val(Ty::Ptr);
    let cnt = f.new_val(Ty::I64);
    f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pin), (AbiReg::Gpr(1), Ty::Ptr, pout), (AbiReg::Gpr(2), Ty::I64, cnt)];
    let z0 = f.new_val(Ty::I64);
    let z1 = f.new_val(Ty::I64);
    let zero_i = f.new_val(Ty::I64);
    let v_mask = f.new_val(Ty::V128);
    let v_sh3 = f.new_val(Ty::V128);
    f.blocks[b0.index()].insts = vec![
        Inst::Param { dst: pin, reg: AbiReg::Gpr(0), ty: Ty::Ptr },
        Inst::Param { dst: pout, reg: AbiReg::Gpr(1), ty: Ty::Ptr },
        Inst::Param { dst: cnt, reg: AbiReg::Gpr(2), ty: Ty::I64 },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        Inst::Const { dst: z1, ty: Ty::I64, val: 0 },
        Inst::Const { dst: zero_i, ty: Ty::I64, val: 0 },
        Inst::VecConst { dst: v_mask, lo: 0x8F8F_8F8F_8F8F_8F8F, hi: 0x8F8F_8F8F_8F8F_8F8F },
        Inst::VecConst { dst: v_sh3, lo: 0x0000_0003_0000_0003, hi: 0x0000_0003_0000_0003 },
    ];
    f.blocks[b0.index()].term = Terminator::Jump(b1);

    let i_phi = f.new_val(Ty::I64);
    let acc_lo = f.new_val(Ty::I64);
    let acc_hi = f.new_val(Ty::I64);
    let i_next = f.new_val(Ty::I64);
    let off_b = f.new_val(Ty::I64);
    let elem_p = f.new_val(Ty::Ptr);
    let vx = f.new_val(Ty::V128);
    let m_lo = f.new_val(Ty::I64);
    let m_dup = f.new_val(Ty::V128);
    let vx_m = f.new_val(Ty::V128);
    let vx_sh = f.new_val(Ty::V128);
    let sp_acc = f.new_val(Ty::V128);
    let v_acc = f.new_val(Ty::V128);
    let v_next = f.new_val(Ty::V128);
    let n_lo = f.new_val(Ty::I64);
    let n_hi = f.new_val(Ty::I64);
    f.blocks[b1.index()].phis = vec![
        crate::ir::Phi { dst: i_phi, ty: Ty::I64, args: vec![(b0, zero_i), (b1, i_next)] },
        crate::ir::Phi { dst: acc_lo, ty: Ty::I64, args: vec![(b0, z0), (b1, n_lo)] },
        crate::ir::Phi { dst: acc_hi, ty: Ty::I64, args: vec![(b0, z1), (b1, n_hi)] },
    ];
    f.blocks[b1.index()].insts = vec![
        Inst::IntBinImm { dst: off_b, ty: Ty::I64, op: IntBinOp::Shl, lhs: i_phi, imm: 4 },
        Inst::PtrIdx { dst: elem_p, base: pin, idx: off_b, scale: 0 },
        Inst::VecLoad { dst: vx, ptr: elem_p, off: 0 },
        Inst::VecExtract { dst: m_lo, dst_ty: Ty::I64, elem: VecElem::I64, vec: v_mask, lane: 0 },
        Inst::VecInsert { dst: m_dup, elem: VecElem::I64, vec: v_mask, lane: 1, val: m_lo },
        Inst::VecBin { dst: vx_m, elem: VecElem::I8, op: VecBinOp::And, lhs: vx, rhs: m_dup },
        Inst::VecBin { dst: vx_sh, elem: VecElem::I32, op: VecBinOp::LShr, lhs: vx_m, rhs: v_sh3 },
        Inst::VecSplat { dst: sp_acc, elem: VecElem::I64, src: acc_lo },
        Inst::VecInsert { dst: v_acc, elem: VecElem::I64, vec: sp_acc, lane: 1, val: acc_hi },
        Inst::VecBin { dst: v_next, elem: VecElem::I32, op: VecBinOp::Add, lhs: v_acc, rhs: vx_sh },
        Inst::VecExtract { dst: n_lo, dst_ty: Ty::I64, elem: VecElem::I64, vec: v_next, lane: 0 },
        Inst::VecExtract { dst: n_hi, dst_ty: Ty::I64, elem: VecElem::I64, vec: v_next, lane: 1 },
        Inst::IntBinImm { dst: i_next, ty: Ty::I64, op: IntBinOp::Add, lhs: i_phi, imm: 1 },
    ];
    f.blocks[b1.index()].term =
        Terminator::BrICmp { op: ICmpOp::ULt, ty: Ty::I64, lhs: i_next, rhs: cnt, then_bb: b1, else_bb: b2 };

    f.blocks[b2.index()].insts = vec![
        Inst::Store { ty: Ty::I64, ptr: pout, off: 0, val: n_lo },
        Inst::Store { ty: Ty::I64, ptr: pout, off: 8, val: n_hi },
    ];
    f.blocks[b2.index()].term = Terminator::Ret(vec![]);
    f.verify().unwrap();

    let mut fv = f.clone();
    assert!(runs_of_stores(&mut fv, OptTarget::Arm64Macos) >= 4);
    fv.verify().unwrap();
    assert!(fv.blocks[b1.index()].phis.iter().any(|p| p.ty == Ty::V128), "must promote (I64, I64) Phi -> Phi<V128>");
    assert!(
        fv.blocks[b1.index()]
            .insts
            .iter()
            .any(|i| matches!(i, Inst::VecUn { op: crate::ir::VecUnOp::UShrImm(3), elem: VecElem::I32, .. })),
        "must fold VecBin(LShr, VecConst(3)) -> VecUn(UShrImm(3)):\n{}",
        crate::dump::text(&fv)
    );
    assert!(
        !fv.blocks[b1.index()].insts.iter().any(|i| matches!(i, Inst::VecInsert { .. } | Inst::VecExtract { .. })),
        "loop body must have ZERO VecInsert/VecExtract GPR bounces:\n{}",
        crate::dump::text(&fv)
    );
    assert!(
        fv.blocks[b2.index()].insts.iter().any(|i| matches!(i, Inst::VecStore { .. })),
        "exit block must pack Store(0, Extract 0) + Store(8, Extract 1) -> VecStore:\n{}",
        crate::dump::text(&fv)
    );

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        use concorde_codegen::patch::sym_hash;
        let j = jit(vec![crate::emit_a64::compile_fn(&f).unwrap(), crate::emit_a64::compile_fn(&fv).unwrap()]);
        let f_orig: extern "C" fn(*const u32, *mut u32, u64) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
        let f_opt: extern "C" fn(*const u32, *mut u32, u64) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
        let inp: [u32; 16] = [
            0x1234_5678,
            0x9ABC_DEF0,
            0xFFFF_FFFF,
            0x0000_00FF,
            0x8080_8080,
            0x7F7F_7F7F,
            0xCAFE_BABE,
            0xDEAD_BEEF,
            0x1122_3344,
            0x5566_7788,
            0x99AA_BBCC,
            0xDDEE_FF00,
            0x0102_0304,
            0x0506_0708,
            0x090A_0B0C,
            0x0D0E_0F10,
        ];
        let (mut o0, mut o1) = ([0u32; 4], [0u32; 4]);
        f_orig(inp.as_ptr(), o0.as_mut_ptr(), 4);
        f_opt(inp.as_ptr(), o1.as_mut_ptr(), 4);
        assert_eq!(o0, o1, "live JIT wave126 promote_vec_phis + UShrImm + VecStore mismatch!");
    }
}

#[test]
fn wave127_glam_dup32_lane_splat_and_vconst_cse_live_jit() {
    // Models `glam` `Mat4 * Vec4` (`Vec4::xxxx()`/`yyyy()` scalar-repacked `dup.2d`) + duplicate `VecConst` CSE!
    let mut f = SsaFn::new(0, "_f0".into());
    let b0 = f.new_block();
    let pin = f.new_val(Ty::Ptr);
    let pcol = f.new_val(Ty::Ptr);
    let pout = f.new_val(Ty::Ptr);
    f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pin), (AbiReg::Gpr(1), Ty::Ptr, pcol), (AbiReg::Gpr(2), Ty::Ptr, pout)];
    let col0 = f.new_val(Ty::V128);
    let col1 = f.new_val(Ty::V128);
    let x0 = f.new_val(Ty::I64);
    let tr0 = f.new_val(Ty::I32);
    let zx0 = f.new_val(Ty::I64);
    let sh0 = f.new_val(Ty::I64);
    let pk0 = f.new_val(Ty::I64);
    let sp0 = f.new_val(Ty::V128);
    let hi_m = f.new_val(Ty::I64);
    let hi_s = f.new_val(Ty::I64);
    let pk1 = f.new_val(Ty::I64);
    let sp1 = f.new_val(Ty::V128);
    let m0 = f.new_val(Ty::V128);
    let m1 = f.new_val(Ty::V128);
    let sum = f.new_val(Ty::V128);
    let vc1 = f.new_val(Ty::V128);
    let vc2 = f.new_val(Ty::V128);
    let t1 = f.new_val(Ty::V128);
    let t2 = f.new_val(Ty::V128);
    f.blocks[b0.index()].insts = vec![
        Inst::Param { dst: pin, reg: AbiReg::Gpr(0), ty: Ty::Ptr },
        Inst::Param { dst: pcol, reg: AbiReg::Gpr(1), ty: Ty::Ptr },
        Inst::Param { dst: pout, reg: AbiReg::Gpr(2), ty: Ty::Ptr },
        Inst::VecLoad { dst: col0, ptr: pcol, off: 0 },
        Inst::VecLoad { dst: col1, ptr: pcol, off: 16 },
        Inst::Load { dst: x0, ty: Ty::I64, ptr: pin, off: 0 },
        Inst::Trunc { dst: tr0, dst_ty: Ty::I32, src_ty: Ty::I64, src: x0 },
        Inst::ZExt { dst: zx0, src_ty: Ty::I32, dst_ty: Ty::I64, src: tr0 },
        Inst::IntBinImm { dst: sh0, ty: Ty::I64, op: IntBinOp::Shl, lhs: x0, imm: 32 },
        Inst::IntBin { dst: pk0, ty: Ty::I64, op: IntBinOp::Or, lhs: zx0, rhs: sh0 },
        Inst::VecSplat { dst: sp0, elem: VecElem::I64, src: pk0 },
        Inst::IntBinImm { dst: hi_m, ty: Ty::I64, op: IntBinOp::And, lhs: x0, imm: 0xFFFF_FFFF_0000_0000 },
        Inst::IntBinImm { dst: hi_s, ty: Ty::I64, op: IntBinOp::LShr, lhs: x0, imm: 32 },
        Inst::IntBin { dst: pk1, ty: Ty::I64, op: IntBinOp::Or, lhs: hi_m, rhs: hi_s },
        Inst::VecSplat { dst: sp1, elem: VecElem::I64, src: pk1 },
        Inst::VecBin { dst: m0, elem: VecElem::F32, op: VecBinOp::FMul, lhs: col0, rhs: sp0 },
        Inst::VecBin { dst: m1, elem: VecElem::F32, op: VecBinOp::FMul, lhs: col1, rhs: sp1 },
        Inst::VecBin { dst: sum, elem: VecElem::F32, op: VecBinOp::FAdd, lhs: m0, rhs: m1 },
        Inst::VecConst { dst: vc1, lo: 0x3F80_0000_3F80_0000, hi: 0x4000_0000_3F80_0000 },
        Inst::VecConst { dst: vc2, lo: 0x3F80_0000_3F80_0000, hi: 0x4000_0000_3F80_0000 },
        Inst::VecBin { dst: t1, elem: VecElem::F32, op: VecBinOp::FAdd, lhs: sum, rhs: vc1 },
        Inst::VecBin { dst: t2, elem: VecElem::F32, op: VecBinOp::FAdd, lhs: t1, rhs: vc2 },
        Inst::VecStore { ptr: pout, off: 0, val: t2 },
    ];
    f.blocks[b0.index()].term = Terminator::Ret(vec![]);
    f.verify().unwrap();

    let mut fv = f.clone();
    fv.name = "_f1".into();
    assert!(runs_of_stores(&mut fv, OptTarget::Arm64Macos) >= 3);
    fv.verify().unwrap();
    let insts = &fv.blocks[b0.index()].insts;
    assert_eq!(
        insts.iter().filter(|i| matches!(i, Inst::VecSplat { elem: VecElem::F32, .. })).count(),
        2,
        "both dup32 lane broadcasts must fold to VecSplat(F32):\n{}",
        crate::dump::text(&fv)
    );
    assert_eq!(
        insts.iter().filter(|i| matches!(i, Inst::VecConst { .. })).count(),
        1,
        "duplicate VecConst must CSE to 1:\n{}",
        crate::dump::text(&fv)
    );

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        use concorde_codegen::patch::sym_hash;
        let j = jit(vec![crate::emit_a64::compile_fn(&f).unwrap(), crate::emit_a64::compile_fn(&fv).unwrap()]);
        let f_orig: extern "C" fn(*const f32, *const f32, *mut f32) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
        let f_opt: extern "C" fn(*const f32, *const f32, *mut f32) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
        let p = [2.5f32, -1.25f32, 0.0, 0.0];
        let cols = [1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
        let (mut o0, mut o1) = ([0f32; 4], [0f32; 4]);
        f_orig(p.as_ptr(), cols.as_ptr(), o0.as_mut_ptr());
        f_opt(p.as_ptr(), cols.as_ptr(), o1.as_mut_ptr());
        assert_eq!(o0.map(f32::to_bits), o1.map(f32::to_bits), "live JIT glam dup32 + vconst CSE mismatch!");
    }
}

#[test]
fn wave127_p0_memchr2_cross_block_vecsplat_and_vecextract_load_preservation_live_jit() {
    // Regression test for Wave 127 P0 `nucleo-matcher-0.3.1` (`memchr::Two::find_raw`) miscompile (#3651):
    // `bb0` loads `(v_lo, v_hi)`, splats `v_sp = VecSplat(I64, v_lo)`, builds `v_ins0 = VecInsert(v_sp, 1, v_hi)`,
    // AND ALSO extracts `ex = VecExtract(I64, v_ins0, 1)` (same-round forwarding hazard) while `bb1` ALSO reuses
    // `v_sp` and `v_hi` in `v_ins1 = VecInsert(v_sp, 1, v_hi)`!
    // `fold_vec_packs` MUST preserve `v_lo`, `v_hi`, and `v_sp` instead of clobbering `v_lo -> 0` / `v_sp -> [0,0]`!
    let mut f = SsaFn::new(0, "_f0".into());
    let b0 = f.new_block();
    let b1 = f.new_block();
    let b2 = f.new_block();
    let pin = f.new_val(Ty::Ptr);
    let flag = f.new_val(Ty::I64);
    let pout = f.new_val(Ty::Ptr);
    f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pin), (AbiReg::Gpr(1), Ty::I64, flag), (AbiReg::Gpr(2), Ty::Ptr, pout)];
    let v_lo = f.new_val(Ty::I64);
    let v_hi = f.new_val(Ty::I64);
    let v_sp = f.new_val(Ty::V128);
    let v_ins0 = f.new_val(Ty::V128);
    let ex_hi = f.new_val(Ty::I64);
    let zero = f.new_val(Ty::I64);
    let cond = f.new_val(Ty::I8);
    let v_ins1 = f.new_val(Ty::V128);
    f.blocks[b0.index()].insts = vec![
        Inst::Param { dst: pin, reg: AbiReg::Gpr(0), ty: Ty::Ptr },
        Inst::Param { dst: flag, reg: AbiReg::Gpr(1), ty: Ty::I64 },
        Inst::Param { dst: pout, reg: AbiReg::Gpr(2), ty: Ty::Ptr },
        Inst::Load { dst: v_lo, ty: Ty::I64, ptr: pin, off: 16 },
        Inst::Load { dst: v_hi, ty: Ty::I64, ptr: pin, off: 24 },
        Inst::VecSplat { dst: v_sp, elem: VecElem::I64, src: v_lo },
        Inst::VecInsert { dst: v_ins0, elem: VecElem::I64, vec: v_sp, lane: 1, val: v_hi },
        Inst::VecExtract { dst: ex_hi, dst_ty: Ty::I64, elem: VecElem::I64, vec: v_ins0, lane: 1 },
        Inst::Const { dst: zero, ty: Ty::I64, val: 0 },
        Inst::ICmp { dst: cond, ty: Ty::I64, op: ICmpOp::Ne, lhs: flag, rhs: zero },
    ];
    f.blocks[b0.index()].term = Terminator::BrIf { cond, then_bb: b1, else_bb: b2 };
    f.blocks[b1.index()].insts = vec![
        Inst::VecInsert { dst: v_ins1, elem: VecElem::I64, vec: v_sp, lane: 1, val: v_hi },
        Inst::VecStore { ptr: pout, off: 0, val: v_ins1 },
    ];
    f.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ex_hi)]);
    f.blocks[b2.index()].insts = vec![Inst::VecStore { ptr: pout, off: 0, val: v_ins0 }];
    f.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ex_hi)]);
    f.verify().unwrap();

    let mut fv = f.clone();
    fv.name = "_f1".into();
    assert!(runs_of_stores(&mut fv, OptTarget::Arm64Macos) >= 1);
    fv.verify().unwrap();
    // `v_sp` in bb0 MUST NOT have been clobbered to `VecConst { lo: 0, hi: 0 }`!
    assert!(
        !fv.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::VecConst { lo: 0, hi: 0, .. })),
        "P0 regression: fold_vec_packs clobbered cross-block live VecSplat to zero!\n{}",
        crate::dump::text(&fv)
    );

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        use concorde_codegen::patch::sym_hash;
        let j = jit(vec![crate::emit_a64::compile_fn(&f).unwrap(), crate::emit_a64::compile_fn(&fv).unwrap()]);
        let f_orig: extern "C" fn(*const u64, u64, *mut u64) -> u64 =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
        let f_opt: extern "C" fn(*const u64, u64, *mut u64) -> u64 =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
        let buf: [u64; 4] =
            [0x1111_1111_1111_1111, 0x2222_2222_2222_2222, 0x6464_6464_6464_6464, 0x6D6D_6D6D_6D6D_6D6D];
        for fl in [0u64, 1u64] {
            let (mut o0, mut o1) = ([0u64; 2], [0u64; 2]);
            let r0 = f_orig(buf.as_ptr(), fl, o0.as_mut_ptr());
            let r1 = f_opt(buf.as_ptr(), fl, o1.as_mut_ptr());
            assert_eq!(o0, o1, "flag={fl}: live JIT cross-block VecSplat output corrupted!");
            assert_eq!(r0, r1, "flag={fl}: live JIT same-round VecExtract return corrupted!");
            assert_eq!(o1, [buf[2], buf[3]], "flag={fl}: expected exact needle pair!");
            assert_eq!(r1, buf[3], "flag={fl}: expected exact hi lane!");
        }
    }
}

#[test]
fn wave128_slp_never_hoists_past_unwinding_call_in_preheader() {
    // Regression test for #3677 / #3691: preheader `b0` ends with an unwinding `Call(lpad: Some(lpad_bb))`,
    // followed by a loop `b1` containing a 4xI32 constant-store SLP run (`b1` wants to hoist `VecConst` into `pre`).
    // `before_loops` MUST reject `b0` so `SsaFn::verify` never sees an instruction after an unwinding call!
    use crate::ir::{CallInfo, CallTarget};
    let mut f = SsaFn::new(0, "unwind_preheader_slp".into());
    let (b0, b1, b2, lpad) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
    let p = f.new_val(Ty::Ptr);
    let n = f.new_val(Ty::I64);
    let iv = f.new_val(Ty::I64);
    let iv_n = f.new_val(Ty::I64);
    let z = f.new_val(Ty::I64);
    let c0 = f.new_val(Ty::I32);
    let c1 = f.new_val(Ty::I32);
    let c2 = f.new_val(Ty::I32);
    let c3 = f.new_val(Ty::I32);
    let call_ret = f.new_val(Ty::I64);
    f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I64, n)];
    f.blocks[b0.index()].insts = vec![
        Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Const { dst: z, ty: Ty::I64, val: 0 },
        Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(99),
            args: vec![],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, call_ret)],
            lpad: Some(lpad),
            lpad_catch: false,
        })),
    ];
    f.blocks[b0.index()].term = Terminator::Jump(b1);
    f.blocks[b1.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z), (b1, iv_n)] }];
    let bp = f.new_val(Ty::Ptr);
    f.blocks[b1.index()].insts = vec![
        Inst::PtrIdx { dst: bp, base: p, idx: iv, scale: 4 },
        Inst::Const { dst: c0, ty: Ty::I32, val: 1 },
        Inst::Const { dst: c1, ty: Ty::I32, val: 2 },
        Inst::Const { dst: c2, ty: Ty::I32, val: 3 },
        Inst::Const { dst: c3, ty: Ty::I32, val: 4 },
        Inst::Store { ty: Ty::I32, ptr: bp, off: 0, val: c0 },
        Inst::Store { ty: Ty::I32, ptr: bp, off: 4, val: c1 },
        Inst::Store { ty: Ty::I32, ptr: bp, off: 8, val: c2 },
        Inst::Store { ty: Ty::I32, ptr: bp, off: 12, val: c3 },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    f.blocks[b1.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv_n, rhs: n, then_bb: b1, else_bb: b2 };
    f.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, call_ret)]);
    f.blocks[lpad.index()].is_cold = true;
    f.blocks[lpad.index()].term = Terminator::Trap;
    f.verify().unwrap();

    let _ = runs_of_stores(&mut f, OptTarget::Arm64Macos);
    f.verify().unwrap();
    assert!(
        matches!(f.blocks[b0.index()].insts.last(), Some(Inst::Call(ci)) if ci.lpad.is_some()),
        "unwinding Call must remain the last instruction in b0!"
    );
}

#[test]
fn wave128_glam_vecinsert_dup32_and_bitcast_f32_extract_live_jit() {
    // Models `glam`'s exact `Vec4::xxxx()`/`yyyy()` IR (`VecInsert(VecSplat(I64, pk), 1, pk)`) +
    // `t.x`/`t.y` scalar extraction (`Bitcast(F32, Trunc(I32, VecExtract(I64, v, 0) | LShr(..., 32)))`):
    // Round 0 must fold `VecInsert -> Copy(v_sp)` BEFORE Round 1 folds `VecSplat(I64, dup32) -> VecSplat(F32)`,
    // leaving ZERO `VecInsert` and ZERO `Bitcast(F32)`!
    let mut f = SsaFn::new(0, "_f0".into());
    let b0 = f.new_block();
    let pin = f.new_val(Ty::Ptr);
    let pcol = f.new_val(Ty::Ptr);
    let pout = f.new_val(Ty::Ptr);
    f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pin), (AbiReg::Gpr(1), Ty::Ptr, pcol), (AbiReg::Gpr(2), Ty::Ptr, pout)];
    let col0 = f.new_val(Ty::V128);
    let x0 = f.new_val(Ty::I64);
    let tr0 = f.new_val(Ty::I32);
    let zx0 = f.new_val(Ty::I64);
    let sh0 = f.new_val(Ty::I64);
    let pk0 = f.new_val(Ty::I64);
    let sp0 = f.new_val(Ty::V128);
    let ins0 = f.new_val(Ty::V128);
    let prod = f.new_val(Ty::V128);
    let ex0 = f.new_val(Ty::I64);
    let lo_t = f.new_val(Ty::I32);
    let lo_f = f.new_val(Ty::F32);
    let hi_s = f.new_val(Ty::I64);
    let hi_t = f.new_val(Ty::I32);
    let hi_f = f.new_val(Ty::F32);
    let sum_f = f.new_val(Ty::F32);
    f.blocks[b0.index()].insts = vec![
        Inst::Param { dst: pin, reg: AbiReg::Gpr(0), ty: Ty::Ptr },
        Inst::Param { dst: pcol, reg: AbiReg::Gpr(1), ty: Ty::Ptr },
        Inst::Param { dst: pout, reg: AbiReg::Gpr(2), ty: Ty::Ptr },
        Inst::VecLoad { dst: col0, ptr: pcol, off: 0 },
        Inst::Load { dst: x0, ty: Ty::I64, ptr: pin, off: 0 },
        Inst::Trunc { dst: tr0, dst_ty: Ty::I32, src_ty: Ty::I64, src: x0 },
        Inst::ZExt { dst: zx0, src_ty: Ty::I32, dst_ty: Ty::I64, src: tr0 },
        Inst::IntBinImm { dst: sh0, ty: Ty::I64, op: IntBinOp::Shl, lhs: x0, imm: 32 },
        Inst::IntBin { dst: pk0, ty: Ty::I64, op: IntBinOp::Or, lhs: zx0, rhs: sh0 },
        Inst::VecSplat { dst: sp0, elem: VecElem::I64, src: pk0 },
        Inst::VecInsert { dst: ins0, elem: VecElem::I64, vec: sp0, lane: 1, val: pk0 },
        Inst::VecBin { dst: prod, elem: VecElem::F32, op: VecBinOp::FMul, lhs: col0, rhs: ins0 },
        Inst::VecStore { ptr: pout, off: 0, val: prod },
        Inst::VecExtract { dst: ex0, dst_ty: Ty::I64, elem: VecElem::I64, vec: prod, lane: 0 },
        Inst::Trunc { dst: lo_t, dst_ty: Ty::I32, src_ty: Ty::I64, src: ex0 },
        Inst::Bitcast { dst: lo_f, dst_ty: Ty::F32, src: lo_t },
        Inst::IntBinImm { dst: hi_s, ty: Ty::I64, op: IntBinOp::LShr, lhs: ex0, imm: 32 },
        Inst::Trunc { dst: hi_t, dst_ty: Ty::I32, src_ty: Ty::I64, src: hi_s },
        Inst::Bitcast { dst: hi_f, dst_ty: Ty::F32, src: hi_t },
        Inst::FltBin { dst: sum_f, ty: Ty::F32, op: FltBinOp::FAdd, lhs: lo_f, rhs: hi_f },
    ];
    f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Fpr(0), Ty::F32, sum_f)]);
    f.verify().unwrap();

    let mut fv = f.clone();
    fv.name = "_f1".into();
    assert!(runs_of_stores(&mut fv, OptTarget::Arm64Macos) >= 3);
    fv.verify().unwrap();
    let insts = &fv.blocks[b0.index()].insts;
    assert!(
        !insts.iter().any(|i| matches!(i, Inst::VecInsert { .. })),
        "redundant VecInsert on dup32 must be eliminated:\n{}",
        crate::dump::text(&fv)
    );
    assert!(
        !insts.iter().any(|i| matches!(i, Inst::Bitcast { dst_ty: Ty::F32, .. })),
        "Bitcast(F32, Trunc(VecExtract)) must fold to VecExtract(F32):\n{}",
        crate::dump::text(&fv)
    );
    assert!(
        insts.iter().any(|i| matches!(i, Inst::VecSplat { elem: VecElem::F32, .. })),
        "dup32 must fold to VecSplat(F32):\n{}",
        crate::dump::text(&fv)
    );

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        use concorde_codegen::patch::sym_hash;
        let j = jit(vec![crate::emit_a64::compile_fn(&f).unwrap(), crate::emit_a64::compile_fn(&fv).unwrap()]);
        let f0: extern "C" fn(*const f32, *const f32, *mut f32) -> f32 =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
        let f1: extern "C" fn(*const f32, *const f32, *mut f32) -> f32 =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
        let inp = [3.5f32, -2.0, 0.0, 0.0];
        let col = [1.5f32, 2.25, -4.0, 8.0];
        let (mut o0, mut o1) = ([0f32; 4], [0f32; 4]);
        let r0 = f0(inp.as_ptr(), col.as_ptr(), o0.as_mut_ptr());
        let r1 = f1(inp.as_ptr(), col.as_ptr(), o1.as_mut_ptr());
        assert_eq!(o0.map(f32::to_bits), o1.map(f32::to_bits));
        assert_eq!(r0.to_bits(), r1.to_bits());
    }
}

/// Wave 129: `glam` `Vec3A::from(t.truncate())` (`[t.0, t.1, t.2, t.2]` dup32 half-pack), per-block pure `V128` CSE
/// (`uuid-simd` duplicate `VecBin`/`VecTbl` + `glam` duplicate `VecExtract`), and loop-exit paired `(Phi<I64>, Phi<I64>)`
/// promotion to `Phi<V128>` (eliminating in-loop `mov.d` GPR bounces!).
#[test]
fn wave129_vec3a_truncate_pack_pure_vec_cse_and_exit_phi_live_jit() {
    use crate::ir::AbiReg;

    // 1. `Vec3A::from(t.truncate())` + duplicate `VecBin(And)` + `VecTbl` CSE!
    let mut f = SsaFn::new(0, "_f0".into());
    let b0 = f.new_block();
    let (pt, pl, po) = (f.new_val(Ty::Ptr), f.new_val(Ty::Ptr), f.new_val(Ty::Ptr));
    f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pt), (AbiReg::Gpr(1), Ty::Ptr, pl), (AbiReg::Gpr(2), Ty::Ptr, po)];
    let (vt, vlut, ex0, ex1, tr1, zx1, sh1, dupz, sp, trunc_v) = (
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::I64),
        f.new_val(Ty::I64),
        f.new_val(Ty::I32),
        f.new_val(Ty::I64),
        f.new_val(Ty::I64),
        f.new_val(Ty::I64),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
    );
    let (k0f_a, k0f_b, m_a, m_b, t_a, t_b, sum) = (
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
    );
    f.blocks[b0.index()].insts = vec![
        Inst::Param { dst: pt, reg: AbiReg::Gpr(0), ty: Ty::Ptr },
        Inst::Param { dst: pl, reg: AbiReg::Gpr(1), ty: Ty::Ptr },
        Inst::Param { dst: po, reg: AbiReg::Gpr(2), ty: Ty::Ptr },
        Inst::VecLoad { dst: vt, ptr: pt, off: 0 },
        Inst::VecLoad { dst: vlut, ptr: pl, off: 0 },
        Inst::VecExtract { dst: ex0, dst_ty: Ty::I64, elem: VecElem::I64, vec: vt, lane: 0 },
        Inst::VecExtract { dst: ex1, dst_ty: Ty::I64, elem: VecElem::I64, vec: vt, lane: 1 },
        Inst::Trunc { dst: tr1, dst_ty: Ty::I32, src_ty: Ty::I64, src: ex1 },
        Inst::ZExt { dst: zx1, src_ty: Ty::I32, dst_ty: Ty::I64, src: tr1 },
        Inst::IntBinImm { dst: sh1, ty: Ty::I64, op: IntBinOp::Shl, lhs: ex1, imm: 32 },
        Inst::IntBin { dst: dupz, ty: Ty::I64, op: IntBinOp::Or, lhs: zx1, rhs: sh1 },
        Inst::VecSplat { dst: sp, elem: VecElem::I64, src: ex0 },
        Inst::VecInsert { dst: trunc_v, elem: VecElem::I64, vec: sp, lane: 1, val: dupz },
        Inst::VecStore { ptr: po, off: 0, val: trunc_v },
        // Duplicate `And` + `VecTbl` chain (identical after `VecConst` CSE):
        Inst::VecConst { dst: k0f_a, lo: 0x0F0F_0F0F_0F0F_0F0F, hi: 0x0F0F_0F0F_0F0F_0F0F },
        Inst::VecBin { dst: m_a, elem: VecElem::I8, op: VecBinOp::And, lhs: trunc_v, rhs: k0f_a },
        Inst::VecTbl { dst: t_a, table: vlut, idx: m_a },
        Inst::VecConst { dst: k0f_b, lo: 0x0F0F_0F0F_0F0F_0F0F, hi: 0x0F0F_0F0F_0F0F_0F0F },
        Inst::VecBin { dst: m_b, elem: VecElem::I8, op: VecBinOp::And, lhs: k0f_b, rhs: trunc_v },
        Inst::VecTbl { dst: t_b, table: vlut, idx: m_b },
        Inst::VecBin { dst: sum, elem: VecElem::I8, op: VecBinOp::Add, lhs: t_a, rhs: t_b },
        Inst::VecStore { ptr: po, off: 16, val: sum },
    ];
    f.blocks[b0.index()].term = Terminator::Ret(vec![]);
    f.verify().unwrap();

    let mut fv = f.clone();
    fv.name = "_f1".into();
    assert!(runs_of_stores(&mut fv, OptTarget::Arm64Macos) >= 4);
    fv.verify().unwrap();
    let insts = &fv.blocks[b0.index()].insts;
    assert!(
        !insts.iter().any(|i| matches!(i, Inst::VecExtract { elem: VecElem::I64, .. })),
        "Vec3A::from(t.truncate()) must eliminate I64 GPR bounces:\n{}",
        crate::dump::text(&fv)
    );
    assert!(
        insts.iter().any(|i| matches!(i, Inst::VecInsert { elem: VecElem::F32, lane: 3, .. })),
        "Vec3A::from(t.truncate()) must emit VecInsert(F32, lane=3):\n{}",
        crate::dump::text(&fv)
    );
    assert_eq!(
        insts.iter().filter(|i| matches!(i, Inst::VecTbl { .. })).count(),
        1,
        "pure V128 CSE must deduplicate identical VecTbl chain:\n{}",
        crate::dump::text(&fv)
    );

    // 2. Exit-block paired `(Phi<I64>, Phi<I64>)` promoted to `Phi<V128>` (zero in-loop `VecExtract`!).
    let mut g = SsaFn::new(0, "_g0".into());
    let (ge, gb, gx) = (g.new_block(), g.new_block(), g.new_block());
    let (gp, gc) = (g.new_val(Ty::Ptr), g.new_val(Ty::I64));
    g.params = vec![(AbiReg::Gpr(0), Ty::Ptr, gp), (AbiReg::Gpr(1), Ty::I64, gc)];
    let (z0, z1, v, e0, e1, plo, phi, ret_x) = (
        g.new_val(Ty::I64),
        g.new_val(Ty::I64),
        g.new_val(Ty::V128),
        g.new_val(Ty::I64),
        g.new_val(Ty::I64),
        g.new_val(Ty::I64),
        g.new_val(Ty::I64),
        g.new_val(Ty::I64),
    );
    g.blocks[ge.index()].insts = vec![
        Inst::Param { dst: gp, reg: AbiReg::Gpr(0), ty: Ty::Ptr },
        Inst::Param { dst: gc, reg: AbiReg::Gpr(1), ty: Ty::I64 },
        Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        Inst::Const { dst: z1, ty: Ty::I64, val: 0 },
    ];
    g.blocks[ge.index()].term =
        Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: gc, imm: 0, then_bb: gx, else_bb: gb };
    g.blocks[gb.index()].insts = vec![
        Inst::VecLoad { dst: v, ptr: gp, off: 0 },
        Inst::VecExtract { dst: e0, dst_ty: Ty::I64, elem: VecElem::I64, vec: v, lane: 0 },
        Inst::VecExtract { dst: e1, dst_ty: Ty::I64, elem: VecElem::I64, vec: v, lane: 1 },
    ];
    g.blocks[gb.index()].term = Terminator::Jump(gx);
    g.blocks[gx.index()].phis = vec![
        crate::ir::Phi { dst: plo, ty: Ty::I64, args: vec![(ge, z0), (gb, e0)] },
        crate::ir::Phi { dst: phi, ty: Ty::I64, args: vec![(ge, z1), (gb, e1)] },
    ];
    g.blocks[gx.index()].insts = vec![Inst::IntBin { dst: ret_x, ty: Ty::I64, op: IntBinOp::Xor, lhs: plo, rhs: phi }];
    g.blocks[gx.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret_x)]);
    g.verify().unwrap();

    let mut gv = g.clone();
    gv.name = "_g1".into();
    assert!(runs_of_stores(&mut gv, OptTarget::Arm64Macos) >= 1);
    gv.verify().unwrap();
    assert!(
        gv.blocks[gx.index()].phis.iter().any(|p| p.ty == Ty::V128),
        "exit-block paired I64 phis must promote to Phi<V128>:\n{}",
        crate::dump::text(&gv)
    );
    assert!(
        !gv.blocks[gb.index()].insts.iter().any(|i| matches!(i, Inst::VecExtract { .. })),
        "predecessor block must have zero VecExtract after exit phi promotion:\n{}",
        crate::dump::text(&gv)
    );

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        use concorde_codegen::patch::sym_hash;
        let j = jit(vec![
            crate::emit_a64::compile_fn(&f).unwrap(),
            crate::emit_a64::compile_fn(&fv).unwrap(),
            crate::emit_a64::compile_fn(&g).unwrap(),
            crate::emit_a64::compile_fn(&gv).unwrap(),
        ]);
        let f0: extern "C" fn(*const f32, *const u8, *mut u8) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
        let f1: extern "C" fn(*const f32, *const u8, *mut u8) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
        let t = [1.25f32, -2.5, 3.75, 99.0];
        let lut: [u8; 16] = std::array::from_fn(|i| (i as u8 * 13).wrapping_add(5));
        let (mut o0, mut o1) = ([0u8; 32], [0u8; 32]);
        f0(t.as_ptr(), lut.as_ptr(), o0.as_mut_ptr());
        f1(t.as_ptr(), lut.as_ptr(), o1.as_mut_ptr());
        assert_eq!(o0, o1);

        let g0: extern "C" fn(*const u64, u64) -> u64 =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f2")).unwrap()) };
        let g1: extern "C" fn(*const u64, u64) -> u64 =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f3")).unwrap()) };
        let buf = [0x1122_3344_5566_7788u64, 0xCAFE_BABE_DEAD_BEEFu64];
        assert_eq!(g0(buf.as_ptr(), 0), g1(buf.as_ptr(), 0));
        assert_eq!(g0(buf.as_ptr(), 1), g1(buf.as_ptr(), 1));
    }
}

/// Wave 130: Verifies (1) `propagate_copies` unlocks ARM64 by-element `fmul.4s v_d, v_col, v_p.s[lane]` with ZERO
/// `dup.4s` on `glam`'s `VecInsert(VecSplat(I64, dup32))`, (2) dominator-scoped cross-block pure `V128` CSE, and
/// (3) `hoist_loop_vconsts` hoists non-trivial (`lo != hi`) `VecConst` out of call-free loops ONLY (never past a call).
#[test]
fn wave130_glam_copy_prop_by_elem_fmul_cross_block_cse_and_vconst_hoist_live_jit() {
    use crate::ir::{AbiReg, CallInfo, CallTarget};

    // 1. `glam` dup32 `VecInsert(VecSplat(I64)) -> FMul` + dominated child duplicate `VecTbl`:
    let mut f = SsaFn::new(0, "_f0".into());
    let (b0, b1, b2) = (f.new_block(), f.new_block(), f.new_block());
    let (pv, pc, po, fl) = (f.new_val(Ty::Ptr), f.new_val(Ty::Ptr), f.new_val(Ty::Ptr), f.new_val(Ty::I64));
    f.params = vec![
        (AbiReg::Gpr(0), Ty::Ptr, pv),
        (AbiReg::Gpr(1), Ty::Ptr, pc),
        (AbiReg::Gpr(2), Ty::Ptr, po),
        (AbiReg::Gpr(3), Ty::I64, fl),
    ];
    let (vp, col, ex0, tr, zx, sh, pk, sp, ins, prod, tbl_a, tbl_b, sum) = (
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::I64),
        f.new_val(Ty::I32),
        f.new_val(Ty::I64),
        f.new_val(Ty::I64),
        f.new_val(Ty::I64),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
    );
    f.blocks[b0.index()].insts = vec![
        Inst::Param { dst: pv, reg: AbiReg::Gpr(0), ty: Ty::Ptr },
        Inst::Param { dst: pc, reg: AbiReg::Gpr(1), ty: Ty::Ptr },
        Inst::Param { dst: po, reg: AbiReg::Gpr(2), ty: Ty::Ptr },
        Inst::Param { dst: fl, reg: AbiReg::Gpr(3), ty: Ty::I64 },
        Inst::VecLoad { dst: vp, ptr: pv, off: 0 },
        Inst::VecLoad { dst: col, ptr: pc, off: 0 },
        Inst::VecExtract { dst: ex0, dst_ty: Ty::I64, elem: VecElem::I64, vec: vp, lane: 0 },
        Inst::Trunc { dst: tr, dst_ty: Ty::I32, src_ty: Ty::I64, src: ex0 },
        Inst::ZExt { dst: zx, src_ty: Ty::I32, dst_ty: Ty::I64, src: tr },
        Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: ex0, imm: 32 },
        Inst::IntBin { dst: pk, ty: Ty::I64, op: IntBinOp::Or, lhs: zx, rhs: sh },
        Inst::VecSplat { dst: sp, elem: VecElem::I64, src: pk },
        Inst::VecInsert { dst: ins, elem: VecElem::I64, vec: sp, lane: 1, val: pk },
        Inst::VecBin { dst: prod, elem: VecElem::F32, op: VecBinOp::FMul, lhs: col, rhs: ins },
        Inst::VecTbl { dst: tbl_a, table: vp, idx: col },
        Inst::VecStore { ptr: po, off: 0, val: prod },
    ];
    f.blocks[b0.index()].term =
        Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: fl, imm: 0, then_bb: b1, else_bb: b2 };
    f.blocks[b1.index()].insts = vec![
        Inst::VecTbl { dst: tbl_b, table: vp, idx: col },
        Inst::VecBin { dst: sum, elem: VecElem::I8, op: VecBinOp::Add, lhs: tbl_a, rhs: tbl_b },
        Inst::VecStore { ptr: po, off: 16, val: sum },
    ];
    f.blocks[b1.index()].term = Terminator::Jump(b2);
    f.blocks[b2.index()].term = Terminator::Ret(vec![]);
    f.verify().unwrap();

    let mut fv = f.clone();
    assert!(runs_of_stores(&mut fv, OptTarget::Arm64Macos) >= 3);
    fv.verify().unwrap();
    assert!(
        !fv.blocks[b1.index()].insts.iter().any(|i| matches!(i, Inst::VecTbl { .. })),
        "cross-block dominator CSE must eliminate duplicate VecTbl in b1:\n{}",
        crate::dump::text(&fv)
    );
    assert!(
        !fv.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::Copy { .. })),
        "propagate_copies + DCE must leave zero stale Copy in b0:\n{}",
        crate::dump::text(&fv)
    );

    // 2. `hoist_loop_vconsts`: hoists non-trivial (`lo != hi`) `VecConst` out of call-free loops only (never calls)!
    let build_vconst_loop = |with_call: bool| -> (SsaFn, BlockId, BlockId) {
        let mut g = SsaFn::new(0, "vconst_loop".into());
        let (pre, hdr, exit) = (g.new_block(), g.new_block(), g.new_block());
        let (pin, pout, n) = (g.new_val(Ty::Ptr), g.new_val(Ty::Ptr), g.new_val(Ty::I64));
        let (z0, iv, iv_n, vx, vc, vr, off) = (
            g.new_val(Ty::I64),
            g.new_val(Ty::I64),
            g.new_val(Ty::I64),
            g.new_val(Ty::V128),
            g.new_val(Ty::V128),
            g.new_val(Ty::V128),
            g.new_val(Ty::Ptr),
        );
        g.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pin), (AbiReg::Gpr(1), Ty::Ptr, pout), (AbiReg::Gpr(2), Ty::I64, n)];
        g.blocks[pre.index()].insts = vec![
            Inst::Param { dst: pin, reg: AbiReg::Gpr(0), ty: Ty::Ptr },
            Inst::Param { dst: pout, reg: AbiReg::Gpr(1), ty: Ty::Ptr },
            Inst::Param { dst: n, reg: AbiReg::Gpr(2), ty: Ty::I64 },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ];
        g.blocks[pre.index()].term = Terminator::Jump(hdr);
        g.blocks[hdr.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(pre, z0), (hdr, iv_n)] }];
        let mut h_insts = vec![
            Inst::PtrIdx { dst: off, base: pin, idx: iv, scale: 4 },
            Inst::VecLoad { dst: vx, ptr: off, off: 0 },
            Inst::VecConst { dst: vc, lo: 0x0706_0504_0302_0100, hi: 0x0F0E_0D0C_0B0A_0908 },
            Inst::VecTbl { dst: vr, table: vc, idx: vx },
            Inst::VecStore { ptr: pout, off: 0, val: vr },
        ];
        if with_call {
            h_insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(77),
                args: vec![],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })));
        }
        h_insts.push(Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 });
        g.blocks[hdr.index()].insts = h_insts;
        g.blocks[hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv_n, rhs: n, then_bb: hdr, else_bb: exit };
        g.blocks[exit.index()].term = Terminator::Ret(vec![]);
        g.verify().unwrap();
        (g, pre, hdr)
    };
    let (mut g_cf, pre_cf, hdr_cf) = build_vconst_loop(false);
    assert!(runs_of_stores(&mut g_cf, OptTarget::Arm64Macos) >= 1);
    g_cf.verify().unwrap();
    assert!(
        g_cf.blocks[pre_cf.index()].insts.iter().any(|i| matches!(i, Inst::VecConst { .. }))
            && !g_cf.blocks[hdr_cf.index()].insts.iter().any(|i| matches!(i, Inst::VecConst { .. })),
        "call-free loop VecConst table must hoist to preheader:\n{}",
        crate::dump::text(&g_cf)
    );
    let (mut g_call, pre_call, hdr_call) = build_vconst_loop(true);
    let _ = runs_of_stores(&mut g_call, OptTarget::Arm64Macos);
    g_call.verify().unwrap();
    assert!(
        !g_call.blocks[pre_call.index()].insts.iter().any(|i| matches!(i, Inst::VecConst { .. }))
            && g_call.blocks[hdr_call.index()].insts.iter().any(|i| matches!(i, Inst::VecConst { .. })),
        "call-containing loop MUST NOT hoist VecConst across Call:\n{}",
        crate::dump::text(&g_call)
    );

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        use concorde_codegen::patch::sym_hash;
        let nf_s = crate::emit_a64::compile_fn(&f).unwrap();
        let nf_v = crate::emit_a64::compile_fn(&fv).unwrap();
        // Verify ZERO `dup.4s` (`0x4E04_0400`) and direct by-element `fmul.4s` (`0x4F80_9000` mask `0xFF80_F400`)!
        assert!(
            nf_v.words.iter().all(|&w| (w & 0xFFE0_FC00) != 0x4E04_0400),
            "propagate_copies + isel_vec must emit ZERO dup.4s!"
        );
        assert!(
            nf_v.words.iter().any(|&w| (w & 0xFF80_F400) == 0x4F80_9000),
            "must emit ARM64 by-element fmul.4s v_d, v_col, v_p.s[lane]!"
        );
        let j = jit(vec![nf_s, nf_v]);
        let f0: extern "C" fn(*const f32, *const f32, *mut u8, u64) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
        let f1: extern "C" fn(*const f32, *const f32, *mut u8, u64) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
        let vp_in = [2.5f32, -1.25, 3.0, 4.0];
        let col_in = [1.5f32, 2.0, -3.5, 0.25];
        for fl in [0u64, 1] {
            let (mut o0, mut o1) = ([0u8; 32], [0u8; 32]);
            f0(vp_in.as_ptr(), col_in.as_ptr(), o0.as_mut_ptr(), fl);
            f1(vp_in.as_ptr(), col_in.as_ptr(), o1.as_mut_ptr(), fl);
            assert_eq!(o0, o1, "live JIT wave130 glam by-elem fmul + cross-block CSE mismatch fl={fl}");
        }
    }
}

/// Wave 133: same-block store-free `VecLoad` CSE (kills 5×/3× duplicate `ldp`/`movdqu` in `base64-simd` & `memchr`),
/// paired 64-bit SWAR const shift (`u32x4_shr::<3>` -> `VecUn(I32, UShrImm(3))`), `VecBin(And, VecConst, VecConst)`,
/// and loop-invariant `VecSplat`/`VecInsert` hoisting (with intervening-store negative test!) + live ARM64 JIT!
#[test]
fn wave133_slp_vload_cse_swar_shift_vconst_fold_and_inv_hoist_live_jit() {
    let mut f = SsaFn::new(0, "w133_b64_decode_kernel".into());
    let (b0, b1, b2) = (f.new_block(), f.new_block(), f.new_block());
    let (ps, pd, tn, k0, k1) =
        (f.new_val(Ty::Ptr), f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
    f.params = vec![
        (AbiReg::Gpr(0), Ty::Ptr, ps),
        (AbiReg::Gpr(1), Ty::Ptr, pd),
        (AbiReg::Gpr(2), Ty::I64, tn),
        (AbiReg::Gpr(3), Ty::I64, k0),
        (AbiReg::Gpr(4), Ty::I64, k1),
    ];
    let z = f.new_val(Ty::I64);
    f.blocks[b0.index()].insts.extend([
        Inst::Param { dst: ps, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: pd, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: tn, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        Inst::Param { dst: k0, ty: Ty::I64, reg: AbiReg::Gpr(3) },
        Inst::Param { dst: k1, ty: Ty::I64, reg: AbiReg::Gpr(4) },
        Inst::Const { dst: z, ty: Ty::I64, val: 0 },
    ]);
    f.blocks[b0.index()].term = Terminator::Jump(b1);

    let (iv, iv_n) = (f.new_val(Ty::I64), f.new_val(Ty::I64));
    f.blocks[b1.index()].phis.push(Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z), (b1, iv_n)] });
    let (l0, l1, s0, m0, s1, m1) = (
        f.new_val(Ty::I64),
        f.new_val(Ty::I64),
        f.new_val(Ty::I64),
        f.new_val(Ty::I64),
        f.new_val(Ty::I64),
        f.new_val(Ty::I64),
    );
    let (t_sp, t_v, sh_sp, sh_v, x_sp, x_v, x_dup, vc0, vc1, vc_and, o1, o2, post_ld, res) = (
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
    );
    f.blocks[b1.index()].insts.extend([
        // Loop-invariant table build `VecSplat(k0) + VecInsert(1, k1)` -> must hoist to `b0`!
        Inst::VecSplat { dst: t_sp, elem: VecElem::I64, src: k0 },
        Inst::VecInsert { dst: t_v, elem: VecElem::I64, vec: t_sp, lane: 1, val: k1 },
        // Adjacent 64-bit loads + SWAR `u32x4_shr::<3>` -> must fold to 1 `VecLoad` + `VecUn(I32, UShrImm(3))`!
        Inst::Load { dst: l0, ty: Ty::I64, ptr: ps, off: 0 },
        Inst::Load { dst: l1, ty: Ty::I64, ptr: ps, off: 8 },
        Inst::IntBinImm { dst: s0, ty: Ty::I64, op: IntBinOp::LShr, lhs: l0, imm: 3 },
        Inst::IntBinImm { dst: m0, ty: Ty::I64, op: IntBinOp::And, lhs: s0, imm: 0x1FFF_FFFF_1FFF_FFFF },
        Inst::IntBinImm { dst: s1, ty: Ty::I64, op: IntBinOp::LShr, lhs: l1, imm: 3 },
        Inst::IntBinImm { dst: m1, ty: Ty::I64, op: IntBinOp::And, lhs: s1, imm: 0x1FFF_FFFF_1FFF_FFFF },
        Inst::VecSplat { dst: sh_sp, elem: VecElem::I64, src: m0 },
        Inst::VecInsert { dst: sh_v, elem: VecElem::I64, vec: sh_sp, lane: 1, val: m1 },
        // Two duplicate `VecLoad(ps, 0)` before any store -> must CSE into 1 `VecLoad`!
        Inst::VecSplat { dst: x_sp, elem: VecElem::I64, src: l0 },
        Inst::VecInsert { dst: x_v, elem: VecElem::I64, vec: x_sp, lane: 1, val: l1 },
        Inst::VecLoad { dst: x_dup, ptr: ps, off: 0 },
        // Constant `VecBin(And, VecConst, VecConst)` -> must fold to `VecConst`!
        Inst::VecConst { dst: vc0, lo: 0xF0F0_F0F0_F0F0_F0F0, hi: 0x0F0F_0F0F_0F0F_0F0F },
        Inst::VecConst { dst: vc1, lo: 0x8F8F_8F8F_8F8F_8F8F, hi: 0x8F8F_8F8F_8F8F_8F8F },
        Inst::VecBin { dst: vc_and, elem: VecElem::I8, op: VecBinOp::And, lhs: vc0, rhs: vc1 },
        Inst::VecBin { dst: o1, elem: VecElem::I8, op: VecBinOp::Xor, lhs: sh_v, rhs: x_v },
        Inst::VecBin { dst: o2, elem: VecElem::I8, op: VecBinOp::Xor, lhs: o1, rhs: x_dup },
        Inst::VecBin { dst: o1, elem: VecElem::I8, op: VecBinOp::Add, lhs: o2, rhs: t_v },
        Inst::VecBin { dst: o2, elem: VecElem::I8, op: VecBinOp::Xor, lhs: o1, rhs: vc_and },
        // Intervening store to `pd` (may alias `ps`!): `post_ld` MUST NOT CSE with pre-store `VecLoad(ps, 0)`!
        Inst::VecStore { ptr: pd, off: 0, val: o2 },
        Inst::VecLoad { dst: post_ld, ptr: ps, off: 0 },
        Inst::VecBin { dst: res, elem: VecElem::I8, op: VecBinOp::Add, lhs: o2, rhs: post_ld },
        Inst::VecStore { ptr: pd, off: 0, val: res },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ]);
    // Fix duplicate dst `o1`/`o2` by using fresh values cleanly:
    let (o3, o4) = (f.new_val(Ty::V128), f.new_val(Ty::V128));
    let bi1 = b1.index();
    let len1 = f.blocks[bi1].insts.len();
    f.blocks[bi1].insts[len1 - 7] = Inst::VecBin { dst: o3, elem: VecElem::I8, op: VecBinOp::Add, lhs: o2, rhs: t_v };
    f.blocks[bi1].insts[len1 - 6] =
        Inst::VecBin { dst: o4, elem: VecElem::I8, op: VecBinOp::Xor, lhs: o3, rhs: vc_and };
    f.blocks[bi1].insts[len1 - 5] = Inst::VecStore { ptr: pd, off: 0, val: o4 };
    f.blocks[bi1].insts[len1 - 3] =
        Inst::VecBin { dst: res, elem: VecElem::I8, op: VecBinOp::Add, lhs: o4, rhs: post_ld };
    f.blocks[bi1].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv_n, rhs: tn, then_bb: b1, else_bb: b2 };
    f.blocks[b2.index()].term = Terminator::Ret(Vec::new());
    f.verify().unwrap();

    let mut fv = f.clone();
    assert!(run(&mut fv, OptTarget::X86_64Macos) > 0);
    fv.verify().unwrap();
    // 1. SWAR `u32x4_shr::<3>` folded to `VecUn(I32, UShrImm(3))`!
    assert!(
        fv.blocks[b1.index()]
            .insts
            .iter()
            .any(|i| matches!(i, Inst::VecUn { elem: VecElem::I32, op: crate::ir::VecUnOp::UShrImm(3), .. })),
        "must fold paired SWAR u32x4_shr::<3> to VecUn(I32, UShrImm(3)):\n{:?}",
        fv
    );
    // 2. Exactly 2 `VecLoad(ps, 0)` remain in `b1` (1 pre-store CSE'd from 3 loads, + 1 post-store preserved!).
    let vloads_in_b1 = fv.blocks[b1.index()].insts.iter().filter(|i| matches!(i, Inst::VecLoad { .. })).count();
    assert_eq!(vloads_in_b1, 2, "must CSE 3 pre-store loads to 1 while preserving post-store reload:\n{:?}", fv);
    // 3. Loop-invariant `VecSplat`/`VecInsert` hoisted out of `b1` into `b0`!
    assert!(
        fv.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::VecInsert { .. })),
        "loop-invariant VecInsert must hoist to preheader b0:\n{:?}",
        fv
    );

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        use concorde_codegen::patch::sym_hash;
        let nf_s = crate::emit_a64::compile_fn(&f).unwrap();
        fv.func_id = 1;
        let nf_v = crate::emit_a64::compile_fn(&fv).unwrap();
        let j = jit(vec![nf_s, nf_v]);
        let f0: extern "C" fn(*mut u8, *mut u8, u64, u64, u64) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
        let f1: extern "C" fn(*mut u8, *mut u8, u64, u64, u64) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
        // Test BOTH disjoint buffers AND exact aliasing (`ps == pd`) to prove post-store reload is 100% sound!
        let init: [u8; 16] = std::array::from_fn(|i| (i as u8).wrapping_mul(29).wrapping_add(5));
        let (mut d0, mut d1) = ([0u8; 16], [0u8; 16]);
        let (mut s0, mut s1) = (init, init);
        f0(s0.as_mut_ptr(), d0.as_mut_ptr(), 3, 0x0102_0304_0506_0708, 0x1112_1314_1516_1718);
        f1(s1.as_mut_ptr(), d1.as_mut_ptr(), 3, 0x0102_0304_0506_0708, 0x1112_1314_1516_1718);
        assert_eq!(d0, d1, "disjoint live JIT mismatch");
        let (mut a0, mut a1) = (init, init);
        f0(a0.as_mut_ptr(), a0.as_mut_ptr(), 3, 0x0102_0304_0506_0708, 0x1112_1314_1516_1718);
        f1(a1.as_mut_ptr(), a1.as_mut_ptr(), 3, 0x0102_0304_0506_0708, 0x1112_1314_1516_1718);
        assert_eq!(a0, a1, "aliasing ps==pd live JIT mismatch (post-store VecLoad must not CSE!)");
    }
}

/// Wave 134: Verifies all three `slp.rs` vector upgrades on live ARM64 `MAP_JIT`:
/// 1. Cold-use `VecExtract` sinking deletes scalar `Load(I64)`s from the hot loop when `fold_vec_packs` creates
///    a `VecLoad` (`encoding_rs::utf_8::fast_utf8_valid_up_to` redundant `ldp` elimination!).
/// 2. `extract_i64(MaxU(UnzipEven(v, v), UnzipOdd(v, v)), 0) != 0` collapses to `VecAnyTrue(v) != 0` (`memchr`!).
/// 3. Call-crossing `VecConst` used `>= 2` times inside a call-free loop clones into the loop preheader!
#[test]
fn wave134_slp_cold_load_sink_pairwise_any_true_and_preheader_vconst_clone_live_jit() {
    use crate::ir::{AbiReg, CallInfo, CallTarget};
    let mut f = SsaFn::new(0, "w134_slp_upgrades".into());
    let (b0, pre, lp, cold, done) = (f.new_block(), f.new_block(), f.new_block(), f.new_block(), f.new_block());
    let (p, n, z, vc_outer, iv, iv_n, ptr_i, ld0, ld1, sp0, v0, v1, eq0, eq1, or_v, ev, od, pm, lo_ex, hit_sum) = (
        f.new_val(Ty::Ptr),
        f.new_val(Ty::I64),
        f.new_val(Ty::I64),
        f.new_val(Ty::V128),
        f.new_val(Ty::I64),
        f.new_val(Ty::I64),
        f.new_val(Ty::Ptr),
        f.new_val(Ty::I64),
        f.new_val(Ty::I64),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::V128),
        f.new_val(Ty::I64),
        f.new_val(Ty::I64),
    );
    f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I64, n)];
    // `b0` defines `vc_outer` (0x5a repeated), then jumps to `pre` (with a dummy external call before loop `lp`
    // in a separate function test? Here we simulate a non-unwinding call in `b0`? No, for live JIT we keep
    // `b0` call-free in the JIT version and verify preheader clone on a cloned `SsaFn` with a call in `b0`!).
    f.blocks[b0.index()].insts = vec![
        Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Const { dst: z, ty: Ty::I64, val: 0 },
        Inst::VecConst { dst: vc_outer, lo: 0x5A5A_5A5A_5A5A_5A5A, hi: 0x5A5A_5A5A_5A5A_5A5A },
    ];
    f.blocks[b0.index()].term = Terminator::Jump(pre);
    f.blocks[pre.index()].term = Terminator::Jump(lp);
    let off_i = f.new_val(Ty::I64);
    f.blocks[lp.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(pre, z), (lp, iv_n)] }];
    f.blocks[lp.index()].insts = vec![
        Inst::IntBinImm { dst: off_i, ty: Ty::I64, op: IntBinOp::Shl, lhs: iv, imm: 5 },
        Inst::PtrIdx { dst: ptr_i, base: p, idx: off_i, scale: 0 },
        Inst::Load { dst: ld0, ty: Ty::I64, ptr: ptr_i, off: 0 },
        Inst::Load { dst: ld1, ty: Ty::I64, ptr: ptr_i, off: 8 },
        Inst::VecSplat { dst: sp0, elem: VecElem::I64, src: ld0 },
        Inst::VecInsert { dst: v0, elem: VecElem::I64, vec: sp0, lane: 1, val: ld1 },
        Inst::VecLoad { dst: v1, ptr: ptr_i, off: 16 },
        Inst::VecBin { dst: eq0, elem: VecElem::I8, op: VecBinOp::CmEq, lhs: v0, rhs: vc_outer },
        Inst::VecBin { dst: eq1, elem: VecElem::I8, op: VecBinOp::CmEq, lhs: v1, rhs: vc_outer },
        Inst::VecBin { dst: or_v, elem: VecElem::I8, op: VecBinOp::Or, lhs: eq0, rhs: eq1 },
        Inst::VecBin { dst: ev, elem: VecElem::I8, op: VecBinOp::UnzipEven, lhs: or_v, rhs: or_v },
        Inst::VecBin { dst: od, elem: VecElem::I8, op: VecBinOp::UnzipOdd, lhs: or_v, rhs: or_v },
        Inst::VecBin { dst: pm, elem: VecElem::I8, op: VecBinOp::MaxU, lhs: ev, rhs: od },
        Inst::VecExtract { dst: lo_ex, dst_ty: Ty::I64, elem: VecElem::I64, vec: pm, lane: 0 },
        Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
    ];
    let cont = f.new_block();
    f.blocks[lp.index()].term =
        Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: lo_ex, imm: 0, then_bb: cold, else_bb: cont };
    f.blocks[cont.index()].term =
        Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv_n, rhs: n, then_bb: lp, else_bb: done };
    // Fix loop phi backedge to come from `cont`!
    f.blocks[lp.index()].phis[0].args[1].0 = cont;
    // Cold exit uses `ld0` and `ld1` directly!
    f.blocks[cold.index()].insts =
        vec![Inst::IntBin { dst: hit_sum, ty: Ty::I64, op: IntBinOp::Xor, lhs: ld0, rhs: ld1 }];
    f.blocks[cold.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, hit_sum)]);
    f.blocks[done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z)]);
    f.verify().unwrap();

    // 1. Verify preheader `VecConst` cloning when `b0` contains a call!
    let mut fc = f.clone();
    fc.blocks[b0.index()].insts.push(Inst::Call(Box::new(CallInfo {
        target: CallTarget::Direct(99),
        args: vec![],
        rets: vec![],
        lpad: None,
        lpad_catch: false,
    })));
    fc.verify().unwrap();
    assert!(run(&mut fc, OptTarget::Arm64Macos) > 0);
    fc.verify().unwrap();
    assert!(
        fc.blocks[pre.index()].insts.iter().any(|i| matches!(i, Inst::VecConst { lo: 0x5A5A_5A5A_5A5A_5A5A, .. })),
        "call-crossing VecConst used >=2x in call-free loop must clone into preheader:\n{:?}",
        fc
    );

    // 2. Verify cold load sinking + `VecAnyTrue` collapse + live ARM64 `MAP_JIT` bit-exactness!
    let mut fv = f.clone();
    assert!(run(&mut fv, OptTarget::Arm64Macos) > 0);
    fv.verify().unwrap();
    assert!(
        fv.blocks[lp.index()].insts.iter().all(|i| !matches!(i, Inst::Load { .. })),
        "folded scalar Load(I64)s used only in cold exit must be sunk out of hot loop:\n{:?}",
        fv
    );
    assert!(
        fv.blocks[cold.index()].insts.iter().filter(|i| matches!(i, Inst::VecExtract { .. })).count() == 2,
        "cold exit must receive 2 sunk VecExtract(I64) instructions:\n{:?}",
        fv
    );
    assert!(
        fv.blocks[lp.index()].insts.iter().any(|i| matches!(i, Inst::VecAnyTrue { .. })),
        "extract0(MaxU(UnzipEven, UnzipOdd)) != 0 must fold to VecAnyTrue:\n{:?}",
        fv
    );

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        use concorde_codegen::patch::sym_hash;
        let nf_s = crate::emit_a64::compile_fn(&f).unwrap();
        fv.func_id = 1;
        let nf_v = crate::emit_a64::compile_fn(&fv).unwrap();
        let j = jit(vec![nf_s, nf_v]);
        let f0: extern "C" fn(*const u8, u64) -> u64 =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
        let f1: extern "C" fn(*const u8, u64) -> u64 =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
        // Miss case (no 0x5A) and hit cases at every byte position 0..32 of chunk 2!
        let mut buf = vec![0x11u8; 128];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = ((i as u8).wrapping_mul(17).wrapping_add(3)) & 0x7F;
            if *b == 0x5A {
                *b = 0x5B;
            }
        }
        assert_eq!(f0(buf.as_ptr(), 4), f1(buf.as_ptr(), 4), "miss case mismatch");
        for pos in 0..32usize {
            let mut b2 = buf.clone();
            b2[64 + pos] = 0x5A;
            assert_eq!(f0(b2.as_ptr(), 4), f1(b2.as_ptr(), 4), "hit at pos={pos} mismatch");
        }
    }
}

/// Wave 134 (`#4045`): 2-stage `glam` `Mat4 * Vec4` (`t = m * p; r = m_inv * t`) where intermediate `t` feeds 4x
/// `VecSplat(F32, t_i)` (not a store/Ret/Phi) must seed `TupleOut` from float `VecSplat` groups and pack `t` too!
#[test]
fn wave134_slp_float_vec_splat_tuple_seeding_mat4_chain_live_jit() {
    let mut f = SsaFn::new(0, "_f0".into());
    let b0 = f.new_block();
    let pm = f.new_val(Ty::Ptr);
    let pinv = f.new_val(Ty::Ptr);
    let pp = f.new_val(Ty::Ptr);
    let pout = f.new_val(Ty::Ptr);
    f.params = vec![
        (AbiReg::Gpr(0), Ty::Ptr, pm),
        (AbiReg::Gpr(1), Ty::Ptr, pinv),
        (AbiReg::Gpr(2), Ty::Ptr, pp),
        (AbiReg::Gpr(3), Ty::Ptr, pout),
    ];
    let mut insts = vec![
        Inst::Param { dst: pm, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: pinv, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: pp, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
        Inst::Param { dst: pout, ty: Ty::Ptr, reg: AbiReg::Gpr(3) },
    ];
    let mut p = [Val(0); 4];
    for (k, slot) in p.iter_mut().enumerate() {
        *slot = f.new_val(Ty::F32);
        insts.push(Inst::Load { dst: *slot, ty: Ty::F32, ptr: pp, off: (k * 4) as i32 });
    }
    // Scalar `t = m * p` (column-major 4x4: 16 scalar FMul + 12 scalar FAdd -> 4 scalar F32 `t[0..4]`).
    let mut t = [Val(0); 4];
    for row in 0..4usize {
        let mut acc = Val(0);
        for col in 0..4usize {
            let m_rc = f.new_val(Ty::F32);
            let prod = f.new_val(Ty::F32);
            insts.push(Inst::Load { dst: m_rc, ty: Ty::F32, ptr: pm, off: ((col * 4 + row) * 4) as i32 });
            insts.push(Inst::FltBin { dst: prod, ty: Ty::F32, op: FltBinOp::FMul, lhs: m_rc, rhs: p[col] });
            if col == 0 {
                acc = prod;
            } else {
                let next = f.new_val(Ty::F32);
                insts.push(Inst::FltBin { dst: next, ty: Ty::F32, op: FltBinOp::FAdd, lhs: acc, rhs: prod });
                acc = next;
            }
        }
        t[row] = acc;
    }
    // Second stage `r = m_inv * t` feeding 4x `VecSplat(F32, t[col])` and storing `r` to `pout`.
    let mut racc = Val(0);
    for col in 0..4usize {
        let vcol = f.new_val(Ty::V128);
        let vspl = f.new_val(Ty::V128);
        let vmul = f.new_val(Ty::V128);
        insts.push(Inst::VecLoad { dst: vcol, ptr: pinv, off: (col * 16) as i32 });
        insts.push(Inst::VecSplat { dst: vspl, elem: VecElem::F32, src: t[col] });
        insts.push(Inst::VecBin { dst: vmul, elem: VecElem::F32, op: VecBinOp::FMul, lhs: vcol, rhs: vspl });
        if col == 0 {
            racc = vmul;
        } else {
            let vadd = f.new_val(Ty::V128);
            insts.push(Inst::VecBin { dst: vadd, elem: VecElem::F32, op: VecBinOp::FAdd, lhs: racc, rhs: vmul });
            racc = vadd;
        }
    }
    insts.push(Inst::VecStore { ptr: pout, off: 0, val: racc });
    f.blocks[b0.index()].insts = insts;
    f.blocks[b0.index()].term = Terminator::Ret(vec![]);
    f.verify().unwrap();

    for tgt in [OptTarget::X86_64Macos, OptTarget::Arm64Macos] {
        let mut fv = f.clone();
        assert!(run(&mut fv, tgt) > 0, "expected SLP to vectorize t = m * p on {tgt:?}");
        fv.verify().unwrap();
        let n_scalar_fbin = fv.blocks[b0.index()].insts.iter().filter(|i| matches!(i, Inst::FltBin { .. })).count();
        let n_vec_fmul = fv.blocks[b0.index()]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::VecBin { elem: VecElem::F32, op: VecBinOp::FMul, .. }))
            .count();
        assert_eq!(n_scalar_fbin, 0, "all 28 scalar FAdd/FMul of t = m * p must vectorize on {tgt:?}");
        assert_eq!(n_vec_fmul, 8, "both stages (4 + 4 FMul) must be V128 on {tgt:?}");
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        use concorde_codegen::patch::sym_hash;
        let mut fv = f.clone();
        fv.func_id = 1;
        fv.name = "_f1".into();
        run(&mut fv, OptTarget::Arm64Macos);
        let j = jit(vec![crate::emit_a64::compile_fn(&f).unwrap(), crate::emit_a64::compile_fn(&fv).unwrap()]);
        let f0: extern "C" fn(*const f32, *const f32, *const f32, *mut f32) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
        let f1: extern "C" fn(*const f32, *const f32, *const f32, *mut f32) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
        let m: [f32; 16] = [1.0, 2.0, -3.0, 0.5, 0.25, -1.0, 4.0, 2.0, -0.5, 3.0, 1.0, -2.0, 2.0, 0.5, -1.5, 1.0];
        let inv: [f32; 16] = [0.5, -1.0, 2.0, 0.25, 1.5, 0.5, -0.75, 1.0, -2.0, 1.25, 0.5, -0.5, 1.0, -0.25, 0.75, 2.0];
        let pv: [f32; 4] = [1.5, -2.25, 3.0, 0.75];
        let (mut o0, mut o1) = ([0.0f32; 4], [0.0f32; 4]);
        f0(m.as_ptr(), inv.as_ptr(), pv.as_ptr(), o0.as_mut_ptr());
        f1(m.as_ptr(), inv.as_ptr(), pv.as_ptr(), o1.as_mut_ptr());
        assert_eq!(o0.map(f32::to_bits), o1.map(f32::to_bits), "2-stage Mat4*Vec4 live JIT mismatch");
    }
}

/// Wave 135: Verifies the `glam` Vec3A/Vec4 SIMD hot-loop bundle end-to-end on both ARM64 & x86_64 + live M5 `MAP_JIT`:
/// 1. 4 contiguous `Load(F32)` feeding `VecSplat(F32)` -> 1× `VecLoad` + 4× `VecExtract(F32)`.
/// 2. 3-lane `Vec3A::length_squared` (`x*x`, `y*y`, `z*z` on `VecExtract(F32, t, 0..3)`) -> `VecBin(F32, FMul, t, t)`.
/// 3. `Vec3A::normalize_or_zero` duplicate-lane `[x, y, z, z]` `FMul + Bitcast + Select(same_cond, _, 0)` ->
///    `VecInsert` + `VecBin(FMul)` + `Select(-1, 0) + VecSplat` + `VecBin(And)` + 4×`I32` Phi -> `Phi<V128>`.
/// 4. `Or(ZExt(Bitcast(VecExtract 0)), Shl(ZExt(Bitcast(VecExtract 1)), 32))` -> `VecExtract(I64)`!
#[test]
fn wave135_glam_vec3a_uniform_select_quad_phi_dup32_and_vec3_sq_live_jit() {
    let mut f = SsaFn::new(0, "_f0".into());
    let b0 = f.new_block();
    let b1 = f.new_block();
    let b2 = f.new_block();
    let pp = f.new_val(Ty::Ptr);
    let pcol = f.new_val(Ty::Ptr);
    let pout = f.new_val(Ty::Ptr);
    let pacc = f.new_val(Ty::Ptr);
    let cond_p = f.new_val(Ty::I8);
    f.params = vec![
        (AbiReg::Gpr(0), Ty::Ptr, pp),
        (AbiReg::Gpr(1), Ty::Ptr, pcol),
        (AbiReg::Gpr(2), Ty::Ptr, pout),
        (AbiReg::Gpr(3), Ty::Ptr, pacc),
        (AbiReg::Gpr(4), Ty::I8, cond_p),
    ];

    let mut b0_insts = vec![
        Inst::Param { dst: pp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: pcol, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: pout, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
        Inst::Param { dst: pacc, ty: Ty::Ptr, reg: AbiReg::Gpr(3) },
        Inst::Param { dst: cond_p, ty: Ty::I8, reg: AbiReg::Gpr(4) },
    ];
    let mut pv = [Val(0); 4];
    for (k, slot) in pv.iter_mut().enumerate() {
        *slot = f.new_val(Ty::F32);
        b0_insts.push(Inst::Load { dst: *slot, ty: Ty::F32, ptr: pp, off: (k * 4) as i32 });
    }
    let mut t_vec = Val(0);
    for col in 0..4usize {
        let vc = f.new_val(Ty::V128);
        let vs = f.new_val(Ty::V128);
        let vm = f.new_val(Ty::V128);
        b0_insts.push(Inst::VecLoad { dst: vc, ptr: pcol, off: (col * 16) as i32 });
        b0_insts.push(Inst::VecSplat { dst: vs, elem: VecElem::F32, src: pv[col] });
        b0_insts.push(Inst::VecBin { dst: vm, elem: VecElem::F32, op: VecBinOp::FMul, lhs: vc, rhs: vs });
        if col == 0 {
            t_vec = vm;
        } else {
            let va = f.new_val(Ty::V128);
            b0_insts.push(Inst::VecBin { dst: va, elem: VecElem::F32, op: VecBinOp::FAdd, lhs: t_vec, rhs: vm });
            t_vec = va;
        }
    }
    // Extract x, y, z, w and compute 3-lane length_squared `x*x + y*y + z*z`.
    let mut tx = [Val(0); 4];
    for (k, slot) in tx.iter_mut().enumerate() {
        *slot = f.new_val(Ty::F32);
        b0_insts.push(Inst::VecExtract { dst: *slot, dst_ty: Ty::F32, elem: VecElem::F32, vec: t_vec, lane: k as u8 });
    }
    let sq0 = f.new_val(Ty::F32);
    let sq1 = f.new_val(Ty::F32);
    let sq2 = f.new_val(Ty::F32);
    let s01 = f.new_val(Ty::F32);
    let len2 = f.new_val(Ty::F32);
    let one_f = f.new_val(Ty::F32);
    let rcp = f.new_val(Ty::F32);
    let zero_i = f.new_val(Ty::I32);
    b0_insts.extend([
        Inst::FltBin { dst: sq0, ty: Ty::F32, op: FltBinOp::FMul, lhs: tx[0], rhs: tx[0] },
        Inst::FltBin { dst: sq1, ty: Ty::F32, op: FltBinOp::FMul, lhs: tx[1], rhs: tx[1] },
        Inst::FltBin { dst: sq2, ty: Ty::F32, op: FltBinOp::FMul, lhs: tx[2], rhs: tx[2] },
        Inst::FltBin { dst: s01, ty: Ty::F32, op: FltBinOp::FAdd, lhs: sq0, rhs: sq1 },
        Inst::FltBin { dst: len2, ty: Ty::F32, op: FltBinOp::FAdd, lhs: s01, rhs: sq2 },
        Inst::Const { dst: one_f, ty: Ty::F32, val: 1.0f32.to_bits() as u64 },
        Inst::FltBin { dst: rcp, ty: Ty::F32, op: FltBinOp::FDiv, lhs: one_f, rhs: len2 },
        Inst::Const { dst: zero_i, ty: Ty::I32, val: 0 },
    ]);
    // Pack `(tx[0], tx[1])` into I64 via `Or(ZExt(Bitcast(tx[0])), Shl(ZExt(Bitcast(tx[1])), 32))` and store to `pacc`.
    let b_t0 = f.new_val(Ty::I32);
    let b_t1 = f.new_val(Ty::I32);
    let z_t0 = f.new_val(Ty::I64);
    let z_t1 = f.new_val(Ty::I64);
    let sh_t1 = f.new_val(Ty::I64);
    let pk_lo = f.new_val(Ty::I64);
    b0_insts.extend([
        Inst::Bitcast { dst: b_t0, dst_ty: Ty::I32, src: tx[0] },
        Inst::Bitcast { dst: b_t1, dst_ty: Ty::I32, src: tx[1] },
        Inst::ZExt { dst: z_t0, src_ty: Ty::I32, dst_ty: Ty::I64, src: b_t0 },
        Inst::ZExt { dst: z_t1, src_ty: Ty::I32, dst_ty: Ty::I64, src: b_t1 },
        Inst::IntBinImm { dst: sh_t1, ty: Ty::I64, op: IntBinOp::Shl, lhs: z_t1, imm: 32 },
        Inst::IntBin { dst: pk_lo, ty: Ty::I64, op: IntBinOp::Or, lhs: z_t0, rhs: sh_t1 },
        Inst::Store { ty: Ty::I64, ptr: pacc, off: 0, val: pk_lo },
    ]);
    f.blocks[b0.index()].insts = b0_insts;
    f.blocks[b0.index()].term = Terminator::BrIf { cond: cond_p, then_bb: b1, else_bb: b2 };

    // b1: `Vec3A` `[x, y, z, z]` scaled by `rcp` and conditionally zeroed by `cond_p`!
    let mut b1_insts = Vec::new();
    let mut scaled = [Val(0); 3];
    let mut bits = [Val(0); 3];
    let mut sel = [Val(0); 3];
    for k in 0..3 {
        scaled[k] = f.new_val(Ty::F32);
        bits[k] = f.new_val(Ty::I32);
        sel[k] = f.new_val(Ty::I32);
        b1_insts.push(Inst::FltBin { dst: scaled[k], ty: Ty::F32, op: FltBinOp::FMul, lhs: tx[k], rhs: rcp });
        b1_insts.push(Inst::Bitcast { dst: bits[k], dst_ty: Ty::I32, src: scaled[k] });
        b1_insts.push(Inst::Select { dst: sel[k], ty: Ty::I32, cond: cond_p, tval: bits[k], fval: zero_i });
    }
    f.blocks[b1.index()].insts = b1_insts;
    f.blocks[b1.index()].term = Terminator::Jump(b2);

    // b2: 4× I32 Phi `[sel[0], sel[1], sel[2], sel[2]]` vs `[0, 0, 0, 0]`, stored as 4× F32 to `pout`.
    let mut phi_v = [Val(0); 4];
    let mut b2_phis = Vec::new();
    let mut b2_insts = Vec::new();
    for k in 0..4 {
        phi_v[k] = f.new_val(Ty::I32);
        let from_b1 = sel[k.min(2)];
        b2_phis.push(crate::ir::Phi { dst: phi_v[k], ty: Ty::I32, args: vec![(b0, zero_i), (b1, from_b1)] });
        b2_insts.push(Inst::Store { ty: Ty::I32, ptr: pout, off: (k * 4) as i32, val: phi_v[k] });
    }
    f.blocks[b2.index()].phis = b2_phis;
    f.blocks[b2.index()].insts = b2_insts;
    f.blocks[b2.index()].term = Terminator::Ret(vec![]);
    f.verify().unwrap();

    for tgt in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
        let mut fv = f.clone();
        assert!(runs_of_stores(&mut fv, tgt) > 0, "expected Wave 135 glam SLP folds on {tgt:?}");
        fv.verify().unwrap();
        // (1) 4x Load(F32) folded into VecLoad in b0 (0 scalar Load(F32) left)
        assert!(
            !fv.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::Load { ty: Ty::F32, .. })),
            "4x Load(F32) -> VecLoad must eliminate scalar F32 loads on {tgt:?}:\n{}",
            crate::dump::text(&fv)
        );
        // (2) 3-lane Vec3 square folded to VecBin(F32, FMul) (0 scalar FMul in b0)
        assert!(
            !fv.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::FltBin { op: FltBinOp::FMul, .. })),
            "3-lane Vec3 square must fold to VecBin(FMul) on {tgt:?}:\n{}",
            crate::dump::text(&fv)
        );
        // (3) Or(ZExt(Extract 0), Shl(ZExt(Extract 1), 32)) folded to VecExtract(I64) (0 scalar Or in b0)
        assert!(
            !fv.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::IntBin { op: IntBinOp::Or, .. })),
            "Or(ZExt(Extract 0), Shl(ZExt(Extract 1), 32)) must fold to VecExtract(I64) on {tgt:?}:\n{}",
            crate::dump::text(&fv)
        );
        // (4) b1 duplicate-lane [x, y, z, z] Select vectorized + b2 4x I32 Phi promoted to Phi<V128> + VecStore!
        assert!(
            fv.blocks[b2.index()].phis.iter().any(|p| p.ty == Ty::V128),
            "4x I32 Phi in b2 must promote to Phi<V128> on {tgt:?}:\n{}",
            crate::dump::text(&fv)
        );
        assert!(
            fv.blocks[b2.index()].insts.iter().any(|i| matches!(i, Inst::VecStore { .. })),
            "b2 must emit VecStore on {tgt:?}:\n{}",
            crate::dump::text(&fv)
        );
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        use concorde_codegen::patch::sym_hash;
        let mut fv = f.clone();
        fv.func_id = 1;
        fv.name = "_f1".into();
        runs_of_stores(&mut fv, OptTarget::Arm64Macos);
        let j = jit(vec![crate::emit_a64::compile_fn(&f).unwrap(), crate::emit_a64::compile_fn(&fv).unwrap()]);
        let f0: extern "C" fn(*const f32, *const f32, *mut u32, *mut u64, u8) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
        let f1: extern "C" fn(*const f32, *const f32, *mut u32, *mut u64, u8) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
        let pv: [f32; 4] = [1.5, -2.25, 3.0, 0.75];
        let cols: [f32; 16] = [1.0, 2.0, -3.0, 0.5, 0.25, -1.0, 4.0, 2.0, -0.5, 3.0, 1.0, -2.0, 2.0, 0.5, -1.5, 1.0];
        for cond in [0u8, 1u8] {
            let (mut o0, mut o1) = ([0u32; 4], [0u32; 4]);
            let (mut a0, mut a1) = (0u64, 0u64);
            f0(pv.as_ptr(), cols.as_ptr(), o0.as_mut_ptr(), &mut a0, cond);
            f1(pv.as_ptr(), cols.as_ptr(), o1.as_mut_ptr(), &mut a1, cond);
            assert_eq!(o0, o1, "live JIT glam Vec3A out mismatch for cond={cond}");
            assert_eq!(a0, a1, "live JIT glam acc I64 mismatch for cond={cond}");
        }
    }
}

/// Wave 136 (`W136-11`): Loop-carried multi-lane `Phi` accumulator SLP (`adler2` `U32X4` `a_vec += val; b_vec += a_vec`
/// with BOTH constant-zero AND dynamic non-constant preheader init):
/// - Vectorizes `4x Load(I8) + ZExt(I8->I32) + 4x Add(a) + 4x Add(b)` into
///   `Load(F32) + ExtLoU(I8) + ExtLoU(I16) + 2x VecBin(I32, Add)`.
/// - Promotes BOTH `a0..a3` and `b0..b3` Phis to `2x Phi<V128>`, collapses gather chains to `Copy`,
///   and sinks exit extracts out of the loop!
#[test]
fn wave136_adler2_loop_carried_u32x4_phi_accumulators_slp_live_jit() {
    let build = |name: &str, id: u32, dynamic_init: bool| -> SsaFn {
        let mut f = SsaFn::new(id, name.into());
        let b_pre = f.new_block();
        let b_hdr = f.new_block();
        let b_body = f.new_block();
        let b_exit = f.new_block();
        let p_in = f.new_val(Ty::Ptr);
        let n_in = f.new_val(Ty::I64);
        let p_out = f.new_val(Ty::Ptr);
        let p_init = f.new_val(Ty::Ptr);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p_in),
            (AbiReg::Gpr(1), Ty::I64, n_in),
            (AbiReg::Gpr(2), Ty::Ptr, p_out),
            (AbiReg::Gpr(3), Ty::Ptr, p_init),
        ];
        let mut pre_insts = vec![
            Inst::Param { dst: p_in, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n_in, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p_out, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: p_init, ty: Ty::Ptr, reg: AbiReg::Gpr(3) },
        ];
        let mut a_init = [Val(0); 4];
        let mut b_init = [Val(0); 4];
        for k in 0..4 {
            a_init[k] = f.new_val(Ty::I32);
            b_init[k] = f.new_val(Ty::I32);
            if dynamic_init {
                pre_insts.push(Inst::Load { dst: a_init[k], ty: Ty::I32, ptr: p_init, off: (k * 4) as i32 });
                pre_insts.push(Inst::Load { dst: b_init[k], ty: Ty::I32, ptr: p_init, off: (16 + k * 4) as i32 });
            } else {
                pre_insts.push(Inst::Const { dst: a_init[k], ty: Ty::I32, val: 0 });
                pre_insts.push(Inst::Const { dst: b_init[k], ty: Ty::I32, val: 0 });
            }
        }
        f.blocks[b_pre.index()].insts = pre_insts;
        f.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);

        let p_phi = f.new_val(Ty::Ptr);
        let r_phi = f.new_val(Ty::I64);
        let a_phi: [Val; 4] = std::array::from_fn(|_| f.new_val(Ty::I32));
        let b_phi: [Val; 4] = std::array::from_fn(|_| f.new_val(Ty::I32));
        let p_next = f.new_val(Ty::Ptr);
        let r_next = f.new_val(Ty::I64);
        let a_next: [Val; 4] = std::array::from_fn(|_| f.new_val(Ty::I32));
        let b_next: [Val; 4] = std::array::from_fn(|_| f.new_val(Ty::I32));

        let mut hdr_phis = vec![
            crate::ir::Phi { dst: p_phi, ty: Ty::Ptr, args: vec![(b_pre, p_in), (b_body, p_next)] },
            crate::ir::Phi { dst: r_phi, ty: Ty::I64, args: vec![(b_pre, n_in), (b_body, r_next)] },
        ];
        for k in 0..4 {
            hdr_phis.push(crate::ir::Phi {
                dst: a_phi[k],
                ty: Ty::I32,
                args: vec![(b_pre, a_init[k]), (b_body, a_next[k])],
            });
        }
        for k in 0..4 {
            hdr_phis.push(crate::ir::Phi {
                dst: b_phi[k],
                ty: Ty::I32,
                args: vec![(b_pre, b_init[k]), (b_body, b_next[k])],
            });
        }
        f.blocks[b_hdr.index()].phis = hdr_phis;
        f.blocks[b_hdr.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::UGe,
            lhs: r_phi,
            imm: 4,
            then_bb: b_body,
            else_bb: b_exit,
        };

        let mut body_insts = Vec::new();
        for k in 0..4 {
            let ld = f.new_val(Ty::I8);
            let z = f.new_val(Ty::I32);
            body_insts.push(Inst::Load { dst: ld, ty: Ty::I8, ptr: p_phi, off: k as i32 });
            body_insts.push(Inst::ZExt { dst: z, src_ty: Ty::I8, dst_ty: Ty::I32, src: ld });
            body_insts.push(Inst::IntBin { dst: a_next[k], ty: Ty::I32, op: IntBinOp::Add, lhs: a_phi[k], rhs: z });
        }
        for k in 0..4 {
            body_insts.push(Inst::IntBin {
                dst: b_next[k],
                ty: Ty::I32,
                op: IntBinOp::Add,
                lhs: b_phi[k],
                rhs: a_next[k],
            });
        }
        body_insts.push(Inst::IntBinImm { dst: p_next, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p_phi, imm: 4 });
        body_insts.push(Inst::IntBinImm { dst: r_next, ty: Ty::I64, op: IntBinOp::Sub, lhs: r_phi, imm: 4 });
        f.blocks[b_body.index()].insts = body_insts;
        f.blocks[b_body.index()].term = Terminator::Jump(b_hdr);

        let mut exit_insts = Vec::new();
        for k in 0..4 {
            exit_insts.push(Inst::Store { ty: Ty::I32, ptr: p_out, off: (k * 4) as i32, val: a_phi[k] });
            exit_insts.push(Inst::Store { ty: Ty::I32, ptr: p_out, off: (16 + k * 4) as i32, val: b_phi[k] });
        }
        f.blocks[b_exit.index()].insts = exit_insts;
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![]);
        f.verify().unwrap();
        f
    };

    for dynamic_init in [false, true] {
        let f_ref = build("_adler_ref", 0, dynamic_init);
        let mut f_vec = build("_adler_vec", 1, dynamic_init);
        assert!(runs_of_stores(&mut f_vec, OptTarget::Arm64Macos) > 0, "adler2 SLP must fire (dyn={dynamic_init})");
        f_vec.verify().unwrap();
        let hdr_v128_phis = f_vec.blocks[1].phis.iter().filter(|p| p.ty == Ty::V128).count();
        let hdr_i32_phis = f_vec.blocks[1].phis.iter().filter(|p| p.ty == Ty::I32).count();
        assert_eq!(hdr_v128_phis, 2, "both a_vec & b_vec must promote to Phi<V128>:\n{}", crate::dump::text(&f_vec));
        assert_eq!(hdr_i32_phis, 0, "0 scalar I32 Phis should remain:\n{}", crate::dump::text(&f_vec));
        let body = &f_vec.blocks[2].insts;
        let vec_adds =
            body.iter().filter(|i| matches!(i, Inst::VecBin { elem: VecElem::I32, op: VecBinOp::Add, .. })).count();
        assert_eq!(vec_adds, 2, "body must emit 2x VecBin(I32, Add):\n{}", crate::dump::text(&f_vec));
        assert!(
            !body.iter().any(|i| matches!(i, Inst::IntBin { ty: Ty::I32, op: IntBinOp::Add, .. })),
            "body must have 0 scalar I32 Adds:\n{}",
            crate::dump::text(&f_vec)
        );
        assert!(
            !body.iter().any(|i| matches!(i, Inst::VecInsert { .. } | Inst::VecExtract { .. }))
                && !f_vec.blocks[1].insts.iter().any(|i| matches!(i, Inst::VecExtract { .. })),
            "hot loop (hdr+body) must have 0 VecInsert/VecExtract (sunk to exit!):\n{}",
            crate::dump::text(&f_vec)
        );
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use crate::vectorize::neon_tests::jit;
            use concorde_codegen::patch::sym_hash;
            let j =
                jit(vec![crate::emit_a64::compile_fn(&f_ref).unwrap(), crate::emit_a64::compile_fn(&f_vec).unwrap()]);
            let f0: extern "C" fn(*const u8, u64, *mut u32, *const u32) =
                unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
            let f1: extern "C" fn(*const u8, u64, *mut u32, *const u32) =
                unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
            let init: [u32; 8] = [1, 7, 13, 29, 100, 200, 300, 400];
            let buf: Vec<u8> = (0..5556usize).map(|i| (i.wrapping_mul(37).wrapping_add(11)) as u8).collect();
            for len in [0usize, 4, 8, 12, 16, 64, 5552] {
                let (mut o0, mut o1) = ([0u32; 8], [0u32; 8]);
                f0(buf.as_ptr(), len as u64, o0.as_mut_ptr(), init.as_ptr());
                f1(buf.as_ptr(), len as u64, o1.as_mut_ptr(), init.as_ptr());
                assert_eq!(o0, o1, "live JIT adler2 mismatch (dyn={dynamic_init}, len={len})");
            }
        }
    }
}

/// Wave 136 (`W136-11`): `fold_vec_packs` fuses:
/// 1. Rust 1.99 `vbslq_*` (`(m & t) | ((m ^ -1) & f)` and `(m & t) | (~m & f)`) -> 1-insn `VecBsl` (`bsl.16b`),
/// 2. `vgetq_lane_{u8,u16,u32}` (`Trunc(I8|I16|I32, [LShr] VecExtract(I64, v, h))`) -> direct `VecExtract` (`umov`),
///    while respecting SSE2-only gating on `X86_64Linux` and preserving `>= 3`-use `VecExtract(I64)` unpacks!
#[test]
fn wave136_fold_vbsl_and_narrow_vecextract_umov_live_jit() {
    let build = |name: &str, id: u32| -> SsaFn {
        let mut f = SsaFn::new(id, name.into());
        let b0 = f.new_block();
        let pm = f.new_val(Ty::Ptr);
        let pt = f.new_val(Ty::Ptr);
        let pf = f.new_val(Ty::Ptr);
        let po = f.new_val(Ty::Ptr);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, pm),
            (AbiReg::Gpr(1), Ty::Ptr, pt),
            (AbiReg::Gpr(2), Ty::Ptr, pf),
            (AbiReg::Gpr(3), Ty::Ptr, po),
        ];
        let vm = f.new_val(Ty::V128);
        let vt = f.new_val(Ty::V128);
        let vf = f.new_val(Ty::V128);
        let all1 = f.new_val(Ty::V128);
        let inv_m = f.new_val(Ty::V128);
        let a_mt = f.new_val(Ty::V128);
        let a_nf = f.new_val(Ty::V128);
        let res = f.new_val(Ty::V128);
        let lo64 = f.new_val(Ty::I64);
        let hi64 = f.new_val(Ty::I64);
        let lo_sh16 = f.new_val(Ty::I64);
        let hi_sh24 = f.new_val(Ty::I64);
        let hi_sh32 = f.new_val(Ty::I64);
        let lane_u16 = f.new_val(Ty::I16);
        let lane_u8 = f.new_val(Ty::I8);
        let lane_u32 = f.new_val(Ty::I32);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: pm, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pt, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: pf, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: po, ty: Ty::Ptr, reg: AbiReg::Gpr(3) },
            Inst::VecLoad { dst: vm, ptr: pm, off: 0 },
            Inst::VecLoad { dst: vt, ptr: pt, off: 0 },
            Inst::VecLoad { dst: vf, ptr: pf, off: 0 },
            Inst::VecConst { dst: all1, lo: u64::MAX, hi: u64::MAX },
            Inst::VecBin { dst: inv_m, elem: VecElem::I8, op: VecBinOp::Xor, lhs: vm, rhs: all1 },
            Inst::VecBin { dst: a_mt, elem: VecElem::I8, op: VecBinOp::And, lhs: vt, rhs: vm },
            Inst::VecBin { dst: a_nf, elem: VecElem::I8, op: VecBinOp::And, lhs: inv_m, rhs: vf },
            Inst::VecBin { dst: res, elem: VecElem::I8, op: VecBinOp::Or, lhs: a_nf, rhs: a_mt },
            Inst::VecStore { ptr: po, off: 0, val: res },
            Inst::VecExtract { dst: lo64, dst_ty: Ty::I64, elem: VecElem::I64, vec: res, lane: 0 },
            Inst::VecExtract { dst: hi64, dst_ty: Ty::I64, elem: VecElem::I64, vec: res, lane: 1 },
            Inst::IntBinImm { dst: lo_sh16, ty: Ty::I64, op: IntBinOp::LShr, lhs: lo64, imm: 16 },
            Inst::Trunc { dst: lane_u16, dst_ty: Ty::I16, src_ty: Ty::I64, src: lo_sh16 },
            Inst::IntBinImm { dst: hi_sh24, ty: Ty::I64, op: IntBinOp::LShr, lhs: hi64, imm: 24 },
            Inst::Trunc { dst: lane_u8, dst_ty: Ty::I8, src_ty: Ty::I64, src: hi_sh24 },
            Inst::IntBinImm { dst: hi_sh32, ty: Ty::I64, op: IntBinOp::LShr, lhs: hi64, imm: 32 },
            Inst::Trunc { dst: lane_u32, dst_ty: Ty::I32, src_ty: Ty::I64, src: hi_sh32 },
            Inst::Store { ty: Ty::I16, ptr: po, off: 16, val: lane_u16 },
            Inst::Store { ty: Ty::I8, ptr: po, off: 18, val: lane_u8 },
            Inst::Store { ty: Ty::I32, ptr: po, off: 20, val: lane_u32 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![]);
        f.verify().unwrap();
        f
    };

    let f_ref = build("_bsl_ref", 0);
    let mut f_arm = build("_bsl_arm", 1);
    assert!(runs_of_stores(&mut f_arm, OptTarget::Arm64Macos) > 0);
    f_arm.verify().unwrap();
    let arm_insts = &f_arm.blocks[0].insts;
    assert!(
        arm_insts.iter().any(|i| matches!(i, Inst::VecBsl { .. })),
        "must fuse VecBsl:\n{}",
        crate::dump::text(&f_arm)
    );
    assert!(
        !arm_insts.iter().any(|i| matches!(i, Inst::VecBin { op: VecBinOp::Or | VecBinOp::And | VecBinOp::Xor, .. })),
        "VecBsl fusion must eliminate And/Or/Xor:\n{}",
        crate::dump::text(&f_arm)
    );
    assert!(
        arm_insts.iter().any(|i| matches!(i, Inst::VecExtract { elem: VecElem::I16, lane: 1, .. }))
            && arm_insts.iter().any(|i| matches!(i, Inst::VecExtract { elem: VecElem::I8, lane: 11, .. }))
            && arm_insts.iter().any(|i| matches!(i, Inst::VecExtract { elem: VecElem::I32, lane: 3, .. })),
        "ARM64 must fold narrow lane extracts to VecExtract(I16/1, I8/11, I32/3):\n{}",
        crate::dump::text(&f_arm)
    );
    // SSE2-only X86_64Linux must fold VecBsl + I16 `pextrw`, while NOT emitting SSE4.1 `pextrb`/`pextrd` (lane != 0)!
    let mut f_x64 = build("_bsl_x64", 2);
    assert!(runs_of_stores(&mut f_x64, OptTarget::X86_64Linux) > 0);
    f_x64.verify().unwrap();
    assert!(f_x64.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBsl { .. })));
    assert!(f_x64.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecExtract { elem: VecElem::I16, lane: 1, .. })));
    assert!(
        !f_x64.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecExtract { elem: VecElem::I8, .. })),
        "X86_64Linux must not emit SSE4.1 pextrb"
    );
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use crate::vectorize::neon_tests::jit;
        use concorde_codegen::patch::sym_hash;
        let j = jit(vec![crate::emit_a64::compile_fn(&f_ref).unwrap(), crate::emit_a64::compile_fn(&f_arm).unwrap()]);
        let f0: extern "C" fn(*const u8, *const u8, *const u8, *mut u8) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
        let f1: extern "C" fn(*const u8, *const u8, *const u8, *mut u8) =
            unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
        let m: [u8; 16] =
            [0xAA, 0x55, 0xF0, 0x0F, 0xFF, 0x00, 0x3C, 0xC3, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF1];
        let t: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let fv: [u8; 16] = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116];
        let (mut o0, mut o1) = ([0u8; 24], [0u8; 24]);
        f0(m.as_ptr(), t.as_ptr(), fv.as_ptr(), o0.as_mut_ptr());
        f1(m.as_ptr(), t.as_ptr(), fv.as_ptr(), o1.as_mut_ptr());
        assert_eq!(o0, o1, "live JIT VecBsl + narrow VecExtract mismatch!");
    }
}

/// Wave 136 (`#4258`/`#4259` regression guard):
/// 1. Two `Phi<I64>` induction/address variables used by scalar ops inside the loop (`memchr::memmem`
///    `searcher_kind_neon` pointer IVs!) MUST NOT be vectorized into `fmov + ins + add.2d + 2x mov.d`.
/// 2. `glam` x86_64 `a3 += Vec3A` (`I64`-packed `F32` `Phi` pair added to folded `VecExtract(F32)` and repacked
///    via `Or(ZExt(Bitcast), Shl 32)`) MUST promote `a3` to `Phi<V128>` with `1x VecBin(FAdd)` & `0` scalar `FAdd`!
#[test]
fn wave136_regression_guards_memmem_ptr_ivs_and_glam_x64_packed_a3() {
    // 1. `memmem`-style loop with two `I64` address IVs used for memory loads inside the loop.
    {
        let mut f = SsaFn::new(0, "_memmem_ivs".into());
        let b_pre = f.new_block();
        let b_loop = f.new_block();
        let b_exit = f.new_block();
        let (p0_in, p1_in, end_in, out_p) =
            (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::Ptr));
        f.params = vec![
            (AbiReg::Gpr(0), Ty::I64, p0_in),
            (AbiReg::Gpr(1), Ty::I64, p1_in),
            (AbiReg::Gpr(2), Ty::I64, end_in),
            (AbiReg::Gpr(3), Ty::Ptr, out_p),
        ];
        f.blocks[b_pre.index()].insts = vec![
            Inst::Param { dst: p0_in, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p1_in, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: end_in, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: out_p, ty: Ty::Ptr, reg: AbiReg::Gpr(3) },
        ];
        f.blocks[b_pre.index()].term = Terminator::Jump(b_loop);
        let (p0, p1, p0n, p1n) = (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
        let (q0, q1, v0, v1, x) =
            (f.new_val(Ty::Ptr), f.new_val(Ty::Ptr), f.new_val(Ty::V128), f.new_val(Ty::V128), f.new_val(Ty::V128));
        f.blocks[b_loop.index()].phis = vec![
            crate::ir::Phi { dst: p0, ty: Ty::I64, args: vec![(b_pre, p0_in), (b_loop, p0n)] },
            crate::ir::Phi { dst: p1, ty: Ty::I64, args: vec![(b_pre, p1_in), (b_loop, p1n)] },
        ];
        f.blocks[b_loop.index()].insts = vec![
            Inst::Bitcast { dst: q0, dst_ty: Ty::Ptr, src: p0 },
            Inst::Bitcast { dst: q1, dst_ty: Ty::Ptr, src: p1 },
            Inst::VecLoad { dst: v0, ptr: q0, off: 0 },
            Inst::VecLoad { dst: v1, ptr: q1, off: 0 },
            Inst::VecBin { dst: x, elem: VecElem::I8, op: VecBinOp::Xor, lhs: v0, rhs: v1 },
            Inst::VecStore { ptr: out_p, off: 0, val: x },
            Inst::IntBinImm { dst: p0n, ty: Ty::I64, op: IntBinOp::Add, lhs: p0, imm: 16 },
            Inst::IntBinImm { dst: p1n, ty: Ty::I64, op: IntBinOp::Add, lhs: p1, imm: 16 },
        ];
        f.blocks[b_loop.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: p0n,
            rhs: end_in,
            then_bb: b_loop,
            else_bb: b_exit,
        };
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![]);
        f.verify().unwrap();
        runs_of_stores(&mut f, OptTarget::Arm64Macos);
        f.verify().unwrap();
        assert!(
            !f.blocks[b_loop.index()]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::VecBin { elem: VecElem::I64, op: VecBinOp::Add, .. })),
            "in-loop used I64 pointer IVs must NEVER vectorize into add.2d:\n{}",
            crate::dump::text(&f)
        );
    }

    // 2. `glam` x86_64 `a3 += Vec3A` with already-folded `VecExtract(F32)` and `I64`-packed `a3` Phis.
    {
        let mut f = SsaFn::new(1, "_glam_a3_x64".into());
        let b_pre = f.new_block();
        let b_hdr = f.new_block();
        let b_exit = f.new_block();
        let (p_in, n_in, p_out) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::Ptr));
        f.params =
            vec![(AbiReg::Gpr(0), Ty::Ptr, p_in), (AbiReg::Gpr(1), Ty::I64, n_in), (AbiReg::Gpr(2), Ty::Ptr, p_out)];
        let z64 = f.new_val(Ty::I64);
        f.blocks[b_pre.index()].insts = vec![
            Inst::Param { dst: p_in, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n_in, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p_out, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z64, ty: Ty::I64, val: 0 },
        ];
        f.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);

        let (p_cur, n_cur, a_lo, a_hi) =
            (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
        let (p_nxt, n_nxt, pk_lo, pk_hi) =
            (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
        f.blocks[b_hdr.index()].phis = vec![
            crate::ir::Phi { dst: p_cur, ty: Ty::Ptr, args: vec![(b_pre, p_in), (b_hdr, p_nxt)] },
            crate::ir::Phi { dst: n_cur, ty: Ty::I64, args: vec![(b_pre, n_in), (b_hdr, n_nxt)] },
            crate::ir::Phi { dst: a_lo, ty: Ty::I64, args: vec![(b_pre, z64), (b_hdr, pk_lo)] },
            crate::ir::Phi { dst: a_hi, ty: Ty::I64, args: vec![(b_pre, z64), (b_hdr, pk_hi)] },
        ];
        let dv = f.new_val(Ty::V128);
        let mut insts = vec![Inst::VecLoad { dst: dv, ptr: p_cur, off: 0 }];
        let mut unpack = [Val(0); 4];
        for (idx, src64) in [(0usize, a_lo), (2usize, a_hi)] {
            let t0 = f.new_val(Ty::I32);
            let f0 = f.new_val(Ty::F32);
            let sh = f.new_val(Ty::I64);
            let t1 = f.new_val(Ty::I32);
            let f1 = f.new_val(Ty::F32);
            insts.extend([
                Inst::Trunc { dst: t0, dst_ty: Ty::I32, src_ty: Ty::I64, src: src64 },
                Inst::Bitcast { dst: f0, dst_ty: Ty::F32, src: t0 },
                Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::LShr, lhs: src64, imm: 32 },
                Inst::Trunc { dst: t1, dst_ty: Ty::I32, src_ty: Ty::I64, src: sh },
                Inst::Bitcast { dst: f1, dst_ty: Ty::F32, src: t1 },
            ]);
            unpack[idx] = f0;
            unpack[idx + 1] = f1;
        }
        let mut sums = [Val(0); 4];
        for k in 0..4 {
            let ex = f.new_val(Ty::F32);
            let sm = f.new_val(Ty::F32);
            insts.push(Inst::VecExtract { dst: ex, dst_ty: Ty::F32, elem: VecElem::F32, vec: dv, lane: k as u8 });
            insts.push(Inst::FltBin { dst: sm, ty: Ty::F32, op: FltBinOp::FAdd, lhs: unpack[k], rhs: ex });
            sums[k] = sm;
        }
        for (lo_s, hi_s, pk_dst) in [(sums[0], sums[1], pk_lo), (sums[2], sums[3], pk_hi)] {
            let (b0, z0, b1, z1, sh1) =
                (f.new_val(Ty::I32), f.new_val(Ty::I64), f.new_val(Ty::I32), f.new_val(Ty::I64), f.new_val(Ty::I64));
            insts.extend([
                Inst::Bitcast { dst: b0, dst_ty: Ty::I32, src: lo_s },
                Inst::ZExt { dst: z0, src_ty: Ty::I32, dst_ty: Ty::I64, src: b0 },
                Inst::Bitcast { dst: b1, dst_ty: Ty::I32, src: hi_s },
                Inst::ZExt { dst: z1, src_ty: Ty::I32, dst_ty: Ty::I64, src: b1 },
                Inst::IntBinImm { dst: sh1, ty: Ty::I64, op: IntBinOp::Shl, lhs: z1, imm: 32 },
                Inst::IntBin { dst: pk_dst, ty: Ty::I64, op: IntBinOp::Or, lhs: z0, rhs: sh1 },
            ]);
        }
        insts.push(Inst::IntBinImm { dst: p_nxt, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p_cur, imm: 16 });
        insts.push(Inst::IntBinImm { dst: n_nxt, ty: Ty::I64, op: IntBinOp::Sub, lhs: n_cur, imm: 1 });
        f.blocks[b_hdr.index()].insts = insts;
        f.blocks[b_hdr.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: n_nxt, imm: 0, then_bb: b_hdr, else_bb: b_exit };
        f.blocks[b_exit.index()].insts = vec![
            Inst::Store { ty: Ty::I64, ptr: p_out, off: 0, val: pk_lo },
            Inst::Store { ty: Ty::I64, ptr: p_out, off: 8, val: pk_hi },
        ];
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![]);
        f.verify().unwrap();
        for tgt in [OptTarget::X86_64Macos, OptTarget::Arm64Macos] {
            let mut fv = f.clone();
            assert!(runs_of_stores(&mut fv, tgt) > 0, "glam a3 must vectorize on {tgt:?}");
            fv.verify().unwrap();
            assert!(
                fv.blocks[b_hdr.index()].phis.iter().any(|p| p.ty == Ty::V128),
                "glam a3 must promote to Phi<V128> on {tgt:?}:\n{}",
                crate::dump::text(&fv)
            );
            assert!(
                !fv.blocks[b_hdr.index()].insts.iter().any(|i| matches!(i, Inst::FltBin { op: FltBinOp::FAdd, .. })),
                "glam a3 must have 0 scalar FAdd in loop on {tgt:?}:\n{}",
                crate::dump::text(&fv)
            );
        }
    }
}
