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
