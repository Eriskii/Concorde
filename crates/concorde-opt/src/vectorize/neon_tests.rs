//! Every vector instruction as ARM64 machine code, run and compared with the interpreter.

use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::ir::{Caps, ModuleBuf, NativeFn};
use concorde_codegen::jit::{JitConfig, JitImage};
use concorde_codegen::opcodes::*;
use concorde_codegen::patch::sym_hash;
use concorde_gpu::MetalContext;

use super::interp::{eval, lanes};
use super::target::{VecOp, supports};
use crate::OptTarget;
use crate::emit_a64::compile_fn;
use crate::ir::*;

/// The functions as callable code, named `_f0`, `_f1`, ..
pub fn jit(fns: Vec<NativeFn>) -> JitImage {
    let ctx = MetalContext::host_only();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 4096, funcs: fns.len().max(1), blocks: 4096 }).expect("ModuleBuf");
    for _ in &fns {
        let fid = m.declare_func();
        let mut fb = FuncBuilder::new(&mut m, fid, 0);
        fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
        fb.finish();
    }
    m.names = (0..fns.len()).map(|i| format!("_f{i}").into()).collect();
    m.native_fns = fns.into_iter().map(Some).collect();
    JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage::load")
}

/// Makes `f` return `n`, so that the linker does not merge it with another function of the same code.
fn numbered(mut f: SsaFn, n: usize) -> SsaFn {
    let c = push(&mut f, Ty::I64, |dst| Inst::Const { dst, ty: Ty::I64, val: n as u64 });
    f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c)]);
    f
}

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Lanes of `e`: small numbers, extremes and random bits (for floats also infinities, NaN, signed zeros).
    fn vec(&mut self, e: VecElem) -> u128 {
        let b = e.bits();
        (0..128 / b).fold(0, |v, i| {
            let ones = (1u128 << b) - 1;
            let x = match (self.next() % 8, e) {
                (0, _) => 0,
                (1, VecElem::F32) => f32::NAN.to_bits() as u128,
                (1, VecElem::F64) => f64::NAN.to_bits() as u128,
                (2, VecElem::F32) => f32::INFINITY.to_bits() as u128,
                (2, VecElem::F64) => f64::INFINITY.to_bits() as u128,
                (3..=5, VecElem::F32) => ((self.next() as i32 >> 12) as f32 / 16.0).to_bits() as u128,
                (3..=5, VecElem::F64) => ((self.next() as i32 >> 8) as f64 / 64.0).to_bits() as u128,
                (1, _) => ones,
                (2, _) => 1 << (b - 1),
                (3, _) => (1 << (b - 1)) - 1,
                (4, _) => (self.next() % 5) as u128,
                _ => self.next() as u128,
            };
            v | ((x & ones) << (i * b))
        })
    }
}

fn all_ops() -> Vec<VecOp> {
    use VecBinOp::*;
    use VecUnOp as U;
    let mut v: Vec<VecOp> = [
        Add, Sub, Mul, And, Or, Xor, MinS, MaxS, MinU, MaxU, CmEq, CmGtS, CmLtS, CmGtU, CmGeS, CmGeU, FAdd, FSub, FMul,
        FDiv, FMin, FMax, AddP, MulWideLoS, MulWideLoU, MulWideHiS, MulWideHiU, ZipLo, ZipHi, UnzipEven, UnzipOdd, Shl,
        LShr, AShr, AbsDiffU, AbsDiffS, AddSatS, AddSatU, SubSatS, SubSatU, FNarrow,
    ]
    .map(VecOp::Bin)
    .to_vec();
    v.extend(
        [
            U::Abs,
            U::Neg,
            U::Not,
            U::ExtLoS,
            U::ExtLoU,
            U::ExtHiS,
            U::ExtHiU,
            U::FExtLo,
            U::FExtHi,
            U::Popcnt,
            U::AddPairsWideS,
            U::AddPairsWideU,
            U::FSqrt,
            U::Reverse,
            U::Clz,
            U::Bswap,
            U::IntToFltS,
            U::IntToFltU,
            U::FltToIntS,
            U::FltToIntU,
        ]
        .map(VecOp::Un),
    );
    for n in [0, 1, 5, 7, 13, 31, 63] {
        v.extend([U::ShlImm(n), U::SShrImm(n), U::UShrImm(n)].map(VecOp::Un));
    }
    v.extend([VecRedOp::MinS, VecRedOp::MaxS, VecRedOp::MinU, VecRedOp::MaxU].map(VecOp::Reduce));
    v.extend([VecOp::ReduceAdd, VecOp::AnyTrue, VecOp::FirstTrue, VecOp::Ext, VecOp::Tbl]);
    v
}

const ELEMS: [VecElem; 6] = [VecElem::I8, VecElem::I16, VecElem::I32, VecElem::I64, VecElem::F32, VecElem::F64];

/// `fn(p)`: loads the vectors at `p`, `p + 16`, `p + 32`, applies what `body` appends, stores its result at `p + 48`.
fn unary_fn(body: &dyn Fn(&mut SsaFn, [Val; 3]) -> Val) -> SsaFn {
    let mut f = SsaFn::new(0, "f".into());
    let b = f.new_block();
    let p = f.new_val(Ty::Ptr);
    f.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
    let v = [0, 16, 32].map(|off| {
        let dst = f.new_val(Ty::V128);
        f.blocks[0].insts.push(Inst::VecLoad { dst, ptr: p, off });
        dst
    });
    let r = body(&mut f, v);
    let ty = f.val_ty(r);
    let store = if ty == Ty::V128 {
        Inst::VecStore { ptr: p, off: 48, val: r }
    } else {
        Inst::Store { ty, ptr: p, off: 48, val: r }
    };
    f.blocks[0].insts.push(store);
    f.blocks[b.index()].term = Terminator::Ret(Vec::new());
    f
}

fn push(f: &mut SsaFn, ty: Ty, make: impl FnOnce(Val) -> Inst) -> Val {
    let dst = f.new_val(ty);
    f.blocks[0].insts.push(make(dst));
    dst
}

fn one_op(op: VecOp, elem: VecElem) -> SsaFn {
    unary_fn(&|f, [a, b, _]| match op {
        VecOp::Bin(op) => push(f, Ty::V128, |dst| Inst::VecBin { dst, elem, op, lhs: a, rhs: b }),
        VecOp::Un(op) => push(f, Ty::V128, |dst| Inst::VecUn { dst, elem, op, src: a }),
        VecOp::Reduce(op) => push(f, elem.scalar_ty(), |dst| Inst::VecReduce { dst, elem, op, vec: a }),
        VecOp::ReduceAdd => {
            let dst_ty = elem.scalar_ty();
            push(f, dst_ty, |dst| Inst::VecReduceAdd { dst, dst_ty, elem, vec: a })
        }
        VecOp::AnyTrue => {
            let any = push(f, Ty::I64, |dst| Inst::VecAnyTrue { dst, vec: a });
            push(f, Ty::I8, |dst| Inst::ICmpImm { dst, ty: Ty::I64, op: ICmpOp::Ne, lhs: any, imm: 0 })
        }
        VecOp::FirstTrue => {
            let mask = push(f, Ty::V128, |dst| Inst::VecBin { dst, elem, op: VecBinOp::CmEq, lhs: a, rhs: b });
            push(f, Ty::I64, |dst| Inst::VecFirstTrue { dst, elem, mask })
        }
        VecOp::Ext => push(f, Ty::V128, |dst| Inst::VecExt { dst, lo: a, hi: b, amt: elem.bits() as u8 / 8 }),
        VecOp::Tbl => push(f, Ty::V128, |dst| Inst::VecTbl { dst, table: a, idx: b }),
        VecOp::Lane | VecOp::Low | VecOp::Const => unreachable!(),
    })
}

/// What the function of [`unary_fn`] stores, by the interpreter, with the lane type NaNs of the result are found by.
fn want(f: &SsaFn, input: &[u128; 3]) -> (Ty, u128) {
    let mut vals = vec![0u128; f.val_ty.len()];
    let mut n = 0;
    for i in &f.blocks[0].insts {
        match *i {
            Inst::VecLoad { dst, .. } => {
                vals[dst.index()] = input[n];
                n += 1;
            }
            Inst::VecStore { val, .. } => return (Ty::V128, vals[val.index()]),
            Inst::Store { ty, val, .. } => return (ty, vals[val.index()]),
            _ => {
                let v = eval(f, i, &|v| vals[v.index()]).unwrap();
                vals[i.dst().unwrap().index()] = v;
            }
        }
    }
    unreachable!()
}

/// `a` and `b` are the same up to which NaN a floating-point lane holds.
fn same(e: VecElem, a: u128, b: u128) -> bool {
    let nan = |v: u128| match e {
        VecElem::F32 => f32::from_bits(v as u32).is_nan(),
        VecElem::F64 => f64::from_bits(v as u64).is_nan(),
        _ => false,
    };
    a == b || e.is_float() && lanes(e, a).iter().zip(&lanes(e, b)).all(|(&x, &y)| x == y || nan(x) && nan(y))
}

fn check(name: &str, e: VecElem, jit: &mut JitImage, n: usize, f: &SsaFn, input: [u128; 3]) {
    let mut buf = [input[0], input[1], input[2], 0];
    let id = jit.call_i64(sym_hash(&format!("_f{n}")), buf.as_mut_ptr() as i64, 0).unwrap();
    assert_eq!(id, n as i64);
    let (ty, w) = want(f, &input);
    let got = if ty == Ty::V128 { buf[3] } else { buf[3] & ty.mask_u64() as u128 };
    let res = [VecElem::F32, VecElem::F64].into_iter().any(|r| e.is_float() && same(r, w, got));
    assert!(w == got || res, "{name} of {:x?} is {got:#x}, not {w:#x}", input);
}

#[test]
fn every_supported_operation_computes_what_the_ir_says() {
    let mut cases = Vec::new();
    for op in all_ops() {
        for e in ELEMS {
            // A pairwise floating-point sum of a whole vector has no scalar counterpart.
            if supports(OptTarget::Arm64Macos, op, e) && !(op == VecOp::ReduceAdd && e.is_float()) {
                cases.push((op, e, numbered(one_op(op, e), cases.len())));
            }
        }
    }
    assert!(cases.len() > 250);
    let code = cases.iter().map(|(op, e, f)| compile_fn(f).unwrap_or_else(|| panic!("no code for {op:?} {e:?}")));
    let mut j = jit(code.collect());
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    for (n, (op, e, f)) in cases.iter().enumerate() {
        for _ in 0..200 {
            let input = [r.vec(*e), r.vec(*e), r.vec(*e)];
            if matches!(op, VecOp::Bin(VecBinOp::FMin | VecBinOp::FMax)) {
                let bad = lanes(*e, input[0]).iter().zip(lanes(*e, input[1])).any(|(&a, b)| {
                    let x = [a, b].map(|v| super::interp::vec_bin(*e, VecBinOp::CmEq, v, v) & 1 == 0);
                    x[0] || x[1] || super::interp::vec_bin(*e, VecBinOp::CmEq, a, b) & 1 == 1
                });
                if bad {
                    continue;
                }
            }
            check(&format!("{op:?} {e:?}"), *e, &mut j, n, f, input);
        }
    }
}

/// Pairs and triples of operations that selection merges into one instruction.
#[test]
fn merged_operations_compute_the_same() {
    type Body = Box<dyn Fn(&mut SsaFn, [Val; 3]) -> Val>;
    let bin = |f: &mut SsaFn, elem, op, lhs, rhs| push(f, Ty::V128, |dst| Inst::VecBin { dst, elem, op, lhs, rhs });
    let un = |f: &mut SsaFn, elem, op, src| push(f, Ty::V128, |dst| Inst::VecUn { dst, elem, op, src });
    use VecBinOp as B;
    use VecUnOp as U;
    let mut cases: Vec<(String, VecElem, Body)> = Vec::new();
    for e in [VecElem::I8, VecElem::I16, VecElem::I32] {
        let w = e.widen().unwrap();
        for acc in [B::Add, B::Sub] {
            for swap in [false, true] {
                let put = move |f: &mut SsaFn, e, a, x| if swap { bin(f, e, acc, x, a) } else { bin(f, e, acc, a, x) };
                cases.push((
                    format!("{acc:?}(mul) {e:?} {swap}"),
                    e,
                    Box::new(move |f, [a, b, c]| {
                        let m = bin(f, e, B::Mul, a, b);
                        put(f, e, c, m)
                    }),
                ));
                for m in [B::MulWideLoS, B::MulWideLoU, B::MulWideHiS, B::MulWideHiU] {
                    cases.push((
                        format!("{acc:?}({m:?}) {e:?} {swap}"),
                        e,
                        Box::new(move |f, [a, b, c]| {
                            let m = bin(f, e, m, a, b);
                            put(f, w, c, m)
                        }),
                    ));
                }
                for u in [U::ExtLoS, U::ExtLoU, U::ExtHiS, U::ExtHiU, U::AddPairsWideS, U::AddPairsWideU] {
                    cases.push((
                        format!("{acc:?}({u:?}) {e:?} {swap}"),
                        e,
                        Box::new(move |f, [a, _, c]| {
                            let m = un(f, e, u, a);
                            put(f, w, c, m)
                        }),
                    ));
                }
            }
        }
        for k in [1, 3, 7] {
            for u in [U::SShrImm(k), U::UShrImm(k)] {
                cases.push((
                    format!("add({u:?}) {e:?}"),
                    e,
                    Box::new(move |f, [a, b, _]| {
                        let s = un(f, e, u, a);
                        bin(f, e, B::Add, b, s)
                    }),
                ));
            }
            for same in [true, false] {
                cases.push((
                    format!("rotate {e:?} by {k}, same source {same}"),
                    e,
                    Box::new(move |f, [a, b, _]| {
                        let l = un(f, e, U::ShlImm(k), a);
                        let r = un(f, e, U::UShrImm(e.bits() as u8 - k), if same { a } else { b });
                        bin(f, e, B::Or, r, l)
                    }),
                ));
            }
        }
        for op in [B::And, B::Or, B::Xor] {
            cases.push((
                format!("{op:?} not"),
                e,
                Box::new(move |f, [a, b, _]| {
                    let n = un(f, e, U::Not, a);
                    bin(f, e, op, n, b)
                }),
            ));
        }
    }
    for e in [VecElem::F32, VecElem::F64] {
        let ty = e.scalar_ty();
        let lane =
            move |f: &mut SsaFn, vec, lane| push(f, ty, |dst| Inst::VecExtract { dst, dst_ty: ty, elem: e, vec, lane });
        for swap in [false, true] {
            cases.push((
                format!("{e:?} times a lane, {swap}"),
                e,
                Box::new(move |f, [a, b, c]| {
                    let x = lane(f, a, 1);
                    let s = push(f, Ty::V128, |dst| Inst::VecSplat { dst, elem: e, src: x });
                    let (l, r) = if swap { (s, b) } else { (b, s) };
                    let (p, q) = (bin(f, e, B::FMul, l, r), bin(f, e, B::FMul, c, s));
                    bin(f, e, B::FAdd, p, q)
                }),
            ));
        }
        // Two scalars side by side, the first one also needed later or not. (The upper lanes are cut off.)
        for again in [false, true] {
            cases.push((
                format!("two {e:?} side by side, {again}"),
                e,
                Box::new(move |f, [a, b, c]| {
                    let (x, y) = (lane(f, a, 1), lane(f, b, 1));
                    let low = push(f, Ty::V128, |dst| Inst::VecLow { dst, elem: e, val: x });
                    let v = push(f, Ty::V128, |dst| Inst::VecInsert { dst, elem: e, vec: low, lane: 1, val: y });
                    let v = if e == VecElem::F32 { bin(f, e, B::ZipLo, v, c) } else { v };
                    if again {
                        let x = lane(f, low, 0);
                        let x = push(f, Ty::V128, |dst| Inst::VecSplat { dst, elem: e, src: x });
                        bin(f, e, B::ZipHi, x, v)
                    } else {
                        v
                    }
                }),
            ));
        }
        cases.push((
            format!("{e:?} stored from lane 0"),
            e,
            Box::new(move |f, [a, b, _]| {
                let v = bin(f, e, B::FAdd, a, b);
                lane(f, v, 0)
            }),
        ));
    }
    for e in [VecElem::I8, VecElem::I16, VecElem::I32, VecElem::I64] {
        cases.push((
            format!("low {e:?}"),
            e,
            Box::new(move |f, [a, b, _]| {
                let ty = e.scalar_ty();
                let x = push(f, ty, |dst| Inst::VecExtract { dst, dst_ty: ty, elem: e, vec: a, lane: 1 });
                let low = push(f, Ty::V128, |dst| Inst::VecLow { dst, elem: e, val: x });
                let s = bin(f, e, B::Add, low, b);
                push(f, ty, |dst| Inst::VecExtract { dst, dst_ty: ty, elem: e, vec: s, lane: 0 })
            }),
        ));
    }
    let fns: Vec<SsaFn> = cases.iter().enumerate().map(|(n, c)| numbered(unary_fn(&c.2), n)).collect();
    let mut j = jit(fns.iter().map(|f| compile_fn(f).expect("code")).collect());
    let mut r = Rng(77);
    for (n, ((name, e, _), f)) in cases.iter().zip(&fns).enumerate() {
        for _ in 0..100 {
            check(name, *e, &mut j, n, f, [r.vec(*e), r.vec(*e), r.vec(*e)]);
        }
    }
}

#[test]
fn constants_and_splats() {
    let consts: Vec<(u64, u64)> = vec![
        (0, 0),
        (u64::MAX, u64::MAX),
        (0x0101_0101_0101_0101, 0x0101_0101_0101_0101),
        (0x00FF_00FF_00FF_00FF, 0x00FF_00FF_00FF_00FF),
        (0x0000_0012_0000_0012, 0x0000_0012_0000_0012),
        (0x0034_0000_0034_0000, 0x0034_0000_0034_0000),
        (0xFFFF_EDFF_FFFF_EDFF, 0xFFFF_EDFF_FFFF_EDFF),
        (0x1200_1200_1200_1200, 0x1200_1200_1200_1200),
        (0xFFED_FFED_FFED_FFED, 0xFFED_FFED_FFED_FFED),
        (0x3F80_0000_3F80_0000, 0x3F80_0000_3F80_0000),
        (0xC1F8_0000_C1F8_0000, 0xC1F8_0000_C1F8_0000),
        (0x3E00_0000_3E00_0000, 0x3E00_0000_3E00_0000),
        (0x3E01_0000_3E01_0000, 0x3E01_0000_3E01_0000),
        (1.0f64.to_bits(), 1.0f64.to_bits()),
        ((-0.125f64).to_bits(), (-0.125f64).to_bits()),
        (31.0f64.to_bits(), 31.0f64.to_bits()),
        (1000.5f64.to_bits(), 1000.5f64.to_bits()),
        (0xFF00_0000_00FF_FF00, 0xFF00_0000_00FF_FF00),
        (0x0706_0504_0302_0100, 0x0F0E_0D0C_0B0A_0908),
        (0, 1),
        (0x1234_5678_9ABC_DEF0, 0x1234_5678_9ABC_DEF0),
    ];
    let mut fns: Vec<SsaFn> = consts
        .iter()
        .map(|&(lo, hi)| unary_fn(&|f, _| push(f, Ty::V128, |dst| Inst::VecConst { dst, lo, hi })))
        .collect();
    for e in ELEMS {
        for val in [0u64, 1, 2, 0x55, 0x80, 0x100, u64::MAX, 0x3F80_0000, 1.5f64.to_bits(), 0xFFFF_FFFE] {
            let ty = e.scalar_ty();
            let val = val & ty.mask_u64();
            fns.push(unary_fn(&|f, _| {
                let c = push(f, ty, |dst| Inst::Const { dst, ty, val });
                push(f, Ty::V128, |dst| Inst::VecSplat { dst, elem: e, src: c })
            }));
        }
    }
    let fns: Vec<SsaFn> = fns.into_iter().enumerate().map(|(n, f)| numbered(f, n)).collect();
    let mut j = jit(fns.iter().map(|f| compile_fn(f).expect("code")).collect());
    for (n, f) in fns.iter().enumerate() {
        check(&format!("constant {n}"), VecElem::I8, &mut j, n, f, [1, 2, 3]);
    }
}

/// `VecBsl` and `NeonAcc` with every register the same or shared with an input that is used again.
#[test]
fn tied_registers_keep_values_that_live_on() {
    let f = unary_fn(&|f, [a, b, c]| {
        let e = VecElem::I16;
        let bin = |f: &mut SsaFn, op, lhs, rhs| push(f, Ty::V128, |dst| Inst::VecBin { dst, elem: e, op, lhs, rhs });
        let m = bin(f, VecBinOp::Mul, a, a);
        let x = bin(f, VecBinOp::Add, a, m); // mla with the accumulator also a factor
        let n = bin(f, VecBinOp::Mul, x, b);
        let y = bin(f, VecBinOp::Sub, c, n);
        let s = push(f, Ty::V128, |dst| Inst::VecBsl { dst, mask: y, tval: x, fval: y });
        let t = bin(f, VecBinOp::Xor, s, a);
        let u = bin(f, VecBinOp::Xor, t, c);
        bin(f, VecBinOp::Add, u, x)
    });
    let f = numbered(f, 0);
    let mut j = jit(vec![compile_fn(&f).unwrap()]);
    let mut r = Rng(5);
    for _ in 0..500 {
        check("tied", VecElem::I16, &mut j, 0, &f, [r.vec(VecElem::I16), r.vec(VecElem::I16), r.vec(VecElem::I16)]);
    }
}
