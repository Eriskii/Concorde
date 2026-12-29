//! An interpreter for [`SsaFn`] (tests only): the reference that vectorized functions and their machine code are compared
//! with. Memory is a set of separate regions with made-up addresses, so that an access outside one, or a store to a
//! read-only one, is an error and not a wrong value.

use crate::ir::*;

/// Bytes at made-up addresses.
#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    pub base: u64,
    pub data: Vec<u8>,
    pub writable: bool,
}

/// How a function ended, with the calls it made.
#[derive(Clone, Debug, PartialEq)]
pub enum End {
    Ret(Vec<u128>),
    Trap,
    /// Reached `Unreachable` (after a call that does not return).
    Stopped,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    pub end: End,
    pub calls: Vec<(CallTarget, Vec<u128>)>,
    /// Instructions executed.
    pub steps: u64,
}

/// The regions, every access so far (address, length, whether it is a store), and the pages of [`PAGE`] bytes that may
/// only be read, by number.
pub struct Mem(pub Vec<Region>, pub Vec<(u64, usize, bool)>, pub Vec<u64>);

/// Bytes whose protection is the same. (No target has smaller pages.)
pub const PAGE: u64 = 4096;
/// Where the stack slots are while a function runs, this far apart.
const FRAME: u64 = 0x7000_0000;
const APART: u64 = 0x1_0000;

impl Mem {
    pub fn new(regions: Vec<Region>) -> Mem {
        Mem(regions, Vec::new(), Vec::new())
    }

    fn at(&mut self, addr: u64, len: usize, write: bool) -> Result<&mut [u8], String> {
        self.1.push((addr, len, write));
        let last = addr.wrapping_add(len as u64 - 1);
        if write && self.2.iter().any(|&p| p == addr / PAGE || p == last / PAGE) {
            return Err(format!("store of {len} bytes to a read-only page at {addr:#x}"));
        }
        for r in &mut self.0 {
            let off = addr.wrapping_sub(r.base);
            if off <= r.data.len() as u64 && r.data.len() as u64 - off >= len as u64 {
                if write && !r.writable {
                    return Err(format!("store of {len} bytes to read-only {addr:#x}"));
                }
                return Ok(&mut r.data[off as usize..off as usize + len]);
            }
        }
        Err(format!("{} of {len} bytes at {addr:#x} is outside every region", if write { "store" } else { "load" }))
    }

    fn load(&mut self, addr: u64, len: usize) -> Result<u128, String> {
        let mut b = [0u8; 16];
        b[..len].copy_from_slice(self.at(addr, len, false)?);
        Ok(u128::from_le_bytes(b))
    }

    fn store(&mut self, addr: u64, len: usize, v: u128) -> Result<(), String> {
        self.at(addr, len, true)?.copy_from_slice(&v.to_le_bytes()[..len]);
        Ok(())
    }
}

fn mask(ty: Ty) -> u128 {
    if ty.bits() == 128 { u128::MAX } else { (1 << ty.bits()) - 1 }
}

fn sext(v: u128, bits: u32) -> i128 {
    ((v << (128 - bits)) as i128) >> (128 - bits)
}

fn flt(ty: Ty, v: u128) -> f64 {
    if ty == Ty::F32 { f32::from_bits(v as u32) as f64 } else { f64::from_bits(v as u64) }
}

/// NaNs as one value: which NaN an operation gives is not specified.
fn canon(ty: Ty, v: u128) -> u128 {
    match ty {
        Ty::F32 if f32::from_bits(v as u32).is_nan() => f32::NAN.to_bits() as u128,
        Ty::F64 if f64::from_bits(v as u64).is_nan() => f64::NAN.to_bits() as u128,
        _ => v,
    }
}

fn flt_bin(ty: Ty, op: FltBinOp, a: u128, b: u128) -> u128 {
    macro_rules! f {
        ($t:ty, $u:ty) => {{
            let (a, b) = (<$t>::from_bits(a as $u), <$t>::from_bits(b as $u));
            let r = match op {
                FltBinOp::FAdd => a + b,
                FltBinOp::FSub => a - b,
                FltBinOp::FMul => a * b,
                FltBinOp::FDiv => a / b,
            };
            canon(ty, r.to_bits() as u128)
        }};
    }
    if ty == Ty::F32 { f!(f32, u32) } else { f!(f64, u64) }
}

fn sqrt(ty: Ty, a: u128) -> u128 {
    let r = if ty == Ty::F32 {
        f32::from_bits(a as u32).sqrt().to_bits() as u128
    } else {
        f64::from_bits(a as u64).sqrt().to_bits() as u128
    };
    canon(ty, r)
}

pub fn int_bin(ty: Ty, op: IntBinOp, a: u128, b: u128) -> Option<u128> {
    let bits = ty.bits();
    let (a, b) = (a & mask(ty), b & mask(ty));
    let (sa, sb) = (sext(a, bits), sext(b, bits));
    let sh = (b % bits as u128) as u32;
    Some(
        match op {
            IntBinOp::Add => a.wrapping_add(b),
            IntBinOp::Sub => a.wrapping_sub(b),
            IntBinOp::Mul => a.wrapping_mul(b),
            IntBinOp::UDiv => a.checked_div(b)?,
            IntBinOp::URem => a.checked_rem(b)?,
            IntBinOp::SDiv => sa.checked_div(sb)? as u128,
            IntBinOp::SRem => sa.checked_rem(sb)? as u128,
            IntBinOp::And => a & b,
            IntBinOp::Or => a | b,
            IntBinOp::Xor => a ^ b,
            IntBinOp::Shl => a << sh,
            IntBinOp::LShr => a >> sh,
            IntBinOp::AShr => (sa >> sh) as u128,
            IntBinOp::MulHU => (a * b) >> bits,
            IntBinOp::MulHS => ((sa * sb) >> bits) as u128,
            IntBinOp::Ror => {
                if sh == 0 {
                    a
                } else {
                    (a >> sh) | (a << (bits - sh))
                }
            }
        } & mask(ty),
    )
}

fn int_un(ty: Ty, op: IntUnOp, a: u128) -> u128 {
    let (a, bits) = (a & mask(ty), ty.bits());
    match op {
        IntUnOp::Neg => a.wrapping_neg() & mask(ty),
        IntUnOp::Not => !a & mask(ty),
        IntUnOp::Clz => (a.leading_zeros() - (128 - bits)) as u128,
        IntUnOp::Rbit => a.reverse_bits() >> (128 - bits),
        IntUnOp::Bswap => a.swap_bytes() >> (128 - bits),
        IntUnOp::Popcnt => a.count_ones() as u128,
    }
}

pub fn icmp(ty: Ty, op: ICmpOp, a: u128, b: u128) -> bool {
    let (a, b) = (a & mask(ty), b & mask(ty));
    let (sa, sb) = (sext(a, ty.bits()), sext(b, ty.bits()));
    match op {
        ICmpOp::Eq => a == b,
        ICmpOp::Ne => a != b,
        ICmpOp::ULt => a < b,
        ICmpOp::ULe => a <= b,
        ICmpOp::UGt => a > b,
        ICmpOp::UGe => a >= b,
        ICmpOp::SLt => sa < sb,
        ICmpOp::SLe => sa <= sb,
        ICmpOp::SGt => sa > sb,
        ICmpOp::SGe => sa >= sb,
    }
}

fn fcmp(op: FCmpOp, a: f64, b: f64) -> bool {
    match op {
        FCmpOp::Eq => a == b,
        FCmpOp::Ne => a != b,
        FCmpOp::Lt => a < b,
        FCmpOp::Le => a <= b,
        FCmpOp::Gt => a > b,
        FCmpOp::Ge => a >= b,
    }
}

fn int_to_flt(ty: Ty, src_ty: Ty, signed: bool, v: u128) -> u128 {
    let v = v & mask(src_ty);
    let s = sext(v, src_ty.bits());
    match (ty, signed) {
        (Ty::F32, true) => (s as f32).to_bits() as u128,
        (Ty::F32, false) => (v as f32).to_bits() as u128,
        (_, true) => (s as f64).to_bits() as u128,
        (_, false) => (v as f64).to_bits() as u128,
    }
}

/// Rust's saturating `as`.
fn flt_to_int(ty: Ty, src_ty: Ty, signed: bool, v: u128) -> u128 {
    let x = flt(src_ty, v);
    let r = match (ty, signed) {
        (Ty::I8, true) => x as i8 as u128,
        (Ty::I8, false) => x as u8 as u128,
        (Ty::I16, true) => x as i16 as u128,
        (Ty::I16, false) => x as u16 as u128,
        (Ty::I32, true) => x as i32 as u128,
        (Ty::I32, false) => x as u32 as u128,
        (_, true) => x as i64 as u128,
        (_, false) => x as u64 as u128,
    };
    r & mask(ty)
}

// ── Vector values ────────────────────────────────────────────────────────────────────────────────────────

pub fn lanes(e: VecElem, v: u128) -> Vec<u128> {
    let b = e.bits();
    (0..128 / b).map(|i| (v >> (i * b)) & ((1 << b) - 1)).collect()
}

pub fn pack(e: VecElem, l: &[u128]) -> u128 {
    assert_eq!(l.len(), e.lanes() as usize);
    l.iter().enumerate().fold(0, |v, (i, &x)| v | ((x & ((1 << e.bits()) - 1)) << (i as u32 * e.bits())))
}

pub fn vec_bin(e: VecElem, op: VecBinOp, a: u128, b: u128) -> u128 {
    use VecBinOp as B;
    let ty = e.scalar_ty();
    let (la, lb) = (lanes(e, a), lanes(e, b));
    let n = la.len();
    let bits = e.bits();
    let each = |f: &dyn Fn(u128, u128) -> u128| pack(e, &(0..n).map(|i| f(la[i], lb[i])).collect::<Vec<_>>());
    let test = |f: &dyn Fn(u128, u128) -> bool| each(&|x, y| if f(x, y) { u128::MAX } else { 0 });
    let int = |op| each(&|x, y| int_bin(ty, op, x, y).unwrap());
    let cmp =
        |iop, fop| test(&|x, y| if e.is_float() { fcmp(fop, flt(ty, x), flt(ty, y)) } else { icmp(ty, iop, x, y) });
    let clamp_s = |v: i128| v.clamp(-(1 << (bits - 1)), (1 << (bits - 1)) - 1) as u128;
    let clamp_u = |v: i128| v.clamp(0, (1 << bits) - 1) as u128;
    let sum = |x: u128, y: u128| {
        if e.is_float() { flt_bin(ty, FltBinOp::FAdd, x, y) } else { x.wrapping_add(y) }
    };
    let wide = |hi: usize, signed: bool| {
        let ext = |x: u128| if signed { sext(x, bits) } else { x as i128 };
        let l: Vec<u128> = (0..n / 2).map(|i| ext(la[hi + i]).wrapping_mul(ext(lb[hi + i])) as u128).collect();
        pack(e.widen().unwrap(), &l)
    };
    let pick = |f: &dyn Fn(usize) -> (bool, usize)| {
        let l: Vec<u128> = (0..n).map(|i| if f(i).0 { lb[f(i).1] } else { la[f(i).1] }).collect();
        pack(e, &l)
    };
    match op {
        B::Add => int(IntBinOp::Add),
        B::Sub => int(IntBinOp::Sub),
        B::Mul => int(IntBinOp::Mul),
        B::And => a & b,
        B::Or => a | b,
        B::Xor => a ^ b,
        B::MinS => each(&|x, y| if icmp(ty, ICmpOp::SLt, x, y) { x } else { y }),
        B::MaxS => each(&|x, y| if icmp(ty, ICmpOp::SGt, x, y) { x } else { y }),
        B::MinU => each(&|x, y| x.min(y)),
        B::MaxU => each(&|x, y| x.max(y)),
        B::CmEq => cmp(ICmpOp::Eq, FCmpOp::Eq),
        B::CmGtS => cmp(ICmpOp::SGt, FCmpOp::Gt),
        B::CmLtS => cmp(ICmpOp::SLt, FCmpOp::Lt),
        B::CmGeS => cmp(ICmpOp::SGe, FCmpOp::Ge),
        B::CmGtU => test(&|x, y| x > y),
        B::CmGeU => test(&|x, y| x >= y),
        B::FAdd => each(&|x, y| flt_bin(ty, FltBinOp::FAdd, x, y)),
        B::FSub => each(&|x, y| flt_bin(ty, FltBinOp::FSub, x, y)),
        B::FMul => each(&|x, y| flt_bin(ty, FltBinOp::FMul, x, y)),
        B::FDiv => each(&|x, y| flt_bin(ty, FltBinOp::FDiv, x, y)),
        B::FMin => each(&|x, y| if flt(ty, x) < flt(ty, y) { x } else { y }),
        B::FMax => each(&|x, y| if flt(ty, x) > flt(ty, y) { x } else { y }),
        B::AddP => {
            let all: Vec<u128> = la.iter().chain(&lb).copied().collect();
            pack(e, &all.chunks(2).map(|c| sum(c[0], c[1])).collect::<Vec<_>>())
        }
        B::MulWideLoS => wide(0, true),
        B::MulWideLoU => wide(0, false),
        B::MulWideHiS => wide(n / 2, true),
        B::MulWideHiU => wide(n / 2, false),
        B::ZipLo => pick(&|i| (i % 2 == 1, i / 2)),
        B::ZipHi => pick(&|i| (i % 2 == 1, n / 2 + i / 2)),
        B::UnzipEven => pick(&|i| (i >= n / 2, i % (n / 2) * 2)),
        B::UnzipOdd => pick(&|i| (i >= n / 2, i % (n / 2) * 2 + 1)),
        B::Shl => int(IntBinOp::Shl),
        B::LShr => int(IntBinOp::LShr),
        B::AShr => int(IntBinOp::AShr),
        B::AbsDiffU => each(&|x, y| x.abs_diff(y)),
        B::AbsDiffS => each(&|x, y| sext(x, bits).abs_diff(sext(y, bits))),
        B::AddSatS => each(&|x, y| clamp_s(sext(x, bits) + sext(y, bits))),
        B::AddSatU => each(&|x, y| clamp_u((x + y) as i128)),
        B::SubSatS => each(&|x, y| clamp_s(sext(x, bits) - sext(y, bits))),
        B::SubSatU => each(&|x, y| clamp_u(x as i128 - y as i128)),
        B::AvgU => each(&|x, y| (x + y + 1) >> 1),
        B::MaddUbs => {
            let out: Vec<u128> = (0..8)
                .map(|k| {
                    let p0 = (la[2 * k] as i32) * (lb[2 * k] as u8 as i8 as i32);
                    let p1 = (la[2 * k + 1] as i32) * (lb[2 * k + 1] as u8 as i8 as i32);
                    ((p0 + p1).clamp(i16::MIN as i32, i16::MAX as i32) as i16 as u16) as u128
                })
                .collect();
            pack(VecElem::I16, &out)
        }
        B::MaddWd => {
            let out: Vec<u128> = (0..4)
                .map(|k| {
                    let p0 = (la[2 * k] as u16 as i16 as i32) * (lb[2 * k] as u16 as i16 as i32);
                    let p1 = (la[2 * k + 1] as u16 as i16 as i32) * (lb[2 * k + 1] as u16 as i16 as i32);
                    (p0.wrapping_add(p1) as u32) as u128
                })
                .collect();
            pack(VecElem::I32, &out)
        }
        B::MulHiU => each(&|x, y| (x * y) >> bits),
        B::FNarrow => {
            let l: Vec<u128> = la.iter().chain(&lb).map(|&x| narrow(x)).collect();
            pack(VecElem::F32, &l)
        }
    }
}

fn narrow(x: u128) -> u128 {
    canon(Ty::F32, (f64::from_bits(x as u64) as f32).to_bits() as u128)
}

fn fext(x: u128) -> u128 {
    canon(Ty::F64, (f32::from_bits(x as u32) as f64).to_bits() as u128)
}

pub fn vec_un(e: VecElem, op: VecUnOp, a: u128) -> u128 {
    use VecUnOp as U;
    let (ty, bits) = (e.scalar_ty(), e.bits());
    let l = lanes(e, a);
    let n = l.len();
    let each = |f: &dyn Fn(u128) -> u128| pack(e, &l.iter().map(|&x| f(x)).collect::<Vec<_>>());
    let int = |op, k: u8| each(&|x| int_bin(ty, op, x, k as u128).unwrap());
    let widen = |hi: usize, signed: bool| {
        let v: Vec<u128> = (0..n / 2).map(|i| if signed { sext(l[hi + i], bits) as u128 } else { l[hi + i] }).collect();
        pack(e.widen().unwrap(), &v)
    };
    let sign = 1u128 << (bits - 1);
    match op {
        U::Abs if e.is_float() => each(&|x| x & !sign),
        U::Abs => each(&|x| sext(x, bits).wrapping_abs() as u128),
        U::Neg if e.is_float() => each(&|x| x ^ sign),
        U::Neg => each(&|x| x.wrapping_neg()),
        U::Not => !a,
        U::ShlImm(k) => int(IntBinOp::Shl, k),
        U::SShrImm(k) => int(IntBinOp::AShr, k),
        U::UShrImm(k) => int(IntBinOp::LShr, k),
        U::ExtLoS => widen(0, true),
        U::ExtLoU => widen(0, false),
        U::ExtHiS => widen(n / 2, true),
        U::ExtHiU => widen(n / 2, false),
        U::FExtLo => pack(VecElem::F64, &[fext(l[0]), fext(l[1])]),
        U::FExtHi => pack(VecElem::F64, &[fext(l[2]), fext(l[3])]),
        U::Popcnt => each(&|x| x.count_ones() as u128),
        U::AddPairsWideS => {
            let v: Vec<u128> = l.chunks(2).map(|c| (sext(c[0], bits) + sext(c[1], bits)) as u128).collect();
            pack(e.widen().unwrap(), &v)
        }
        U::AddPairsWideU => pack(e.widen().unwrap(), &l.chunks(2).map(|c| c[0] + c[1]).collect::<Vec<_>>()),
        U::FSqrt => each(&|x| sqrt(ty, x)),
        U::Reverse => pack(e, &l.iter().rev().copied().collect::<Vec<_>>()),
        U::Clz => each(&|x| int_un(ty, IntUnOp::Clz, x)),
        U::Bswap => each(&|x| int_un(ty, IntUnOp::Bswap, x)),
        U::IntToFltS | U::IntToFltU => {
            let f = if e == VecElem::I32 { Ty::F32 } else { Ty::F64 };
            each(&|x| int_to_flt(f, ty, op == U::IntToFltS, x))
        }
        U::FltToIntS | U::FltToIntU => each(&|x| flt_to_int(e.to_int().scalar_ty(), ty, op == U::FltToIntS, x)),
    }
}

/// The result of one instruction that neither touches memory nor calls; `None` for a division by zero.
pub fn eval(f: &SsaFn, i: &Inst, get: &dyn Fn(Val) -> u128) -> Option<u128> {
    let bool_of = |b: bool| b as u128;
    let ok = |dst: Val, v: u128| Some(v & mask(f.val_ty(dst)));
    match *i {
        Inst::Const { ty, val, .. } => Some(val as u128 & mask(ty)),
        Inst::Const128 { lo, hi, .. } | Inst::VecConst { lo, hi, .. } => Some(lo as u128 | ((hi as u128) << 64)),
        Inst::Copy { dst, src, .. } | Inst::Bitcast { dst, src, .. } => ok(dst, get(src)),
        Inst::IntBin { ty, op, lhs, rhs, .. } => int_bin(ty, op, get(lhs), get(rhs)),
        Inst::IntBinImm { ty, op, lhs, imm, .. } => int_bin(ty, op, get(lhs), imm as u128),
        Inst::IntUn { ty, op, src, .. } => Some(int_un(ty, op, get(src))),
        Inst::FltBin { ty, op, lhs, rhs, .. } => Some(flt_bin(ty, op, get(lhs), get(rhs))),
        Inst::FltUn { ty, op: FltUnOp::FNeg, src, .. } => Some(get(src) ^ (1 << (ty.bits() - 1))),
        Inst::FltUn { ty, op: FltUnOp::FSqrt, src, .. } => Some(sqrt(ty, get(src))),
        Inst::MAdd { dst, ty, lhs, rhs, acc, is_sub } if !ty.is_float() => {
            let p = get(lhs).wrapping_mul(get(rhs));
            ok(dst, if is_sub { get(acc).wrapping_sub(p) } else { get(acc).wrapping_add(p) })
        }
        Inst::ICmp { ty, op, lhs, rhs, .. } => Some(bool_of(icmp(ty, op, get(lhs), get(rhs)))),
        Inst::ICmpImm { ty, op, lhs, imm, .. } => Some(bool_of(icmp(ty, op, get(lhs), imm as u128))),
        Inst::FCmp { ty, op, lhs, rhs, .. } => Some(bool_of(fcmp(op, flt(ty, get(lhs)), flt(ty, get(rhs))))),
        Inst::Select { dst, cond, tval, fval, .. } => ok(dst, get(if get(cond) & 0xFF != 0 { tval } else { fval })),
        Inst::ZExt { src_ty, src, .. } => Some(get(src) & mask(src_ty)),
        Inst::SExt { dst, src_ty, src, .. } => ok(dst, sext(get(src), src_ty.bits()) as u128),
        Inst::Trunc { dst, src, .. } => ok(dst, get(src)),
        Inst::IntToFlt { dst_ty, src_ty, signed, src, .. } => Some(int_to_flt(dst_ty, src_ty, signed, get(src))),
        Inst::FltToInt { dst_ty, src_ty, signed, src, .. } => Some(flt_to_int(dst_ty, src_ty, signed, get(src))),
        Inst::FpExt { src, .. } => Some(fext(get(src))),
        Inst::FpTrunc { src, .. } => Some(narrow(get(src))),
        Inst::PtrIdx { dst, base, idx, scale } => ok(dst, get(base).wrapping_add(get(idx) << scale)),
        Inst::VecSplat { elem, src, .. } => Some(pack(elem, &vec![get(src); elem.lanes() as usize])),
        // (Something that is easily noticed in the undefined lanes.)
        Inst::VecLow { elem, val, .. } => {
            let mut l = vec![0xA5A5_A5A5_A5A5_A5A5 >> (64 - elem.bits()); elem.lanes() as usize];
            l[0] = get(val);
            Some(pack(elem, &l))
        }
        Inst::VecBin { elem, op, lhs, rhs, .. } => Some(vec_bin(elem, op, get(lhs), get(rhs))),
        Inst::VecUn { elem, op, src, .. } => Some(vec_un(elem, op, get(src))),
        Inst::VecBsl { mask, tval, fval, .. } => Some((get(mask) & get(tval)) | (!get(mask) & get(fval))),
        Inst::VecExtract { elem, vec, lane, .. } => Some(lanes(elem, get(vec))[lane as usize]),
        Inst::VecInsert { elem, vec, lane, val, .. } => {
            let mut l = lanes(elem, get(vec));
            l[lane as usize] = get(val);
            Some(pack(elem, &l))
        }
        Inst::VecReduceAdd { dst, elem, vec, .. } if !elem.is_float() => {
            ok(dst, lanes(elem, get(vec)).iter().fold(0, |a, &b| a.wrapping_add(b)))
        }
        Inst::VecReduce { elem, op, vec, .. } => {
            let l = lanes(elem, get(vec));
            let s = |v: &u128| sext(*v, elem.bits());
            match op {
                VecRedOp::MinU => l.into_iter().min(),
                VecRedOp::MaxU => l.into_iter().max(),
                VecRedOp::MinS => l.into_iter().min_by_key(s),
                VecRedOp::MaxS => l.into_iter().max_by_key(s),
            }
        }
        Inst::VecAnyTrue { vec, .. } => Some(bool_of(get(vec) != 0)),
        Inst::VecFirstTrue { elem, mask, .. } => {
            let l = lanes(elem, get(mask));
            let ones = (1u128 << elem.bits()) - 1;
            assert!(l.iter().all(|&x| x == 0 || x == ones), "VecFirstTrue of a value that is no mask");
            Some(l.iter().position(|&x| x != 0).unwrap_or(l.len()) as u128)
        }
        Inst::VecExt { lo, hi, amt, .. } => {
            Some(if amt == 0 { get(lo) } else { (get(lo) >> (8 * amt)) | (get(hi) << (128 - 8 * amt as u32)) })
        }
        Inst::VecTbl { table, idx, .. } => {
            let (t, x) = (get(table).to_le_bytes(), get(idx).to_le_bytes());
            Some(u128::from_le_bytes(std::array::from_fn(|i| t.get(x[i] as usize).copied().unwrap_or(0))))
        }
        _ => panic!("the test interpreter does not know {i:?}"),
    }
}

/// Runs `f` on `args`. `Err` describes a memory error or a function that does not end in `max_steps` instructions.
pub fn run(f: &SsaFn, args: &[u128], mem: &mut Mem, max_steps: u64) -> Result<Run, String> {
    let regions = mem.0.len();
    for (i, s) in f.slots.iter().enumerate() {
        mem.0.push(Region { base: FRAME + i as u64 * APART, data: vec![0xA5; s.size as usize], writable: true });
    }
    let r = run_in(f, args, mem, max_steps);
    mem.0.truncate(regions);
    r
}

fn run_in(f: &SsaFn, args: &[u128], mem: &mut Mem, max_steps: u64) -> Result<Run, String> {
    let mut vals: Vec<Option<u128>> = vec![None; f.val_ty.len()];
    for (&(_, ty, v), &a) in f.params.iter().zip(args) {
        vals[v.index()] = Some(a & mask(ty));
    }
    let mut out = Run { end: End::Stopped, calls: Vec::new(), steps: 0 };
    let (mut at, mut from) = (BlockId::ENTRY, BlockId::INVALID);
    loop {
        let b = &f.blocks[at.index()];
        let phis: Vec<(Val, u128)> = b
            .phis
            .iter()
            .map(|p| {
                let (_, v) = p.args.iter().find(|a| a.0 == from).expect("phi without an argument for the edge taken");
                (p.dst, vals[v.index()].expect("phi argument without a value"))
            })
            .collect();
        for (d, v) in phis {
            vals[d.index()] = Some(v);
        }
        for i in &b.insts {
            out.steps += 1;
            let get = |v: Val| vals[v.index()].unwrap_or_else(|| panic!("v{} has no value in {i:?}", v.0));
            let addr = |b: Val, off: i64| (get(b) as u64).wrapping_add(off as u64);
            let (dst, v) = match *i {
                // `f.params` has given it its value; `Prefetch` is a pure memory hint.
                Inst::Param { .. } | Inst::Prefetch { .. } => continue,
                Inst::StackAddr { dst, slot, off } => (dst, (FRAME + slot.0 as u64 * APART + off as u64) as u128),
                Inst::Load { dst, ty, ptr, off } => (dst, mem.load(addr(ptr, off as i64), ty.bytes() as usize)?),
                Inst::LoadIdx { dst, ty, base, idx, scale } => {
                    (dst, mem.load(addr(base, ((get(idx) as u64) << scale) as i64), ty.bytes() as usize)?)
                }
                Inst::AtomicLoad { dst, ty, ptr, .. } => (dst, mem.load(addr(ptr, 0), ty.bytes() as usize)?),
                Inst::VecLoad { dst, ptr, off } => (dst, mem.load(addr(ptr, off as i64), 16)?),
                Inst::Store { ty, ptr, off, val } => {
                    mem.store(addr(ptr, off as i64), ty.bytes() as usize, get(val))?;
                    continue;
                }
                Inst::StoreIdx { ty, base, idx, scale, val } => {
                    mem.store(addr(base, ((get(idx) as u64) << scale) as i64), ty.bytes() as usize, get(val))?;
                    continue;
                }
                Inst::VecStore { ptr, off, val } => {
                    mem.store(addr(ptr, off as i64), 16, get(val))?;
                    continue;
                }
                Inst::IntOvf { dst_val, dst_ovf, ty, op, lhs, rhs } => {
                    let signed = matches!(op, OvfOp::AddS | OvfOp::SubS | OvfOp::MulS);
                    let ext = |v: Val| {
                        let v = get(v) & mask(ty);
                        if signed { sext(v, ty.bits()) } else { v as i128 }
                    };
                    let (a, b) = (ext(lhs), ext(rhs));
                    let r = match op {
                        OvfOp::AddU | OvfOp::AddS => a + b,
                        OvfOp::SubU | OvfOp::SubS => a - b,
                        OvfOp::MulU | OvfOp::MulS => a.wrapping_mul(b),
                    };
                    let low = r as u128 & mask(ty);
                    let back = if signed { sext(low, ty.bits()) } else { low as i128 };
                    vals[dst_ovf.index()] = Some((back != r) as u128);
                    (dst_val, low)
                }
                Inst::Call(ref ci) => {
                    out.calls.push((ci.target, ci.args.iter().map(|a| get(a.2)).collect()));
                    for r in &ci.rets {
                        vals[r.2.index()] = Some(0);
                    }
                    continue;
                }
                _ => match eval(f, i, &get) {
                    Some(v) => (i.dst().expect("an instruction with a result"), v),
                    None => return Ok(Run { end: End::Trap, ..out }),
                },
            };
            vals[dst.index()] = Some(v);
        }
        if out.steps > max_steps || out.steps == 0 && from == at {
            return Err("does not end".into());
        }
        out.steps += 1;
        let get = |v: Val| vals[v.index()].unwrap_or_else(|| panic!("v{} has no value in {:?}", v.0, b.term));
        let pick = |c: bool, t: BlockId, e: BlockId| if c { t } else { e };
        let next = match b.term {
            Terminator::Jump(t) => t,
            Terminator::BrIf { cond, then_bb, else_bb } => pick(get(cond) & 0xFF != 0, then_bb, else_bb),
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                pick(icmp(ty, op, get(lhs), get(rhs)), then_bb, else_bb)
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                pick(icmp(ty, op, get(lhs), imm as u128), then_bb, else_bb)
            }
            Terminator::Switch { val, ty, default, ref cases } => {
                let v = get(val) & mask(ty);
                cases.iter().find(|c| c.0 as u128 & mask(ty) == v).map_or(default, |c| c.1)
            }
            Terminator::Ret(ref vs) => {
                out.end = End::Ret(vs.iter().map(|&(_, ty, v)| get(v) & mask(ty)).collect());
                return Ok(out);
            }
            Terminator::Trap => return Ok(Run { end: End::Trap, ..out }),
            Terminator::Unreachable => return Ok(out),
            Terminator::TailCall { target, ref args } => {
                out.calls.push((target, args.iter().map(|a| get(a.2)).collect()));
                return Ok(out);
            }
        };
        (from, at) = (at, next);
    }
}
