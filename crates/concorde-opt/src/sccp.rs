//! Wegman-Zadeck Sparse Conditional Constant Propagation (SCCP) + CFG simplification.
//!
//! Propagates constants across SSA values and conditional branches simultaneously, folds
//! constant branches/switches to unconditional jumps, removes unreachable blocks, eliminates
//! trivial `Phi` nodes, threads empty jump trampolines, and merges single-predecessor chains.

use concorde_codegen::ir::{ModuleBuf, RelocTarget};
use crate::ir::{
    BlockId, CallTarget, FCmpOp, FltBinOp, FltUnOp, GlobalKind, ICmpOp, Inst, IntBinOp, IntUnOp, OvfOp, SsaFn,
    Terminator, Ty, Val,
};
use concorde_cpu::{FxMap, FxSet};

/// Sign-extends the low `ty.bits()` bits of `v` to `i64`.
#[inline]
pub(crate) fn sext_i64(ty: Ty, v: u64) -> i64 {
    match ty {
        Ty::I8 => (v as u8 as i8) as i64,
        Ty::I16 => (v as u16 as i16) as i64,
        Ty::I32 => (v as u32 as i32) as i64,
        _ => v as i64,
    }
}

/// Evaluates an integer binary op on constants of type `ty`. Returns `None` for trapping div/rem or `I128`.
pub(crate) fn fold_int_bin(ty: Ty, op: IntBinOp, lhs: u64, rhs: u64) -> Option<u64> {
    if !ty.is_scalar_gpr() {
        return None;
    }
    let mask = ty.mask_u64();
    let bits = ty.bits();
    let a = lhs & mask;
    let b = rhs & mask;
    let sh = (b as u32) & (bits - 1);
    let res = match op {
        IntBinOp::Add => a.wrapping_add(b),
        IntBinOp::Sub => a.wrapping_sub(b),
        IntBinOp::Mul => a.wrapping_mul(b),
        IntBinOp::UDiv => {
            if b == 0 {
                return None;
            }
            a / b
        }
        IntBinOp::URem => {
            if b == 0 {
                return None;
            }
            a % b
        }
        IntBinOp::SDiv => {
            let sa = sext_i64(ty, a);
            let sb = sext_i64(ty, b);
            let min = match ty {
                Ty::I8 => i8::MIN as i64,
                Ty::I16 => i16::MIN as i64,
                Ty::I32 => i32::MIN as i64,
                _ => i64::MIN,
            };
            if sb == 0 || (sa == min && sb == -1) {
                return None;
            }
            sa.wrapping_div(sb) as u64
        }
        IntBinOp::SRem => {
            let sa = sext_i64(ty, a);
            let sb = sext_i64(ty, b);
            let min = match ty {
                Ty::I8 => i8::MIN as i64,
                Ty::I16 => i16::MIN as i64,
                Ty::I32 => i32::MIN as i64,
                _ => i64::MIN,
            };
            if sb == 0 || (sa == min && sb == -1) {
                return None;
            }
            sa.wrapping_rem(sb) as u64
        }
        IntBinOp::And => a & b,
        IntBinOp::Or => a | b,
        IntBinOp::Xor => a ^ b,
        IntBinOp::Shl => a.wrapping_shl(sh),
        IntBinOp::LShr => a.wrapping_shr(sh),
        IntBinOp::AShr => (sext_i64(ty, a).wrapping_shr(sh)) as u64,
        IntBinOp::MulHU => match ty {
            Ty::I32 => ((a as u32) as u64 * (b as u32) as u64) >> 32,
            Ty::I64 | Ty::Ptr => (((a as u128) * (b as u128)) >> 64) as u64,
            _ => return None,
        },
        IntBinOp::MulHS => match ty {
            Ty::I32 => ((((a as u32 as i32) as i64) * ((b as u32 as i32) as i64)) >> 32) as u32 as u64,
            Ty::I64 | Ty::Ptr => ((((a as i64) as i128) * ((b as i64) as i128)) >> 64) as u64,
            _ => return None,
        },
        IntBinOp::Ror => match ty {
            Ty::I8 => (a as u8).rotate_right(sh) as u64,
            Ty::I16 => (a as u16).rotate_right(sh) as u64,
            Ty::I32 => (a as u32).rotate_right(sh) as u64,
            _ => a.rotate_right(sh),
        },
    };
    Some(res & mask)
}

/// Evaluates an integer unary op on a constant of type `ty`.
pub(crate) fn fold_int_un(ty: Ty, op: IntUnOp, src: u64) -> Option<u64> {
    if !ty.is_scalar_gpr() {
        return None;
    }
    let mask = ty.mask_u64();
    let a = src & mask;
    let res = match op {
        IntUnOp::Neg => a.wrapping_neg(),
        IntUnOp::Not => !a,
        IntUnOp::Clz => match ty {
            Ty::I8 => (a as u8).leading_zeros() as u64,
            Ty::I16 => (a as u16).leading_zeros() as u64,
            Ty::I32 => (a as u32).leading_zeros() as u64,
            _ => a.leading_zeros() as u64,
        },
        IntUnOp::Rbit => match ty {
            Ty::I8 => (a as u8).reverse_bits() as u64,
            Ty::I16 => (a as u16).reverse_bits() as u64,
            Ty::I32 => (a as u32).reverse_bits() as u64,
            _ => a.reverse_bits(),
        },
        IntUnOp::Bswap => match ty {
            Ty::I8 => a,
            Ty::I16 => (a as u16).swap_bytes() as u64,
            Ty::I32 => (a as u32).swap_bytes() as u64,
            _ => a.swap_bytes(),
        },
    };
    Some(res & mask)
}

/// Evaluates an integer comparison on constants of type `ty`, returning `0` or `1`.
pub(crate) fn fold_icmp(ty: Ty, op: ICmpOp, lhs: u64, rhs: u64) -> Option<u64> {
    if !ty.is_scalar_gpr() {
        return None;
    }
    let mask = ty.mask_u64();
    let a = lhs & mask;
    let b = rhs & mask;
    let sa = sext_i64(ty, a);
    let sb = sext_i64(ty, b);
    let r = match op {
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
    };
    Some(u64::from(r))
}

/// Evaluates an overflow-checked integer op on constants of type `ty`, returning `(wrapped_val, ovf_0_or_1)`.
pub(crate) fn fold_int_ovf(ty: Ty, op: OvfOp, lhs: u64, rhs: u64) -> Option<(u64, u64)> {
    let mask = ty.mask_u64();
    let a = lhs & mask;
    let b = rhs & mask;
    macro_rules! ovf_w {
        ($u:ty, $s:ty) => {{
            let (v, o) = match op {
                OvfOp::AddU => {
                    let (v, o) = (a as $u).overflowing_add(b as $u);
                    (v as u64, o)
                }
                OvfOp::SubU => {
                    let (v, o) = (a as $u).overflowing_sub(b as $u);
                    (v as u64, o)
                }
                OvfOp::MulU => {
                    let (v, o) = (a as $u).overflowing_mul(b as $u);
                    (v as u64, o)
                }
                OvfOp::AddS => {
                    let (v, o) = (a as $s).overflowing_add(b as $s);
                    ((v as $u) as u64, o)
                }
                OvfOp::SubS => {
                    let (v, o) = (a as $s).overflowing_sub(b as $s);
                    ((v as $u) as u64, o)
                }
                OvfOp::MulS => {
                    let (v, o) = (a as $s).overflowing_mul(b as $s);
                    ((v as $u) as u64, o)
                }
            };
            Some((v & mask, u64::from(o)))
        }};
    }
    match ty {
        Ty::I8 => ovf_w!(u8, i8),
        Ty::I16 => ovf_w!(u16, i16),
        Ty::I32 => ovf_w!(u32, i32),
        Ty::I64 | Ty::Ptr => ovf_w!(u64, i64),
        _ => None,
    }
}

pub(crate) fn fold_flt_bin(ty: Ty, op: FltBinOp, lhs: u64, rhs: u64) -> Option<u64> {
    match ty {
        Ty::F32 => {
            let a = f32::from_bits(lhs as u32);
            let b = f32::from_bits(rhs as u32);
            let r = match op {
                FltBinOp::FAdd => a + b,
                FltBinOp::FSub => a - b,
                FltBinOp::FMul => a * b,
                FltBinOp::FDiv => a / b,
            };
            Some(r.to_bits() as u64)
        }
        Ty::F64 => {
            let a = f64::from_bits(lhs);
            let b = f64::from_bits(rhs);
            let r = match op {
                FltBinOp::FAdd => a + b,
                FltBinOp::FSub => a - b,
                FltBinOp::FMul => a * b,
                FltBinOp::FDiv => a / b,
            };
            Some(r.to_bits())
        }
        _ => None,
    }
}

pub(crate) fn fold_flt_un(ty: Ty, op: FltUnOp, src: u64) -> Option<u64> {
    match ty {
        Ty::F32 => {
            let a = f32::from_bits(src as u32);
            let r = match op {
                FltUnOp::FNeg => -a,
                FltUnOp::FSqrt => a.sqrt(),
            };
            Some(r.to_bits() as u64)
        }
        Ty::F64 => {
            let a = f64::from_bits(src);
            let r = match op {
                FltUnOp::FNeg => -a,
                FltUnOp::FSqrt => a.sqrt(),
            };
            Some(r.to_bits())
        }
        _ => None,
    }
}

pub(crate) fn fold_fcmp(ty: Ty, op: FCmpOp, lhs: u64, rhs: u64) -> Option<u64> {
    let r = match ty {
        Ty::F32 => {
            let a = f32::from_bits(lhs as u32);
            let b = f32::from_bits(rhs as u32);
            match op {
                FCmpOp::Eq => a == b,
                FCmpOp::Ne => a != b,
                FCmpOp::Lt => a < b,
                FCmpOp::Le => a <= b,
                FCmpOp::Gt => a > b,
                FCmpOp::Ge => a >= b,
            }
        }
        Ty::F64 => {
            let a = f64::from_bits(lhs);
            let b = f64::from_bits(rhs);
            match op {
                FCmpOp::Eq => a == b,
                FCmpOp::Ne => a != b,
                FCmpOp::Lt => a < b,
                FCmpOp::Le => a <= b,
                FCmpOp::Gt => a > b,
                FCmpOp::Ge => a >= b,
            }
        }
        _ => return None,
    };
    Some(u64::from(r))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Lat {
    Top,
    Const(u64),
    /// Known function pointer (`Inst::GlobalAddr { kind: GlobalKind::Func(fid) }` or immutable vtable method load).
    FuncAddr(u32),
    /// Known static data pointer (`Inst::GlobalAddr { kind: GlobalKind::Data(off) } + const_off`) for vtable lookup.
    DataAddr(u32),
    Overdefined,
}

impl Lat {
    #[inline]
    fn meet(self, other: Lat) -> Lat {
        match (self, other) {
            (Lat::Top, x) | (x, Lat::Top) => x,
            (Lat::Const(a), Lat::Const(b)) if a == b => Lat::Const(a),
            (Lat::FuncAddr(a), Lat::FuncAddr(b)) if a == b => Lat::FuncAddr(a),
            (Lat::DataAddr(a), Lat::DataAddr(b)) if a == b => Lat::DataAddr(a),
            _ => Lat::Overdefined,
        }
    }
}

/// Builds a read-only map `data_byte_off -> FuncId` for immutable Rust vtable method slots (`slot >= 3`)
/// recorded in `m.vtable_method_relocs` and backed by an unambiguous `RelocTarget::Func` with `addend == 0`.
pub(crate) fn build_vtable_fn_map(m: &ModuleBuf) -> FxMap<u32, u32> {
    let mut out = FxMap::default();
    if m.vtable_method_relocs.is_empty() || m.relocs.is_empty() {
        return out;
    }
    let mut func_reloc_at: FxMap<u32, Option<u32>> = FxMap::default();
    func_reloc_at.reserve(m.relocs.len());
    for r in &m.relocs {
        let entry = match r.target {
            RelocTarget::Func(fid) if r.addend == 0 && (fid.0 as usize) < m.n_funcs => Some(fid.0),
            _ => None,
        };
        func_reloc_at
            .entry(r.at)
            .and_modify(|prev| {
                if *prev != entry {
                    *prev = None;
                }
            })
            .or_insert(entry);
    }
    out.reserve(m.vtable_method_relocs.len());
    for &(at, _meth) in &m.vtable_method_relocs {
        if let Some(Some(fid)) = func_reloc_at.get(&at).copied() {
            out.insert(at, fid);
        }
    }
    out
}

/// Site referencing a value in the SSA def-use worklist.
#[derive(Clone, Copy)]
enum UseSite {
    Phi(u32, u32),  // (block, phi_idx)
    Inst(u32, u32), // (block, inst_idx)
    Term(u32),      // (block)
}

/// Runs Wegman-Zadeck SCCP + devirtualization + CFG simplification on `f`. Returns `true` if `f` changed.
pub fn run(f: &mut SsaFn) -> bool {
    run_with_vtables(f, None)
}

/// Runs Wegman-Zadeck SCCP + direct & immutable-vtable devirtualization + CFG simplification on `f`.
pub fn run_with_vtables(f: &mut SsaFn, vtable_fns: Option<&FxMap<u32, u32>>) -> bool {
    if f.blocks.is_empty() {
        return false;
    }
    let mut changed = false;
    changed |= run_sccp(f, vtable_fns);
    changed |= simplify_cfg(f);
    changed
}

fn run_sccp(f: &mut SsaFn, vtable_fns: Option<&FxMap<u32, u32>>) -> bool {
    let nb = f.blocks.len();
    let nv = f.val_ty.len();
    if nb == 0 || nv == 0 {
        return false;
    }

    // Build sparse use-lists (`uses[v]`) for O(1) incremental propagation.
    let mut uses: Vec<Vec<UseSite>> = vec![Vec::new(); nv];
    for (bi, b) in f.blocks.iter().enumerate() {
        let b32 = bi as u32;
        for (pi, phi) in b.phis.iter().enumerate() {
            for &(_, v) in &phi.args {
                if v.is_valid() {
                    uses[v.index()].push(UseSite::Phi(b32, pi as u32));
                }
            }
        }
        for (ii, inst) in b.insts.iter().enumerate() {
            inst.for_each_use(|v| {
                if v.is_valid() {
                    uses[v.index()].push(UseSite::Inst(b32, ii as u32));
                }
            });
        }
        b.term.for_each_use(|v| {
            if v.is_valid() {
                uses[v.index()].push(UseSite::Term(b32));
            }
        });
    }

    let mut lat = vec![Lat::Top; nv];
    let mut exec_block = vec![false; nb];
    let mut exec_edges: FxSet<(u32, u32)> = FxSet::default();
    let mut cfg_wl: Vec<(u32, u32)> = Vec::with_capacity(nb * 2);
    let mut ssa_wl: Vec<u32> = Vec::with_capacity(nv.min(256));

    // Seed entry block (synthetic predecessor `u32::MAX -> 0`).
    cfg_wl.push((u32::MAX, 0));

    let set_lat = |v: Val, new_l: Lat, lat: &mut [Lat], ssa_wl: &mut Vec<u32>| {
        if !v.is_valid() {
            return;
        }
        let i = v.index();
        let merged = lat[i].meet(new_l);
        if merged != lat[i] {
            lat[i] = merged;
            ssa_wl.push(v.0);
        }
    };

    let mark_edge = |src: u32, dst: u32, exec_edges: &mut FxSet<(u32, u32)>, cfg_wl: &mut Vec<(u32, u32)>| {
        if exec_edges.insert((src, dst)) {
            cfg_wl.push((src, dst));
        }
    };

    let eval_phi = |f: &SsaFn,
                    bi: usize,
                    pi: usize,
                    lat: &mut [Lat],
                    exec_edges: &FxSet<(u32, u32)>,
                    ssa_wl: &mut Vec<u32>| {
        let phi = &f.blocks[bi].phis[pi];
        let mut acc = Lat::Top;
        for &(pred, v) in &phi.args {
            if exec_edges.contains(&(pred.0, bi as u32)) {
                acc = acc.meet(lat[v.index()]);
            }
        }
        set_lat(phi.dst, acc, lat, ssa_wl);
    };

    let eval_inst = |f: &SsaFn,
                     bi: usize,
                     ii: usize,
                     lat: &mut [Lat],
                     exec_edges: &mut FxSet<(u32, u32)>,
                     cfg_wl: &mut Vec<(u32, u32)>,
                     ssa_wl: &mut Vec<u32>| {
        let inst = &f.blocks[bi].insts[ii];
        match *inst {
            Inst::Const { dst, ty, val } => set_lat(dst, Lat::Const(val & ty.mask_u64()), lat, ssa_wl),
            Inst::GlobalAddr { dst, kind } => {
                let l = match kind {
                    GlobalKind::Func(fid) => Lat::FuncAddr(fid),
                    GlobalKind::Data(off) => Lat::DataAddr(off),
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::Copy { dst, ty, src } => {
                let l = match lat[src.index()] {
                    Lat::Const(c) => Lat::Const(c & ty.mask_u64()),
                    Lat::FuncAddr(fid) if matches!(ty, Ty::Ptr | Ty::I64) => Lat::FuncAddr(fid),
                    Lat::DataAddr(off) if matches!(ty, Ty::Ptr | Ty::I64) => Lat::DataAddr(off),
                    Lat::Top => Lat::Top,
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::IntBin { dst, ty, op, lhs, rhs } => {
                let l = match (lat[lhs.index()], lat[rhs.index()]) {
                    (Lat::Top, _) | (_, Lat::Top) => {
                        // Absorbing constants: `x & 0 == 0`, `x * 0 == 0`, `x | !0 == !0` only if both non-top;
                        // stay conservative (Top) until inputs arrive.
                        Lat::Top
                    }
                    (Lat::Const(a), Lat::Const(b)) => {
                        fold_int_bin(ty, op, a, b).map_or(Lat::Overdefined, Lat::Const)
                    }
                    (Lat::DataAddr(off), Lat::Const(c)) | (Lat::Const(c), Lat::DataAddr(off))
                        if op == IntBinOp::Add && matches!(ty, Ty::Ptr | Ty::I64) =>
                    {
                        (off as i64)
                            .checked_add(c as i64)
                            .and_then(|v| u32::try_from(v).ok())
                            .map_or(Lat::Overdefined, Lat::DataAddr)
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::IntBinImm { dst, ty, op, lhs, imm } => {
                let l = match lat[lhs.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(a) => fold_int_bin(ty, op, a, imm).map_or(Lat::Overdefined, Lat::Const),
                    Lat::DataAddr(off) if matches!(op, IntBinOp::Add | IntBinOp::Sub) && matches!(ty, Ty::Ptr | Ty::I64) => {
                        let sum = if op == IntBinOp::Add {
                            (off as i64).checked_add(imm as i64)
                        } else {
                            (off as i64).checked_sub(imm as i64)
                        };
                        sum.and_then(|v| u32::try_from(v).ok()).map_or(Lat::Overdefined, Lat::DataAddr)
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::IntUn { dst, ty, op, src } => {
                let l = match lat[src.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(a) => fold_int_un(ty, op, a).map_or(Lat::Overdefined, Lat::Const),
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::FltBin { dst, ty, op, lhs, rhs } => {
                let l = match (lat[lhs.index()], lat[rhs.index()]) {
                    (Lat::Top, _) | (_, Lat::Top) => Lat::Top,
                    (Lat::Const(a), Lat::Const(b)) => {
                        fold_flt_bin(ty, op, a, b).map_or(Lat::Overdefined, Lat::Const)
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::FltUn { dst, ty, op, src } => {
                let l = match lat[src.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(a) => fold_flt_un(ty, op, a).map_or(Lat::Overdefined, Lat::Const),
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::MAdd { dst, ty, lhs, rhs, acc, is_sub } => {
                let l = match (lat[lhs.index()], lat[rhs.index()], lat[acc.index()]) {
                    (Lat::Top, _, _) | (_, Lat::Top, _) | (_, _, Lat::Top) => Lat::Top,
                    (Lat::Const(a), Lat::Const(b), Lat::Const(c)) => {
                        if ty.is_scalar_gpr() {
                            let prod = a.wrapping_mul(b);
                            let r = if is_sub { c.wrapping_sub(prod) } else { c.wrapping_add(prod) };
                            Lat::Const(r & ty.mask_u64())
                        } else if ty == Ty::F32 {
                            let (fa, fb, fc) = (f32::from_bits(a as u32), f32::from_bits(b as u32), f32::from_bits(c as u32));
                            let r = if is_sub { (-fa).mul_add(fb, fc) } else { fa.mul_add(fb, fc) };
                            Lat::Const(r.to_bits() as u64)
                        } else if ty == Ty::F64 {
                            let (fa, fb, fc) = (f64::from_bits(a), f64::from_bits(b), f64::from_bits(c));
                            let r = if is_sub { (-fa).mul_add(fb, fc) } else { fa.mul_add(fb, fc) };
                            Lat::Const(r.to_bits())
                        } else {
                            Lat::Overdefined
                        }
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::ICmp { dst, ty, op, lhs, rhs } => {
                let l = match (lat[lhs.index()], lat[rhs.index()]) {
                    (Lat::Top, _) | (_, Lat::Top) => Lat::Top,
                    (Lat::Const(a), Lat::Const(b)) => {
                        fold_icmp(ty, op, a, b).map_or(Lat::Overdefined, Lat::Const)
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                let l = match lat[lhs.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(a) => fold_icmp(ty, op, a, imm).map_or(Lat::Overdefined, Lat::Const),
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::FCmp { dst, ty, op, lhs, rhs } => {
                let l = match (lat[lhs.index()], lat[rhs.index()]) {
                    (Lat::Top, _) | (_, Lat::Top) => Lat::Top,
                    (Lat::Const(a), Lat::Const(b)) => {
                        fold_fcmp(ty, op, a, b).map_or(Lat::Overdefined, Lat::Const)
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::Select { dst, ty, cond, tval, fval } => {
                let l = match lat[cond.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(c) => {
                        let pick = if (c & 0xFF) != 0 { lat[tval.index()] } else { lat[fval.index()] };
                        match pick {
                            Lat::Const(v) => Lat::Const(v & ty.mask_u64()),
                            Lat::FuncAddr(fid) if matches!(ty, Ty::Ptr | Ty::I64) => Lat::FuncAddr(fid),
                            Lat::DataAddr(off) if matches!(ty, Ty::Ptr | Ty::I64) => Lat::DataAddr(off),
                            Lat::Top => Lat::Top,
                            _ => Lat::Overdefined,
                        }
                    }
                    _ => lat[tval.index()].meet(lat[fval.index()]),
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::ZExt { dst, dst_ty, src_ty, src } => {
                let l = match lat[src.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(v) if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() => {
                        Lat::Const((v & src_ty.mask_u64()) & dst_ty.mask_u64())
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::SExt { dst, dst_ty, src_ty, src } => {
                let l = match lat[src.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(v) if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() => {
                        Lat::Const((sext_i64(src_ty, v) as u64) & dst_ty.mask_u64())
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::Trunc { dst, dst_ty, src_ty, src } => {
                let l = match lat[src.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(v) if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() => {
                        Lat::Const(v & dst_ty.mask_u64())
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::Bitcast { dst, dst_ty, src } => {
                let l = match lat[src.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(v) if dst_ty != Ty::I128 && dst_ty != Ty::V128 => {
                        Lat::Const(v & dst_ty.mask_u64())
                    }
                    Lat::FuncAddr(fid) if matches!(dst_ty, Ty::Ptr | Ty::I64) => Lat::FuncAddr(fid),
                    Lat::DataAddr(off) if matches!(dst_ty, Ty::Ptr | Ty::I64) => Lat::DataAddr(off),
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::Load { dst, ty, ptr, off } => {
                let l = match lat[ptr.index()] {
                    Lat::Top => Lat::Top,
                    Lat::DataAddr(base) if matches!(ty, Ty::Ptr | Ty::I64) => {
                        if let Some(vt) = vtable_fns
                            && let Some(slot_off) = (base as i64).checked_add(off as i64).and_then(|v| u32::try_from(v).ok())
                            && let Some(&fid) = vt.get(&slot_off)
                        {
                            Lat::FuncAddr(fid)
                        } else {
                            Lat::Overdefined
                        }
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::FpExt { dst, src } => {
                let l = match lat[src.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(v) => Lat::Const((f32::from_bits(v as u32) as f64).to_bits()),
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::FpTrunc { dst, src } => {
                let l = match lat[src.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(v) => Lat::Const((f64::from_bits(v) as f32).to_bits() as u64),
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::IntOvf { dst_val, dst_ovf, ty, op, lhs, rhs } => {
                match (lat[lhs.index()], lat[rhs.index()]) {
                    (Lat::Top, _) | (_, Lat::Top) => {}
                    (Lat::Const(a), Lat::Const(b)) => {
                        if let Some((v, o)) = fold_int_ovf(ty, op, a, b) {
                            set_lat(dst_val, Lat::Const(v), lat, ssa_wl);
                            set_lat(dst_ovf, Lat::Const(o), lat, ssa_wl);
                        } else {
                            set_lat(dst_val, Lat::Overdefined, lat, ssa_wl);
                            set_lat(dst_ovf, Lat::Overdefined, lat, ssa_wl);
                        }
                    }
                    _ => {
                        set_lat(dst_val, Lat::Overdefined, lat, ssa_wl);
                        set_lat(dst_ovf, Lat::Overdefined, lat, ssa_wl);
                    }
                }
            }
            Inst::Call(ref ci) => {
                for &(_, _, v) in &ci.rets {
                    set_lat(v, Lat::Overdefined, lat, ssa_wl);
                }
                if let Some(lp) = ci.lpad {
                    mark_edge(bi as u32, lp.0, exec_edges, cfg_wl);
                }
            }
            _ => {
                inst.for_each_def(|d| set_lat(d, Lat::Overdefined, lat, ssa_wl));
            }
        }
    };

    let eval_term = |f: &SsaFn,
                     bi: usize,
                     lat: &[Lat],
                     exec_edges: &mut FxSet<(u32, u32)>,
                     cfg_wl: &mut Vec<(u32, u32)>| {
        let src = bi as u32;
        match &f.blocks[bi].term {
            Terminator::Jump(t) => mark_edge(src, t.0, exec_edges, cfg_wl),
            Terminator::BrIf { cond, then_bb, else_bb } => match lat[cond.index()] {
                Lat::Top => {}
                Lat::Const(c) => {
                    let target = if (c & 0xFF) != 0 { then_bb.0 } else { else_bb.0 };
                    mark_edge(src, target, exec_edges, cfg_wl);
                }
                _ => {
                    mark_edge(src, then_bb.0, exec_edges, cfg_wl);
                    mark_edge(src, else_bb.0, exec_edges, cfg_wl);
                }
            },
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                match (lat[lhs.index()], lat[rhs.index()]) {
                    (Lat::Top, _) | (_, Lat::Top) => {}
                    (Lat::Const(a), Lat::Const(b)) => {
                        if let Some(c) = fold_icmp(*ty, *op, a, b) {
                            let target = if c != 0 { then_bb.0 } else { else_bb.0 };
                            mark_edge(src, target, exec_edges, cfg_wl);
                        } else {
                            mark_edge(src, then_bb.0, exec_edges, cfg_wl);
                            mark_edge(src, else_bb.0, exec_edges, cfg_wl);
                        }
                    }
                    _ => {
                        mark_edge(src, then_bb.0, exec_edges, cfg_wl);
                        mark_edge(src, else_bb.0, exec_edges, cfg_wl);
                    }
                }
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => match lat[lhs.index()] {
                Lat::Top => {}
                Lat::Const(a) => {
                    if let Some(c) = fold_icmp(*ty, *op, a, *imm) {
                        let target = if c != 0 { then_bb.0 } else { else_bb.0 };
                        mark_edge(src, target, exec_edges, cfg_wl);
                    } else {
                        mark_edge(src, then_bb.0, exec_edges, cfg_wl);
                        mark_edge(src, else_bb.0, exec_edges, cfg_wl);
                    }
                }
                _ => {
                    mark_edge(src, then_bb.0, exec_edges, cfg_wl);
                    mark_edge(src, else_bb.0, exec_edges, cfg_wl);
                }
            },
            Terminator::Switch { val, ty, default, cases } => match lat[val.index()] {
                Lat::Top => {}
                Lat::Const(c) => {
                    let k = c & ty.mask_u64();
                    let target = cases.iter().find(|&&(cv, _)| (cv & ty.mask_u64()) == k).map_or(default.0, |&(_, b)| b.0);
                    mark_edge(src, target, exec_edges, cfg_wl);
                }
                _ => {
                    mark_edge(src, default.0, exec_edges, cfg_wl);
                    for &(_, b) in cases {
                        mark_edge(src, b.0, exec_edges, cfg_wl);
                    }
                }
            },
            Terminator::Ret(_) | Terminator::TailCall { .. } | Terminator::Trap | Terminator::Unreachable => {}
        }
    };

    // Main Wegman-Zadeck worklist loop.
    while !cfg_wl.is_empty() || !ssa_wl.is_empty() {
        while let Some((_, dst)) = cfg_wl.pop() {
            let bi = dst as usize;
            let first = !exec_block[bi];
            exec_block[bi] = true;
            for pi in 0..f.blocks[bi].phis.len() {
                eval_phi(f, bi, pi, &mut lat, &exec_edges, &mut ssa_wl);
            }
            if first {
                for ii in 0..f.blocks[bi].insts.len() {
                    eval_inst(f, bi, ii, &mut lat, &mut exec_edges, &mut cfg_wl, &mut ssa_wl);
                }
                eval_term(f, bi, &lat, &mut exec_edges, &mut cfg_wl);
            }
        }
        while let Some(v) = ssa_wl.pop() {
            for &site in &uses[v as usize] {
                match site {
                    UseSite::Phi(b, pi) if exec_block[b as usize] => {
                        eval_phi(f, b as usize, pi as usize, &mut lat, &exec_edges, &mut ssa_wl);
                    }
                    UseSite::Inst(b, ii) if exec_block[b as usize] => {
                        eval_inst(f, b as usize, ii as usize, &mut lat, &mut exec_edges, &mut cfg_wl, &mut ssa_wl);
                    }
                    UseSite::Term(b) if exec_block[b as usize] => {
                        eval_term(f, b as usize, &lat, &mut exec_edges, &mut cfg_wl);
                    }
                    _ => {}
                }
            }
        }
    }

    // Materialize folded constants & simplify constant terminators.
    let mut changed = false;
    let mut new_consts: Vec<(usize, Val, Ty, u64)> = Vec::new();
    for bi in 0..nb {
        if !exec_block[bi] {
            continue;
        }
        // Replace constant Phis with `Const` instructions at the top of the block.
        let mut keep_phis = Vec::with_capacity(f.blocks[bi].phis.len());
        let old_phis = std::mem::take(&mut f.blocks[bi].phis);
        for mut phi in old_phis {
            if let Lat::Const(c) = lat[phi.dst.index()]
                && phi.ty != Ty::I128
                && phi.ty != Ty::V128
            {
                new_consts.push((bi, phi.dst, phi.ty, c));
                changed = true;
            } else {
                let before = phi.args.len();
                phi.args.retain(|&(p, _)| exec_edges.contains(&(p.0, bi as u32)));
                if phi.args.len() != before {
                    changed = true;
                }
                keep_phis.push(phi);
            }
        }
        f.blocks[bi].phis = keep_phis;

        // Replace pure constant-valued instructions with `Inst::Const`, materialize constant `Inst::IntOvf`,
        // and devirtualize indirect calls whose callee resolved to a known `Lat::FuncAddr(fid)`.
        for inst in &mut f.blocks[bi].insts {
            if let Inst::Call(ci) = inst {
                if let CallTarget::Indirect(callee) = ci.target
                    && let Lat::FuncAddr(fid) = lat[callee.index()]
                {
                    ci.target = CallTarget::Direct(fid);
                    changed = true;
                }
                continue;
            }
            if let Inst::IntOvf { dst_val, dst_ovf, ty, .. } = *inst
                && let (Lat::Const(v), Lat::Const(o)) = (lat[dst_val.index()], lat[dst_ovf.index()])
                && ty != Ty::I128
                && ty != Ty::V128
            {
                *inst = Inst::Const { dst: dst_val, ty, val: v & ty.mask_u64() };
                new_consts.push((bi, dst_ovf, Ty::I8, o & 1));
                changed = true;
                continue;
            }
            if inst.has_side_effects() {
                continue;
            }
            if matches!(inst, Inst::Const { .. } | Inst::Const128 { .. }) {
                continue;
            }
            if let Some(dst) = inst.dst()
                && let Lat::Const(c) = lat[dst.index()]
            {
                let ty = f.val_ty[dst.index()];
                if ty != Ty::I128 && ty != Ty::V128 {
                    *inst = Inst::Const { dst, ty, val: c & ty.mask_u64() };
                    changed = true;
                }
            }
        }

        // Devirtualize indirect tail calls (`Terminator::TailCall { target: Indirect(callee) }` -> `Direct(fid)`).
        if let Terminator::TailCall { target, .. } = &mut f.blocks[bi].term
            && let CallTarget::Indirect(callee) = *target
            && let Lat::FuncAddr(fid) = lat[callee.index()]
        {
            *target = CallTarget::Direct(fid);
            changed = true;
        }

        // Fold constant conditional branches / switches into `Jump`.
        let new_term = match &f.blocks[bi].term {
            Terminator::BrIf { cond, then_bb, else_bb } => match lat[cond.index()] {
                Lat::Const(c) => Some(Terminator::Jump(if (c & 0xFF) != 0 { *then_bb } else { *else_bb })),
                _ if then_bb == else_bb => Some(Terminator::Jump(*then_bb)),
                _ => None,
            },
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                if then_bb == else_bb {
                    Some(Terminator::Jump(*then_bb))
                } else if let (Lat::Const(a), Lat::Const(b)) = (lat[lhs.index()], lat[rhs.index()]) {
                    fold_icmp(*ty, *op, a, b).map(|c| Terminator::Jump(if c != 0 { *then_bb } else { *else_bb }))
                } else {
                    None
                }
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                if then_bb == else_bb {
                    Some(Terminator::Jump(*then_bb))
                } else if let Lat::Const(a) = lat[lhs.index()] {
                    fold_icmp(*ty, *op, a, *imm).map(|c| Terminator::Jump(if c != 0 { *then_bb } else { *else_bb }))
                } else {
                    None
                }
            }
            Terminator::Switch { val, ty, default, cases } => match lat[val.index()] {
                Lat::Const(c) => {
                    let k = c & ty.mask_u64();
                    let target = cases.iter().find(|&&(cv, _)| (cv & ty.mask_u64()) == k).map_or(*default, |&(_, b)| b);
                    Some(Terminator::Jump(target))
                }
                _ if cases.is_empty() => Some(Terminator::Jump(*default)),
                _ => None,
            },
            _ => None,
        };
        if let Some(t) = new_term {
            f.blocks[bi].term = t;
            changed = true;
        }
    }

    // Insert hoisted Phi-turned-Const instructions after any leading entry/lpad `Inst::Param` instructions.
    for (bi, dst, ty, val) in new_consts {
        let pos = f.blocks[bi].insts.iter().take_while(|i| matches!(i, Inst::Param { .. })).count();
        f.blocks[bi].insts.insert(pos, Inst::Const { dst, ty, val });
    }

    if exec_block.iter().any(|&e| !e) {
        changed = true;
    }

    changed
}

/// Applies global value substitution `repl` (path-compressed) to all phis, instructions, and terminators in `f`.
pub(crate) fn apply_val_replacements(f: &mut SsaFn, repl: &mut [Val]) -> bool {
    let mut any = false;
    fn resolve(v: Val, repl: &mut [Val]) -> Val {
        if !v.is_valid() {
            return v;
        }
        let mut cur = v;
        let mut steps = 0;
        while repl[cur.index()] != cur && steps < 64 {
            cur = repl[cur.index()];
            steps += 1;
        }
        let mut x = v;
        while repl[x.index()] != cur && steps > 0 {
            let next = repl[x.index()];
            repl[x.index()] = cur;
            x = next;
            steps -= 1;
        }
        cur
    }
    for b in &mut f.blocks {
        for phi in &mut b.phis {
            for (_, v) in &mut phi.args {
                let r = resolve(*v, repl);
                if r != *v {
                    *v = r;
                    any = true;
                }
            }
        }
        for inst in &mut b.insts {
            inst.remap_uses(|v| {
                let r = resolve(*v, repl);
                if r != *v {
                    *v = r;
                    any = true;
                }
            });
        }
        b.term.remap_uses(|v| {
            let r = resolve(*v, repl);
            if r != *v {
                *v = r;
                any = true;
            }
        });
    }
    any
}

/// Eliminates trivial `Phi`s, removes unreachable blocks, threads empty trampolines, merges single-pred chains,
/// and compacts `f.blocks` densely.
pub(crate) fn simplify_cfg(f: &mut SsaFn) -> bool {
    let mut changed = false;
    for _ in 0..8 {
        let mut round = false;
        round |= compact_unreachable_blocks(f);
        round |= simplify_trivial_phis(f);
        round |= thread_empty_jumps(f);
        round |= merge_single_pred_blocks(f);
        if !round {
            break;
        }
        changed = true;
    }
    changed
}

/// Removes unreachable blocks, trims dead predecessors from `Phi`s, and compacts `BlockId`s densely.
pub(crate) fn compact_unreachable_blocks(f: &mut SsaFn) -> bool {
    let nb = f.blocks.len();
    if nb == 0 {
        return false;
    }
    let rpo = f.rpo();
    let mut reach = vec![false; nb];
    for &b in &rpo {
        reach[b.index()] = true;
    }
    let preds = f.preds();
    let mut changed = false;

    // Prune phi args whose predecessor is not an actual reachable predecessor of the block.
    for &b in &rpo {
        let bi = b.index();
        let ps = &preds[bi];
        for phi in &mut f.blocks[bi].phis {
            let before = phi.args.len();
            phi.args.retain(|&(p, _)| reach[p.index()] && ps.contains(&p));
            if phi.args.len() != before {
                changed = true;
            }
        }
    }

    if rpo.len() == nb {
        return changed;
    }

    // Compact blocks, keeping entry at index 0 and preserving relative order of reachable blocks.
    let mut map = vec![BlockId::INVALID; nb];
    let mut new_blocks = Vec::with_capacity(rpo.len());
    let old_blocks = std::mem::take(&mut f.blocks);
    for (old_i, blk) in old_blocks.into_iter().enumerate() {
        if reach[old_i] {
            map[old_i] = BlockId(new_blocks.len() as u32);
            new_blocks.push(blk);
        }
    }
    for blk in &mut new_blocks {
        for phi in &mut blk.phis {
            for (p, _) in &mut phi.args {
                *p = map[p.index()];
            }
        }
        for inst in &mut blk.insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = &mut ci.lpad
            {
                *lp = map[lp.index()];
            }
        }
        blk.term.remap_succs(|s| *s = map[s.index()]);
    }
    f.blocks = new_blocks;
    true
}

/// Eliminates `Phi` nodes where every incoming argument (ignoring self-references) is the same value `v`.
pub(crate) fn simplify_trivial_phis(f: &mut SsaFn) -> bool {
    let nv = f.val_ty.len();
    let mut repl: Vec<Val> = (0..nv as u32).map(Val).collect();
    let mut any = false;
    for b in &mut f.blocks {
        let old = std::mem::take(&mut b.phis);
        let mut keep = Vec::with_capacity(old.len());
        for phi in old {
            let mut unique: Option<Val> = None;
            let mut multi = false;
            for &(_, v) in &phi.args {
                if v == phi.dst {
                    continue;
                }
                match unique {
                    None => unique = Some(v),
                    Some(u) if u == v => {}
                    Some(_) => {
                        multi = true;
                        break;
                    }
                }
            }
            if !multi && let Some(u) = unique {
                repl[phi.dst.index()] = u;
                any = true;
            } else {
                keep.push(phi);
            }
        }
        b.phis = keep;
    }
    if any {
        apply_val_replacements(f, &mut repl);
    }
    any
}

fn collect_lpad_targets(f: &SsaFn) -> Vec<bool> {
    let mut is_lpad = vec![false; f.blocks.len()];
    for b in &f.blocks {
        for inst in &b.insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
            {
                is_lpad[lp.index()] = true;
            }
        }
    }
    is_lpad
}

/// Threads edges through empty unconditional-jump blocks `P -> T -> S` when `S` has no `Phi`s (safe & fast).
fn thread_empty_jumps(f: &mut SsaFn) -> bool {
    let nb = f.blocks.len();
    let is_lpad = collect_lpad_targets(f);
    let mut target: Vec<Option<BlockId>> = vec![None; nb];
    for bi in 1..nb {
        let b = &f.blocks[bi];
        if !is_lpad[bi] && b.phis.is_empty() && b.insts.is_empty() && let Terminator::Jump(succ) = b.term {
            if succ.index() != bi && f.blocks[succ.index()].phis.is_empty() {
                target[bi] = Some(succ);
            }
        }
    }
    let mut changed = false;
    for b in &mut f.blocks {
        b.term.remap_succs(|s| {
            let mut cur = *s;
            let mut steps = 0;
            while let Some(next) = target[cur.index()] {
                cur = next;
                steps += 1;
                if steps > 16 {
                    break;
                }
            }
            if cur != *s {
                *s = cur;
                changed = true;
            }
        });
    }
    changed
}

/// Merges `A -> B` when `A` terminates in `Jump(B)`, `B != ENTRY`, `B` has `A` as its sole predecessor,
/// `B != A`, and `B` is not a landing pad target.
fn merge_single_pred_blocks(f: &mut SsaFn) -> bool {
    let nb = f.blocks.len();
    let preds = f.preds();
    let is_lpad = collect_lpad_targets(f);
    let mut merged_into = vec![false; nb];
    let mut repl: Vec<Val> = (0..f.val_ty.len() as u32).map(Val).collect();
    let mut has_repl = false;
    let mut changed = false;

    for ai in 0..nb {
        if merged_into[ai] {
            continue;
        }
        let Terminator::Jump(b_id) = f.blocks[ai].term else { continue };
        let bi = b_id.index();
        if bi == 0 || bi == ai || merged_into[bi] || is_lpad[bi] {
            continue;
        }
        if preds[bi].len() != 1 || preds[bi][0].index() != ai {
            continue;
        }
        // Only merge if `B`'s successors don't have Phis that reference `B` AND already reference `A` (would create
        // duplicate predecessor keys in a Phi if `A` also directly jumped to that successor — impossible since `A`
        // ends in `Jump(B)` unless `A` has a `Call` lpad to the same block!).
        let mut lpad_conflict = false;
        let mut a_lpads: Vec<BlockId> = Vec::new();
        for inst in &f.blocks[ai].insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
            {
                a_lpads.push(lp);
            }
        }
        if !a_lpads.is_empty() {
            f.blocks[bi].for_each_succ(|s| {
                if a_lpads.contains(&s) && !f.blocks[s.index()].phis.is_empty() {
                    lpad_conflict = true;
                }
            });
        }
        if lpad_conflict {
            continue;
        }

        // Resolve `B`'s single-pred Phis.
        let b_phis = std::mem::take(&mut f.blocks[bi].phis);
        for phi in b_phis {
            if let Some(&(_, v)) = phi.args.first() {
                repl[phi.dst.index()] = v;
                has_repl = true;
            }
        }
        let b_insts = std::mem::take(&mut f.blocks[bi].insts);
        let b_term = std::mem::replace(&mut f.blocks[bi].term, Terminator::Unreachable);
        let mut b_succs = Vec::new();
        for inst in &b_insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
            {
                b_succs.push(lp);
            }
        }
        b_term.for_each_succ(|s| b_succs.push(s));

        f.blocks[ai].insts.extend(b_insts);
        f.blocks[ai].term = b_term;
        merged_into[bi] = true;

        // Update incoming Phi predecessor labels from `B` to `A` in `B`'s successors.
        for s in b_succs {
            for phi in &mut f.blocks[s.index()].phis {
                for (p, _) in &mut phi.args {
                    if *p == b_id {
                        *p = BlockId(ai as u32);
                    }
                }
            }
        }
        changed = true;
    }

    if has_repl {
        apply_val_replacements(f, &mut repl);
    }
    if changed {
        compact_unreachable_blocks(f);
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Phi;

    #[test]
    fn sccp_folds_constant_branch_and_merges_cfg() {
        let mut f = SsaFn::new(0, "const_br".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b2 = f.new_block();
        let b3 = f.new_block();
        let c1 = f.new_val(Ty::I64);
        let c2 = f.new_val(Ty::I64);
        let sum = f.new_val(Ty::I64);
        let cmp = f.new_val(Ty::I8);
        let v1 = f.new_val(Ty::I64);
        let v2 = f.new_val(Ty::I64);
        let p = f.new_val(Ty::I64);

        f.blocks[b0.index()].insts = vec![
            Inst::Const { dst: c1, ty: Ty::I64, val: 10 },
            Inst::Const { dst: c2, ty: Ty::I64, val: 20 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: c1, rhs: c2 },
            Inst::ICmpImm { dst: cmp, ty: Ty::I64, op: ICmpOp::Eq, lhs: sum, imm: 30 },
        ];
        f.blocks[b0.index()].term = Terminator::BrIf { cond: cmp, then_bb: b1, else_bb: b2 };

        f.blocks[b1.index()].insts = vec![Inst::Const { dst: v1, ty: Ty::I64, val: 77 }];
        f.blocks[b1.index()].term = Terminator::Jump(b3);

        f.blocks[b2.index()].insts = vec![Inst::Const { dst: v2, ty: Ty::I64, val: 99 }];
        f.blocks[b2.index()].term = Terminator::Jump(b3);

        f.blocks[b3.index()].phis = vec![Phi { dst: p, ty: Ty::I64, args: vec![(b1, v1), (b2, v2)] }];
        f.blocks[b3.index()].term = Terminator::Ret(vec![(crate::ir::AbiReg::Gpr(0), Ty::I64, p)]);

        assert!(run(&mut f));
        assert!(f.verify().is_ok());
        // Everything folds down to 1 single block returning constant 77!
        assert_eq!(f.blocks.len(), 1);
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::Const { dst, val: 77, .. } if *dst == p)));
    }

    #[test]
    fn sccp_preserves_trapping_div_by_zero_and_min_div_neg1() {
        let mut f = SsaFn::new(0, "trap_div".into());
        let b0 = f.new_block();
        let a = f.new_val(Ty::I64);
        let z = f.new_val(Ty::I64);
        let q = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::Const { dst: a, ty: Ty::I64, val: i64::MIN as u64 },
            Inst::Const { dst: z, ty: Ty::I64, val: (-1i64) as u64 },
            Inst::IntBin { dst: q, ty: Ty::I64, op: IntBinOp::SDiv, lhs: a, rhs: z },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(crate::ir::AbiReg::Gpr(0), Ty::I64, q)]);

        run(&mut f);
        assert!(f.verify().is_ok());
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntBin { op: IntBinOp::SDiv, .. })),
            "trapping MIN / -1 must NOT be constant-folded"
        );
    }

    #[test]
    fn sccp_folds_constant_switch_to_jump() {
        let mut f = SsaFn::new(0, "const_sw".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b2 = f.new_block();
        let b3 = f.new_block();
        let k = f.new_val(Ty::I64);
        let v1 = f.new_val(Ty::I64);
        let v2 = f.new_val(Ty::I64);
        let v3 = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts = vec![Inst::Const { dst: k, ty: Ty::I64, val: 2 }];
        f.blocks[b0.index()].term = Terminator::Switch {
            ty: Ty::I64,
            val: k,
            default: b3,
            cases: vec![(1, b1), (2, b2)],
        };
        f.blocks[b1.index()].insts = vec![Inst::Const { dst: v1, ty: Ty::I64, val: 10 }];
        f.blocks[b1.index()].term = Terminator::Ret(vec![(crate::ir::AbiReg::Gpr(0), Ty::I64, v1)]);
        f.blocks[b2.index()].insts = vec![Inst::Const { dst: v2, ty: Ty::I64, val: 20 }];
        f.blocks[b2.index()].term = Terminator::Ret(vec![(crate::ir::AbiReg::Gpr(0), Ty::I64, v2)]);
        f.blocks[b3.index()].insts = vec![Inst::Const { dst: v3, ty: Ty::I64, val: 30 }];
        f.blocks[b3.index()].term = Terminator::Ret(vec![(crate::ir::AbiReg::Gpr(0), Ty::I64, v3)]);

        assert!(run(&mut f));
        assert!(f.verify().is_ok());
        assert_eq!(f.blocks.len(), 1);
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::Const { val: 20, .. })));
    }

    #[test]
    fn sccp_materializes_constant_int_ovf_into_consts() {
        let mut f = SsaFn::new(0, "const_ovf".into());
        let b0 = f.new_block();
        let a = f.new_val(Ty::I64);
        let one = f.new_val(Ty::I64);
        let x = f.new_val(Ty::I64);
        let v = f.new_val(Ty::I64);
        let ovf = f.new_val(Ty::I8);
        let sel = f.new_val(Ty::I64);
        f.params = vec![(crate::ir::AbiReg::Gpr(0), Ty::I64, x)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: crate::ir::AbiReg::Gpr(0) },
            Inst::Const { dst: a, ty: Ty::I64, val: i64::MAX as u64 },
            Inst::Const { dst: one, ty: Ty::I64, val: 1 },
            Inst::IntOvf { dst_val: v, dst_ovf: ovf, ty: Ty::I64, op: OvfOp::AddS, lhs: a, rhs: one },
            Inst::Select { dst: sel, ty: Ty::I64, cond: ovf, tval: v, fval: x },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(crate::ir::AbiReg::Gpr(0), Ty::I64, sel)]);

        assert!(run(&mut f));
        assert!(f.verify().is_ok());
        assert!(
            !f.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntOvf { .. })),
            "constant IntOvf must be materialized into Inst::Const!"
        );
        assert!(
            f.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::Const { dst, val, .. } if *dst == sel && *val == (i64::MIN as u64))),
            "Select on constant IntOvf ovf=1 must fold to wrapped i64::MIN!"
        );
    }
}
