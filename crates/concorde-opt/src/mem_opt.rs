//! Alias-aware store-to-load forwarding, redundant load elimination (RLE), and dead store elimination (DSE).

use crate::attrs::{FnAttrs, SretOp};
use crate::ir::{
    AbiReg, BlockId, CallInfo, CallTarget, DomTree, GlobalKind, ICmpOp, Inst, IntBinOp, Phi, SlotId, SsaFn,
    Terminator, Ty, Val, VecElem,
};
use crate::sccp::apply_val_replacements;
use concorde_codegen::ir::ModuleBuf;
use concorde_cpu::{FxMap, FxSet};

const MAX_MEM_OPT_INSTS: usize = 131_072;

/// Pre-resolved `ModuleBuf::imports` indices for C/Rust bulk memory intrinsics
/// (`memcpy`, `memmove`, `memset`, `bzero`, `memcmp`, `bcmp`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemImportIds {
    pub memcpy: Option<u32>,
    pub memmove: Option<u32>,
    pub memset: Option<u32>,
    pub bzero: Option<u32>,
    pub memcmp: Option<u32>,
    pub bcmp: Option<u32>,
}

impl MemImportIds {
    pub fn from_module(m: &ModuleBuf) -> Self {
        let mut ids = Self::default();
        for (i, sym) in m.imports.iter().enumerate() {
            let idx = i as u32;
            match sym.as_str() {
                "memcpy" | "_memcpy" => ids.memcpy = Some(idx),
                "memmove" | "_memmove" => ids.memmove = Some(idx),
                "memset" | "_memset" => ids.memset = Some(idx),
                "bzero" | "_bzero" | "__bzero" => ids.bzero = Some(idx),
                "memcmp" | "_memcmp" => ids.memcmp = Some(idx),
                "bcmp" | "_bcmp" => ids.bcmp = Some(idx),
                _ => {}
            }
        }
        ids
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.memcpy.is_none()
            && self.memmove.is_none()
            && self.memset.is_none()
            && self.bzero.is_none()
            && self.memcmp.is_none()
            && self.bcmp.is_none()
    }

    #[inline]
    fn matches_any(self, imp: u32) -> bool {
        self.memcpy == Some(imp)
            || self.memmove == Some(imp)
            || self.memset == Some(imp)
            || self.bzero == Some(imp)
            || self.memcmp == Some(imp)
            || self.bcmp == Some(imp)
    }
}

/// Lowers constant-size external `memcpy` (`<= 128 B`), `memmove` (`<= 64 B`, overlap-safe load-all-then-store-all),
/// and `memset`/`bzero` (`<= 256 B` zero / `<= 128 B` general) calls directly into inline SSA NEON / scalar memory ops,
/// eliminating `libsystem_platform` (`_platform_memmove` / `_platform_memset`) call overhead and caller-saved spills!
pub fn lower_mem_intrinsics(f: &mut SsaFn, ids: MemImportIds, opt_mode: u8) -> bool {
    crate::check::pass(f, "mem_opt.lower_intrinsics", |f| lower_mem_intrinsics_pass(f, ids, opt_mode))
}

fn lower_mem_intrinsics_pass(f: &mut SsaFn, ids: MemImportIds, opt_mode: u8) -> bool {
    if ids.is_empty() || opt_mode < 2 {
        return false;
    }
    let has_cand = f.blocks.iter().any(|b| {
        b.insts.iter().any(|inst| {
            matches!(
                inst,
                Inst::Call(ci) if ci.lpad.is_none() && matches!(ci.target, CallTarget::Ext(imp) if ids.matches_any(imp))
            )
        })
    });
    let has_zero_bounce_cand = !f.slots.is_empty()
        && (ids.memset.is_some() || ids.bzero.is_some())
        && f.blocks.iter().any(|b| {
            b.insts.iter().any(|inst| {
                matches!(inst, Inst::MemCpy { len, .. } | Inst::SlotCopy { len, .. } if *len >= 64)
            })
        });
    if !has_cand && !has_zero_bounce_cand {
        return false;
    }
    if !has_cand {
        return collapse_zero_init_stack_bounces(f, ids, opt_mode);
    }

    // Fast 1-pass constant propagation over RPO (evaluates `n * size_of::<T>()` even before `sccp` runs!).
    let rpo = f.rpo();
    let mut cval: Vec<Option<u64>> = vec![None; f.val_ty.len()];
    for &b in &rpo {
        for inst in &f.blocks[b.index()].insts {
            match *inst {
                Inst::Const { dst, ty, val } => cval[dst.index()] = Some(val & ty.mask_u64()),
                Inst::Copy { dst, src, .. } => cval[dst.index()] = cval[src.index()],
                Inst::ZExt { dst, src_ty, src, .. } => {
                    cval[dst.index()] = cval[src.index()].map(|v| v & src_ty.mask_u64());
                }
                Inst::Trunc { dst, dst_ty, src, .. } => {
                    cval[dst.index()] = cval[src.index()].map(|v| v & dst_ty.mask_u64());
                }
                Inst::Bitcast { dst, dst_ty, src }
                    if dst_ty.is_int() && f.val_ty[src.index()].is_int() =>
                {
                    cval[dst.index()] = cval[src.index()];
                }
                Inst::IntBin { dst, ty, op, lhs, rhs } => {
                    if let (Some(a), Some(b)) = (cval[lhs.index()], cval[rhs.index()]) {
                        let res = match op {
                            IntBinOp::Add => Some(a.wrapping_add(b)),
                            IntBinOp::Sub => Some(a.wrapping_sub(b)),
                            IntBinOp::Mul => Some(a.wrapping_mul(b)),
                            IntBinOp::Shl => Some(a.wrapping_shl((b as u32) & (ty.bits() - 1))),
                            IntBinOp::LShr => Some((a & ty.mask_u64()).wrapping_shr((b as u32) & (ty.bits() - 1))),
                            IntBinOp::And => Some(a & b),
                            IntBinOp::Or => Some(a | b),
                            IntBinOp::Xor => Some(a ^ b),
                            _ => None,
                        };
                        if let Some(r) = res {
                            cval[dst.index()] = Some(r & ty.mask_u64());
                        }
                    }
                }
                Inst::IntBinImm { dst, ty, op, lhs, imm } => {
                    if let Some(a) = cval[lhs.index()] {
                        let res = match op {
                            IntBinOp::Add => Some(a.wrapping_add(imm)),
                            IntBinOp::Sub => Some(a.wrapping_sub(imm)),
                            IntBinOp::Mul => Some(a.wrapping_mul(imm)),
                            IntBinOp::Shl => Some(a.wrapping_shl((imm as u32) & (ty.bits() - 1))),
                            IntBinOp::LShr => Some((a & ty.mask_u64()).wrapping_shr((imm as u32) & (ty.bits() - 1))),
                            IntBinOp::And => Some(a & imm),
                            IntBinOp::Or => Some(a | imm),
                            IntBinOp::Xor => Some(a ^ imm),
                            _ => None,
                        };
                        if let Some(r) = res {
                            cval[dst.index()] = Some(r & ty.mask_u64());
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let size_opt = matches!(opt_mode, 5 | 6);
    let max_memcpy: u32 = if size_opt { 64 } else { 1024 };
    let max_memmove: u32 = if size_opt { 32 } else { 64 };
    let max_memset_zero: u32 = if size_opt { 64 } else { 256 };
    let max_memset_gen: u32 = if size_opt { 32 } else { 128 };
    let max_memcmp: u32 = if size_opt { 16 } else { 32 };

    let arg_gpr = |args: &[(AbiReg, Ty, Val)], r: u8| -> Option<Val> {
        args.iter()
            .find(|&&(reg, _, _)| reg == AbiReg::Gpr(r) || reg == AbiReg::GprSext(r))
            .map(|&(_, _, v)| v)
    };
    let ret_ok = |rets: &[(AbiReg, Ty, Val)]| -> bool {
        rets.is_empty()
            || (rets.len() == 1 && rets[0].0 == AbiReg::Gpr(0) && matches!(rets[0].1, Ty::Ptr | Ty::I64))
    };
    let memcmp_ret_ok = |rets: &[(AbiReg, Ty, Val)]| -> bool {
        rets.is_empty()
            || (rets.len() == 1
                && matches!(rets[0].0, AbiReg::Gpr(0) | AbiReg::GprSext(0))
                && matches!(rets[0].1, Ty::I32 | Ty::I64))
    };
    let emit_ret_dst = |out: &mut Vec<Inst>, rets: &[(AbiReg, Ty, Val)], dst: Val, dst_ty: Ty| {
        if let Some(&(_, rty, rval)) = rets.first() {
            if rty == dst_ty {
                out.push(Inst::Copy { dst: rval, ty: rty, src: dst });
            } else {
                out.push(Inst::Bitcast { dst: rval, dst_ty: rty, src: dst });
            }
        }
    };

    // Pre-verify `memcmp`/`bcmp` calls whose return value is strictly tested for `== 0` / `!= 0` BEFORE mutating
    // any block's `insts` (since `std::mem::take` temporarily empties the block during rewriting).
    let mut memcmp_eq_zero_ok: FxSet<u32> = FxSet::default();
    if ids.memcmp.is_some() || ids.bcmp.is_some() {
        for b in &f.blocks {
            for inst in &b.insts {
                let Inst::Call(ci) = inst else { continue };
                let CallTarget::Ext(imp) = ci.target else { continue };
                if ci.lpad.is_some()
                    || (ids.memcmp != Some(imp) && ids.bcmp != Some(imp))
                    || ci.args.len() != 3
                    || !memcmp_ret_ok(&ci.rets)
                {
                    continue;
                }
                let Some(len_v) = arg_gpr(&ci.args, 2) else { continue };
                let Some(k) = cval.get(len_v.index()).copied().flatten() else { continue };
                if k > max_memcmp as u64 {
                    continue;
                }
                if let Some(&(_, _, rval)) = ci.rets.first()
                    && memcmp_result_only_eq_zero(f, &rpo, &cval, rval)
                {
                    memcmp_eq_zero_ok.insert(rval.0);
                }
            }
        }
    }

    let mut changed = false;
    for bi in 0..f.blocks.len() {
        let blk_has = f.blocks[bi].insts.iter().any(|inst| {
            matches!(
                inst,
                Inst::Call(ci) if ci.lpad.is_none() && matches!(ci.target, CallTarget::Ext(imp) if ids.matches_any(imp))
            )
        });
        if !blk_has {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[bi].insts);
        let mut out = Vec::with_capacity(old.len() + 8);
        for inst in old {
            let Inst::Call(ref ci) = inst else {
                out.push(inst);
                continue;
            };
            let CallTarget::Ext(imp) = ci.target else {
                out.push(inst);
                continue;
            };
            if ci.lpad.is_some() || !ids.matches_any(imp) {
                out.push(inst);
                continue;
            }

            // 0. Constant-size `memcmp`/`bcmp` (`<= 32 B`) tested ONLY for `== 0` / `!= 0` -> overlapping
            //    `8B`/`4B`/`2B`/`1B` `Load + Xor + Or` (eliminates PLT calls & caller-saved spills in `[u8; N]::eq`!).
            if (ids.memcmp == Some(imp) || ids.bcmp == Some(imp))
                && ci.args.len() == 3
                && memcmp_ret_ok(&ci.rets)
                && let (Some(a), Some(b), Some(len_v)) =
                    (arg_gpr(&ci.args, 0), arg_gpr(&ci.args, 1), arg_gpr(&ci.args, 2))
                && matches!(f.val_ty[a.index()], Ty::Ptr | Ty::I64)
                && matches!(f.val_ty[b.index()], Ty::Ptr | Ty::I64)
                && let Some(k) = cval.get(len_v.index()).copied().flatten()
                && k <= max_memcmp as u64
            {
                let can_inline = match ci.rets.first() {
                    None => true,
                    Some(&(_, _, rval)) => memcmp_eq_zero_ok.contains(&rval.0),
                };
                if can_inline {
                    if let Some(&(_, rty, rval)) = ci.rets.first() {
                        emit_inline_memcmp_eq(f, &mut out, a, b, k as u32, rval, rty);
                    }
                    changed = true;
                    continue;
                }
            }

            if !ret_ok(&ci.rets) {
                out.push(inst);
                continue;
            }

            // 1. Constant-size `memcpy(dst, src, K)` -> `Inst::MemCpy` (unlocks SROA/mem_opt + inline NEON ldp/stp q!).
            if ids.memcpy == Some(imp)
                && ci.args.len() == 3
                && let (Some(dst), Some(src), Some(len_v)) =
                    (arg_gpr(&ci.args, 0), arg_gpr(&ci.args, 1), arg_gpr(&ci.args, 2))
                && matches!(f.val_ty[dst.index()], Ty::Ptr | Ty::I64)
                && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64)
                && let Some(k) = cval.get(len_v.index()).copied().flatten()
                && k <= max_memcpy as u64
            {
                let n = k as u32;
                if n > 0 && dst != src {
                    out.push(Inst::MemCpy { dst, src, len: n });
                }
                emit_ret_dst(&mut out, &ci.rets, dst, f.val_ty[dst.index()]);
                changed = true;
                continue;
            }

            // 2. Constant-size `memmove(dst, src, K)` (`<= 64 B`) -> 100% overlap-safe load-all-then-store-all SSA!
            if ids.memmove == Some(imp)
                && ci.args.len() == 3
                && let (Some(dst), Some(src), Some(len_v)) =
                    (arg_gpr(&ci.args, 0), arg_gpr(&ci.args, 1), arg_gpr(&ci.args, 2))
                && matches!(f.val_ty[dst.index()], Ty::Ptr | Ty::I64)
                && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64)
                && let Some(k) = cval.get(len_v.index()).copied().flatten()
                && k <= max_memmove as u64
            {
                let n = k as u32;
                if n > 0 && dst != src {
                    let mut chunks: Vec<(i32, Option<Ty>, Val)> = Vec::with_capacity(8);
                    let mut off = 0u32;
                    while off + 16 <= n {
                        let v = f.new_val(Ty::V128);
                        out.push(Inst::VecLoad { dst: v, ptr: src, off: off as i32 });
                        chunks.push((off as i32, None, v));
                        off += 16;
                    }
                    for &(sz, ty) in &[(8u32, Ty::I64), (4, Ty::I32), (2, Ty::I16), (1, Ty::I8)] {
                        if off + sz <= n {
                            let v = f.new_val(ty);
                            out.push(Inst::Load { dst: v, ty, ptr: src, off: off as i32 });
                            chunks.push((off as i32, Some(ty), v));
                            off += sz;
                        }
                    }
                    for (o, opt_ty, v) in chunks {
                        match opt_ty {
                            None => out.push(Inst::VecStore { ptr: dst, off: o, val: v }),
                            Some(ty) => out.push(Inst::Store { ty, ptr: dst, off: o, val: v }),
                        }
                    }
                }
                emit_ret_dst(&mut out, &ci.rets, dst, f.val_ty[dst.index()]);
                changed = true;
                continue;
            }

            // 3. Constant-size `memset(dst, byte, K)` / `bzero(dst, K)` -> inline `stp xzr, xzr` / `dup v + stp q, q`!
            let memset_args = if ids.memset == Some(imp) && ci.args.len() == 3 {
                arg_gpr(&ci.args, 0)
                    .zip(arg_gpr(&ci.args, 1))
                    .zip(arg_gpr(&ci.args, 2))
                    .map(|((d, b), l)| (d, Some(b), l))
            } else if ids.bzero == Some(imp) && ci.args.len() == 2 && ci.rets.is_empty() {
                arg_gpr(&ci.args, 0).zip(arg_gpr(&ci.args, 1)).map(|(d, l)| (d, None, l))
            } else {
                None
            };
            if let Some((dst, opt_byte, len_v)) = memset_args
                && matches!(f.val_ty[dst.index()], Ty::Ptr | Ty::I64)
                && let Some(k) = cval.get(len_v.index()).copied().flatten()
            {
                let byte_const = match opt_byte {
                    None => Some(0u8),
                    Some(bv) => cval.get(bv.index()).copied().flatten().map(|v| (v & 0xFF) as u8),
                };
                let is_zero = byte_const == Some(0);
                let cap = if is_zero { max_memset_zero } else { max_memset_gen };
                if k <= cap as u64 {
                    let n = k as u32;
                    if n > 0 {
                        if is_zero && n < 32 {
                            // Scalar zero stores (`<= 31 B`): `peep_a64` folds to `stp xzr, xzr` / `str xzr/wzr` (0 NEON setup!).
                            let mut off = 0u32;
                            let mut z64 = None;
                            while off + 8 <= n {
                                let z = *z64.get_or_insert_with(|| {
                                    let v = f.new_val(Ty::I64);
                                    out.push(Inst::Const { dst: v, ty: Ty::I64, val: 0 });
                                    v
                                });
                                out.push(Inst::Store { ty: Ty::I64, ptr: dst, off: off as i32, val: z });
                                off += 8;
                            }
                            for &(sz, ty) in &[(4u32, Ty::I32), (2, Ty::I16), (1, Ty::I8)] {
                                if off + sz <= n {
                                    let z = f.new_val(ty);
                                    out.push(Inst::Const { dst: z, ty, val: 0 });
                                    out.push(Inst::Store { ty, ptr: dst, off: off as i32, val: z });
                                    off += sz;
                                }
                            }
                        } else if n >= 16 {
                            // 16B+ NEON splat + `stp q, q` (32 bytes / 1 insn!) + optional overlapping tail `stur q`!
                            let b8 = match byte_const {
                                Some(b) => {
                                    let v = f.new_val(Ty::I8);
                                    out.push(Inst::Const { dst: v, ty: Ty::I8, val: b as u64 });
                                    v
                                }
                                None => {
                                    let bv = opt_byte.unwrap();
                                    let bv_ty = f.val_ty[bv.index()];
                                    if bv_ty == Ty::I8 {
                                        bv
                                    } else {
                                        let t = f.new_val(Ty::I8);
                                        out.push(Inst::Trunc { dst: t, dst_ty: Ty::I8, src_ty: bv_ty, src: bv });
                                        t
                                    }
                                }
                            };
                            let zv = f.new_val(Ty::V128);
                            out.push(Inst::VecSplat { dst: zv, elem: VecElem::I8, src: b8 });
                            let mut off = 0u32;
                            while off + 16 <= n {
                                out.push(Inst::VecStore { ptr: dst, off: off as i32, val: zv });
                                off += 16;
                            }
                            if off < n {
                                out.push(Inst::VecStore { ptr: dst, off: (n - 16) as i32, val: zv });
                            }
                        } else {
                            // Non-zero small `1..=15 B` memset.
                            if let Some(b) = byte_const {
                                let w64 = u64::from_ne_bytes([b; 8]);
                                let mut off = 0u32;
                                for &(sz, ty) in &[(8u32, Ty::I64), (4, Ty::I32), (2, Ty::I16), (1, Ty::I8)] {
                                    if off + sz <= n {
                                        let v = f.new_val(ty);
                                        out.push(Inst::Const { dst: v, ty, val: w64 & ty.mask_u64() });
                                        out.push(Inst::Store { ty, ptr: dst, off: off as i32, val: v });
                                        off += sz;
                                    }
                                }
                            } else {
                                let bv = opt_byte.unwrap();
                                let bv_ty = f.val_ty[bv.index()];
                                let b8 = if bv_ty == Ty::I8 {
                                    bv
                                } else {
                                    let t = f.new_val(Ty::I8);
                                    out.push(Inst::Trunc { dst: t, dst_ty: Ty::I8, src_ty: bv_ty, src: bv });
                                    t
                                };
                                if n == 1 {
                                    out.push(Inst::Store { ty: Ty::I8, ptr: dst, off: 0, val: b8 });
                                } else {
                                    let zv = f.new_val(Ty::V128);
                                    out.push(Inst::VecSplat { dst: zv, elem: VecElem::I8, src: b8 });
                                    let w64 = f.new_val(Ty::I64);
                                    out.push(Inst::VecExtract { dst: w64, dst_ty: Ty::I64, elem: VecElem::I64, vec: zv, lane: 0 });
                                    let mut off = 0u32;
                                    for &(sz, ty) in &[(8u32, Ty::I64), (4, Ty::I32), (2, Ty::I16), (1, Ty::I8)] {
                                        if off + sz <= n {
                                            let v = if ty == Ty::I64 {
                                                w64
                                            } else {
                                                let t = f.new_val(ty);
                                                out.push(Inst::Trunc { dst: t, dst_ty: ty, src_ty: Ty::I64, src: w64 });
                                                t
                                            };
                                            out.push(Inst::Store { ty, ptr: dst, off: off as i32, val: v });
                                            off += sz;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    emit_ret_dst(&mut out, &ci.rets, dst, f.val_ty[dst.index()]);
                    changed = true;
                    continue;
                }
            }

            out.push(inst);
        }
        f.blocks[bi].insts = out;
    }

    if !f.slots.is_empty() && (ids.memset.is_some() || ids.bzero.is_some()) {
        changed |= collapse_zero_init_stack_bounces(f, ids, opt_mode);
    }

    changed
}

fn zero_range_add(iv: &mut Vec<(u32, u32)>, lo: u32, hi: u32) {
    if hi <= lo {
        return;
    }
    iv.push((lo, hi));
    iv.sort_unstable();
    let mut out_len = 0usize;
    for i in 0..iv.len() {
        let (s, e) = iv[i];
        if out_len > 0 && iv[out_len - 1].1 >= s {
            iv[out_len - 1].1 = iv[out_len - 1].1.max(e);
        } else {
            iv[out_len] = (s, e);
            out_len += 1;
        }
    }
    iv.truncate(out_len);
}

fn zero_range_kill(iv: &mut Vec<(u32, u32)>, lo: u32, hi: u32) {
    if hi <= lo || iv.is_empty() {
        return;
    }
    let mut next: Vec<(u32, u32)> = Vec::with_capacity(iv.len() + 1);
    for &(s, e) in iv.iter() {
        if e <= lo || s >= hi {
            next.push((s, e));
        } else {
            if s < lo {
                next.push((s, lo));
            }
            if hi < e {
                next.push((hi, e));
            }
        }
    }
    *iv = next;
}

#[inline]
fn zero_range_covers(iv: &[(u32, u32)], lo: u32, hi: u32) -> bool {
    lo < hi && iv.iter().any(|&(s, e)| s <= lo && hi <= e)
}

#[inline]
fn ranges_overlap_u32(a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32) -> bool {
    a_lo < b_hi && b_lo < a_hi
}

/// Emits a zero-fill of `n` bytes at `dst`: inline NEON `VecConst(0, 0) + VecStore` for `<= inline_cap`,
/// or a single external `memset(dst, 0, n)` / `bzero(dst, n)` call for large buffers (`> inline_cap`).
fn emit_zero_fill_insts(
    f: &mut SsaFn,
    out: &mut Vec<Inst>,
    ids: MemImportIds,
    dst: Val,
    n: u32,
    inline_cap: u32,
    rets: &[(AbiReg, Ty, Val)],
) -> bool {
    let dst_ty = f.val_ty[dst.index()];
    let dst_ptr = if dst_ty == Ty::Ptr {
        dst
    } else if dst_ty == Ty::I64 {
        let p = f.new_val(Ty::Ptr);
        out.push(Inst::Bitcast { dst: p, dst_ty: Ty::Ptr, src: dst });
        p
    } else {
        return false;
    };
    if n <= inline_cap && n >= 16 {
        let zv = f.new_val(Ty::V128);
        out.push(Inst::VecConst { dst: zv, lo: 0, hi: 0 });
        let mut off = 0u32;
        while off + 16 <= n {
            out.push(Inst::VecStore { ptr: dst_ptr, off: off as i32, val: zv });
            off += 16;
        }
        if off < n {
            out.push(Inst::VecStore { ptr: dst_ptr, off: (n - 16) as i32, val: zv });
        }
    } else if let Some(imp) = ids.memset {
        let z = f.new_val(Ty::I32);
        let k = f.new_val(Ty::I64);
        out.push(Inst::Const { dst: z, ty: Ty::I32, val: 0 });
        out.push(Inst::Const { dst: k, ty: Ty::I64, val: n as u64 });
        out.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Ext(imp),
            args: vec![
                (AbiReg::Gpr(0), Ty::Ptr, dst_ptr),
                (AbiReg::Gpr(1), Ty::I32, z),
                (AbiReg::Gpr(2), Ty::I64, k),
            ],
            rets: Vec::new(),
            lpad: None,
            lpad_catch: false,
        })));
    } else if let Some(imp) = ids.bzero {
        let k = f.new_val(Ty::I64);
        out.push(Inst::Const { dst: k, ty: Ty::I64, val: n as u64 });
        out.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Ext(imp),
            args: vec![(AbiReg::Gpr(0), Ty::Ptr, dst_ptr), (AbiReg::Gpr(1), Ty::I64, k)],
            rets: Vec::new(),
            lpad: None,
            lpad_catch: false,
        })));
    } else {
        return false;
    }
    if let Some(&(_, rty, rval)) = rets.first() {
        if rty == dst_ty {
            out.push(Inst::Copy { dst: rval, ty: rty, src: dst });
        } else {
            out.push(Inst::Bitcast { dst: rval, dst_ty: rty, src: dst });
        }
    }
    true
}

/// Wave 136: General zero-initialized stack-buffer copy collapsing & stack-bounce zero-init elision.
///
/// 1. Tracks proven-zero byte intervals `[lo, hi)` on each local `StackSlot` inside each basic block
///    (seeded by `SlotStore(0)`, `Store(0)`, `VecStore(0)`, `memset(0)`, `bzero`, and propagated across
///    proven-zero `MemCpy`/`SlotCopy`/`memcpy` copies).
/// 2. Rewrites any `>= 64 B` `MemCpy`/`SlotCopy`/`Call(memcpy)` whose source is a proven-zero stack
///    subrange directly into a zero-fill (inline NEON zero stores or `memset(dst, 0, len)`/`bzero`).
/// 3. Deletes dead zero-writes (and marks `slot.dead = true`) on any unescaped private stack slot that
///    has zero remaining reads across `f` (eliminating multi-KB `Box::new(Default)` stack bounces!).
/// 4. Coalesces contiguous runs (`>= 2` ops, `>= 64 B`, including at least one `memset`/`bzero` or
///    `> inline_cap`) of zero-writes to the same live slot into a single `memset`/`bzero` call!
fn collapse_zero_init_stack_bounces(f: &mut SsaFn, ids: MemImportIds, opt_mode: u8) -> bool {
    let ns = f.slots.len();
    if ns == 0 || f.blocks.is_empty() || (ids.memset.is_none() && ids.bzero.is_none()) {
        return false;
    }
    let has_relevant = f.blocks.iter().any(|b| {
        b.insts.iter().any(|inst| match inst {
            Inst::MemCpy { len, .. } | Inst::SlotCopy { len, .. } => *len >= 64,
            Inst::Call(ci) => {
                ci.lpad.is_none()
                    && matches!(
                        ci.target,
                        CallTarget::Ext(imp)
                            if ids.memcpy == Some(imp) || ids.memset == Some(imp) || ids.bzero == Some(imp)
                    )
            }
            _ => false,
        })
    });
    if !has_relevant {
        return false;
    }

    let rpo = f.rpo();
    let nv = f.val_ty.len();
    let mut cval: Vec<Option<u64>> = vec![None; nv];
    let mut is_zero_vec: Vec<bool> = vec![false; nv];
    for &b in &rpo {
        for inst in &f.blocks[b.index()].insts {
            match *inst {
                Inst::Const { dst, ty, val } => cval[dst.index()] = Some(val & ty.mask_u64()),
                Inst::Copy { dst, src, .. } => {
                    cval[dst.index()] = cval[src.index()];
                    is_zero_vec[dst.index()] = is_zero_vec[src.index()];
                }
                Inst::ZExt { dst, src_ty, src, .. } => {
                    cval[dst.index()] = cval[src.index()].map(|v| v & src_ty.mask_u64());
                }
                Inst::Trunc { dst, dst_ty, src, .. } => {
                    cval[dst.index()] = cval[src.index()].map(|v| v & dst_ty.mask_u64());
                }
                Inst::Bitcast { dst, dst_ty, src }
                    if dst_ty.is_int() && f.val_ty[src.index()].is_int() =>
                {
                    cval[dst.index()] = cval[src.index()];
                }
                Inst::VecConst { dst, lo: 0, hi: 0 } => is_zero_vec[dst.index()] = true,
                Inst::VecSplat { dst, src, .. } if cval[src.index()] == Some(0) => {
                    is_zero_vec[dst.index()] = true;
                }
                _ => {}
            }
        }
    }

    let (slot_ptr, _) = trace_slot_ptrs(f, &rpo);

    let arg_gpr = |args: &[(AbiReg, Ty, Val)], r: u8| -> Option<Val> {
        args.iter()
            .find(|&&(reg, _, _)| reg == AbiReg::Gpr(r) || reg == AbiReg::GprSext(r))
            .map(|&(_, _, v)| v)
    };
    let ret_ok = |rets: &[(AbiReg, Ty, Val)]| -> bool {
        rets.is_empty()
            || (rets.len() == 1 && rets[0].0 == AbiReg::Gpr(0) && matches!(rets[0].1, Ty::Ptr | Ty::I64))
    };
    let slot_range = |f: &SsaFn,
                      slot_ptr: &[Option<(SlotId, i64)>],
                      ptr: Val,
                      off: i32,
                      len: u64|
     -> Option<(SlotId, u32, u32)> {
        let (s, bo) = slot_ptr.get(ptr.index()).copied().flatten()?;
        let lo = bo.checked_add(off as i64)?;
        if lo < 0 {
            return None;
        }
        let hi = (lo as u64).checked_add(len)?;
        if hi > f.slots[s.index()].size as u64 {
            return None;
        }
        Some((s, lo as u32, hi as u32))
    };

    // Determine which slots ever have an untracked/escaping address use.
    let mut slot_unknown_addr = vec![false; ns];
    let mark_unk = |v: Val, unk: &mut [bool]| {
        if let Some((s, _)) = slot_ptr.get(v.index()).copied().flatten() {
            unk[s.index()] = true;
        }
    };
    for blk in &f.blocks {
        for phi in &blk.phis {
            for &(_, v) in &phi.args {
                mark_unk(v, &mut slot_unknown_addr);
            }
        }
        blk.term.for_each_use(|v| mark_unk(v, &mut slot_unknown_addr));
        for inst in &blk.insts {
            match *inst {
                Inst::StackAddr { .. }
                | Inst::Copy { .. }
                | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, .. } => {}
                Inst::Bitcast { dst_ty, src, .. }
                    if matches!(dst_ty, Ty::Ptr | Ty::I64)
                        && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) => {}
                Inst::SlotLoad { .. } | Inst::SlotCopy { .. } => {}
                Inst::SlotStore { val, .. } => mark_unk(val, &mut slot_unknown_addr),
                Inst::Load { ty, ptr, off, .. } => {
                    if slot_ptr.get(ptr.index()).copied().flatten().is_some()
                        && slot_range(f, &slot_ptr, ptr, off, ty.bytes() as u64).is_none()
                    {
                        mark_unk(ptr, &mut slot_unknown_addr);
                    }
                }
                Inst::VecLoad { ptr, off, .. } => {
                    if slot_ptr.get(ptr.index()).copied().flatten().is_some()
                        && slot_range(f, &slot_ptr, ptr, off, 16).is_none()
                    {
                        mark_unk(ptr, &mut slot_unknown_addr);
                    }
                }
                Inst::Store { ty, ptr, off, val } => {
                    mark_unk(val, &mut slot_unknown_addr);
                    if slot_ptr.get(ptr.index()).copied().flatten().is_some()
                        && slot_range(f, &slot_ptr, ptr, off, ty.bytes() as u64).is_none()
                    {
                        mark_unk(ptr, &mut slot_unknown_addr);
                    }
                }
                Inst::VecStore { ptr, off, val } => {
                    mark_unk(val, &mut slot_unknown_addr);
                    if slot_ptr.get(ptr.index()).copied().flatten().is_some()
                        && slot_range(f, &slot_ptr, ptr, off, 16).is_none()
                    {
                        mark_unk(ptr, &mut slot_unknown_addr);
                    }
                }
                Inst::MemCpy { dst, src, len } => {
                    if slot_ptr.get(dst.index()).copied().flatten().is_some()
                        && slot_range(f, &slot_ptr, dst, 0, len as u64).is_none()
                    {
                        mark_unk(dst, &mut slot_unknown_addr);
                    }
                    if slot_ptr.get(src.index()).copied().flatten().is_some()
                        && slot_range(f, &slot_ptr, src, 0, len as u64).is_none()
                    {
                        mark_unk(src, &mut slot_unknown_addr);
                    }
                }
                Inst::Call(ref ci) if ci.lpad.is_none() => {
                    let known_mem = match ci.target {
                        CallTarget::Ext(imp) if ids.memset == Some(imp) && ci.args.len() == 3 => {
                            let ok = arg_gpr(&ci.args, 0)
                                .zip(arg_gpr(&ci.args, 2))
                                .is_some_and(|(d, l)| {
                                    cval.get(l.index()).copied().flatten().is_some_and(|k| {
                                        slot_ptr.get(d.index()).copied().flatten().is_none()
                                            || slot_range(f, &slot_ptr, d, 0, k).is_some()
                                    })
                                });
                            if ok {
                                if let Some(b) = arg_gpr(&ci.args, 1) {
                                    mark_unk(b, &mut slot_unknown_addr);
                                }
                                if let Some(l) = arg_gpr(&ci.args, 2) {
                                    mark_unk(l, &mut slot_unknown_addr);
                                }
                            }
                            ok
                        }
                        CallTarget::Ext(imp) if ids.bzero == Some(imp) && ci.args.len() == 2 => {
                            let ok = arg_gpr(&ci.args, 0)
                                .zip(arg_gpr(&ci.args, 1))
                                .is_some_and(|(d, l)| {
                                    cval.get(l.index()).copied().flatten().is_some_and(|k| {
                                        slot_ptr.get(d.index()).copied().flatten().is_none()
                                            || slot_range(f, &slot_ptr, d, 0, k).is_some()
                                    })
                                });
                            if ok && let Some(l) = arg_gpr(&ci.args, 1) {
                                mark_unk(l, &mut slot_unknown_addr);
                            }
                            ok
                        }
                        CallTarget::Ext(imp) if ids.memcpy == Some(imp) && ci.args.len() == 3 => {
                            let ok = arg_gpr(&ci.args, 0)
                                .zip(arg_gpr(&ci.args, 1))
                                .zip(arg_gpr(&ci.args, 2))
                                .is_some_and(|((d, s), l)| {
                                    cval.get(l.index()).copied().flatten().is_some_and(|k| {
                                        (slot_ptr.get(d.index()).copied().flatten().is_none()
                                            || slot_range(f, &slot_ptr, d, 0, k).is_some())
                                            && (slot_ptr.get(s.index()).copied().flatten().is_none()
                                                || slot_range(f, &slot_ptr, s, 0, k).is_some())
                                    })
                                });
                            if ok && let Some(l) = arg_gpr(&ci.args, 2) {
                                mark_unk(l, &mut slot_unknown_addr);
                            }
                            ok
                        }
                        _ => false,
                    };
                    if !known_mem {
                        inst.for_each_use(|v| mark_unk(v, &mut slot_unknown_addr));
                    }
                }
                _ => {
                    inst.for_each_use(|v| mark_unk(v, &mut slot_unknown_addr));
                }
            }
        }
    }

    let size_opt = matches!(opt_mode, 5 | 6);
    let inline_cap: u32 = if size_opt { 64 } else { 256 };
    let mut changed = false;

    // Sub-pass 1a: Propagate proven-zero stack byte ranges within each block and rewrite `>= 64 B`
    // copies sourced from a proven-zero stack subrange directly into a zero-fill!
    for bi in 0..f.blocks.len() {
        let mut zranges: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ns];
        let clear_unknown = |zr: &mut [Vec<(u32, u32)>]| {
            for si in 0..ns {
                if slot_unknown_addr[si] {
                    zr[si].clear();
                }
            }
        };
        let old = std::mem::take(&mut f.blocks[bi].insts);
        let mut out = Vec::with_capacity(old.len() + 8);
        for inst in old {
            match inst {
                Inst::SlotStore { ty, slot, off, val } => {
                    let hi = off.saturating_add(ty.bytes());
                    if cval.get(val.index()).copied().flatten() == Some(0) {
                        zero_range_add(&mut zranges[slot.index()], off, hi);
                    } else {
                        zero_range_kill(&mut zranges[slot.index()], off, hi);
                    }
                    out.push(inst);
                }
                Inst::Store { ty, ptr, off, val } => {
                    if let Some((s, lo, hi)) = slot_range(f, &slot_ptr, ptr, off, ty.bytes() as u64) {
                        if cval.get(val.index()).copied().flatten() == Some(0) {
                            zero_range_add(&mut zranges[s.index()], lo, hi);
                        } else {
                            zero_range_kill(&mut zranges[s.index()], lo, hi);
                        }
                    } else {
                        clear_unknown(&mut zranges);
                    }
                    out.push(inst);
                }
                Inst::VecStore { ptr, off, val } => {
                    if let Some((s, lo, hi)) = slot_range(f, &slot_ptr, ptr, off, 16) {
                        if is_zero_vec.get(val.index()).copied().unwrap_or(false) {
                            zero_range_add(&mut zranges[s.index()], lo, hi);
                        } else {
                            zero_range_kill(&mut zranges[s.index()], lo, hi);
                        }
                    } else {
                        clear_unknown(&mut zranges);
                    }
                    out.push(inst);
                }
                Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                    let s_hi = src_off.saturating_add(len);
                    let d_hi = dst_off.saturating_add(len);
                    let src_zero = len > 0 && zero_range_covers(&zranges[src_slot.index()], src_off, s_hi);
                    let no_overlap =
                        dst_slot != src_slot || !ranges_overlap_u32(dst_off, d_hi, src_off, s_hi);
                    if src_zero && no_overlap {
                        zero_range_add(&mut zranges[dst_slot.index()], dst_off, d_hi);
                        if len >= 64 {
                            let dp = f.new_val(Ty::Ptr);
                            out.push(Inst::StackAddr { dst: dp, slot: dst_slot, off: dst_off as i32 });
                            if emit_zero_fill_insts(f, &mut out, ids, dp, len, inline_cap, &[]) {
                                f.slots[dst_slot.index()].escaped = true;
                                changed = true;
                                continue;
                            }
                            out.pop();
                        }
                    } else {
                        zero_range_kill(&mut zranges[dst_slot.index()], dst_off, d_hi);
                    }
                    out.push(inst);
                }
                Inst::MemCpy { dst, src, len } => {
                    let src_sr = slot_range(f, &slot_ptr, src, 0, len as u64);
                    let dst_sr = slot_range(f, &slot_ptr, dst, 0, len as u64);
                    let src_zero = len > 0
                        && src_sr.is_some_and(|(ss, slo, shi)| zero_range_covers(&zranges[ss.index()], slo, shi));
                    let self_overlap = match (dst_sr, src_sr) {
                        (Some((ds, dlo, dhi)), Some((ss, slo, shi))) if ds == ss => {
                            ranges_overlap_u32(dlo, dhi, slo, shi)
                        }
                        _ => false,
                    };
                    if src_zero && !self_overlap {
                        if let Some((ds, dlo, dhi)) = dst_sr {
                            zero_range_add(&mut zranges[ds.index()], dlo, dhi);
                        } else {
                            clear_unknown(&mut zranges);
                        }
                        if len >= 64 && emit_zero_fill_insts(f, &mut out, ids, dst, len, inline_cap, &[]) {
                            changed = true;
                            continue;
                        }
                    } else if let Some((ds, dlo, dhi)) = dst_sr {
                        zero_range_kill(&mut zranges[ds.index()], dlo, dhi);
                    } else {
                        clear_unknown(&mut zranges);
                    }
                    out.push(inst);
                }
                Inst::Call(ref ci) if ci.lpad.is_none() => {
                    let mut handled = false;
                    if let CallTarget::Ext(imp) = ci.target {
                        if ids.memset == Some(imp)
                            && ci.args.len() == 3
                            && let (Some(dst), Some(bv), Some(lv)) =
                                (arg_gpr(&ci.args, 0), arg_gpr(&ci.args, 1), arg_gpr(&ci.args, 2))
                            && let Some(k) = cval.get(lv.index()).copied().flatten()
                        {
                            handled = true;
                            if let Some((ds, dlo, dhi)) = slot_range(f, &slot_ptr, dst, 0, k) {
                                if cval.get(bv.index()).copied().flatten().map(|v| v & 0xFF) == Some(0) {
                                    zero_range_add(&mut zranges[ds.index()], dlo, dhi);
                                } else {
                                    zero_range_kill(&mut zranges[ds.index()], dlo, dhi);
                                }
                            } else {
                                clear_unknown(&mut zranges);
                            }
                        } else if ids.bzero == Some(imp)
                            && ci.args.len() == 2
                            && let (Some(dst), Some(lv)) = (arg_gpr(&ci.args, 0), arg_gpr(&ci.args, 1))
                            && let Some(k) = cval.get(lv.index()).copied().flatten()
                        {
                            handled = true;
                            if let Some((ds, dlo, dhi)) = slot_range(f, &slot_ptr, dst, 0, k) {
                                zero_range_add(&mut zranges[ds.index()], dlo, dhi);
                            } else {
                                clear_unknown(&mut zranges);
                            }
                        } else if ids.memcpy == Some(imp)
                            && ci.args.len() == 3
                            && ret_ok(&ci.rets)
                            && let (Some(dst), Some(src), Some(lv)) =
                                (arg_gpr(&ci.args, 0), arg_gpr(&ci.args, 1), arg_gpr(&ci.args, 2))
                            && let Some(k) = cval.get(lv.index()).copied().flatten()
                        {
                            handled = true;
                            let src_sr = slot_range(f, &slot_ptr, src, 0, k);
                            let dst_sr = slot_range(f, &slot_ptr, dst, 0, k);
                            let src_zero = k > 0
                                && src_sr.is_some_and(|(ss, slo, shi)| {
                                    zero_range_covers(&zranges[ss.index()], slo, shi)
                                });
                            let self_overlap = match (dst_sr, src_sr) {
                                (Some((ds, dlo, dhi)), Some((ss, slo, shi))) if ds == ss => {
                                    ranges_overlap_u32(dlo, dhi, slo, shi)
                                }
                                _ => false,
                            };
                            if src_zero && !self_overlap {
                                if let Some((ds, dlo, dhi)) = dst_sr {
                                    zero_range_add(&mut zranges[ds.index()], dlo, dhi);
                                } else {
                                    clear_unknown(&mut zranges);
                                }
                                if let Ok(n) = u32::try_from(k)
                                    && n >= 64
                                    && emit_zero_fill_insts(f, &mut out, ids, dst, n, inline_cap, &ci.rets)
                                {
                                    changed = true;
                                    continue;
                                }
                            } else if let Some((ds, dlo, dhi)) = dst_sr {
                                zero_range_kill(&mut zranges[ds.index()], dlo, dhi);
                            } else {
                                clear_unknown(&mut zranges);
                            }
                        }
                    }
                    if !handled {
                        clear_unknown(&mut zranges);
                    }
                    out.push(inst);
                }
                Inst::StoreIdx { .. }
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::Call(_) => {
                    clear_unknown(&mut zranges);
                    out.push(inst);
                }
                _ => out.push(inst),
            }
        }
        f.blocks[bi].insts = out;
    }

    // Refresh `slot_ptr` & `cval` after any Sub-pass 1a rewrites.
    let (slot_ptr, _) = trace_slot_ptrs(f, &rpo);
    let nv2 = f.val_ty.len();
    cval.resize(nv2, None);
    is_zero_vec.resize(nv2, false);
    for &b in &rpo {
        for inst in &f.blocks[b.index()].insts {
            match *inst {
                Inst::Const { dst, ty, val } => cval[dst.index()] = Some(val & ty.mask_u64()),
                Inst::Copy { dst, src, .. } => {
                    cval[dst.index()] = cval[src.index()];
                    is_zero_vec[dst.index()] = is_zero_vec[src.index()];
                }
                Inst::VecConst { dst, lo: 0, hi: 0 } => is_zero_vec[dst.index()] = true,
                Inst::VecSplat { dst, src, .. } if cval[src.index()] == Some(0) => {
                    is_zero_vec[dst.index()] = true;
                }
                _ => {}
            }
        }
    }

    // Sub-pass 1b: Delete ALL writes to any private (`!slot_unknown_addr[si]`) stack slot that has
    // ZERO remaining reads anywhere in `f`, and mark `f.slots[si].dead = true`!
    let mut slot_read = vec![false; ns];
    for blk in &f.blocks {
        for inst in &blk.insts {
            match *inst {
                Inst::SlotLoad { slot, .. } => slot_read[slot.index()] = true,
                Inst::SlotCopy { src_slot, .. } => slot_read[src_slot.index()] = true,
                Inst::Load { ptr, .. } | Inst::VecLoad { ptr, .. } => {
                    if let Some((s, _)) = slot_ptr.get(ptr.index()).copied().flatten() {
                        slot_read[s.index()] = true;
                    }
                }
                Inst::MemCpy { src, .. } => {
                    if let Some((s, _)) = slot_ptr.get(src.index()).copied().flatten() {
                        slot_read[s.index()] = true;
                    }
                }
                Inst::Call(ref ci) => {
                    if let CallTarget::Ext(imp) = ci.target
                        && ids.memcpy == Some(imp)
                        && let Some(src) = arg_gpr(&ci.args, 1)
                        && let Some((s, _)) = slot_ptr.get(src.index()).copied().flatten()
                    {
                        slot_read[s.index()] = true;
                    }
                }
                _ => {}
            }
        }
    }
    let dead_private: Vec<bool> = (0..ns)
        .map(|si| !f.slots[si].dead && !slot_unknown_addr[si] && !slot_read[si])
        .collect();
    if dead_private.iter().any(|&d| d) {
        let mut killed_any = false;
        for bi in 0..f.blocks.len() {
            let old = std::mem::take(&mut f.blocks[bi].insts);
            let mut out = Vec::with_capacity(old.len());
            for inst in old {
                let drop_inst = match &inst {
                    Inst::SlotStore { slot, .. } => dead_private[slot.index()],
                    Inst::SlotCopy { dst_slot, .. } => dead_private[dst_slot.index()],
                    Inst::Store { ty, ptr, off, .. } => slot_range(f, &slot_ptr, *ptr, *off, ty.bytes() as u64)
                        .is_some_and(|(s, _, _)| dead_private[s.index()]),
                    Inst::VecStore { ptr, off, .. } => slot_range(f, &slot_ptr, *ptr, *off, 16)
                        .is_some_and(|(s, _, _)| dead_private[s.index()]),
                    Inst::Call(ci) if ci.lpad.is_none() => match ci.target {
                        CallTarget::Ext(imp)
                            if (ids.memset == Some(imp) && ci.args.len() == 3)
                                || (ids.bzero == Some(imp) && ci.args.len() == 2) =>
                        {
                            let len_arg = if ids.memset == Some(imp) {
                                arg_gpr(&ci.args, 2)
                            } else {
                                arg_gpr(&ci.args, 1)
                            };
                            if let Some(dst) = arg_gpr(&ci.args, 0)
                                && let Some(lv) = len_arg
                                && let Some(k) = cval.get(lv.index()).copied().flatten()
                                && slot_range(f, &slot_ptr, dst, 0, k)
                                    .is_some_and(|(s, _, _)| dead_private[s.index()])
                                && ret_ok(&ci.rets)
                            {
                                if let Some(&(_, rty, rval)) = ci.rets.first() {
                                    let dty = f.val_ty[dst.index()];
                                    if rty == dty {
                                        out.push(Inst::Copy { dst: rval, ty: rty, src: dst });
                                    } else {
                                        out.push(Inst::Bitcast { dst: rval, dst_ty: rty, src: dst });
                                    }
                                }
                                true
                            } else {
                                false
                            }
                        }
                        _ => false,
                    },
                    _ => false,
                };
                if drop_inst {
                    killed_any = true;
                } else {
                    out.push(inst);
                }
            }
            f.blocks[bi].insts = out;
        }
        if killed_any {
            // Prune now-unused `StackAddr`/`Copy`/`Bitcast`/`IntBinImm` chains for `dead_private` slots
            // before marking any unreferenced slot `dead = true` (keeps `f.verify()` 100% happy!).
            for _ in 0..3 {
                let mut uses = vec![0u32; f.val_ty.len()];
                for blk in &f.blocks {
                    for phi in &blk.phis {
                        for &(_, v) in &phi.args {
                            uses[v.index()] = uses[v.index()].saturating_add(1);
                        }
                    }
                    for inst in &blk.insts {
                        inst.for_each_use(|v| uses[v.index()] = uses[v.index()].saturating_add(1));
                    }
                    blk.term.for_each_use(|v| uses[v.index()] = uses[v.index()].saturating_add(1));
                }
                let mut pruned = false;
                for blk in &mut f.blocks {
                    let prev_len = blk.insts.len();
                    blk.insts.retain(|inst| {
                        let is_dead_addr = match *inst {
                            Inst::StackAddr { dst, slot, .. } => {
                                dead_private[slot.index()] && uses[dst.index()] == 0
                            }
                            Inst::Copy { dst, .. }
                            | Inst::Bitcast { dst, .. }
                            | Inst::IntBinImm { dst, op: IntBinOp::Add | IntBinOp::Sub, .. } => {
                                uses[dst.index()] == 0
                                    && slot_ptr
                                        .get(dst.index())
                                        .copied()
                                        .flatten()
                                        .is_some_and(|(s, _)| dead_private[s.index()])
                            }
                            _ => false,
                        };
                        !is_dead_addr
                    });
                    if blk.insts.len() != prev_len {
                        pruned = true;
                    }
                }
                if !pruned {
                    break;
                }
            }
            let mut still_ref = vec![false; ns];
            for blk in &f.blocks {
                for inst in &blk.insts {
                    match *inst {
                        Inst::StackAddr { slot, .. }
                        | Inst::SlotLoad { slot, .. }
                        | Inst::SlotStore { slot, .. } => still_ref[slot.index()] = true,
                        Inst::SlotCopy { dst_slot, src_slot, .. } => {
                            still_ref[dst_slot.index()] = true;
                            still_ref[src_slot.index()] = true;
                        }
                        _ => {}
                    }
                }
            }
            for si in 0..ns {
                if dead_private[si] && !still_ref[si] {
                    f.slots[si].dead = true;
                }
            }
            changed = true;
        }
    }

    // Sub-pass 1c: Coalesce contiguous runs (`>= 2` ops, `>= 64 B`, and either containing a `memset`/`bzero`
    // call or covering `> inline_cap` bytes) of zero-writes to the SAME live slot into ONE `memset`/`bzero`!
    struct ZeroRunOp {
        ii: usize,
        lo: u32,
        hi: u32,
        is_call: bool,
        ret_dst: Option<(Val, Ty, Val)>,
    }
    for bi in 0..f.blocks.len() {
        let n = f.blocks[bi].insts.len();
        if n < 2 {
            continue;
        }
        let mut to_delete = vec![false; n];
        let mut replace_at: Vec<(usize, Vec<Inst>)> = Vec::new();
        let mut active_slot: Option<SlotId> = None;
        let mut run: Vec<ZeroRunOp> = Vec::new();

        let flush_run = |f: &mut SsaFn,
                         slot_opt: &mut Option<SlotId>,
                         run: &mut Vec<ZeroRunOp>,
                         to_delete: &mut [bool],
                         replace_at: &mut Vec<(usize, Vec<Inst>)>| {
            let Some(slot) = slot_opt.take() else {
                run.clear();
                return;
            };
            if run.len() < 2 {
                run.clear();
                return;
            }
            let mut iv: Vec<(u32, u32)> = Vec::with_capacity(run.len());
            let mut has_call = false;
            for op in run.iter() {
                zero_range_add(&mut iv, op.lo, op.hi);
                has_call |= op.is_call;
            }
            if iv.len() != 1 {
                run.clear();
                return;
            }
            let (lo, hi) = iv[0];
            let total = hi - lo;
            if total < 64 || (!has_call && total <= inline_cap) {
                run.clear();
                return;
            }
            let last_ii = run.last().unwrap().ii;
            let mut emit = Vec::with_capacity(run.len() + 6);
            for op in run.iter() {
                to_delete[op.ii] = true;
                if let Some((dst, rty, rval)) = op.ret_dst {
                    let dty = f.val_ty[dst.index()];
                    if rty == dty {
                        emit.push(Inst::Copy { dst: rval, ty: rty, src: dst });
                    } else {
                        emit.push(Inst::Bitcast { dst: rval, dst_ty: rty, src: dst });
                    }
                }
            }
            let dp = f.new_val(Ty::Ptr);
            emit.push(Inst::StackAddr { dst: dp, slot, off: lo as i32 });
            if emit_zero_fill_insts(f, &mut emit, ids, dp, total, 0, &[]) {
                f.slots[slot.index()].escaped = true;
                replace_at.push((last_ii, emit));
            } else {
                for op in run.iter() {
                    to_delete[op.ii] = false;
                }
            }
            run.clear();
        };

        for ii in 0..n {
            let inst = &f.blocks[bi].insts[ii];
            let zero_op: Option<(SlotId, ZeroRunOp)> = match *inst {
                Inst::SlotStore { ty, slot, off, val }
                    if cval.get(val.index()).copied().flatten() == Some(0) =>
                {
                    Some((
                        slot,
                        ZeroRunOp { ii, lo: off, hi: off.saturating_add(ty.bytes()), is_call: false, ret_dst: None },
                    ))
                }
                Inst::Store { ty, ptr, off, val }
                    if cval.get(val.index()).copied().flatten() == Some(0) =>
                {
                    slot_range(f, &slot_ptr, ptr, off, ty.bytes() as u64).map(|(s, lo, hi)| {
                        (s, ZeroRunOp { ii, lo, hi, is_call: false, ret_dst: None })
                    })
                }
                Inst::VecStore { ptr, off, val }
                    if is_zero_vec.get(val.index()).copied().unwrap_or(false) =>
                {
                    slot_range(f, &slot_ptr, ptr, off, 16).map(|(s, lo, hi)| {
                        (s, ZeroRunOp { ii, lo, hi, is_call: false, ret_dst: None })
                    })
                }
                Inst::Call(ref ci) if ci.lpad.is_none() && ret_ok(&ci.rets) => match ci.target {
                    CallTarget::Ext(imp)
                        if ids.memset == Some(imp)
                            && ci.args.len() == 3
                            && let (Some(dst), Some(bv), Some(lv)) =
                                (arg_gpr(&ci.args, 0), arg_gpr(&ci.args, 1), arg_gpr(&ci.args, 2))
                            && cval.get(bv.index()).copied().flatten().map(|v| v & 0xFF) == Some(0)
                            && let Some(k) = cval.get(lv.index()).copied().flatten() =>
                    {
                        slot_range(f, &slot_ptr, dst, 0, k).map(|(s, lo, hi)| {
                            let ret_dst = ci.rets.first().map(|&(_, rty, rval)| (dst, rty, rval));
                            (s, ZeroRunOp { ii, lo, hi, is_call: true, ret_dst })
                        })
                    }
                    CallTarget::Ext(imp)
                        if ids.bzero == Some(imp)
                            && ci.args.len() == 2
                            && let (Some(dst), Some(lv)) = (arg_gpr(&ci.args, 0), arg_gpr(&ci.args, 1))
                            && let Some(k) = cval.get(lv.index()).copied().flatten() =>
                    {
                        slot_range(f, &slot_ptr, dst, 0, k).map(|(s, lo, hi)| {
                            (s, ZeroRunOp { ii, lo, hi, is_call: true, ret_dst: None })
                        })
                    }
                    _ => None,
                },
                _ => None,
            };
            if let Some((s, op)) = zero_op {
                if active_slot != Some(s) {
                    flush_run(f, &mut active_slot, &mut run, &mut to_delete, &mut replace_at);
                    active_slot = Some(s);
                }
                run.push(op);
            } else if !inst.has_side_effects()
                && !matches!(
                    *inst,
                    Inst::Load { .. } | Inst::LoadIdx { .. } | Inst::VecLoad { .. } | Inst::SlotLoad { .. }
                )
            {
                // Pure non-memory instruction (e.g. `Const(0)` / `StackAddr`): keep run open.
            } else {
                flush_run(f, &mut active_slot, &mut run, &mut to_delete, &mut replace_at);
            }
        }
        flush_run(f, &mut active_slot, &mut run, &mut to_delete, &mut replace_at);

        if !replace_at.is_empty() {
            let old = std::mem::take(&mut f.blocks[bi].insts);
            let mut out = Vec::with_capacity(old.len());
            let mut r_idx = 0usize;
            for (ii, inst) in old.into_iter().enumerate() {
                if r_idx < replace_at.len() && replace_at[r_idx].0 == ii {
                    out.extend(std::mem::take(&mut replace_at[r_idx].1));
                    r_idx += 1;
                } else if !to_delete[ii] {
                    out.push(inst);
                }
            }
            f.blocks[bi].insts = out;
            changed = true;
        }
    }

    changed
}

/// Returns `true` iff every use of `root` (and its lossless `Copy`/`ZExt`/`SExt`/`Trunc(I64->I32)` aliases)
/// across `f` only tests equality/inequality against `0` (`== 0` / `!= 0`), never signed/unsigned ordering
/// (`< 0` / `> 0`) or escaping into a `Phi`/`Store`/`Call`/`Ret`.
fn memcmp_result_only_eq_zero(f: &SsaFn, rpo: &[BlockId], cval: &[Option<u64>], root: Val) -> bool {
    let mut eq_set: FxSet<Val> = FxSet::default();
    eq_set.insert(root);
    for &bid in rpo {
        for inst in &f.blocks[bid.index()].insts {
            match *inst {
                Inst::Copy { dst, src, .. }
                | Inst::ZExt { dst, src, .. }
                | Inst::SExt { dst, src, .. }
                    if eq_set.contains(&src) =>
                {
                    eq_set.insert(dst);
                }
                Inst::Trunc { dst, dst_ty: Ty::I32, src_ty: Ty::I64, src }
                    if eq_set.contains(&src) =>
                {
                    eq_set.insert(dst);
                }
                _ => {}
            }
        }
    }

    let is_zero_const = |v: Val| -> bool { cval.get(v.index()).copied().flatten() == Some(0) };
    for b in &f.blocks {
        for phi in &b.phis {
            if phi.args.iter().any(|&(_, v)| eq_set.contains(&v)) {
                return false;
            }
        }
        for inst in &b.insts {
            if inst.dst().is_some_and(|d| eq_set.contains(&d)) {
                continue;
            }
            match *inst {
                Inst::ICmpImm { op: ICmpOp::Eq | ICmpOp::Ne, lhs, imm: 0, .. }
                    if eq_set.contains(&lhs) =>
                {
                    continue;
                }
                Inst::ICmp { op: ICmpOp::Eq | ICmpOp::Ne, lhs, rhs, .. } => {
                    let l = eq_set.contains(&lhs);
                    let r = eq_set.contains(&rhs);
                    if (l && !r && is_zero_const(rhs)) || (r && !l && is_zero_const(lhs)) {
                        continue;
                    }
                }
                _ => {}
            }
            let mut bad = false;
            inst.for_each_use(|v| {
                if eq_set.contains(&v) {
                    bad = true;
                }
            });
            if bad {
                return false;
            }
        }
        match b.term {
            Terminator::BrICmpImm { op: ICmpOp::Eq | ICmpOp::Ne, lhs, imm: 0, .. }
                if eq_set.contains(&lhs) => {}
            Terminator::BrICmp { op: ICmpOp::Eq | ICmpOp::Ne, lhs, rhs, .. }
                if (eq_set.contains(&lhs) && !eq_set.contains(&rhs) && is_zero_const(rhs))
                    || (eq_set.contains(&rhs) && !eq_set.contains(&lhs) && is_zero_const(lhs)) => {}
            Terminator::Switch { val, ref cases, .. }
                if eq_set.contains(&val) && cases.len() == 1 && cases[0].0 == 0 => {}
            _ => {
                let mut bad = false;
                b.term.for_each_use(|v| {
                    if eq_set.contains(&v) {
                        bad = true;
                    }
                });
                if bad {
                    return false;
                }
            }
        }
    }
    true
}

/// Emits an inline equality-only comparison for `memcmp(a, b, n)` (`n <= 32`) producing `0` iff all `n` bytes
/// match and non-zero otherwise.
fn emit_inline_memcmp_eq(
    f: &mut SsaFn,
    out: &mut Vec<Inst>,
    a: Val,
    b: Val,
    n: u32,
    rval: Val,
    rty: Ty,
) {
    if n == 0 || a == b {
        out.push(Inst::Const { dst: rval, ty: rty, val: 0 });
        return;
    }
    fn emit_xor_chunk(f: &mut SsaFn, out: &mut Vec<Inst>, a: Val, b: Val, ty: Ty, off: i32) -> Val {
        let va = f.new_val(ty);
        let vb = f.new_val(ty);
        let xd = f.new_val(ty);
        out.push(Inst::Load { dst: va, ty, ptr: a, off });
        out.push(Inst::Load { dst: vb, ty, ptr: b, off });
        out.push(Inst::IntBin { dst: xd, ty, op: IntBinOp::Xor, lhs: va, rhs: vb });
        xd
    }
    let emit_widen = |out: &mut Vec<Inst>, src: Val, src_ty: Ty| {
        if rty == src_ty {
            out.push(Inst::Copy { dst: rval, ty: rty, src });
        } else {
            out.push(Inst::ZExt { dst: rval, dst_ty: rty, src_ty, src });
        }
    };

    match n {
        1 => {
            let d = emit_xor_chunk(f, out, a, b, Ty::I8, 0);
            emit_widen(out, d, Ty::I8);
        }
        2 => {
            let d = emit_xor_chunk(f, out, a, b, Ty::I16, 0);
            emit_widen(out, d, Ty::I16);
        }
        3 => {
            let d0 = emit_xor_chunk(f, out, a, b, Ty::I16, 0);
            let d1 = emit_xor_chunk(f, out, a, b, Ty::I16, 1);
            let acc = f.new_val(Ty::I16);
            out.push(Inst::IntBin { dst: acc, ty: Ty::I16, op: IntBinOp::Or, lhs: d0, rhs: d1 });
            emit_widen(out, acc, Ty::I16);
        }
        4 => {
            let d = emit_xor_chunk(f, out, a, b, Ty::I32, 0);
            emit_widen(out, d, Ty::I32);
        }
        5..=7 => {
            let d0 = emit_xor_chunk(f, out, a, b, Ty::I32, 0);
            let d1 = emit_xor_chunk(f, out, a, b, Ty::I32, (n - 4) as i32);
            let acc = f.new_val(Ty::I32);
            out.push(Inst::IntBin { dst: acc, ty: Ty::I32, op: IntBinOp::Or, lhs: d0, rhs: d1 });
            emit_widen(out, acc, Ty::I32);
        }
        _ => {
            let mut off = 0u32;
            let mut acc: Option<Val> = None;
            while off + 8 <= n {
                let d = emit_xor_chunk(f, out, a, b, Ty::I64, off as i32);
                acc = Some(match acc {
                    None => d,
                    Some(prev) => {
                        let o = f.new_val(Ty::I64);
                        out.push(Inst::IntBin { dst: o, ty: Ty::I64, op: IntBinOp::Or, lhs: prev, rhs: d });
                        o
                    }
                });
                off += 8;
            }
            if off < n {
                let d = emit_xor_chunk(f, out, a, b, Ty::I64, (n - 8) as i32);
                let prev = acc.unwrap();
                let o = f.new_val(Ty::I64);
                out.push(Inst::IntBin { dst: o, ty: Ty::I64, op: IntBinOp::Or, lhs: prev, rhs: d });
                acc = Some(o);
            }
            let diff64 = acc.unwrap();
            if rty == Ty::I64 {
                out.push(Inst::Copy { dst: rval, ty: Ty::I64, src: diff64 });
            } else {
                let nz = f.new_val(Ty::I8);
                out.push(Inst::ICmpImm { dst: nz, ty: Ty::I64, op: ICmpOp::Ne, lhs: diff64, imm: 0 });
                out.push(Inst::ZExt { dst: rval, dst_ty: rty, src_ty: Ty::I8, src: nz });
            }
        }
    }
}

/// Canonical base object of a memory reference for fast sound alias analysis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum MemBase {
    Slot(SlotId),
    Global(GlobalKind),
    Param(Val),
    Ptr(Val),
}

/// Canonical memory access `(base, byte_offset, byte_size)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MemLoc {
    pub base: MemBase,
    pub off: i64,
    pub size: u32,
}

impl MemLoc {
    #[inline]
    pub fn is_rodata(&self) -> bool {
        matches!(self.base, MemBase::Global(GlobalKind::Rodata(_)))
    }

    /// True iff `self` addresses immutable memory (`Rodata`, a whole-struct freeze `&T` `PARAM_READONLY` param,
    /// or frozen 8-byte words inside a `!Freeze` `&T` param via `param_word_freeze` such as `TyCtxt`/`FnCtxt`).
    #[inline]
    pub fn is_readonly(&self, f: &SsaFn) -> bool {
        self.is_rodata()
            || matches!(self.base, MemBase::Param(p) if f.is_param_range_readonly(p, self.off, self.size))
    }

    #[inline]
    pub fn is_unescaped_slot(&self, f: &SsaFn) -> bool {
        matches!(self.base, MemBase::Slot(s) if !f.slots[s.index()].escaped)
    }
}

/// Precomputed base-pointer resolution table (`ptr_info[v] -> (MemBase, const_byte_off)`),
/// `slot_min_origin[v]` recording the minimum `StackAddr` origin offset for stack-derived pointers,
/// `ro_ptr[v]` marking pointers derived directly (via `Copy`/`Bitcast`/`IntBinImm`/`PtrIdx`/`Select`/all-ro `Phi`,
/// NEVER through `Load`) from `GlobalKind::Rodata`, proven-immutable `GlobalKind::Data`, or `SsaFn::param_readonly`,
/// and `ro_globals` recording `GlobalKind::Data(base)` offsets proven immutable by whole-program `ReadOnlyData`.
pub(crate) struct PtrTable {
    info: Vec<(MemBase, i64)>,
    slot_min_origin: Vec<i64>,
    ro_ptr: Vec<bool>,
    ro_globals: FxSet<u32>,
    /// Wave 124 (`#3036` §1): Entry `param_noalias` root `Val` for pointers derived purely via pointer arithmetic
    /// (`Copy`/`Bitcast`/`Add`/`Sub`/`PtrIdx`/same-root `Select`/`Phi`, NEVER through `Load`!).
    noalias_root: Vec<Val>,
    /// Wave 130: Values proven in `[0, u32::MAX]`, so `base + (idx << scale)` (`scale <= 4`,
    /// `0 < base_off <= 2^40`) can never wrap `i64` or reach offsets `< base_off`.
    nonneg_u32: Vec<bool>,
}

impl PtrTable {
    pub fn build(f: &SsaFn) -> Self {
        let rpo = f.rpo();
        Self::build_with_rpo_and_ro(f, &rpo, None)
    }

    pub fn build_with_rpo(f: &SsaFn, rpo: &[BlockId]) -> Self {
        Self::build_with_rpo_and_ro(f, rpo, None)
    }

    pub(crate) fn build_with_rpo_and_ro(
        f: &SsaFn,
        rpo: &[BlockId],
        ro_data: Option<&crate::sccp::ReadOnlyData<'_>>,
    ) -> Self {
        let nv = f.val_ty.len();
        let mut info: Vec<(MemBase, i64)> = (0..nv as u32).map(|v| (MemBase::Ptr(Val(v)), 0)).collect();
        let mut slot_min_origin: Vec<i64> = vec![0; nv];
        let mut ro_ptr: Vec<bool> = vec![false; nv];
        let mut noalias_root: Vec<Val> = vec![Val::INVALID; nv];
        let mut nonneg_u32: Vec<bool> = vec![false; nv];
        let mut const_val: Vec<Option<i64>> = vec![None; nv];
        let mut ro_globals: FxSet<u32> = FxSet::default();
        let mut rpo_pos: Vec<u32> = vec![u32::MAX; f.blocks.len()];
        for (idx, &b) in rpo.iter().enumerate() {
            rpo_pos[b.index()] = idx as u32;
        }
        for (bi_pos, &b) in rpo.iter().enumerate() {
            let blk = &f.blocks[b.index()];
            for phi in &blk.phis {
                if !phi.args.is_empty()
                    && phi.args.iter().all(|&(pred, v)| {
                        rpo_pos[pred.index()] < bi_pos as u32
                            && v.is_valid()
                            && ro_ptr[v.index()]
                    })
                {
                    ro_ptr[phi.dst.index()] = true;
                }
                if !phi.args.is_empty()
                    && phi.args.iter().all(|&(pred, v)| rpo_pos[pred.index()] < bi_pos as u32 && v.is_valid())
                {
                    let first_r = noalias_root[phi.args[0].1.index()];
                    if first_r.is_valid() && phi.args[1..].iter().all(|&(_, v)| noalias_root[v.index()] == first_r) {
                        noalias_root[phi.dst.index()] = first_r;
                    }
                }
            }
            for inst in &blk.insts {
                match *inst {
                    Inst::Const { dst, val, .. } => {
                        const_val[dst.index()] = Some(val as i64);
                        if val <= 0xFFFF_FFFF {
                            nonneg_u32[dst.index()] = true;
                        }
                    }
                    Inst::ZExt { dst, src_ty: Ty::I8 | Ty::I16 | Ty::I32, .. } => {
                        nonneg_u32[dst.index()] = true;
                    }
                    Inst::IntBinImm { dst, ty, op: IntBinOp::And, imm, .. }
                        if matches!(ty, Ty::I8 | Ty::I16 | Ty::I32) || imm <= 0xFFFF_FFFF =>
                    {
                        nonneg_u32[dst.index()] = true;
                    }
                    Inst::IntBinImm { dst, ty, op: IntBinOp::LShr, imm, .. }
                        if matches!(ty, Ty::I8 | Ty::I16 | Ty::I32) || (imm & 63) >= 32 =>
                    {
                        nonneg_u32[dst.index()] = true;
                    }
                    Inst::Param { dst, .. } => {
                        info[dst.index()] = (MemBase::Param(dst), 0);
                        ro_ptr[dst.index()] = f.param_readonly.contains(dst);
                        if f.param_noalias.contains(dst) {
                            noalias_root[dst.index()] = dst;
                        }
                    }
                    Inst::StackAddr { dst, slot, off } => {
                        let o = off as i64;
                        info[dst.index()] = (MemBase::Slot(slot), o);
                        slot_min_origin[dst.index()] = o;
                    }
                    Inst::GlobalAddr { dst, kind } => {
                        info[dst.index()] = (MemBase::Global(kind), 0);
                        let is_ro = match kind {
                            GlobalKind::Rodata(_) => true,
                            GlobalKind::Data(off) => {
                                let imm = ro_data.is_some_and(|ro| ro.item_never_written(off));
                                if imm {
                                    ro_globals.insert(off);
                                }
                                imm
                            }
                            _ => false,
                        };
                        ro_ptr[dst.index()] = is_ro;
                    }
                    Inst::Copy { dst, src, .. } => {
                        info[dst.index()] = info[src.index()];
                        slot_min_origin[dst.index()] = slot_min_origin[src.index()];
                        ro_ptr[dst.index()] = ro_ptr[src.index()];
                        noalias_root[dst.index()] = noalias_root[src.index()];
                        nonneg_u32[dst.index()] = nonneg_u32[src.index()];
                        const_val[dst.index()] = const_val[src.index()];
                    }
                    Inst::Bitcast { dst, dst_ty, src }
                        if matches!(dst_ty, Ty::Ptr | Ty::I64)
                            && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                    {
                        info[dst.index()] = info[src.index()];
                        slot_min_origin[dst.index()] = slot_min_origin[src.index()];
                        ro_ptr[dst.index()] = ro_ptr[src.index()];
                        noalias_root[dst.index()] = noalias_root[src.index()];
                        const_val[dst.index()] = const_val[src.index()];
                    }
                    Inst::IntBinImm { dst, ty, op: IntBinOp::Add, lhs, imm } => {
                        let (base, off) = info[lhs.index()];
                        let no = off.wrapping_add(imm as i64);
                        info[dst.index()] = (base, no);
                        slot_min_origin[dst.index()] = slot_min_origin[lhs.index()].min(no);
                        if matches!(ty, Ty::Ptr | Ty::I64) {
                            ro_ptr[dst.index()] = ro_ptr[lhs.index()];
                        }
                        if ty == Ty::Ptr {
                            noalias_root[dst.index()] = noalias_root[lhs.index()];
                        }
                    }
                    Inst::IntBinImm { dst, ty, op: IntBinOp::Sub, lhs, imm } => {
                        let (base, off) = info[lhs.index()];
                        let no = off.wrapping_sub(imm as i64);
                        info[dst.index()] = (base, no);
                        slot_min_origin[dst.index()] = slot_min_origin[lhs.index()].min(no);
                        if matches!(ty, Ty::Ptr | Ty::I64) {
                            ro_ptr[dst.index()] = ro_ptr[lhs.index()];
                        }
                        if ty == Ty::Ptr {
                            noalias_root[dst.index()] = noalias_root[lhs.index()];
                        }
                    }
                    Inst::IntBin { dst, ty, op: IntBinOp::Add, lhs, rhs } if matches!(ty, Ty::Ptr | Ty::I64) => {
                        if let Some(k) = const_val[rhs.index()] {
                            let (base, off) = info[lhs.index()];
                            let no = off.wrapping_add(k);
                            info[dst.index()] = (base, no);
                            slot_min_origin[dst.index()] = slot_min_origin[lhs.index()].min(no);
                            ro_ptr[dst.index()] = ro_ptr[lhs.index()];
                            if ty == Ty::Ptr {
                                noalias_root[dst.index()] = noalias_root[lhs.index()];
                            }
                        } else if let Some(k) = const_val[lhs.index()] {
                            let (base, off) = info[rhs.index()];
                            let no = off.wrapping_add(k);
                            info[dst.index()] = (base, no);
                            slot_min_origin[dst.index()] = slot_min_origin[rhs.index()].min(no);
                            ro_ptr[dst.index()] = ro_ptr[rhs.index()];
                            if ty == Ty::Ptr {
                                noalias_root[dst.index()] = noalias_root[rhs.index()];
                            }
                        } else if ty == Ty::Ptr && noalias_root[lhs.index()].is_valid() && !noalias_root[rhs.index()].is_valid() {
                            noalias_root[dst.index()] = noalias_root[lhs.index()];
                        } else if ty == Ty::Ptr && noalias_root[rhs.index()].is_valid() && !noalias_root[lhs.index()].is_valid() {
                            noalias_root[dst.index()] = noalias_root[rhs.index()];
                        }
                    }
                    Inst::PtrIdx { dst, base, idx, scale } => {
                        ro_ptr[dst.index()] = ro_ptr[base.index()];
                        noalias_root[dst.index()] = noalias_root[base.index()];
                        if let Some(iv) = const_val[idx.index()]
                            && scale <= 4
                        {
                            let (b, off) = info[base.index()];
                            let no = off.wrapping_add(iv.wrapping_shl(scale as u32));
                            info[dst.index()] = (b, no);
                            slot_min_origin[dst.index()] = slot_min_origin[base.index()].min(no);
                        }
                    }
                    Inst::Select { dst, ty, tval, fval, .. } if matches!(ty, Ty::Ptr | Ty::I64) => {
                        if ro_ptr[tval.index()] && ro_ptr[fval.index()] {
                            ro_ptr[dst.index()] = true;
                        }
                        let tr = noalias_root[tval.index()];
                        if tr.is_valid() && tr == noalias_root[fval.index()] {
                            noalias_root[dst.index()] = tr;
                        }
                        if nonneg_u32[tval.index()] && nonneg_u32[fval.index()] {
                            nonneg_u32[dst.index()] = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        Self { info, slot_min_origin, ro_ptr, ro_globals, noalias_root, nonneg_u32 }
    }

    /// True iff `loc` is strictly below `base + (idx << scale)` on the same base object
    /// (`0 < base_off <= 2^40`, `scale <= 4`, `0 <= idx <= u32::MAX`, `0 <= loc.off`,
    /// `loc.off + loc.size <= base_off`).
    #[inline]
    pub fn idx_strictly_above_loc(&self, base: Val, idx: Val, scale: u8, loc: MemLoc) -> bool {
        if scale > 4
            || !idx.is_valid()
            || !self.nonneg_u32.get(idx.index()).copied().unwrap_or(false)
        {
            return false;
        }
        let (wbase, woff) = self.base_and_off(base);
        loc.base == wbase
            && woff > 0
            && woff <= (1i64 << 40)
            && loc.off >= 0
            && loc.off.checked_add(loc.size as i64).is_some_and(|hi| hi <= woff)
    }

    /// Returns the entry `param_noalias` root `Val` if `ptr` was derived purely via pointer arithmetic
    /// (`Copy`/`Bitcast`/`Add`/`Sub`/`PtrIdx`/same-root `Select`/`Phi`) from that parameter.
    #[inline]
    pub fn noalias_param_root(&self, ptr: Val) -> Option<Val> {
        let r = self.noalias_root.get(ptr.index()).copied().unwrap_or(Val::INVALID);
        r.is_valid().then_some(r)
    }

    #[inline]
    pub fn base_and_off(&self, ptr: Val) -> (MemBase, i64) {
        self.info.get(ptr.index()).copied().unwrap_or((MemBase::Ptr(ptr), 0))
    }

    #[inline]
    pub fn is_readonly_ptr(&self, ptr: Val) -> bool {
        self.ro_ptr.get(ptr.index()).copied().unwrap_or(false)
    }

    #[inline]
    pub fn is_readonly_loc(&self, f: &SsaFn, loc: MemLoc) -> bool {
        loc.is_readonly(f)
            || matches!(loc.base, MemBase::Ptr(p) if self.is_readonly_ptr(p))
            || matches!(loc.base, MemBase::Global(GlobalKind::Data(off)) if self.ro_globals.contains(&off))
    }

    #[inline]
    pub fn loc_of_ptr(&self, ptr: Val, off: i32, size: u32) -> MemLoc {
        let (base, base_off) = self.info.get(ptr.index()).copied().unwrap_or((MemBase::Ptr(ptr), 0));
        MemLoc { base, off: base_off.wrapping_add(off as i64), size }
    }

    /// Minimum `StackAddr` origin byte offset for `ptr` (equals `StackAddr.off` for positive additions,
    /// decremented on negative offsets/subtractions, `0` for non-slot pointers).
    #[inline]
    pub fn slot_origin_off(&self, ptr: Val) -> i64 {
        self.slot_min_origin.get(ptr.index()).copied().unwrap_or(0)
    }

    #[inline]
    pub fn loc_of_slot(&self, slot: SlotId, off: u32, size: u32) -> MemLoc {
        MemLoc { base: MemBase::Slot(slot), off: off as i64, size }
    }
}

/// Sound per-function provenance analysis for Rust `noalias` entry pointer parameters (`f.param_noalias`).
/// Tracks up to 16 `noalias` params via a compact `u16` bitmask:
/// - `may_depend_on[v]` has bit `k` set if value `v` could transitively derive from `params[k]` — including
///   through `Load`/`LoadIdx`/`VecLoad`/`Phi`/`Select`/`Call` rets (100% sound against self-referential structs!).
/// - `escaped_mask` has bit `k` set if any value depending on `params[k]` is stored to memory, copied via
///   `MemCpy` (`src`), or passed to a call not proven `arg_no_capture(r)`.
/// When `(escaped_mask & bit(p)) == 0 && (may_depend_on[v] & bit(p)) == 0`, `MemBase::Ptr(v)` is proven NOT based
/// on `p` (disjoint from `MemBase::Param(p)`!), and any `Call` whose args have zero dependence on `p` cannot read
/// or write `MemBase::Param(p)`.
pub(crate) struct NoaliasParamInfo {
    params: [Val; 16],
    n_params: usize,
    /// Number of leading entries in `params` that are `f.param_noalias` entry params (remaining entries are
    /// Wave 116 `FnAttrs::RET_FRESH` fresh heap allocation return roots!).
    n_param_only: usize,
    /// Bit `k` is set iff `params[k]` is a `FnAttrs::RET_FRESH` fresh heap allocation return root.
    fresh_mask: u16,
    may_depend_on: Vec<u16>,
    escaped_mask: u16,
}

impl NoaliasParamInfo {
    pub fn build(f: &SsaFn, rpo: &[BlockId], attrs: Option<&[FnAttrs]>) -> Self {
        if rpo.is_empty() {
            return Self {
                params: [Val::INVALID; 16],
                n_params: 0,
                n_param_only: 0,
                fresh_mask: 0,
                may_depend_on: Vec::new(),
                escaped_mask: 0,
            };
        }
        let mut params = [Val::INVALID; 16];
        let mut n_params = 0usize;
        for &(_, _, v) in &f.params {
            if f.param_noalias.contains(v) && n_params < 16 && !params[..n_params].contains(&v) {
                params[n_params] = v;
                n_params += 1;
            }
        }
        let n_param_only = n_params;
        let mut fresh_mask = 0u16;
        if let Some(at) = attrs
            && n_params < 16
        {
            'scan_fresh: for &b in rpo {
                for inst in &f.blocks[b.index()].insts {
                    if let Inst::Call(ci) = inst
                        && let CallTarget::Direct(cid) = ci.target
                        && at.get(cid as usize).is_some_and(|ca| ca.returns_fresh_alloc())
                        && let Some(&(_, rty, rv)) = ci.rets.iter().find(|&&(r, _, _)| r == AbiReg::Gpr(0))
                        && matches!(rty, Ty::Ptr | Ty::I64)
                        && !params[..n_params].contains(&rv)
                    {
                        params[n_params] = rv;
                        fresh_mask |= 1u16 << n_params;
                        n_params += 1;
                        if n_params >= 16 {
                            break 'scan_fresh;
                        }
                    }
                }
            }
        }
        if n_params == 0 {
            return Self {
                params,
                n_params: 0,
                n_param_only: 0,
                fresh_mask: 0,
                may_depend_on: Vec::new(),
                escaped_mask: 0,
            };
        }
        let nv = f.val_ty.len();
        let mut may_depend_on = vec![0u16; nv];
        let mut slot_dep = vec![0u16; f.slots.len()];
        for (k, &p) in params[..n_params].iter().enumerate() {
            if p.index() < nv {
                may_depend_on[p.index()] = 1u16 << k;
            }
        }
        // Sub-32-bit integers (`I8`, `I16`) and scalar floats (`F32`, `F64`) can never carry a 64-bit pointer!
        let may_carry_ptr = |ty: Ty| !matches!(ty, Ty::I8 | Ty::I16 | Ty::F32 | Ty::F64);
        let mut escaped_mask = 0u16;
        for iter in 0..5 {
            let mut changed = false;
            let mut dirty_bits = 0u16;
            let dep_of = |dep: &[u16], v: Val| if v.is_valid() { dep[v.index()] } else { 0 };
            let mut set_dep = |dst: &mut [u16], idx: usize, m: u16| {
                let old = dst[idx];
                let nw = old | m;
                if nw != old {
                    dst[idx] = nw;
                    changed = true;
                    dirty_bits |= nw ^ old;
                }
            };
            for &b in rpo {
                let blk = &f.blocks[b.index()];
                for phi in &blk.phis {
                    if !may_carry_ptr(phi.ty) {
                        continue;
                    }
                    let m = phi.args.iter().fold(0u16, |acc, &(_, a)| acc | dep_of(&may_depend_on, a));
                    set_dep(&mut may_depend_on, phi.dst.index(), m);
                }
                for inst in &blk.insts {
                    match *inst {
                        Inst::Const { .. }
                        | Inst::Const128 { .. }
                        | Inst::Param { .. }
                        | Inst::StackAddr { .. }
                        | Inst::GlobalAddr { .. }
                        | Inst::ParamAddr { .. }
                        | Inst::VecConst { .. }
                        | Inst::ICmp { .. }
                        | Inst::ICmpImm { .. }
                        | Inst::FCmp { .. }
                        | Inst::Fence { .. } => {}
                        Inst::Select { dst, ty, tval, fval, .. } => if may_carry_ptr(ty) {
                            let m = dep_of(&may_depend_on, tval) | dep_of(&may_depend_on, fval);
                            set_dep(&mut may_depend_on, dst.index(), m);
                        }
                        Inst::IntOvf { dst_val, ty, lhs, rhs, .. } => if may_carry_ptr(ty) {
                            let m = dep_of(&may_depend_on, lhs) | dep_of(&may_depend_on, rhs);
                            set_dep(&mut may_depend_on, dst_val.index(), m);
                        }
                        Inst::Load { dst, ty, ptr, .. }
                        | Inst::LoadIdx { dst, ty, base: ptr, .. }
                        | Inst::AtomicLoad { dst, ty, ptr, .. } => if may_carry_ptr(ty) {
                            let m = dep_of(&may_depend_on, ptr);
                            set_dep(&mut may_depend_on, dst.index(), m);
                        }
                        Inst::VecLoad { dst, ptr, .. } => {
                            let m = dep_of(&may_depend_on, ptr);
                            set_dep(&mut may_depend_on, dst.index(), m);
                        }
                        Inst::SlotLoad { dst, ty, slot, .. } => if may_carry_ptr(ty) {
                            set_dep(&mut may_depend_on, dst.index(), slot_dep[slot.index()]);
                        }
                        Inst::SlotStore { ty, slot, val, .. } => if val.is_valid() && may_carry_ptr(ty) {
                            let m = may_depend_on[val.index()];
                            if m != 0 {
                                if !f.slots[slot.index()].escaped {
                                    set_dep(&mut slot_dep, slot.index(), m);
                                } else {
                                    escaped_mask |= m;
                                }
                            }
                        }
                        Inst::SlotCopy { dst_slot, src_slot, .. } => {
                            let m = slot_dep[src_slot.index()];
                            if m != 0 {
                                if !f.slots[dst_slot.index()].escaped {
                                    set_dep(&mut slot_dep, dst_slot.index(), m);
                                } else {
                                    escaped_mask |= m;
                                }
                            }
                        }
                        Inst::Store { ty, val, .. }
                        | Inst::StoreIdx { ty, val, .. }
                        | Inst::AtomicStore { ty, val, .. } => if val.is_valid() && may_carry_ptr(ty) {
                            escaped_mask |= may_depend_on[val.index()];
                        }
                        Inst::VecStore { val, .. } => if val.is_valid() {
                            escaped_mask |= may_depend_on[val.index()];
                        }
                        Inst::MemCpy { src, .. } => if src.is_valid() {
                            escaped_mask |= may_depend_on[src.index()];
                        }
                        Inst::AtomicRmw { dst, ty, ptr, val, .. } => if may_carry_ptr(ty) {
                            let vm = dep_of(&may_depend_on, val);
                            escaped_mask |= vm;
                            let m = dep_of(&may_depend_on, ptr) | vm;
                            set_dep(&mut may_depend_on, dst.index(), m);
                        }
                        Inst::AtomicCas { dst_old, ty, ptr, expected, desired, .. } => if may_carry_ptr(ty) {
                            let dm = dep_of(&may_depend_on, desired);
                            escaped_mask |= dm;
                            let m = dep_of(&may_depend_on, ptr) | dep_of(&may_depend_on, expected) | dm;
                            set_dep(&mut may_depend_on, dst_old.index(), m);
                        }
                        Inst::Call(ref ci) => {
                            let callee_a = match ci.target {
                                CallTarget::Direct(cid) => attrs.and_then(|a| a.get(cid as usize)).copied(),
                                _ => None,
                            };
                            let mut arg_mask = 0u16;
                            for &(reg, aty, a) in &ci.args {
                                if !a.is_valid() || !may_carry_ptr(aty) {
                                    continue;
                                }
                                let am = may_depend_on[a.index()];
                                if am == 0 {
                                    continue;
                                }
                                arg_mask |= am;
                                if !matches!((callee_a, reg), (Some(ca), AbiReg::Gpr(r)) if ca.arg_no_capture(r)) {
                                    escaped_mask |= am;
                                }
                            }
                            if arg_mask != 0 {
                                for &(_, rty, d) in &ci.rets {
                                    if may_carry_ptr(rty) {
                                        set_dep(&mut may_depend_on, d.index(), arg_mask);
                                    }
                                }
                            }
                        }
                        _ => {
                            let mut m = 0u16;
                            inst.for_each_use(|u| m |= dep_of(&may_depend_on, u));
                            if m != 0 {
                                inst.for_each_def(|d| if may_carry_ptr(f.val_ty[d.index()]) {
                                    set_dep(&mut may_depend_on, d.index(), m);
                                });
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
            if iter == 4 {
                escaped_mask |= dirty_bits;
            }
        }
        Self { params, n_params, n_param_only, fresh_mask, may_depend_on, escaped_mask }
    }

    #[inline]
    pub fn param_bit(&self, p: Val) -> u16 {
        for (k, &pv) in self.params[..self.n_params].iter().enumerate() {
            if pv == p {
                return 1u16 << k;
            }
        }
        0
    }

    /// True iff `v` is a tracked `FnAttrs::RET_FRESH` fresh heap allocation return root.
    #[inline]
    pub fn is_fresh_alloc(&self, v: Val) -> bool {
        let b = self.param_bit(v);
        b != 0 && (self.fresh_mask & b) != 0
    }

    /// True iff `v` is an unescaped tracked `FnAttrs::RET_FRESH` fresh heap allocation return root.
    #[inline]
    pub fn is_unescaped_fresh_alloc(&self, v: Val) -> bool {
        let b = self.param_bit(v);
        b != 0 && (self.fresh_mask & b) != 0 && (self.escaped_mask & b) == 0
    }

    #[inline]
    pub fn iter_params(&self) -> impl Iterator<Item = (Val, u16)> + '_ {
        self.params[..self.n_param_only].iter().enumerate().map(|(k, &p)| (p, 1u16 << k))
    }

    #[inline]
    pub fn is_disjoint_from_ptr(&self, p: Val, ptr_v: Val) -> bool {
        let b = self.param_bit(p);
        b != 0
            && (self.escaped_mask & b) == 0
            && (self.may_depend_on.get(ptr_v.index()).copied().unwrap_or(0) & b) == 0
    }

    #[inline]
    pub fn may_alias_loc(&self, f: &SsaFn, a: MemLoc, b: MemLoc, slot_min_cap: &[u32]) -> bool {
        if !may_alias_with_cap(f, a, b, slot_min_cap) {
            return false;
        }
        match (a.base, b.base) {
            (MemBase::Param(p), MemBase::Ptr(v)) | (MemBase::Ptr(v), MemBase::Param(p))
                if self.is_disjoint_from_ptr(p, v) =>
            {
                false
            }
            // Wave 116: An unescaped `FnAttrs::RET_FRESH` fresh allocation cannot alias any stack slot,
            // global, entry parameter, or any pointer that does not transitively depend on it!
            (MemBase::Ptr(r), MemBase::Slot(_) | MemBase::Global(_) | MemBase::Param(_))
            | (MemBase::Slot(_) | MemBase::Global(_) | MemBase::Param(_), MemBase::Ptr(r))
                if self.is_unescaped_fresh_alloc(r) =>
            {
                false
            }
            (MemBase::Ptr(r), MemBase::Ptr(v)) | (MemBase::Ptr(v), MemBase::Ptr(r))
                if self.is_fresh_alloc(r) && self.is_disjoint_from_ptr(r, v) =>
            {
                false
            }
            _ => true,
        }
    }

    /// Wave 126: Like [`Self::may_alias_loc`], also proving disjointness when either `MemBase::Ptr(r)` is
    /// derived purely by pointer arithmetic from an entry `f.param_noalias` root (`ptrs.noalias_param_root(r)`).
    pub fn may_alias_loc_ptrs(
        &self,
        f: &SsaFn,
        ptrs: &PtrTable,
        a: MemLoc,
        b: MemLoc,
        slot_min_cap: &[u32],
    ) -> bool {
        if !self.may_alias_loc(f, a, b, slot_min_cap) {
            return false;
        }
        let disjoint_root = |r: Val, other: MemBase| -> bool {
            let Some(p) = ptrs.noalias_param_root(r) else {
                return false;
            };
            match other {
                MemBase::Slot(_) | MemBase::Global(_) => true,
                MemBase::Param(p2) => p2 != p,
                MemBase::Ptr(v) => self.is_disjoint_from_ptr(p, v),
            }
        };
        match (a.base, b.base) {
            (MemBase::Ptr(r), ob) if disjoint_root(r, ob) => false,
            (oa, MemBase::Ptr(r)) if disjoint_root(r, oa) => false,
            _ => true,
        }
    }

    /// True iff `ci` may write to `MemBase::Param(p)` (`p` in `f.param_noalias` or unescaped `RET_FRESH`).
    /// Wave 121: Respects callee `FnAttrs::arg_readonly(r)` so passing `&p` in a proven-readonly argument
    /// register to a call that mutates another parameter (`foo(out, &p)`) never clobbers `p`'s known fields!
    #[inline]
    pub fn call_may_write_param(&self, ci: &CallInfo, p: Val, attrs: Option<&[FnAttrs]>) -> bool {
        if !call_may_write_mem(ci, attrs) {
            return false;
        }
        let b = self.param_bit(p);
        if b == 0 || (self.escaped_mask & b) != 0 {
            return true;
        }
        let callee_a = match ci.target {
            CallTarget::Direct(cid) => attrs.and_then(|a| a.get(cid as usize)).copied(),
            _ => None,
        };
        ci.args.iter().any(|&(reg, _, v)| {
            if !v.is_valid() || (self.may_depend_on.get(v.index()).copied().unwrap_or(0) & b) == 0 {
                return false;
            }
            !matches!((callee_a, reg), (Some(ca), AbiReg::Gpr(r)) if ca.arg_readonly(r))
        })
    }

    /// True iff `ci` may read from `MemBase::Param(p)` (`p` in `f.param_noalias`).
    #[inline]
    pub fn call_may_read_param(&self, ci: &CallInfo, p: Val, attrs: Option<&[FnAttrs]>) -> bool {
        if !call_may_read_mem(ci, attrs) {
            return false;
        }
        let b = self.param_bit(p);
        if b == 0 || (self.escaped_mask & b) != 0 {
            return true;
        }
        ci.args
            .iter()
            .any(|&(_, _, v)| v.is_valid() && (self.may_depend_on.get(v.index()).copied().unwrap_or(0) & b) != 0)
    }
}

/// Sound pairwise alias query between two memory accesses `a` and `b`.
pub(crate) fn may_alias(f: &SsaFn, a: MemLoc, b: MemLoc) -> bool {
    // Read-only memory (`Rodata` or `PARAM_READONLY` freeze `&T`) is never aliased by a write.
    if a.is_readonly(f) != b.is_readonly(f) {
        return false;
    }
    if a.base == b.base {
        let a_end = a.off.saturating_add(a.size as i64);
        let b_end = b.off.saturating_add(b.size as i64);
        return a.off < b_end && b.off < a_end;
    }
    match (a.base, b.base) {
        // Distinct stack allocations never overlap.
        (MemBase::Slot(s1), MemBase::Slot(s2)) => s1 == s2,
        // A non-escaped stack slot cannot alias any pointer, parameter, or global.
        (MemBase::Slot(s), _) | (_, MemBase::Slot(s)) if !f.slots[s.index()].escaped => false,
        // Distinct global categories (e.g. Data vs Tls, Rodata vs Data) never overlap.
        (MemBase::Global(g1), MemBase::Global(g2)) => match (g1, g2) {
            (GlobalKind::Data(_), GlobalKind::Data(_))
            | (GlobalKind::Rodata(_), GlobalKind::Rodata(_))
            | (GlobalKind::Tls(_), GlobalKind::Tls(_))
            | (GlobalKind::ExtDataGot(_), GlobalKind::ExtDataGot(_)) => true,
            _ => false,
        },
        // Escaped slot cannot alias a Global directly (globals live outside stack frame).
        (MemBase::Slot(_), MemBase::Global(_)) | (MemBase::Global(_), MemBase::Slot(_)) => false,
        // A caller pointer parameter existed before `f`'s stack frame was allocated, so it can NEVER point
        // inside any local stack slot of `f` (true stack-vs-heap/caller-frame alias separation!).
        (MemBase::Slot(_), MemBase::Param(_)) | (MemBase::Param(_), MemBase::Slot(_)) => false,
        // Two distinct entry parameters where at least one is Rust `noalias` (`&mut T`, `Box<T>`, freeze `&T`,
        // or `sret`) cannot alias in any read-vs-write or write-vs-write access pair!
        (MemBase::Param(p1), MemBase::Param(p2))
            if p1 != p2 && (f.param_noalias.contains(p1) || f.param_noalias.contains(p2)) =>
        {
            false
        }
        // A `noalias` parameter cannot alias a direct `Global` access in any read-vs-write or write-vs-write pair.
        (MemBase::Param(p), MemBase::Global(_)) | (MemBase::Global(_), MemBase::Param(p))
            if f.param_noalias.contains(p) =>
        {
            false
        }
        _ => true,
    }
}

/// Symmetric pairwise alias query enhanced with `slot_min_cap`:
/// an uncaptured stack byte range (`is_loc_uncaptured`) can NEVER alias any pointer/param/global
/// or any non-overlapping range of the same or another stack slot!
#[inline]
pub(crate) fn may_alias_with_cap(f: &SsaFn, a: MemLoc, b: MemLoc, slot_min_cap: &[u32]) -> bool {
    if a.is_readonly(f) != b.is_readonly(f) {
        return false;
    }
    if a.base == b.base {
        let a_end = a.off.saturating_add(a.size as i64);
        let b_end = b.off.saturating_add(b.size as i64);
        return a.off < b_end && b.off < a_end;
    }
    if is_loc_uncaptured(f, a, slot_min_cap) || is_loc_uncaptured(f, b, slot_min_cap) {
        return false;
    }
    may_alias(f, a, b)
}

/// Returns `false` when `ci` is a direct call to a proven `READ_ONLY` or `NO_MEM` callee (cannot write memory).
#[inline]
fn call_may_write_mem(ci: &CallInfo, attrs: Option<&[FnAttrs]>) -> bool {
    match ci.target {
        CallTarget::Direct(cid) => {
            attrs.and_then(|a| a.get(cid as usize)).is_none_or(|a| !a.is_readonly() && !a.is_nomem())
        }
        _ => true,
    }
}

/// Returns `false` when `ci` is a direct call to a proven `NO_MEM` callee (neither reads nor writes caller memory).
#[inline]
fn call_may_read_mem(ci: &CallInfo, attrs: Option<&[FnAttrs]>) -> bool {
    match ci.target {
        CallTarget::Direct(cid) => attrs.and_then(|a| a.get(cid as usize)).is_none_or(|a| !a.is_nomem()),
        _ => true,
    }
}

/// Returns `true` iff `ci` may mutate an uncaptured byte range `[off .. off + size)` of local stack `slot`.
/// Because NO pointer to an uncaptured range exists in memory, only arguments pointing into `MemBase::Slot(slot)`
/// can mutate it — and when the callee proves `arg_write_max_bytes(r) == Some(max_b)` (e.g. `24` B for `Vec`
/// methods, `0` B for `drop_in_place`), disjoint objects inside a shared `lift.rs` frame slot never clobber each other!
#[inline]
pub(crate) fn call_may_mutate_uncaptured_range(
    ci: &CallInfo,
    slot: SlotId,
    off: i64,
    size: u32,
    ptrs: &PtrTable,
    attrs: Option<&[FnAttrs]>,
) -> bool {
    if !call_may_write_mem(ci, attrs) {
        return false;
    }
    let callee_a = match ci.target {
        CallTarget::Direct(cid) => attrs.and_then(|a| a.get(cid as usize)).copied(),
        _ => None,
    };
    let lo = off;
    let hi = off.saturating_add(size as i64);
    for &(reg, _, v) in &ci.args {
        let aloc = ptrs.loc_of_ptr(v, 0, 1);
        if aloc.base != MemBase::Slot(slot) {
            continue;
        }
        if matches!((callee_a, reg), (Some(ca), AbiReg::Gpr(r)) if ca.arg_readonly(r)) {
            continue;
        }
        if let (Some(ca), AbiReg::Gpr(r)) = (callee_a, reg)
            && let Some(max_b) = ca.arg_write_max_bytes(r)
            && aloc.off >= 0
        {
            if max_b == 0 {
                continue;
            }
            let wlo = aloc.off;
            let whi = aloc.off.saturating_add(max_b as i64);
            if lo < whi && wlo < hi {
                return true;
            }
            continue;
        }
        // Unknown/unbounded callee receiving a pointer whose `StackAddr` origin starts at `orig >= hi`:
        // separate local object at a higher frame offset cannot alias `[lo .. hi)`.
        let orig = ptrs.slot_origin_off(v);
        if orig > 0 && hi <= orig {
            continue;
        }
        return true;
    }
    false
}

/// If `ci` is a non-unwinding direct call to a `WRITES_G0_G8_ONLY` callee whose writable `Gpr(0)` / `Gpr(8)`
/// pointer arguments ALL point strictly into uncaptured local stack slot ranges, returns `Some((n, wlocs))`
/// listing the `0..=2` exact `(slot, lo, hi)` byte ranges written in caller-visible memory (`(slot, i64::MIN, i64::MAX)`
/// for an unbounded write to a whole-uncaptured slot). Every caller `MemLoc` outside these ranges (including ALL
/// `Param`, `Ptr`, `Global`, and non-overlapping `Slot` loads!) is provably preserved across `ci`!
#[inline]
pub(crate) fn call_uncap_write_locs(
    f: &SsaFn,
    ci: &CallInfo,
    ptrs: &PtrTable,
    attrs: Option<&[FnAttrs]>,
    slot_min_cap: &[u32],
) -> Option<(usize, [(SlotId, i64, i64); 2])> {
    if ci.lpad.is_some() {
        return None;
    }
    let CallTarget::Direct(cid) = ci.target else {
        return None;
    };
    let ca = attrs?.get(cid as usize).copied()?;
    if !ca.writes_g0_g8_only() {
        return None;
    }
    let mut out = [(SlotId(0), 0i64, 0i64); 2];
    let mut n = 0usize;
    for &(reg, ty, v) in &ci.args {
        let r = match reg {
            AbiReg::Gpr(0) => 0u8,
            AbiReg::Gpr(8) => 8u8,
            _ => continue,
        };
        if ca.arg_readonly(r) || !matches!(ty, Ty::Ptr | Ty::I64) {
            continue;
        }
        let aloc = ptrs.loc_of_ptr(v, 0, 1);
        let MemBase::Slot(ws) = aloc.base else {
            return None;
        };
        if n >= 2 {
            return None;
        }
        if let Some(max_b) = ca.arg_write_max_bytes(r)
            && aloc.off >= 0
        {
            if max_b == 0 {
                continue;
            }
            let wloc = MemLoc { base: MemBase::Slot(ws), off: aloc.off, size: max_b };
            if !is_loc_uncaptured(f, wloc, slot_min_cap) {
                return None;
            }
            out[n] = (ws, aloc.off, aloc.off.saturating_add(max_b as i64));
            n += 1;
        } else {
            if f.slots[ws.index()].escaped && slot_min_cap[ws.index()] != u32::MAX {
                return None;
            }
            out[n] = (ws, i64::MIN, i64::MAX);
            n += 1;
        }
    }
    Some((n, out))
}

/// Generalizes [`call_uncap_write_locs`] to BOTH uncaptured local stack slots AND entry pointer parameters
/// (`MemBase::Param(wp)`, e.g. `&mut self`, `&mut FxHasher`, `&mut MemDecoder`!) for non-unwinding direct calls
/// to `WRITES_G0_G8_ONLY` callees: returns up to 2 `(MemBase, wlo, whi)` exact write ranges (`(base, i64::MIN, i64::MAX)`
/// for unbounded writes). Callers filter `known` / `idx_known` / LICM using exact alias checks against these ranges,
/// preserving disjoint `Param` fields, `Slot`s, `Global`s, and disjoint heap `Ptr`s across `WRITES_G0_G8_ONLY` calls!
#[inline]
pub(crate) fn call_bounded_write_locs(
    f: &SsaFn,
    ci: &CallInfo,
    ptrs: &PtrTable,
    attrs: Option<&[FnAttrs]>,
    slot_min_cap: &[u32],
) -> Option<(usize, [(MemBase, i64, i64); 2])> {
    if ci.lpad.is_some() {
        return None;
    }
    let CallTarget::Direct(cid) = ci.target else {
        return None;
    };
    let ca = attrs?.get(cid as usize).copied()?;
    if !ca.writes_g0_g8_only() {
        return None;
    }
    let mut out = [(MemBase::Slot(SlotId(0)), 0i64, 0i64); 2];
    let mut n = 0usize;
    for &(reg, ty, v) in &ci.args {
        let r = match reg {
            AbiReg::Gpr(0) => 0u8,
            AbiReg::Gpr(8) => 8u8,
            _ => continue,
        };
        if ca.arg_readonly(r) || !matches!(ty, Ty::Ptr | Ty::I64) {
            continue;
        }
        if n >= 2 {
            return None;
        }
        let aloc = ptrs.loc_of_ptr(v, 0, 1);
        match aloc.base {
            MemBase::Slot(ws) => {
                if let Some(max_b) = ca.arg_write_max_bytes(r)
                    && aloc.off >= 0
                {
                    if max_b == 0 {
                        continue;
                    }
                    let wloc = MemLoc { base: MemBase::Slot(ws), off: aloc.off, size: max_b };
                    if !is_loc_uncaptured(f, wloc, slot_min_cap) {
                        return None;
                    }
                    out[n] = (MemBase::Slot(ws), aloc.off, aloc.off.saturating_add(max_b as i64));
                    n += 1;
                } else {
                    if f.slots[ws.index()].escaped && slot_min_cap[ws.index()] != u32::MAX {
                        return None;
                    }
                    out[n] = (MemBase::Slot(ws), i64::MIN, i64::MAX);
                    n += 1;
                }
            }
            MemBase::Param(wp) => {
                if let Some(max_b) = ca.arg_write_max_bytes(r)
                    && aloc.off >= 0
                {
                    if max_b == 0 {
                        continue;
                    }
                    out[n] = (MemBase::Param(wp), aloc.off, aloc.off.saturating_add(max_b as i64));
                    n += 1;
                } else {
                    out[n] = (MemBase::Param(wp), i64::MIN, i64::MAX);
                    n += 1;
                }
            }
            _ => return None,
        }
    }
    Some((n, out))
}

/// Runs store-to-load forwarding, redundant load elimination, and dead store elimination on `f`.
pub fn run(f: &mut SsaFn) -> bool {
    run_with_attrs_and_ro(f, None, None)
}

#[inline]
fn take_cfg_cache(
    f: &SsaFn,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> (DomTree, Vec<Vec<BlockId>>) {
    cfg_cache
        .take()
        .filter(|(d, _)| d.idom.len() == f.blocks.len())
        .unwrap_or_else(|| DomTree::compute_with_preds(f))
}

/// Runs ONLY forward `MemCpy`/`SlotCopy` copy-elision (used right between `sroa` Phase 1 `StackAddr` deref
/// rewriting and Phase 2 scalarization so temporary `56B`/`64B` stack bounces like `middle::Arena::alloc`
/// collapse straight from `src -> dst` BEFORE scalarization can shred them into scalar spills!).
#[cfg(test)]
pub(crate) fn elide_copies(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> bool {
    let mut cfg_cache = None;
    elide_copies_cached(f, attrs, &mut cfg_cache)
}

pub(crate) fn elide_copies_cached(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> bool {
    if f.blocks.is_empty() || f.slots.is_empty() || f.inst_count() > MAX_MEM_OPT_INSTS {
        return false;
    }
    let mut max_copy_len = 0u32;
    let mut has_memcpy32 = false;
    let mut has_call = false;
    for b in &f.blocks {
        for inst in &b.insts {
            match *inst {
                Inst::MemCpy { len, .. } => {
                    max_copy_len = max_copy_len.max(len);
                    if len >= 32 {
                        has_memcpy32 = true;
                    }
                }
                Inst::SlotCopy { len, .. } => {
                    max_copy_len = max_copy_len.max(len);
                }
                Inst::Call(_) => has_call = true,
                _ => {}
            }
        }
    }
    if max_copy_len == 0 {
        return false;
    }
    crate::check::pass(f, "mem_opt.elide_copies", |f| {
        elide_copies_pass(f, attrs, cfg_cache, max_copy_len, has_memcpy32, has_call)
    })
}

fn elide_copies_pass(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
    max_copy_len: u32,
    has_memcpy32: bool,
    has_call: bool,
) -> bool {
    let mut changed = false;
    if f.has_sret {
        changed |= elide_sret_return_copy_cached(f, attrs, cfg_cache);
    }
    if has_call && max_copy_len >= 16 {
        changed |= elide_call_sret_bounce_cached(f, attrs, cfg_cache);
    }
    if max_copy_len >= 64 {
        changed |= split_header_and_bulk_copy_cached(f, attrs, cfg_cache);
    }
    changed |= elide_forward_copies_cached(f, attrs, cfg_cache);
    let sunk = has_memcpy32 && f.blocks.len() >= 3 && sink_hot_copy_to_cold_branch_cached(f, attrs, cfg_cache);
    if sunk {
        *cfg_cache = None;
        changed = true;
        if max_copy_len >= 64 {
            split_header_and_bulk_copy_cached(f, attrs, cfg_cache);
        }
        elide_forward_copies_cached(f, attrs, cfg_cache);
    }
    changed
}

/// Runs store-to-load forwarding, RLE, NRVO `sret` return-copy elision, inter-call `sret` bounce forwarding,
/// forward `MemCpy`/`SlotCopy` copy-elision, DSE, and constant-store coalescing on `f`.
pub fn run_with_attrs(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> bool {
    run_with_attrs_and_ro(f, attrs, None)
}

pub(crate) fn run_with_attrs_and_ro(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    ro_data: Option<&crate::sccp::ReadOnlyData<'_>>,
) -> bool {
    let mut cfg_cache = None;
    run_with_attrs_and_ro_cached(f, attrs, ro_data, &mut cfg_cache)
}

pub(crate) fn run_with_attrs_and_ro_cached(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    ro_data: Option<&crate::sccp::ReadOnlyData<'_>>,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> bool {
    crate::check::pass(f, "mem_opt", |f| run_with_attrs_pass(f, attrs, ro_data, cfg_cache))
}

fn run_with_attrs_pass(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    ro_data: Option<&crate::sccp::ReadOnlyData<'_>>,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> bool {
    if f.blocks.is_empty() || f.inst_count() > MAX_MEM_OPT_INSTS {
        return false;
    }
    let mut max_copy_len = 0u32;
    let mut has_memcpy32 = false;
    let mut has_call = false;
    if !f.slots.is_empty() {
        for b in &f.blocks {
            for inst in &b.insts {
                match *inst {
                    Inst::MemCpy { len, .. } => {
                        max_copy_len = max_copy_len.max(len);
                        if len >= 32 {
                            has_memcpy32 = true;
                        }
                    }
                    Inst::SlotCopy { len, .. } => {
                        max_copy_len = max_copy_len.max(len);
                    }
                    Inst::Call(_) => has_call = true,
                    _ => {}
                }
            }
        }
    }
    let mut changed = false;
    if max_copy_len > 0 {
        if f.has_sret {
            changed |= elide_sret_return_copy_cached(f, attrs, cfg_cache);
        }
        if has_call && max_copy_len >= 16 {
            changed |= elide_call_sret_bounce_cached(f, attrs, cfg_cache);
        }
    }
    changed |= forward_and_rle_with_ro(f, attrs, ro_data, cfg_cache);
    if max_copy_len > 0 {
        if max_copy_len >= 64 {
            changed |= split_header_and_bulk_copy_cached(f, attrs, cfg_cache);
        }
        changed |= elide_forward_copies_cached(f, attrs, cfg_cache);
        let sunk = has_memcpy32 && f.blocks.len() >= 3 && sink_hot_copy_to_cold_branch_cached(f, attrs, cfg_cache);
        if sunk {
            *cfg_cache = None;
            changed = true;
            if max_copy_len >= 64 {
                split_header_and_bulk_copy_cached(f, attrs, cfg_cache);
            }
            elide_forward_copies_cached(f, attrs, cfg_cache);
        }
    }
    let rpo_hint = cfg_cache.as_ref().and_then(|(d, _)| (d.idom.len() == f.blocks.len()).then_some(d.rpo.as_slice()));
    changed |= dead_store_elim_with_rpo(f, attrs, rpo_hint);
    changed |= coalesce_adjacent_const_stores_with_rpo(f, rpo_hint);
    changed |= combine_vec_extract_stores(f);
    changed |= combine_adjacent_vec_loads(f);
    changed |= combine_adjacent_le_loads(f);
    changed |= sink_branch_only_loads_cached(f, cfg_cache);
    changed
}

/// Wave 99 (`#2327` §2.2): Inter-Call `sret` Direct-Destination Forwarding.
///
/// Rewrites `Call(sret = &tmp_slot[off_s])` followed in the same block by `MemCpy(final_dst, &tmp_slot[off_s], len)`
/// or `SlotCopy(dst_slot[dst_off], tmp_slot[off_s], len)` (`len >= 16`) so the callee writes directly into `final_dst`,
/// deleting the entire 64B–152B stack bounce copy (and marking `tmp_slot.dead = true` when unused)!
///
/// 100% sound:
/// - `tmp_slot[off_s..off_s+len)` has ZERO other accesses or lower-offset escapes anywhere in `f` (so it is
///   uninitialized before `Call` — proving `Call` only initializes it — and dead after the copy & on unwind).
/// - `final_dst` strictly dominates `Call`, is NOT passed as another arg to `Call`, has zero intervening reads/writes
///   or unwinding calls between `Call` and the copy, and is provably disjoint from `Call`:
///   (A) caller's own `has_sret` `Gpr(0)` param (safe even when `Call` unwinds!), OR
///   (B) uncaptured writable `PARAM_NOALIAS` param (`ci.lpad.is_none()`), OR
///   (C) uncaptured local `Slot` range (`ci.lpad.is_none()`).
#[cfg(test)]
fn elide_call_sret_bounce(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> bool {
    let mut cfg_cache = None;
    elide_call_sret_bounce_cached(f, attrs, &mut cfg_cache)
}

fn elide_call_sret_bounce_cached(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> bool {
    crate::check::pass(f, "mem_opt.call_sret_bounce", |f| {
        elide_call_sret_bounce_pass(f, attrs, cfg_cache)
    })
}

fn elide_call_sret_bounce_pass(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> bool {
    if f.slots.is_empty() || f.blocks.is_empty() {
        return false;
    }
    let mut has_call = false;
    let mut has_big_copy = false;
    for b in &f.blocks {
        for inst in &b.insts {
            match *inst {
                Inst::Call(_) => has_call = true,
                Inst::MemCpy { len, .. } | Inst::SlotCopy { len, .. } if len >= 16 => has_big_copy = true,
                _ => {}
            }
        }
    }
    if !has_call || !has_big_copy {
        return false;
    }

    let mut any_changed = false;
    let caller_sret_v = f.has_sret.then(|| {
        f.params
            .iter()
            .find_map(|&(reg, ty, v)| (reg == AbiReg::Gpr(0) && ty == Ty::Ptr).then_some(v))
    }).flatten();

    let (dom, preds) = take_cfg_cache(f, cfg_cache);
    for _iter in 0..4 {
        if dom.rpo.is_empty() {
            break;
        }
        let ptrs = PtrTable::build_with_rpo(f, &dom.rpo);
        let slot_min_cap = compute_slot_min_cap_off_with_preds(f, &ptrs, attrs, Some(&preds));
        let na_info = NoaliasParamInfo::build(f, &dom.rpo, attrs);
        let nv = f.val_ty.len();
        let mut def_pos: Vec<(u32, usize)> = vec![(u32::MAX, 0); nv];
        for (bi, b) in f.blocks.iter().enumerate() {
            let b32 = bi as u32;
            for phi in &b.phis {
                def_pos[phi.dst.index()] = (b32, 0);
            }
            for (ii, inst) in b.insts.iter().enumerate() {
                inst.for_each_def(|d| def_pos[d.index()] = (b32, ii + 1));
            }
        }

        // Check whether `caller_sret_v` is ever read anywhere in `f` (if read, never pass it early).
        let caller_sret_read = caller_sret_v.is_some_and(|sv| {
            f.blocks.iter().any(|b| {
                b.insts.iter().any(|inst| match *inst {
                    Inst::Load { ptr, .. }
                    | Inst::VecLoad { ptr, .. }
                    | Inst::AtomicLoad { ptr, .. }
                    | Inst::AtomicRmw { ptr, .. }
                    | Inst::AtomicCas { ptr, .. } => ptrs.loc_of_ptr(ptr, 0, 1).base == MemBase::Param(sv),
                    Inst::LoadIdx { base, .. } => ptrs.loc_of_ptr(base, 0, 1).base == MemBase::Param(sv),
                    Inst::MemCpy { src, .. } => ptrs.loc_of_ptr(src, 0, 1).base == MemBase::Param(sv),
                    Inst::Call(ref ci) => ci.args.iter().any(|&(_, _, v)| ptrs.loc_of_ptr(v, 0, 1).base == MemBase::Param(sv)),
                    _ => false,
                })
            })
        });

        let dominates_inst = |v: Val, target_bi: u32, target_ii: usize| -> bool {
            let (db, di) = def_pos[v.index()];
            if db == u32::MAX {
                return false;
            }
            if db == target_bi {
                // `di == 0` is a Phi at top of block; `di == k + 1` is `insts[k]`.
                di <= target_ii
            } else {
                dom.dominates(BlockId(db), BlockId(target_bi))
            }
        };

        // Returns true iff `inst` is a pure pointer-derivation step (`StackAddr`/`Copy`/`Add|Sub`/ptr-`Bitcast`).
        let is_addr_chain = |inst: &Inst| -> bool {
            match *inst {
                Inst::StackAddr { .. }
                | Inst::Copy { .. }
                | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, .. } => true,
                Inst::Bitcast { dst_ty, src, .. } => {
                    matches!(dst_ty, Ty::Ptr | Ty::I64) && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64)
                }
                _ => false,
            }
        };

        // Returns true iff the ENTIRE slot `tmp_s` has ZERO uses anywhere in `f` outside `(call_bi, call_ii)`
        // at `arg_idx` and `(copy_bi, copy_ii)` as copy `src` (when `!copy_is_dst`) or `dst` (when `copy_is_dst`).
        let tmp_slot_exclusive = |tmp_s: SlotId, call_bi: usize, call_ii: usize, arg_idx: usize, copy_bi: usize, copy_ii: usize, copy_is_dst: bool| -> bool {
            for (bi, b) in f.blocks.iter().enumerate() {
                for phi in &b.phis {
                    for &(_, v) in &phi.args {
                        if v.is_valid() && ptrs.loc_of_ptr(v, 0, 1).base == MemBase::Slot(tmp_s) {
                            return false;
                        }
                    }
                }
                let mut term_bad = false;
                b.term.for_each_use(|v| {
                    if v.is_valid() && ptrs.loc_of_ptr(v, 0, 1).base == MemBase::Slot(tmp_s) {
                        term_bad = true;
                    }
                });
                if term_bad {
                    return false;
                }
                for (ii, inst) in b.insts.iter().enumerate() {
                    if is_addr_chain(inst) {
                        continue;
                    }
                    if bi == call_bi && ii == call_ii {
                        if let Inst::Call(ci) = inst {
                            for (ai, &(_, _, v)) in ci.args.iter().enumerate() {
                                if ai != arg_idx
                                    && v.is_valid()
                                    && ptrs.loc_of_ptr(v, 0, 1).base == MemBase::Slot(tmp_s)
                                {
                                    return false;
                                }
                            }
                            if let CallTarget::Indirect(fv) = ci.target
                                && ptrs.loc_of_ptr(fv, 0, 1).base == MemBase::Slot(tmp_s)
                            {
                                return false;
                            }
                        }
                        continue;
                    }
                    if bi == copy_bi && ii == copy_ii {
                        match *inst {
                            Inst::MemCpy { dst, src, .. } => {
                                let other = if copy_is_dst { src } else { dst };
                                if ptrs.loc_of_ptr(other, 0, 1).base == MemBase::Slot(tmp_s) {
                                    return false;
                                }
                            }
                            Inst::SlotCopy { dst_slot, src_slot, .. } => {
                                let other = if copy_is_dst { src_slot } else { dst_slot };
                                if other == tmp_s {
                                    return false;
                                }
                            }
                            _ => {}
                        }
                        continue;
                    }
                    match *inst {
                        Inst::SlotLoad { slot, .. } | Inst::SlotStore { slot, .. } if slot == tmp_s => {
                            return false;
                        }
                        Inst::SlotCopy { dst_slot, src_slot, .. } if dst_slot == tmp_s || src_slot == tmp_s => {
                            return false;
                        }
                        _ => {}
                    }
                    // Soundness (`#2360`): ALWAYS check `for_each_use` unconditionally — including
                    // `SlotStore { slot: other_env_slot, val: &tmp_s }` storing `&tmp_s` into a closure env!
                    let mut bad = false;
                    inst.for_each_use(|v| {
                        if v.is_valid() && ptrs.loc_of_ptr(v, 0, 1).base == MemBase::Slot(tmp_s) {
                            bad = true;
                        }
                    });
                    if bad {
                        return false;
                    }
                }
            }
            true
        };

        // Returns true iff `ds` has ZERO non-address uses anywhere in `f` outside instructions strictly after
        // `(copy_bi, copy_ii)` (dominated by `copy_bi`), AND `copy_bi` cannot reach `call_bi` via any CFG cycle.
        // Proves `ds` is 100% untouched & unescaped before `copy_ii` — so neither `Call` nor `Call`'s unwind `lpad`
        // can possibly read, write, or drop `ds`, even when `ds` later escapes to `tracing` or `drop_glue` (`#2363` §2)!
        let ds_only_used_after_copy = |ds: SlotId, call_bi: usize, copy_bi: usize, copy_ii: usize| -> bool {
            // 1. Verify `copy_bi` cannot reach `call_bi` through any outgoing edge (rules out loop re-entry).
            let nb = f.blocks.len();
            let mut seen = vec![false; nb];
            let mut stack: Vec<usize> = Vec::with_capacity(8);
            f.blocks[copy_bi].for_each_succ(|s| {
                let si = s.index();
                if si < nb && !seen[si] {
                    seen[si] = true;
                    stack.push(si);
                }
            });
            while let Some(u) = stack.pop() {
                if u == call_bi {
                    return false;
                }
                f.blocks[u].for_each_succ(|s| {
                    let si = s.index();
                    if si < nb && !seen[si] {
                        seen[si] = true;
                        stack.push(si);
                    }
                });
            }
            let copy_bb = BlockId(copy_bi as u32);
            for (ubi, ub) in f.blocks.iter().enumerate() {
                for phi in &ub.phis {
                    for &(pb, v) in &phi.args {
                        if v.is_valid()
                            && ptrs.loc_of_ptr(v, 0, 1).base == MemBase::Slot(ds)
                            && !dom.dominates(copy_bb, pb)
                        {
                            return false;
                        }
                    }
                }
                let mut term_bad = false;
                ub.term.for_each_use(|v| {
                    if v.is_valid()
                        && ptrs.loc_of_ptr(v, 0, 1).base == MemBase::Slot(ds)
                        && !dom.dominates(copy_bb, BlockId(ubi as u32))
                    {
                        term_bad = true;
                    }
                });
                if term_bad {
                    return false;
                }
                for (uii, inst) in ub.insts.iter().enumerate() {
                    if ubi == copy_bi && uii == copy_ii {
                        continue;
                    }
                    if is_addr_chain(inst) {
                        continue;
                    }
                    let mut touches_ds = match *inst {
                        Inst::SlotLoad { slot, .. } | Inst::SlotStore { slot, .. } => slot == ds,
                        Inst::SlotCopy { dst_slot, src_slot, .. } => dst_slot == ds || src_slot == ds,
                        _ => false,
                    };
                    if !touches_ds {
                        inst.for_each_use(|v| {
                            if v.is_valid() && ptrs.loc_of_ptr(v, 0, 1).base == MemBase::Slot(ds) {
                                touches_ds = true;
                            }
                        });
                    }
                    if touches_ds {
                        let strictly_after = (ubi == copy_bi && uii > copy_ii)
                            || (ubi != copy_bi && dom.dominates(copy_bb, BlockId(ubi as u32)));
                        if !strictly_after {
                            return false;
                        }
                    }
                }
            }
            true
        };

        // Wave 128: Returns true iff `src_s` is NEVER address-taken anywhere in `f` AND is never read or written
        // after `(copy_bi, copy_ii)` on any normal or unwind path (proving pre-call `SlotCopy(tmp_s <- src_s)`
        // can pass `&src_s[src_off]` directly to `Call` with zero aliasing or use-after-mutation!).
        let src_only_used_before_copy = |src_s: SlotId, copy_bi: usize, copy_ii: usize| -> bool {
            let nb = f.blocks.len();
            let mut used_in_other = vec![false; nb];
            let mut any_other = false;
            let mut read_in_copy_bi = false;
            for (ubi, ub) in f.blocks.iter().enumerate() {
                for phi in &ub.phis {
                    for &(_, v) in &phi.args {
                        if v.is_valid() && ptrs.loc_of_ptr(v, 0, 1).base == MemBase::Slot(src_s) {
                            return false;
                        }
                    }
                }
                let mut term_bad = false;
                ub.term.for_each_use(|v| {
                    if v.is_valid() && ptrs.loc_of_ptr(v, 0, 1).base == MemBase::Slot(src_s) {
                        term_bad = true;
                    }
                });
                if term_bad {
                    return false;
                }
                for (uii, inst) in ub.insts.iter().enumerate() {
                    if ubi == copy_bi && uii == copy_ii {
                        continue;
                    }
                    if matches!(*inst, Inst::StackAddr { slot, .. } if slot == src_s) {
                        return false;
                    }
                    let mut ptr_bad = false;
                    inst.for_each_use(|v| {
                        if v.is_valid() && ptrs.loc_of_ptr(v, 0, 1).base == MemBase::Slot(src_s) {
                            ptr_bad = true;
                        }
                    });
                    if ptr_bad {
                        return false;
                    }
                    let (touches, is_read) = match *inst {
                        Inst::SlotLoad { slot, .. } => (slot == src_s, slot == src_s),
                        Inst::SlotStore { slot, .. } => (slot == src_s, false),
                        Inst::SlotCopy { dst_slot, src_slot, .. } => {
                            (dst_slot == src_s || src_slot == src_s, src_slot == src_s)
                        }
                        _ => (false, false),
                    };
                    if touches {
                        if ubi == copy_bi {
                            if uii > copy_ii {
                                return false;
                            }
                            if is_read {
                                read_in_copy_bi = true;
                            }
                        } else {
                            used_in_other[ubi] = true;
                            any_other = true;
                        }
                    }
                }
            }
            if any_other || read_in_copy_bi {
                let mut seen = vec![false; nb];
                let mut stack: Vec<usize> = Vec::with_capacity(8);
                f.blocks[copy_bi].for_each_succ(|s| {
                    let si = s.index();
                    if si < nb && !seen[si] {
                        seen[si] = true;
                        stack.push(si);
                    }
                });
                while let Some(u) = stack.pop() {
                    if u == copy_bi || used_in_other[u] {
                        return false;
                    }
                    f.blocks[u].for_each_succ(|s| {
                        let si = s.index();
                        if si < nb && !seen[si] {
                            seen[si] = true;
                            stack.push(si);
                        }
                    });
                }
            }
            true
        };

        enum BounceAction {
            MemCpyDst { call_bi: usize, call_ii: usize, arg_idx: usize, copy_bi: usize, copy_ii: usize, new_dst: Val, dst_slot_opt: Option<SlotId>, tmp_s: SlotId },
            SlotCopyDst { call_bi: usize, call_ii: usize, arg_idx: usize, copy_bi: usize, copy_ii: usize, dst_slot: SlotId, dst_off: u32, tmp_s: SlotId },
            PreCallArgSlotCopy { call_bi: usize, call_ii: usize, arg_idx: usize, copy_ii: usize, src_slot: SlotId, src_off: u32, tmp_s: SlotId },
        }

        let mut action: Option<BounceAction> = None;
        'search: for bi in 0..f.blocks.len() {
            let insts = &f.blocks[bi].insts;
            for call_ii in 0..insts.len() {
                let Inst::Call(ref ci) = insts[call_ii] else { continue };
                // Wave 128: Pre-call by-value indirect-arg bounce elision (`SlotCopy(tmp_s, 0, src_s, src_off, len)` ->
                // `Call(..., &tmp_s)` on any `AbiReg::Gpr`/`AbiReg::Stack` pointer arg, e.g. 88B closure env in
                // `Resolver::resolve_ident_in_scope_set_inner` -> `visit_scopes`!). Runs before post-call `sret` scan
                // so calls at the end of `Ret`/`BrIf`/multi-pred blocks are also eligible!
                for (arg_idx, &(_, ty, p_tmp)) in ci.args.iter().enumerate() {
                    if !matches!(ty, Ty::Ptr | Ty::I64) {
                        continue;
                    }
                    let (MemBase::Slot(tmp_s), off_s) = ptrs.base_and_off(p_tmp) else {
                        continue;
                    };
                    if off_s != 0 {
                        continue;
                    }
                    let tmp_sz = f.slots[tmp_s.index()].size;
                    if tmp_sz < 16 {
                        continue;
                    }
                    for copy_ii in (0..call_ii).rev() {
                        if let Inst::SlotCopy { dst_slot, dst_off: 0, src_slot, src_off, len } = insts[copy_ii]
                            && dst_slot == tmp_s
                            && len == tmp_sz
                            && src_slot != tmp_s
                            && (src_off as u64).saturating_add(len as u64) <= f.slots[src_slot.index()].size as u64
                        {
                            let req_align = f.slots[tmp_s.index()].align.max(1);
                            let align_ok = src_off == 0
                                || (src_off % req_align == 0 && f.slots[src_slot.index()].align >= req_align);
                            if align_ok
                                && tmp_slot_exclusive(tmp_s, bi, call_ii, arg_idx, bi, copy_ii, true)
                                && src_only_used_before_copy(src_slot, bi, copy_ii)
                            {
                                action = Some(BounceAction::PreCallArgSlotCopy {
                                    call_bi: bi,
                                    call_ii,
                                    arg_idx,
                                    copy_ii,
                                    src_slot,
                                    src_off,
                                    tmp_s,
                                });
                                break 'search;
                            }
                            break;
                        }
                    }
                }
                // Scan forward in the same block, OR in the unique single-pred `Jump(cont)` continuation block
                // when `Call` is the final instruction of `bi` (the standard SSA shape for unwinding `lpad` calls!).
                let (copy_bi, scan_start) = if call_ii + 1 < insts.len() {
                    (bi, call_ii + 1)
                } else if let Terminator::Jump(next_b) = f.blocks[bi].term
                    && next_b.index() != 0
                    && next_b.index() != bi
                    && preds[next_b.index()].len() == 1
                    && f.blocks[next_b.index()].phis.is_empty()
                {
                    (next_b.index(), 0)
                } else {
                    continue;
                };
                let scan_insts = &f.blocks[copy_bi].insts;
                for (arg_idx, &(reg, ty, p_tmp)) in ci.args.iter().enumerate() {
                    if !matches!(reg, AbiReg::Gpr(0) | AbiReg::Gpr(8)) || ty != Ty::Ptr {
                        continue;
                    }
                    let (MemBase::Slot(tmp_s), off_s) = ptrs.base_and_off(p_tmp) else {
                        continue;
                    };
                    // Soundness (`#2351`): ONLY whole standalone `tmp_s` slots (`off_s == 0 && len == tmp_s.size`)!
                    // Otherwise the callee may legally write `[off_s + len .. tmp_s.size)` and overflow `dst_loc`
                    // (e.g. `align_to` 48B `sret` partially copied 32B into a 32B `dst_slot`!).
                    if off_s != 0 || f.slots[tmp_s.index()].dead {
                        continue;
                    }
                    let tmp_size = f.slots[tmp_s.index()].size;
                    let tmp_align = f.slots[tmp_s.index()].align.max(1) as u64;
                    if tmp_size < 16 {
                        continue;
                    }
                    for copy_ii in scan_start..scan_insts.len() {
                        if let Inst::Call(ref inner) = scan_insts[copy_ii]
                            && inner.lpad.is_some()
                        {
                            break;
                        }
                        let (dst_loc, len, is_slot_copy_target) = match scan_insts[copy_ii] {
                            Inst::MemCpy { dst, src, len }
                                if len == tmp_size
                                    && ptrs.loc_of_ptr(src, 0, len)
                                        == (MemLoc { base: MemBase::Slot(tmp_s), off: 0, size: len }) =>
                            {
                                (ptrs.loc_of_ptr(dst, 0, len), len, None)
                            }
                            Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len }
                                if len == tmp_size
                                    && src_slot == tmp_s
                                    && src_off == 0
                                    && dst_slot != tmp_s =>
                            {
                                (ptrs.loc_of_slot(dst_slot, dst_off, len), len, Some((dst_slot, dst_off)))
                            }
                            _ => continue,
                        };
                        if dst_loc.base == MemBase::Slot(tmp_s) {
                            break;
                        }
                        if dst_loc.off < 0 || (dst_loc.off as u64) % tmp_align != 0 {
                            break;
                        }
                        // Verify `final_dst` strictly dominates `Call`.
                        if is_slot_copy_target.is_none()
                            && let Inst::MemCpy { dst, .. } = scan_insts[copy_ii]
                            && !dominates_inst(dst, bi as u32, call_ii)
                        {
                            break;
                        }
                        // Verify `dst_loc` is 100% disjoint from `Call` (cases A, B, C) and fits in `dst_slot`.
                        let mut ds_after_only = false;
                        let dst_disjoint_from_call = match dst_loc.base {
                            MemBase::Param(p) if caller_sret_v == Some(p) && !caller_sret_read => {
                                ci.args.iter().all(|&(_, _, v)| ptrs.loc_of_ptr(v, 0, 1).base != MemBase::Param(p))
                            }
                            MemBase::Param(p)
                                if ci.lpad.is_none()
                                    && f.param_noalias.contains(p)
                                    && !f.param_readonly.contains(p) =>
                            {
                                !na_info.call_may_write_param(ci, p, attrs)
                                    && !na_info.call_may_read_param(ci, p, attrs)
                            }
                            MemBase::Slot(ds)
                                if ds != tmp_s
                                    && !f.slots[ds.index()].dead
                                    && (dst_loc.off as u64).saturating_add(len as u64)
                                        <= f.slots[ds.index()].size as u64 =>
                            {
                                let uncap_whole_fn = ci.lpad.is_none()
                                    && (dst_loc.off as u64).saturating_add(len as u64)
                                        <= slot_min_cap[ds.index()] as u64
                                    && ci.args.iter().all(|&(_, _, v)| ptrs.loc_of_ptr(v, 0, 1).base != MemBase::Slot(ds));
                                if uncap_whole_fn {
                                    true
                                } else if ds_only_used_after_copy(ds, bi, copy_bi, copy_ii) {
                                    ds_after_only = true;
                                    true
                                } else {
                                    false
                                }
                            }
                            _ => false,
                        };
                        if !dst_disjoint_from_call {
                            break;
                        }
                        // Verify NO intervening instruction in `scan_start..copy_ii` reads or writes `dst_loc`.
                        let intervening_touches_dst = scan_insts[scan_start..copy_ii].iter().any(|mid| match *mid {
                            Inst::Load { ty, ptr, off, .. } | Inst::Store { ty, ptr, off, .. } => {
                                !ds_after_only
                                    && na_info.may_alias_loc(f, ptrs.loc_of_ptr(ptr, off, ty.bytes()), dst_loc, &slot_min_cap)
                            }
                            Inst::VecLoad { ptr, off, .. } | Inst::VecStore { ptr, off, .. } => {
                                !ds_after_only
                                    && na_info.may_alias_loc(f, ptrs.loc_of_ptr(ptr, off, 16), dst_loc, &slot_min_cap)
                            }
                            Inst::SlotLoad { ty, slot, off, .. } | Inst::SlotStore { ty, slot, off, .. } => {
                                na_info.may_alias_loc(f, ptrs.loc_of_slot(slot, off, ty.bytes()), dst_loc, &slot_min_cap)
                            }
                            Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len: clen } => {
                                na_info.may_alias_loc(f, ptrs.loc_of_slot(dst_slot, dst_off, clen), dst_loc, &slot_min_cap)
                                    || na_info.may_alias_loc(f, ptrs.loc_of_slot(src_slot, src_off, clen), dst_loc, &slot_min_cap)
                            }
                            Inst::MemCpy { dst, src, len: clen } => {
                                !ds_after_only
                                    && (na_info.may_alias_loc(f, ptrs.loc_of_ptr(dst, 0, clen), dst_loc, &slot_min_cap)
                                        || na_info.may_alias_loc(f, ptrs.loc_of_ptr(src, 0, clen), dst_loc, &slot_min_cap))
                            }
                            Inst::Call(ref inner) => match dst_loc.base {
                                MemBase::Param(p) if caller_sret_v == Some(p) => {
                                    inner.args.iter().any(|&(_, _, v)| ptrs.loc_of_ptr(v, 0, 1).base == MemBase::Param(p))
                                }
                                MemBase::Param(p) if f.param_noalias.contains(p) => {
                                    na_info.call_may_write_param(inner, p, attrs)
                                        || na_info.call_may_read_param(inner, p, attrs)
                                }
                                MemBase::Slot(ds) if ds_after_only => {
                                    inner.args.iter().any(|&(_, _, v)| ptrs.loc_of_ptr(v, 0, 1).base == MemBase::Slot(ds))
                                }
                                MemBase::Slot(ds)
                                    if (dst_loc.off as u64).saturating_add(len as u64)
                                        <= slot_min_cap[ds.index()] as u64 =>
                                {
                                    inner.args.iter().any(|&(_, _, v)| ptrs.loc_of_ptr(v, 0, 1).base == MemBase::Slot(ds))
                                }
                                _ => true,
                            },
                            Inst::LoadIdx { .. }
                            | Inst::StoreIdx { .. }
                            | Inst::AtomicLoad { .. }
                            | Inst::AtomicStore { .. }
                            | Inst::AtomicRmw { .. }
                            | Inst::AtomicCas { .. }
                            | Inst::Fence { .. } => true,
                            _ => false,
                        });
                        if intervening_touches_dst {
                            break;
                        }
                        if !tmp_slot_exclusive(tmp_s, bi, call_ii, arg_idx, copy_bi, copy_ii, false) {
                            break;
                        }
                        let dst_slot_opt = match dst_loc.base {
                            MemBase::Slot(ds) => Some(ds),
                            _ => None,
                        };
                        action = Some(match is_slot_copy_target {
                            Some((dst_slot, dst_off)) => BounceAction::SlotCopyDst {
                                call_bi: bi,
                                call_ii,
                                arg_idx,
                                copy_bi,
                                copy_ii,
                                dst_slot,
                                dst_off,
                                tmp_s,
                            },
                            None => {
                                let Inst::MemCpy { dst, .. } = scan_insts[copy_ii] else { unreachable!() };
                                BounceAction::MemCpyDst {
                                    call_bi: bi,
                                    call_ii,
                                    arg_idx,
                                    copy_bi,
                                    copy_ii,
                                    new_dst: dst,
                                    dst_slot_opt,
                                    tmp_s,
                                }
                            }
                        });
                        break 'search;
                    }
                }
            }
        }

        let Some(act) = action else { break };
        let dead_slot_cand = match act {
            BounceAction::MemCpyDst { call_bi, call_ii, arg_idx, copy_bi, copy_ii, new_dst, dst_slot_opt, tmp_s } => {
                if let Some(ds) = dst_slot_opt {
                    f.slots[ds.index()].escaped = true;
                    f.slots[ds.index()].align = f.slots[ds.index()].align.max(f.slots[tmp_s.index()].align);
                }
                if let Inst::Call(ref mut ci) = f.blocks[call_bi].insts[call_ii] {
                    ci.args[arg_idx].2 = new_dst;
                }
                f.blocks[copy_bi].insts.remove(copy_ii);
                tmp_s
            }
            BounceAction::SlotCopyDst { call_bi, call_ii, arg_idx, copy_bi, copy_ii, dst_slot, dst_off, tmp_s } => {
                let new_ptr = f.new_val(Ty::Ptr);
                f.slots[dst_slot.index()].escaped = true;
                f.slots[dst_slot.index()].align = f.slots[dst_slot.index()].align.max(f.slots[tmp_s.index()].align);
                if let Inst::Call(ref mut ci) = f.blocks[call_bi].insts[call_ii] {
                    ci.args[arg_idx].2 = new_ptr;
                }
                f.blocks[copy_bi].insts.remove(copy_ii);
                f.blocks[call_bi].insts.insert(call_ii, Inst::StackAddr { dst: new_ptr, slot: dst_slot, off: dst_off as i32 });
                tmp_s
            }
            BounceAction::PreCallArgSlotCopy { call_bi, call_ii, arg_idx, copy_ii, src_slot, src_off, tmp_s } => {
                let arg_ty = match &f.blocks[call_bi].insts[call_ii] {
                    Inst::Call(ci) => ci.args[arg_idx].1,
                    _ => Ty::Ptr,
                };
                let new_ptr = f.new_val(Ty::Ptr);
                f.slots[src_slot.index()].escaped = true;
                if src_off == 0 {
                    f.slots[src_slot.index()].align = f.slots[src_slot.index()].align.max(f.slots[tmp_s.index()].align);
                }
                if arg_ty == Ty::Ptr {
                    f.blocks[call_bi].insts.insert(call_ii, Inst::StackAddr { dst: new_ptr, slot: src_slot, off: src_off as i32 });
                    if let Inst::Call(ref mut ci) = f.blocks[call_bi].insts[call_ii + 1] {
                        ci.args[arg_idx].2 = new_ptr;
                    }
                } else {
                    let new_i64 = f.new_val(arg_ty);
                    f.blocks[call_bi].insts.insert(call_ii, Inst::StackAddr { dst: new_ptr, slot: src_slot, off: src_off as i32 });
                    f.blocks[call_bi].insts.insert(call_ii + 1, Inst::Bitcast { dst: new_i64, dst_ty: arg_ty, src: new_ptr });
                    if let Inst::Call(ref mut ci) = f.blocks[call_bi].insts[call_ii + 2] {
                        ci.args[arg_idx].2 = new_i64;
                    }
                }
                f.blocks[call_bi].insts.remove(copy_ii);
                tmp_s
            }
        };
        {
            // Strip dead `StackAddr` / pointer-offset defs for `dead_slot_cand` before marking `.dead = true`
            // so `SsaFn::verify` never sees any instruction referencing a dead slot.
            for _ in 0..4 {
                let mut used = vec![false; f.val_ty.len()];
                for blk in &f.blocks {
                    for phi in &blk.phis {
                        for &(_, v) in &phi.args {
                            if v.is_valid() {
                                used[v.index()] = true;
                            }
                        }
                    }
                    for inst in &blk.insts {
                        inst.for_each_use(|v| {
                            if v.is_valid() {
                                used[v.index()] = true;
                            }
                        });
                    }
                    blk.term.for_each_use(|v| {
                        if v.is_valid() {
                            used[v.index()] = true;
                        }
                    });
                }
                let mut removed_any = false;
                for blk in &mut f.blocks {
                    let before = blk.insts.len();
                    blk.insts.retain(|inst| match *inst {
                        Inst::StackAddr { dst, slot, .. } if slot == dead_slot_cand && !used[dst.index()] => false,
                        Inst::Copy { dst, .. }
                        | Inst::Bitcast { dst, .. }
                        | Inst::IntBinImm { dst, op: IntBinOp::Add | IntBinOp::Sub, .. }
                            if !used[dst.index()]
                                && ptrs.loc_of_ptr(dst, 0, 1).base == MemBase::Slot(dead_slot_cand) =>
                        {
                            false
                        }
                        _ => true,
                    });
                    if blk.insts.len() != before {
                        removed_any = true;
                    }
                }
                if !removed_any {
                    break;
                }
            }
            let still_referenced = f.blocks.iter().any(|blk| {
                blk.insts.iter().any(|inst| match *inst {
                    Inst::StackAddr { slot, .. }
                    | Inst::SlotLoad { slot, .. }
                    | Inst::SlotStore { slot, .. } => slot == dead_slot_cand,
                    Inst::SlotCopy { dst_slot, src_slot, .. } => {
                        dst_slot == dead_slot_cand || src_slot == dead_slot_cand
                    }
                    _ => false,
                })
            });
            if !still_referenced {
                f.slots[dead_slot_cand.index()].dead = true;
            }
        }
        any_changed = true;
    }

    *cfg_cache = Some((dom, preds));
    any_changed
}

/// Wave 99 (`#2327` §2.3): Adjacent Constant/Zero Store Coalescing & Widening.
///
/// Merges non-interfering narrow constant/zero stores (`strb wzr; strh wzr; str wzr` -> `str xzr` / `str q`)
/// sharing the same `SlotId` (`SlotStore`) or base pointer `Val` (`Store`) into fewer wide little-endian
/// `I16`/`I32`/`I64`/`VecStore(16B)` stores, strictly covering ONLY bytes written by the original run!
fn coalesce_adjacent_const_stores_with_rpo(f: &mut SsaFn, rpo_hint: Option<&[BlockId]>) -> bool {
    crate::check::pass(f, "mem_opt.coalesce_stores", |f| {
        coalesce_adjacent_const_stores_pass(f, rpo_hint)
    })
}

fn coalesce_adjacent_const_stores_pass(f: &mut SsaFn, rpo_hint: Option<&[BlockId]>) -> bool {
    // Wave 128: Zero-allocation fast exit — skip `const_val` + `rpo` on ~85% of functions lacking >=2 scalar stores in a block!
    let has_store_pair = f.blocks.iter().any(|b| {
        let mut sc = 0u32;
        for inst in &b.insts {
            if matches!(inst, Inst::Store { ty, .. } | Inst::SlotStore { ty, .. } if ty.bytes() <= 8) {
                sc += 1;
                if sc >= 2 {
                    return true;
                }
            }
        }
        false
    });
    if !has_store_pair {
        return false;
    }
    let nv = f.val_ty.len();
    let mut const_val: Vec<Option<u64>> = vec![None; nv];
    let owned_rpo;
    let rpo: &[BlockId] = match rpo_hint {
        Some(r) => r,
        None => {
            owned_rpo = f.rpo();
            &owned_rpo
        }
    };
    for &bb in rpo {
        for inst in &f.blocks[bb.index()].insts {
            match *inst {
                Inst::Const { dst, ty, val } if ty.is_scalar_gpr() => {
                    const_val[dst.index()] = Some(val & ty.mask_u64());
                }
                Inst::Copy { dst, src, .. } => {
                    const_val[dst.index()] = const_val[src.index()];
                }
                Inst::Bitcast { dst, dst_ty, src }
                    if dst_ty.is_scalar_gpr() && f.val_ty[src.index()].bytes() == dst_ty.bytes() =>
                {
                    const_val[dst.index()] = const_val[src.index()];
                }
                _ => {}
            }
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum RunKey {
        Slot(SlotId),
        Ptr(Val),
    }

    struct StoreItem {
        ii: usize,
        off: i64,
        size: u32,
        val: u64,
    }

    let mut any_changed = false;
    for bi in 0..f.blocks.len() {
        let n = f.blocks[bi].insts.len();
        if n < 2 {
            continue;
        }
        let mut to_delete = vec![false; n];
        let mut replace_at: Vec<(usize, Vec<Inst>)> = Vec::new();
        let mut active_key: Option<RunKey> = None;
        let mut run: Vec<StoreItem> = Vec::new();

        let flush = |f: &mut SsaFn,
                     key_opt: &mut Option<RunKey>,
                     run: &mut Vec<StoreItem>,
                     to_delete: &mut [bool],
                     replace_at: &mut Vec<(usize, Vec<Inst>)>| {
            let Some(key) = key_opt.take() else {
                run.clear();
                return;
            };
            if run.len() < 2 {
                run.clear();
                return;
            }
            let min_off = run.iter().map(|s| s.off).min().unwrap();
            let max_end = run.iter().map(|s| s.off.saturating_add(s.size as i64)).max().unwrap();
            if max_end <= min_off || max_end - min_off > 64 {
                run.clear();
                return;
            }
            // For `SlotStore`, verify offsets remain valid non-negative `u32` inside the slot.
            if let RunKey::Slot(sl) = key
                && (min_off < 0 || max_end as u64 > f.slots[sl.index()].size as u64)
            {
                run.clear();
                return;
            }
            // For `Store`, verify offset fits in `i32` (with room for `min_off + 64`).
            if matches!(key, RunKey::Ptr(_))
                && (min_off < i32::MIN as i64 || max_end > i32::MAX as i64)
            {
                run.clear();
                return;
            }

            let span = (max_end - min_off) as usize;
            let mut buf = [0u8; 64];
            let mut mask = 0u64;
            for s in run.iter() {
                let rel = (s.off - min_off) as usize;
                let bytes = s.val.to_le_bytes();
                for k in 0..(s.size as usize) {
                    buf[rel + k] = bytes[k];
                    mask |= 1u64 << (rel + k);
                }
            }
            // Plan minimal greedy wide scalar stores (`I64`/`I32`/`I16`/`I8`) over each maximal contiguous covered
            // byte range: adjacent `I64` zero stores pair into a single 1-insn `stp xzr, xzr` in `peep_a64` without
            // dirtying a SIMD register under ARM64 IPRA!
            let mut chunks: Vec<(usize, u32)> = Vec::new();
            let mut pos = 0usize;
            while pos < span {
                if (mask & (1u64 << pos)) == 0 {
                    pos += 1;
                    continue;
                }
                let start = pos;
                while pos < span && (mask & (1u64 << pos)) != 0 {
                    pos += 1;
                }
                let mut cur = start;
                while cur < pos {
                    let rem = pos - cur;
                    let w = if rem >= 8 {
                        8
                    } else if rem >= 4 {
                        4
                    } else if rem >= 2 {
                        2
                    } else {
                        1
                    };
                    chunks.push((cur, w));
                    cur += w as usize;
                }
            }
            if chunks.len() < run.len() {
                let last_ii = run.last().unwrap().ii;
                for s in run.iter() {
                    to_delete[s.ii] = true;
                }
                let mut emit = Vec::with_capacity(chunks.len() * 2);
                for (rel, w) in chunks {
                    let off = min_off + rel as i64;
                    let (ty, raw) = match w {
                        8 => (Ty::I64, u64::from_le_bytes(buf[rel..rel + 8].try_into().unwrap())),
                        4 => (Ty::I32, u32::from_le_bytes(buf[rel..rel + 4].try_into().unwrap()) as u64),
                        2 => (Ty::I16, u16::from_le_bytes(buf[rel..rel + 2].try_into().unwrap()) as u64),
                        _ => (Ty::I8, buf[rel] as u64),
                    };
                    let cv = f.new_val(ty);
                    emit.push(Inst::Const { dst: cv, ty, val: raw });
                    match key {
                        RunKey::Slot(slot) => {
                            emit.push(Inst::SlotStore { ty, slot, off: off as u32, val: cv });
                        }
                        RunKey::Ptr(ptr) => {
                            emit.push(Inst::Store { ty, ptr, off: off as i32, val: cv });
                        }
                    }
                }
                replace_at.push((last_ii, emit));
            }
            run.clear();
        };

        for ii in 0..n {
            let inst = &f.blocks[bi].insts[ii];
            match *inst {
                Inst::SlotStore { ty, slot, off, val }
                    if matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64)
                        && const_val.get(val.index()).copied().flatten().is_some() =>
                {
                    let c = const_val[val.index()].unwrap();
                    let k = RunKey::Slot(slot);
                    if active_key != Some(k) {
                        flush(f, &mut active_key, &mut run, &mut to_delete, &mut replace_at);
                        active_key = Some(k);
                    }
                    run.push(StoreItem { ii, off: off as i64, size: ty.bytes(), val: c });
                }
                Inst::Store { ty, ptr, off, val }
                    if matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64)
                        && const_val.get(val.index()).copied().flatten().is_some() =>
                {
                    let c = const_val[val.index()].unwrap();
                    let k = RunKey::Ptr(ptr);
                    if active_key != Some(k) {
                        flush(f, &mut active_key, &mut run, &mut to_delete, &mut replace_at);
                        active_key = Some(k);
                    }
                    run.push(StoreItem { ii, off: off as i64, size: ty.bytes(), val: c });
                }
                _ if !inst.has_side_effects()
                    && !matches!(
                        *inst,
                        Inst::Load { .. } | Inst::LoadIdx { .. } | Inst::VecLoad { .. } | Inst::SlotLoad { .. }
                    ) =>
                {
                    // Pure non-memory instruction (e.g. `Const(0)`): does NOT break a store run.
                }
                _ => {
                    flush(f, &mut active_key, &mut run, &mut to_delete, &mut replace_at);
                }
            }
        }
        flush(f, &mut active_key, &mut run, &mut to_delete, &mut replace_at);

        if !replace_at.is_empty() {
            let old = std::mem::take(&mut f.blocks[bi].insts);
            let mut out = Vec::with_capacity(old.len());
            let mut r_idx = 0usize;
            for (ii, inst) in old.into_iter().enumerate() {
                if r_idx < replace_at.len() && replace_at[r_idx].0 == ii {
                    out.extend(std::mem::take(&mut replace_at[r_idx].1));
                    r_idx += 1;
                } else if !to_delete[ii] {
                    out.push(inst);
                }
            }
            f.blocks[bi].insts = out;
            any_changed = true;
        }
    }
    any_changed
}

/// True NRVO / direct `sret` construction (`MemCpy { dst: sret, src: StackAddr(S, 0), len }` -> construct `S`
/// directly in caller's hidden `sret` buffer, delete the return `MemCpy`, and mark `S.dead = true`!).
///
/// Soundness:
/// - ONLY fires when `f.has_sret == true` (proven by `concorde-lower`'s `FN_HINT_SRET` and ICF-safe across all
///   aliases in `LiftView`), so `sret_v` (`AbiReg::Gpr(0): Ty::Ptr`) is a fresh caller-allocated return buffer
///   that CANNOT alias any other parameter, global, or local stack slot, and is unobserved on unwind.
/// - Requires `len >= 16 && len == f.slots[S].size` (copied from `S` at offset 0), zero self-overlapping `SlotCopy`
///   on `S`, zero CFG overlap between accesses to `S` and any other non-`Ret` use of `sret_v`, and zero post-copy
///   writes to `S` (including captured-pointer writes if `S` escaped) on any normal path from the copy to `Ret`.
#[cfg(test)]
pub(crate) fn elide_sret_return_copy(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> bool {
    let mut cfg_cache = None;
    elide_sret_return_copy_cached(f, attrs, &mut cfg_cache)
}

fn elide_sret_return_copy_cached(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> bool {
    crate::check::pass(f, "mem_opt.sret_copy", |f| {
        elide_sret_return_copy_pass(f, attrs, cfg_cache)
    })
}

fn elide_sret_return_copy_pass(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> bool {
    if !f.has_sret || f.slots.is_empty() || f.blocks.is_empty() {
        return false;
    }
    let Some(sret_v) = f
        .params
        .iter()
        .find_map(|&(reg, ty, v)| (reg == AbiReg::Gpr(0) && ty == Ty::Ptr).then_some(v))
    else {
        return false;
    };
    let has_memcpy = f
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| matches!(i, Inst::MemCpy { len, .. } if *len >= 16)));
    if !has_memcpy {
        return false;
    }

    let mut any_changed = false;
    let (dom, preds) = take_cfg_cache(f, cfg_cache);
    let unwind_only = compute_unwind_only_blocks_with_preds(f, &preds);

    for _iter in 0..3 {
        let nb = f.blocks.len();
        let nv = f.val_ty.len();
        let rpo = &dom.rpo;
        if rpo.is_empty() {
            break;
        }

        // Locate `sret_v`'s defining index in `ENTRY` (`blocks[0]`).
        let Some(sret_def_ii) = f.blocks[0]
            .insts
            .iter()
            .position(|i| matches!(*i, Inst::Param { dst, .. } if dst == sret_v))
        else {
            break;
        };

        // 1. Track `sret_v` aliases (`Copy`/`Bitcast`) and `StackAddr`-rooted slot pointers in RPO order.
        let mut is_sret = vec![false; nv];
        is_sret[sret_v.index()] = true;
        let mut slot_ptr: Vec<Option<(SlotId, i64)>> = vec![None; nv];
        for &bb in rpo {
            for inst in &f.blocks[bb.index()].insts {
                match *inst {
                    Inst::Copy { dst, src, .. } => {
                        if is_sret[src.index()] {
                            is_sret[dst.index()] = true;
                        }
                        slot_ptr[dst.index()] = slot_ptr[src.index()];
                    }
                    Inst::Bitcast { dst, dst_ty, src }
                        if matches!(dst_ty, Ty::Ptr | Ty::I64)
                            && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                    {
                        if is_sret[src.index()] {
                            is_sret[dst.index()] = true;
                        }
                        slot_ptr[dst.index()] = slot_ptr[src.index()];
                    }
                    Inst::StackAddr { dst, slot, off } => {
                        slot_ptr[dst.index()] = Some((slot, off as i64));
                    }
                    Inst::IntBinImm { dst, op: IntBinOp::Add, lhs, imm, .. } => {
                        if let Some((s, o)) = slot_ptr[lhs.index()] {
                            slot_ptr[dst.index()] = Some((s, o.wrapping_add(imm as i64)));
                        }
                    }
                    Inst::IntBinImm { dst, op: IntBinOp::Sub, lhs, imm, .. } => {
                        if let Some((s, o)) = slot_ptr[lhs.index()] {
                            slot_ptr[dst.index()] = Some((s, o.wrapping_sub(imm as i64)));
                        }
                    }
                    _ => {}
                }
            }
        }

        // 2. Collect all `MemCpy { dst: sret, src: StackAddr(S, 0), len == S.size }` candidates AND all other uses of `sret`.
        let mut sret_copies: Vec<(usize, usize, SlotId, u32)> = Vec::new();
        let mut other_sret_uses: Vec<(usize, usize)> = Vec::new(); // (bi, ii or usize::MAX for phi/term)
        let mut sret_escapes_or_read = false;

        for (bi, blk) in f.blocks.iter().enumerate() {
            for phi in &blk.phis {
                if phi.args.iter().any(|&(_, v)| v.is_valid() && is_sret[v.index()]) {
                    sret_escapes_or_read = true;
                    break;
                }
            }
            if sret_escapes_or_read {
                break;
            }
            for (ii, inst) in blk.insts.iter().enumerate() {
                match *inst {
                    Inst::Copy { src, .. } if is_sret[src.index()] => {}
                    Inst::Bitcast { dst_ty, src, .. }
                        if is_sret[src.index()]
                            && matches!(dst_ty, Ty::Ptr | Ty::I64)
                            && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) => {}
                    Inst::MemCpy { dst, src, len } if is_sret[dst.index()] => {
                        if is_sret[src.index()] {
                            sret_escapes_or_read = true;
                            break;
                        }
                        if len >= 16
                            && let Some((s, 0)) = slot_ptr[src.index()]
                            && !f.slots[s.index()].dead
                            && f.slots[s.index()].size == len
                        {
                            sret_copies.push((bi, ii, s, len));
                        } else {
                            other_sret_uses.push((bi, ii));
                        }
                    }
                    Inst::Load { ptr, .. }
                    | Inst::VecLoad { ptr, .. }
                    | Inst::AtomicLoad { ptr, .. }
                    | Inst::AtomicRmw { ptr, .. }
                    | Inst::AtomicCas { ptr, .. }
                        if is_sret[ptr.index()] =>
                    {
                        sret_escapes_or_read = true;
                        break;
                    }
                    Inst::MemCpy { src, .. } if is_sret[src.index()] => {
                        sret_escapes_or_read = true;
                        break;
                    }
                    _ => {
                        let mut uses_sret = false;
                        inst.for_each_use(|v| {
                            if v.is_valid() && is_sret[v.index()] {
                                uses_sret = true;
                            }
                        });
                        if uses_sret {
                            other_sret_uses.push((bi, ii));
                        }
                    }
                }
            }
            if sret_escapes_or_read {
                break;
            }
            match &blk.term {
                Terminator::Ret(_) => {} // SysV x86_64 returns `sret` in `rax` (`Gpr(0)`).
                other => {
                    let mut uses_sret = false;
                    other.for_each_use(|v| {
                        if v.is_valid() && is_sret[v.index()] {
                            uses_sret = true;
                        }
                    });
                    if uses_sret {
                        other_sret_uses.push((bi, usize::MAX));
                    }
                }
            }
        }

        if sret_escapes_or_read || sret_copies.is_empty() {
            break;
        }

        // Order candidate slots by descending copy size (biggest NRVO win first, e.g. 896B `TypeckResults`).
        let mut cand_slots: Vec<(u32, SlotId)> = Vec::new();
        for &(_, _, s, len) in &sret_copies {
            if !cand_slots.iter().any(|&(_, cs)| cs == s) {
                cand_slots.push((len, s));
            }
        }
        cand_slots.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.0.cmp(&b.1.0)));

        let ptrs = PtrTable::build_with_rpo(f, &rpo);
        let slot_min_cap = compute_slot_min_cap_off_with_preds(f, &ptrs, attrs, Some(&preds));

        let mut chosen: Option<(SlotId, Vec<(usize, usize)>)> = None;
        for &(_, cand_s) in &cand_slots {
            // Check 1: Gather all accesses to `cand_s` and verify offset bounds + no overlapping self-`SlotCopy`
            // and no access in `ENTRY` before `sret_def_ii`.
            let mut s_access_blks = vec![false; nb];
            let mut s_copies: Vec<(usize, usize)> = Vec::new();
            let mut other_blks = vec![false; nb];
            for &(bi, ii) in &other_sret_uses {
                other_blks[bi] = true;
                let _ = ii;
            }
            for &(bi, ii, s, _) in &sret_copies {
                if s == cand_s {
                    s_copies.push((bi, ii));
                } else {
                    other_blks[bi] = true;
                }
            }

            let mut slot_ok = !s_copies.is_empty();
            for (bi, blk) in f.blocks.iter().enumerate() {
                if !slot_ok {
                    break;
                }
                for (ii, inst) in blk.insts.iter().enumerate() {
                    if s_copies.contains(&(bi, ii)) {
                        continue;
                    }
                    let mut touches_s = false;
                    match *inst {
                        Inst::StackAddr { slot, .. } if slot == cand_s => {
                            touches_s = true;
                        }
                        Inst::SlotLoad { slot, off, .. } | Inst::SlotStore { slot, off, .. } if slot == cand_s => {
                            if off > i32::MAX as u32 {
                                slot_ok = false;
                                break;
                            }
                            touches_s = true;
                        }
                        Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len }
                            if dst_slot == cand_s || src_slot == cand_s =>
                        {
                            if dst_off > i32::MAX as u32 || src_off > i32::MAX as u32 {
                                slot_ok = false;
                                break;
                            }
                            if dst_slot == cand_s
                                && src_slot == cand_s
                                && dst_off != src_off
                                && (dst_off as u64) < (src_off as u64).saturating_add(len as u64)
                                && (src_off as u64) < (dst_off as u64).saturating_add(len as u64)
                            {
                                slot_ok = false;
                                break;
                            }
                            touches_s = true;
                        }
                        _ => {
                            inst.for_each_use(|v| {
                                if v.is_valid() && matches!(slot_ptr[v.index()], Some((s, _)) if s == cand_s) {
                                    touches_s = true;
                                }
                            });
                        }
                    }
                    if touches_s {
                        if bi == 0 && ii <= sret_def_ii {
                            slot_ok = false;
                            break;
                        }
                        s_access_blks[bi] = true;
                    }
                }
            }
            if !slot_ok {
                continue;
            }

            // Check 2: If there are any OTHER `sret_v` uses (`other_blks`), verify complete CFG disjointness between
            // `other_blks` and `s_access_blks` (plus `s_copies`) along ALL non-unwind-only edges!
            let has_other_sret = other_blks.iter().any(|&x| x);
            if has_other_sret {
                let mut s_all_blks = s_access_blks.clone();
                for &(bi, _) in &s_copies {
                    s_all_blks[bi] = true;
                }
                let mut overlap = (0..nb).any(|bi| s_all_blks[bi] && other_blks[bi]);
                if !overlap {
                    // Forward BFS from `other_blks` must not reach `s_all_blks`.
                    let mut seen = vec![false; nb];
                    let mut q: Vec<usize> = Vec::new();
                    for bi in 0..nb {
                        if other_blks[bi] {
                            seen[bi] = true;
                            q.push(bi);
                        }
                    }
                    while let Some(u) = q.pop() {
                        f.blocks[u].for_each_succ(|succ| {
                            let si = succ.index();
                            if si < nb && !unwind_only[si] && !seen[si] {
                                if s_all_blks[si] {
                                    overlap = true;
                                }
                                seen[si] = true;
                                q.push(si);
                            }
                        });
                        if overlap {
                            break;
                        }
                    }
                }
                if !overlap {
                    // Forward BFS from `s_all_blks` must not reach `other_blks`.
                    let mut seen = vec![false; nb];
                    let mut q: Vec<usize> = Vec::new();
                    for bi in 0..nb {
                        if s_all_blks[bi] {
                            seen[bi] = true;
                            q.push(bi);
                        }
                    }
                    while let Some(u) = q.pop() {
                        f.blocks[u].for_each_succ(|succ| {
                            let si = succ.index();
                            if si < nb && !unwind_only[si] && !seen[si] {
                                if other_blks[si] {
                                    overlap = true;
                                }
                                seen[si] = true;
                                q.push(si);
                            }
                        });
                        if overlap {
                            break;
                        }
                    }
                }
                if overlap {
                    continue;
                }
            }

            // Check 3: After EVERY `sret_copy` `(c_bi, c_ii)` of `cand_s -> sret_v`, NO normal (non-unwind-only) path
            // may access `cand_s` again (nor mutate `cand_s` through an escaped/captured pointer if `cand_s` is captured!).
            let s_uncaptured = !f.slots[cand_s.index()].escaped || slot_min_cap[cand_s.index()] == u32::MAX;
            let inst_post_copy_conflict = |inst: &Inst| -> bool {
                // Any direct or `slot_ptr`-derived access to `cand_s` after the copy is forbidden.
                match *inst {
                    Inst::StackAddr { slot, .. } | Inst::SlotLoad { slot, .. } | Inst::SlotStore { slot, .. }
                        if slot == cand_s =>
                    {
                        return true;
                    }
                    Inst::SlotCopy { dst_slot, src_slot, .. } if dst_slot == cand_s || src_slot == cand_s => {
                        return true;
                    }
                    _ => {
                        let mut uses_s = false;
                        inst.for_each_use(|v| {
                            if v.is_valid() && matches!(slot_ptr[v.index()], Some((s, _)) if s == cand_s) {
                                uses_s = true;
                            }
                        });
                        if uses_s {
                            return true;
                        }
                    }
                }
                if s_uncaptured {
                    return false;
                }
                // `cand_s` may have been captured into memory/callee before the copy: forbid any memory-writing
                // instruction that could alias `cand_s`!
                match *inst {
                    Inst::SlotStore { .. } | Inst::SlotCopy { .. } => false, // already checked `slot != cand_s`
                    Inst::Store { ty, ptr, off, .. } => {
                        let wloc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                        !matches!(wloc.base, MemBase::Slot(ws) if ws != cand_s)
                    }
                    Inst::VecStore { ptr, off, .. } => {
                        let wloc = ptrs.loc_of_ptr(ptr, off, 16);
                        !matches!(wloc.base, MemBase::Slot(ws) if ws != cand_s)
                    }
                    Inst::MemCpy { dst, len, .. } => {
                        let wloc = ptrs.loc_of_ptr(dst, 0, len);
                        !matches!(wloc.base, MemBase::Slot(ws) if ws != cand_s)
                    }
                    Inst::Call(ref ci) => {
                        if !call_may_write_mem(ci, attrs) {
                            return false;
                        }
                        if let Some((nw, wlocs)) = call_uncap_write_locs(f, ci, &ptrs, attrs, &slot_min_cap) {
                            return wlocs[..nw].iter().any(|&(ws, _, _)| ws == cand_s);
                        }
                        true
                    }
                    _ => inst.may_write_mem(),
                }
            };

            let mut post_ok = true;
            let mut post_seen = vec![false; nb];
            let mut post_q: Vec<usize> = Vec::new();
            for &(c_bi, c_ii) in &s_copies {
                // Check remainder of `c_bi` after `c_ii`.
                for (ii, inst) in f.blocks[c_bi].insts.iter().enumerate().skip(c_ii + 1) {
                    if s_copies.contains(&(c_bi, ii)) || inst_post_copy_conflict(inst) {
                        post_ok = false;
                        break;
                    }
                    if let Inst::Call(ci) = inst
                        && let Some(lp) = ci.lpad
                        && !unwind_only[lp.index()]
                        && !post_seen[lp.index()]
                    {
                        post_seen[lp.index()] = true;
                        post_q.push(lp.index());
                    }
                }
                if !post_ok {
                    break;
                }
                f.blocks[c_bi].term.for_each_succ(|succ| {
                    let si = succ.index();
                    if si < nb && !unwind_only[si] && !post_seen[si] {
                        post_seen[si] = true;
                        post_q.push(si);
                    }
                });
            }
            while post_ok && let Some(u) = post_q.pop() {
                for (ii, inst) in f.blocks[u].insts.iter().enumerate() {
                    if s_copies.contains(&(u, ii)) || inst_post_copy_conflict(inst) {
                        post_ok = false;
                        break;
                    }
                    if let Inst::Call(ci) = inst
                        && let Some(lp) = ci.lpad
                        && !unwind_only[lp.index()]
                        && !post_seen[lp.index()]
                    {
                        post_seen[lp.index()] = true;
                        post_q.push(lp.index());
                    }
                }
                if !post_ok {
                    break;
                }
                f.blocks[u].term.for_each_succ(|succ| {
                    let si = succ.index();
                    if si < nb && !unwind_only[si] && !post_seen[si] {
                        post_seen[si] = true;
                        post_q.push(si);
                    }
                });
            }
            if !post_ok {
                continue;
            }

            chosen = Some((cand_s, s_copies));
            break;
        }

        let Some((cand_s, s_copies)) = chosen else {
            break;
        };

        // 3. Apply NRVO rewrite: redirect every access to `cand_s` directly to `sret_v` and delete `s_copies`!
        for bi in 0..nb {
            let old = std::mem::take(&mut f.blocks[bi].insts);
            let mut out = Vec::with_capacity(old.len());
            for (ii, inst) in old.into_iter().enumerate() {
                if s_copies.contains(&(bi, ii)) {
                    continue;
                }
                match inst {
                    Inst::StackAddr { dst, slot, off } if slot == cand_s => {
                        if off == 0 {
                            out.push(Inst::Copy { dst, ty: Ty::Ptr, src: sret_v });
                        } else if off > 0 {
                            out.push(Inst::IntBinImm {
                                dst,
                                ty: Ty::Ptr,
                                op: IntBinOp::Add,
                                lhs: sret_v,
                                imm: off as u64,
                            });
                        } else {
                            out.push(Inst::IntBinImm {
                                dst,
                                ty: Ty::Ptr,
                                op: IntBinOp::Sub,
                                lhs: sret_v,
                                imm: (off as i64).unsigned_abs(),
                            });
                        }
                    }
                    Inst::SlotLoad { dst, ty, slot, off } if slot == cand_s => {
                        out.push(Inst::Load { dst, ty, ptr: sret_v, off: off as i32 });
                    }
                    Inst::SlotStore { ty, slot, off, val } if slot == cand_s => {
                        out.push(Inst::Store { ty, ptr: sret_v, off: off as i32, val });
                    }
                    Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len }
                        if dst_slot == cand_s || src_slot == cand_s =>
                    {
                        if len == 0 || (dst_slot == cand_s && src_slot == cand_s && dst_off == src_off) {
                            continue;
                        }
                        let dst_p = if dst_slot == cand_s {
                            if dst_off == 0 {
                                sret_v
                            } else {
                                let v = f.new_val(Ty::Ptr);
                                out.push(Inst::IntBinImm {
                                    dst: v,
                                    ty: Ty::Ptr,
                                    op: IntBinOp::Add,
                                    lhs: sret_v,
                                    imm: dst_off as u64,
                                });
                                v
                            }
                        } else {
                            let v = f.new_val(Ty::Ptr);
                            f.slots[dst_slot.index()].escaped = true;
                            out.push(Inst::StackAddr { dst: v, slot: dst_slot, off: dst_off as i32 });
                            v
                        };
                        let src_p = if src_slot == cand_s {
                            if src_off == 0 {
                                sret_v
                            } else {
                                let v = f.new_val(Ty::Ptr);
                                out.push(Inst::IntBinImm {
                                    dst: v,
                                    ty: Ty::Ptr,
                                    op: IntBinOp::Add,
                                    lhs: sret_v,
                                    imm: src_off as u64,
                                });
                                v
                            }
                        } else {
                            let v = f.new_val(Ty::Ptr);
                            f.slots[src_slot.index()].escaped = true;
                            out.push(Inst::StackAddr { dst: v, slot: src_slot, off: src_off as i32 });
                            v
                        };
                        out.push(Inst::MemCpy { dst: dst_p, src: src_p, len });
                    }
                    other => out.push(other),
                }
            }
            f.blocks[bi].insts = out;
        }
        f.slots[cand_s.index()].dead = true;
        f.slots[cand_s.index()].escaped = false;
        any_changed = true;
    }

    *cfg_cache = Some((dom, preds));
    any_changed
}

/// Identifies blocks reachable ONLY through non-catch unwind `Call::lpad` edges and NEVER reaching a normal
/// `Ret` or non-unwind `TailCall` (pure cleanup/drop-glue landing-pad chains).
fn compute_unwind_info_with_preds(f: &SsaFn, preds: &[Vec<BlockId>]) -> (Vec<bool>, Vec<bool>) {
    let nb = f.blocks.len();
    if nb <= 1 {
        let reaches_ret = f
            .blocks
            .iter()
            .map(|b| matches!(b.term, Terminator::Ret(_) | Terminator::TailCall { .. }))
            .collect();
        return (vec![false; nb], reaches_ret);
    }
    // 1. Blocks reachable via normal (non-lpad) control-flow edges from ENTRY.
    let mut norm_reach = vec![false; nb];
    let mut stack = vec![BlockId::ENTRY];
    norm_reach[0] = true;
    while let Some(bb) = stack.pop() {
        f.blocks[bb.index()].term.for_each_succ(|s| {
            if s.index() < nb && !norm_reach[s.index()] {
                norm_reach[s.index()] = true;
                stack.push(s);
            }
        });
    }
    // 2. Blocks reachable ONLY via non-catch `Call::lpad` edges (and never via catch pads or normal edges).
    let mut has_catch_reach = vec![false; nb];
    let mut cstack: Vec<BlockId> = Vec::new();
    for b in &f.blocks {
        for inst in &b.insts {
            if let Inst::Call(ci) = inst
                && ci.lpad_catch
                && let Some(lp) = ci.lpad
                && lp.index() < nb
                && !has_catch_reach[lp.index()]
            {
                has_catch_reach[lp.index()] = true;
                cstack.push(lp);
            }
        }
    }
    while let Some(bb) = cstack.pop() {
        f.blocks[bb.index()].for_each_succ(|s| {
            if s.index() < nb && !has_catch_reach[s.index()] {
                has_catch_reach[s.index()] = true;
                cstack.push(s);
            }
        });
    }
    // 3. Any block that can reach `Ret` or `TailCall` is NOT unwind-only (backward propagation).
    let mut reaches_ret = vec![false; nb];
    let mut rstack: Vec<BlockId> = Vec::new();
    for (bi, b) in f.blocks.iter().enumerate() {
        if matches!(b.term, Terminator::Ret(_) | Terminator::TailCall { .. }) {
            reaches_ret[bi] = true;
            rstack.push(BlockId(bi as u32));
        }
    }
    while let Some(bb) = rstack.pop() {
        for &p in &preds[bb.index()] {
            if p.index() < nb && !reaches_ret[p.index()] {
                reaches_ret[p.index()] = true;
                rstack.push(p);
            }
        }
    }
    let mut unwind_only = vec![false; nb];
    for bi in 1..nb {
        if !norm_reach[bi] && !has_catch_reach[bi] && !reaches_ret[bi] {
            unwind_only[bi] = true;
        }
    }
    (unwind_only, reaches_ret)
}

fn compute_unwind_only_blocks_with_preds(f: &SsaFn, preds: &[Vec<BlockId>]) -> Vec<bool> {
    compute_unwind_info_with_preds(f, preds).0
}

/// Returns true iff `target` is reachable from `start` along any CFG edge (normal or unwind `lpad`).
fn block_reaches(f: &SsaFn, start: BlockId, target: BlockId) -> bool {
    if start == target {
        return true;
    }
    let nb = f.blocks.len();
    let mut seen = vec![false; nb];
    let mut stack = vec![start];
    seen[start.index()] = true;
    while let Some(bb) = stack.pop() {
        let mut hit = false;
        f.blocks[bb.index()].for_each_succ(|s| {
            if s == target {
                hit = true;
            } else if s.index() < nb && !seen[s.index()] {
                seen[s.index()] = true;
                stack.push(s);
            }
        });
        if hit {
            return true;
        }
    }
    false
}

/// Forward `MemCpy` / `SlotCopy` copy-elision (including per-subrange elision inside shared `lift.rs` frame slots
/// AND unwind-only `lpad` drop-glue argument rewriting so `!Copy` arena bounces like `896B` `TypeckResults` elide cleanly!):
#[cfg(test)]
fn elide_forward_copies(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> bool {
    let mut cfg_cache = None;
    elide_forward_copies_cached(f, attrs, &mut cfg_cache)
}

fn elide_forward_copies_cached(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> bool {
    crate::check::pass(f, "mem_opt.forward_copies", |f| {
        elide_forward_copies_pass(f, attrs, cfg_cache)
    })
}

/// Trace `StackAddr`-rooted pointer chains in RPO order, returning `(slot_ptr, slot_ptr_base)`
/// where `slot_ptr_base[v]` is the minimum offset along the derivation chain.
fn trace_slot_ptrs(f: &SsaFn, rpo: &[BlockId]) -> (Vec<Option<(SlotId, i64)>>, Vec<i64>) {
    let nv = f.val_ty.len();
    let mut slot_ptr: Vec<Option<(SlotId, i64)>> = vec![None; nv];
    let mut slot_ptr_base: Vec<i64> = vec![0; nv];
    for &bb in rpo {
        for inst in &f.blocks[bb.index()].insts {
            match *inst {
                Inst::StackAddr { dst, slot, off } => {
                    let o = off as i64;
                    slot_ptr[dst.index()] = Some((slot, o));
                    slot_ptr_base[dst.index()] = o;
                }
                Inst::Copy { dst, src, .. } => {
                    slot_ptr[dst.index()] = slot_ptr[src.index()];
                    slot_ptr_base[dst.index()] = slot_ptr_base[src.index()];
                }
                Inst::Bitcast { dst, dst_ty, src }
                    if matches!(dst_ty, Ty::Ptr | Ty::I64) && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                {
                    slot_ptr[dst.index()] = slot_ptr[src.index()];
                    slot_ptr_base[dst.index()] = slot_ptr_base[src.index()];
                }
                Inst::IntBinImm { dst, op: IntBinOp::Add | IntBinOp::Sub, lhs, imm, .. } => {
                    if let Some((s, o)) = slot_ptr[lhs.index()] {
                        let no = if matches!(*inst, Inst::IntBinImm { op: IntBinOp::Add, .. }) {
                            o.wrapping_add(imm as i64)
                        } else {
                            o.wrapping_sub(imm as i64)
                        };
                        slot_ptr[dst.index()] = Some((s, no));
                        slot_ptr_base[dst.index()] = slot_ptr_base[lhs.index()].min(no);
                    }
                }
                _ => {}
            }
        }
    }
    (slot_ptr, slot_ptr_base)
}

fn elide_forward_copies_pass(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> bool {
    if f.slots.is_empty() {
        return false;
    }
    let has_copy = f
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| matches!(i, Inst::MemCpy { .. } | Inst::SlotCopy { .. })));
    if !has_copy {
        return false;
    }

    #[derive(Clone, Copy)]
    enum CopyEnd {
        Ptr(Val),
        Slot(SlotId, u32),
    }

    #[derive(Clone, Copy)]
    struct CopySite {
        bb: BlockId,
        idx: usize,
        off_s: u32,
        len: u32,
        other: CopyEnd,
    }

    #[derive(Clone, Copy)]
    struct LpadArgUse {
        bb: BlockId,
        idx: usize,
        arg_idx: usize,
        off_s: u32,
    }

    #[derive(Clone, Copy)]
    struct RewriteAction {
        src: CopyEnd,
        dst: CopyEnd,
        len: u32,
        forward_safe: bool,
    }

    #[inline]
    fn ranges_overlap(a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32) -> bool {
        a_lo < b_hi && b_lo < a_hi
    }

    let mut any_changed = false;
    let (dom, preds) = take_cfg_cache(f, cfg_cache);
    if dom.rpo.is_empty() {
        *cfg_cache = Some((dom, preds));
        return false;
    }
    let unwind_only = compute_unwind_only_blocks_with_preds(f, &preds);

    for _iter in 0..4 {
        let ns = f.slots.len();
        let nb = f.blocks.len();

        let (slot_ptr, slot_ptr_base) = trace_slot_ptrs(f, &dom.rpo);

        // 2a. Transitive escape fixpoint to clean up dead unread `SlotStore`s / `SlotCopy`s (including stores strictly
        //     below `min_esc_off[si]` even when a monolithic fallback slot has an escaping `StackAddr` higher up!).
        {
            let mut min_esc_off = vec![u32::MAX; ns];
            let mut read_ranges: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ns];
            let mut ptr_stores: Vec<(SlotId, u32, u32, SlotId, u32)> = Vec::new();
            let esc_off_of = |base: i64| -> u32 {
                if base <= 0 { 0 } else { (base as u64).min(u32::MAX as u64) as u32 }
            };
            for blk in &f.blocks {
                for phi in &blk.phis {
                    for &(_, v) in &phi.args {
                        if let Some((s, _)) = slot_ptr[v.index()] {
                            min_esc_off[s.index()] = min_esc_off[s.index()].min(esc_off_of(slot_ptr_base[v.index()]));
                        }
                    }
                }
                blk.term.for_each_use(|v| {
                    if let Some((s, _)) = slot_ptr[v.index()] {
                        min_esc_off[s.index()] = min_esc_off[s.index()].min(esc_off_of(slot_ptr_base[v.index()]));
                    }
                });
                for inst in &blk.insts {
                    match *inst {
                        Inst::StackAddr { .. }
                        | Inst::Copy { .. }
                        | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, .. } => {}
                        Inst::Bitcast { dst_ty, src, .. }
                            if matches!(dst_ty, Ty::Ptr | Ty::I64)
                                && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) => {}
                        Inst::SlotLoad { ty, slot, off, .. } => {
                            read_ranges[slot.index()].push((off, off.saturating_add(ty.bytes())));
                        }
                        Inst::SlotStore { ty, slot, off, val } => {
                            if let Some((target_s, _)) = slot_ptr[val.index()] {
                                ptr_stores.push((
                                    slot,
                                    off,
                                    off.saturating_add(ty.bytes()),
                                    target_s,
                                    esc_off_of(slot_ptr_base[val.index()]),
                                ));
                            }
                        }
                        Inst::SlotCopy { src_slot, src_off, len, .. } => {
                            read_ranges[src_slot.index()].push((src_off, src_off.saturating_add(len)));
                        }
                        Inst::MemCpy { dst, src, len } => {
                            if let Some((ds, doff)) = slot_ptr[dst.index()]
                                && (doff < 0 || (doff as u64).saturating_add(len as u64) > f.slots[ds.index()].size as u64)
                            {
                                min_esc_off[ds.index()] =
                                    min_esc_off[ds.index()].min(esc_off_of(slot_ptr_base[dst.index()]));
                            }
                            if let Some((ss, soff)) = slot_ptr[src.index()] {
                                if soff < 0 || (soff as u64).saturating_add(len as u64) > f.slots[ss.index()].size as u64 {
                                    min_esc_off[ss.index()] =
                                        min_esc_off[ss.index()].min(esc_off_of(slot_ptr_base[src.index()]));
                                } else {
                                    let s0 = soff as u32;
                                    read_ranges[ss.index()].push((s0, s0.saturating_add(len)));
                                }
                            }
                        }
                        Inst::IntBin { op: IntBinOp::Add | IntBinOp::Sub, lhs, rhs, .. } => {
                            // Dynamic pointer arithmetic could step negatively below `base`: conservatively clamp to 0.
                            if let Some((s, _)) = slot_ptr[lhs.index()] {
                                min_esc_off[s.index()] = 0;
                            }
                            if let Some((s, _)) = slot_ptr[rhs.index()] {
                                min_esc_off[s.index()] = 0;
                            }
                        }
                        _ => {
                            inst.for_each_use(|v| {
                                if let Some((s, _)) = slot_ptr[v.index()] {
                                    min_esc_off[s.index()] =
                                        min_esc_off[s.index()].min(esc_off_of(slot_ptr_base[v.index()]));
                                }
                            });
                        }
                    }
                }
            }
            loop {
                let mut prop = false;
                for &(ds, lo, hi, target_s, target_esc) in &ptr_stores {
                    if min_esc_off[target_s.index()] <= target_esc {
                        continue;
                    }
                    let dst_read = hi > min_esc_off[ds.index()]
                        || read_ranges[ds.index()].iter().any(|&(rlo, rhi)| ranges_overlap(lo, hi, rlo, rhi));
                    if dst_read {
                        min_esc_off[target_s.index()] = target_esc;
                        prop = true;
                    }
                }
                if !prop {
                    break;
                }
            }
            let mut killed_unread_store = false;
            for blk in &mut f.blocks {
                let old_len = blk.insts.len();
                blk.insts.retain(|inst| match *inst {
                    Inst::SlotStore { ty, slot, off, .. } => {
                        let si = slot.index();
                        let lo = off;
                        let hi = off.saturating_add(ty.bytes());
                        if hi <= min_esc_off[si]
                            && !read_ranges[si].iter().any(|&(rlo, rhi)| ranges_overlap(lo, hi, rlo, rhi))
                        {
                            return false;
                        }
                        true
                    }
                    Inst::SlotCopy { dst_slot, dst_off, len, .. } => {
                        let si = dst_slot.index();
                        let lo = dst_off;
                        let hi = dst_off.saturating_add(len);
                        if hi <= min_esc_off[si]
                            && !read_ranges[si].iter().any(|&(rlo, rhi)| ranges_overlap(lo, hi, rlo, rhi))
                        {
                            return false;
                        }
                        true
                    }
                    _ => true,
                });
                if blk.insts.len() != old_len {
                    killed_unread_store = true;
                }
            }
            if killed_unread_store {
                any_changed = true;
            }
        }

        let ptrs = PtrTable::build_with_rpo(f, &dom.rpo);
        let slot_min_cap = compute_slot_min_cap_off_with_preds(f, &ptrs, attrs, Some(&preds));

        // Track `Param` pointers that never escape or get written on any normal path, plus `Param` pointers
        // passed directly to an unwind-only `lpad` destructor (`drop_glue(param)`), which proves Rust by-value
        // indirect (`Abi::Ind`) ownership (strictly disjoint from local slots and arena/heap pointers!).
        let mut param_escaped: FxSet<Val> = FxSet::default();
        let mut param_has_lpad_use: FxSet<Val> = FxSet::default();
        for (bi, blk) in f.blocks.iter().enumerate() {
            if unwind_only[bi] {
                for inst in &blk.insts {
                    if let Inst::Call(ref ci) = *inst {
                        for &(_, _, v) in &ci.args {
                            if v.is_valid() {
                                let ploc = ptrs.loc_of_ptr(v, 0, 1);
                                if let MemBase::Param(pv) = ploc.base
                                    && ploc.off == 0
                                {
                                    param_has_lpad_use.insert(pv);
                                }
                            }
                        }
                    }
                }
                continue;
            }
            let mut mark_p = |v: Val| {
                if v.is_valid()
                    && let MemBase::Param(pv) = ptrs.loc_of_ptr(v, 0, 1).base
                {
                    param_escaped.insert(pv);
                }
            };
            for phi in &blk.phis {
                for &(_, v) in &phi.args {
                    mark_p(v);
                }
            }
            for inst in &blk.insts {
                match *inst {
                    Inst::Param { .. }
                    | Inst::Copy { .. }
                    | Inst::Bitcast { .. }
                    | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, .. }
                    | Inst::Load { .. }
                    | Inst::VecLoad { .. }
                    | Inst::ICmp { .. }
                    | Inst::ICmpImm { .. } => {}
                    Inst::MemCpy { dst, .. } => mark_p(dst),
                    Inst::Store { ptr, val, .. } | Inst::VecStore { ptr, val, .. } => {
                        mark_p(ptr);
                        mark_p(val);
                    }
                    Inst::SlotStore { val, .. } => mark_p(val),
                    _ => inst.for_each_use(&mut mark_p),
                }
            }
            match &blk.term {
                Terminator::Jump(_)
                | Terminator::BrIf { .. }
                | Terminator::BrICmp { .. }
                | Terminator::BrICmpImm { .. }
                | Terminator::Trap
                | Terminator::Unreachable => {}
                _ => blk.term.for_each_use(&mut mark_p),
            }
        }

        // 2b. Classify slots and per-slot byte-range accesses:
        //     - `unknown_escape[s]`: slot address used outside known-offset `MemCpy` (blocks elision on `s`).
        //     - `truly_escaped[s]`: slot address escapes beyond pure memory derefs (`MemCpy`/`Load`/`Store`/`VecLoad`/`VecStore`).
        //     - `scalar_ranges[s]`: byte intervals `[lo, hi)` touched by `SlotLoad` or `SlotStore`.
        //     - `writes[s]` / `reads[s]`: all `MemCpy` / `SlotCopy` writes & reads on `s`.
        let mut unknown_escape = vec![false; ns];
        let mut truly_escaped = vec![false; ns];
        let mut scalar_ranges: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ns];
        let mut writes: Vec<Vec<CopySite>> = vec![Vec::new(); ns];
        let mut reads: Vec<Vec<CopySite>> = vec![Vec::new(); ns];
        let mut lpad_uses: Vec<Vec<LpadArgUse>> = vec![Vec::new(); ns];

        for (bi, blk) in f.blocks.iter().enumerate() {
            let bb = BlockId(bi as u32);
            let is_unwind_blk = unwind_only[bi];
            for phi in &blk.phis {
                for &(_, v) in &phi.args {
                    if let Some((s, _)) = slot_ptr[v.index()] {
                        unknown_escape[s.index()] = true;
                        truly_escaped[s.index()] = true;
                    }
                }
            }
            blk.term.for_each_use(|v| {
                if let Some((s, _)) = slot_ptr[v.index()] {
                    unknown_escape[s.index()] = true;
                    truly_escaped[s.index()] = true;
                }
            });
            for (idx, inst) in blk.insts.iter().enumerate() {
                match *inst {
                    Inst::StackAddr { .. }
                    | Inst::Copy { .. }
                    | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, .. } => {}
                    Inst::Bitcast { dst_ty, src, .. }
                        if matches!(dst_ty, Ty::Ptr | Ty::I64)
                            && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) => {}
                    Inst::MemCpy { dst, src, len } => {
                        let dsp = slot_ptr[dst.index()];
                        let ssp = slot_ptr[src.index()];
                        if let (Some((ds, doff)), Some((ss, soff))) = (dsp, ssp)
                            && ds == ss
                        {
                            let sz = f.slots[ds.index()].size as u64;
                            let d_ok = doff >= 0 && (doff as u64).saturating_add(len as u64) <= sz;
                            let s_ok = soff >= 0 && (soff as u64).saturating_add(len as u64) <= sz;
                            if d_ok
                                && s_ok
                                && !ranges_overlap(
                                    doff as u32,
                                    (doff as u32).saturating_add(len),
                                    soff as u32,
                                    (soff as u32).saturating_add(len),
                                )
                            {
                                writes[ds.index()].push(CopySite {
                                    bb,
                                    idx,
                                    off_s: doff as u32,
                                    len,
                                    other: CopyEnd::Ptr(src),
                                });
                                reads[ss.index()].push(CopySite {
                                    bb,
                                    idx,
                                    off_s: soff as u32,
                                    len,
                                    other: CopyEnd::Ptr(dst),
                                });
                            } else {
                                unknown_escape[ds.index()] = true;
                            }
                            continue;
                        }
                        if let Some((ds, doff)) = dsp {
                            if doff < 0 || (doff as u64).saturating_add(len as u64) > f.slots[ds.index()].size as u64 {
                                unknown_escape[ds.index()] = true;
                            } else {
                                writes[ds.index()].push(CopySite {
                                    bb,
                                    idx,
                                    off_s: doff as u32,
                                    len,
                                    other: CopyEnd::Ptr(src),
                                });
                            }
                        }
                        if let Some((ss, soff)) = ssp {
                            if soff < 0 || (soff as u64).saturating_add(len as u64) > f.slots[ss.index()].size as u64 {
                                unknown_escape[ss.index()] = true;
                            } else {
                                reads[ss.index()].push(CopySite {
                                    bb,
                                    idx,
                                    off_s: soff as u32,
                                    len,
                                    other: CopyEnd::Ptr(dst),
                                });
                            }
                        }
                    }
                    Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                        if dst_slot == src_slot
                            && ranges_overlap(
                                dst_off,
                                dst_off.saturating_add(len),
                                src_off,
                                src_off.saturating_add(len),
                            )
                        {
                            scalar_ranges[dst_slot.index()].push((dst_off, dst_off.saturating_add(len)));
                            scalar_ranges[src_slot.index()].push((src_off, src_off.saturating_add(len)));
                        } else {
                            writes[dst_slot.index()].push(CopySite {
                                bb,
                                idx,
                                off_s: dst_off,
                                len,
                                other: CopyEnd::Slot(src_slot, src_off),
                            });
                            reads[src_slot.index()].push(CopySite {
                                bb,
                                idx,
                                off_s: src_off,
                                len,
                                other: CopyEnd::Slot(dst_slot, dst_off),
                            });
                        }
                    }
                    Inst::SlotLoad { ty, slot, off, .. } => {
                        scalar_ranges[slot.index()].push((off, off.saturating_add(ty.bytes())));
                    }
                    Inst::SlotStore { ty, slot, off, val } => {
                        scalar_ranges[slot.index()].push((off, off.saturating_add(ty.bytes())));
                        if let Some((s, _)) = slot_ptr[val.index()] {
                            unknown_escape[s.index()] = true;
                            truly_escaped[s.index()] = true;
                        }
                    }
                    Inst::Load { ty, ptr, off, .. } => {
                        if let Some((s, base_off)) = slot_ptr[ptr.index()] {
                            let eff = base_off.saturating_add(off as i64);
                            let sz = ty.bytes() as u64;
                            if eff >= 0 && (eff as u64).saturating_add(sz) <= f.slots[s.index()].size as u64 {
                                let lo = eff as u32;
                                scalar_ranges[s.index()].push((lo, lo.saturating_add(ty.bytes())));
                            } else {
                                unknown_escape[s.index()] = true;
                            }
                        }
                    }
                    Inst::VecLoad { ptr, off, .. } => {
                        if let Some((s, base_off)) = slot_ptr[ptr.index()] {
                            let eff = base_off.saturating_add(off as i64);
                            if eff >= 0 && (eff as u64).saturating_add(16) <= f.slots[s.index()].size as u64 {
                                let lo = eff as u32;
                                scalar_ranges[s.index()].push((lo, lo.saturating_add(16)));
                            } else {
                                unknown_escape[s.index()] = true;
                            }
                        }
                    }
                    Inst::Store { ty, ptr, off, val } => {
                        if let Some((s, base_off)) = slot_ptr[ptr.index()] {
                            let eff = base_off.saturating_add(off as i64);
                            let sz = ty.bytes() as u64;
                            if eff >= 0 && (eff as u64).saturating_add(sz) <= f.slots[s.index()].size as u64 {
                                let lo = eff as u32;
                                scalar_ranges[s.index()].push((lo, lo.saturating_add(ty.bytes())));
                            } else {
                                unknown_escape[s.index()] = true;
                            }
                        }
                        if let Some((s, _)) = slot_ptr[val.index()] {
                            unknown_escape[s.index()] = true;
                            truly_escaped[s.index()] = true;
                        }
                    }
                    Inst::VecStore { ptr, off, val } => {
                        if let Some((s, base_off)) = slot_ptr[ptr.index()] {
                            let eff = base_off.saturating_add(off as i64);
                            if eff >= 0 && (eff as u64).saturating_add(16) <= f.slots[s.index()].size as u64 {
                                let lo = eff as u32;
                                scalar_ranges[s.index()].push((lo, lo.saturating_add(16)));
                            } else {
                                unknown_escape[s.index()] = true;
                            }
                        }
                        if let Some((s, _)) = slot_ptr[val.index()] {
                            unknown_escape[s.index()] = true;
                            truly_escaped[s.index()] = true;
                        }
                    }
                    Inst::Call(ref ci) if is_unwind_blk => {
                        // In a pure unwind-only cleanup landing pad, track `drop_in_place(&slot + off)` argument uses
                        // separately so stack-to-stack bounces (`[sp+0] -> [sp+0x380] -> [arena]`) can rewrite
                        // `drop_in_place(&[sp+0x380]) -> drop_in_place(&[sp+0])` and elide the bounce completely!
                        if let CallTarget::Indirect(tv) = ci.target
                            && let Some((s, _)) = slot_ptr[tv.index()]
                        {
                            unknown_escape[s.index()] = true;
                            truly_escaped[s.index()] = true;
                        }
                        for (arg_idx, &(_, _, v)) in ci.args.iter().enumerate() {
                            if let Some((s, off)) = slot_ptr[v.index()] {
                                if off >= 0 && (off as u64) < f.slots[s.index()].size as u64 {
                                    // Pure unwind-only cleanup pads (`drop_glue(&s + off)`) never execute before or
                                    // during normal-path instructions and never return to normal execution, so they
                                    // do NOT escape `s` to normal-path pointers/calls!
                                    lpad_uses[s.index()].push(LpadArgUse {
                                        bb,
                                        idx,
                                        arg_idx,
                                        off_s: off as u32,
                                    });
                                } else {
                                    unknown_escape[s.index()] = true;
                                    truly_escaped[s.index()] = true;
                                }
                            }
                        }
                    }
                    _ => {
                        inst.for_each_use(|v| {
                            if let Some((s, _)) = slot_ptr[v.index()] {
                                unknown_escape[s.index()] = true;
                                truly_escaped[s.index()] = true;
                            }
                        });
                    }
                }
            }
        }

        let na_info = NoaliasParamInfo::build(f, &dom.rpo, attrs);
        let loc_is_unescaped = |loc: MemLoc| -> bool {
            is_loc_uncaptured(f, loc, &slot_min_cap)
                || matches!(loc.base, MemBase::Slot(sl) if !truly_escaped[sl.index()])
        };
        let locs_may_alias = |a: MemLoc, b: MemLoc| -> bool {
            if ptrs.is_readonly_loc(f, a) != ptrs.is_readonly_loc(f, b) {
                return false;
            }
            if a.base == b.base {
                let a_end = a.off.saturating_add(a.size as i64);
                let b_end = b.off.saturating_add(b.size as i64);
                return a.off < b_end && b.off < a_end;
            }
            if loc_is_unescaped(a) || loc_is_unescaped(b) {
                return false;
            }
            na_info.may_alias_loc(f, a, b, &slot_min_cap)
        };
        let inst_may_clobber = |inst: &Inst, src_loc: MemLoc, owned_indirect_param: bool| -> bool {
            if ptrs.is_readonly_loc(f, src_loc) {
                return false;
            }
            let store_clobbers = |wloc: MemLoc| -> bool {
                if owned_indirect_param && wloc.base != src_loc.base {
                    false
                } else {
                    locs_may_alias(wloc, src_loc)
                }
            };
            match *inst {
                Inst::Store { ty, ptr, off, .. } => store_clobbers(ptrs.loc_of_ptr(ptr, off, ty.bytes())),
                Inst::VecStore { ptr, off, .. } => store_clobbers(ptrs.loc_of_ptr(ptr, off, 16)),
                Inst::SlotStore { ty, slot, off, .. } => store_clobbers(ptrs.loc_of_slot(slot, off, ty.bytes())),
                Inst::SlotCopy { dst_slot, dst_off, len, .. } => store_clobbers(ptrs.loc_of_slot(dst_slot, dst_off, len)),
                Inst::MemCpy { dst, len, .. } => store_clobbers(ptrs.loc_of_ptr(dst, 0, len)),
                Inst::Call(ref ci) => {
                    if !call_may_write_mem(ci, attrs) {
                        false
                    } else if let MemBase::Param(p) = src_loc.base
                        && f.param_noalias.contains(p)
                        && !na_info.call_may_write_param(ci, p, attrs)
                    {
                        false
                    } else if let MemBase::Slot(s) = src_loc.base
                        && is_loc_uncaptured(f, src_loc, &slot_min_cap)
                    {
                        call_may_mutate_uncaptured_range(ci, s, src_loc.off, src_loc.size, &ptrs, attrs)
                    } else if let Some((nw, wlocs)) = call_uncap_write_locs(f, ci, &ptrs, attrs, &slot_min_cap) {
                        matches!(
                            src_loc.base,
                            MemBase::Slot(s)
                                if wlocs[..nw].iter().any(|&(ws, wlo, whi)| {
                                    ws == s && src_loc.off < whi && wlo < src_loc.off.saturating_add(src_loc.size as i64)
                                })
                        )
                    } else {
                        !loc_is_unescaped(src_loc)
                    }
                }
                Inst::StoreIdx { base, .. } => {
                    if loc_is_unescaped(src_loc) {
                        let wbase = ptrs.loc_of_ptr(base, 0, 1).base;
                        wbase == src_loc.base
                    } else if let MemBase::Param(p) = src_loc.base
                        && f.param_noalias.contains(p)
                    {
                        match ptrs.loc_of_ptr(base, 0, 1).base {
                            MemBase::Param(p2) => p2 == p,
                            MemBase::Slot(_) | MemBase::Global(_) => false,
                            MemBase::Ptr(v) => !na_info.is_disjoint_from_ptr(p, v),
                        }
                    } else {
                        true
                    }
                }
                Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::Fence { .. } => !loc_is_unescaped(src_loc),
                _ => false,
            }
        };

        // 3. Plan non-conflicting elisions for every single-write temporary byte range `(si, off_s .. off_s + len)`.
        let mut touched_sites: FxSet<(u32, usize)> = FxSet::default();
        let mut delete_sites: FxSet<(u32, usize)> = FxSet::default();
        let mut rewrite_sites: FxMap<(u32, usize), RewriteAction> = FxMap::default();
        let mut lpad_rewrites: FxMap<(u32, usize), Vec<(usize, CopyEnd)>> = FxMap::default();
        let mut elided_slots: Vec<SlotId> = Vec::new();
        let mut between = vec![false; nb];
        let mut worklist: Vec<BlockId> = Vec::new();

        for si in 0..ns {
            if f.slots[si].dead || unknown_escape[si] || writes[si].is_empty() || reads[si].is_empty() {
                continue;
            }
            for (wi, &w) in writes[si].iter().enumerate() {
                if w.len == 0 || touched_sites.contains(&(w.bb.0, w.idx)) {
                    continue;
                }
                let w_lo = w.off_s;
                let w_hi = w.off_s.saturating_add(w.len);
                // No scalar `SlotLoad`/`SlotStore` may overlap `[w_lo, w_hi)`.
                if scalar_ranges[si].iter().any(|&(slo, shi)| ranges_overlap(w_lo, w_hi, slo, shi)) {
                    continue;
                }
                // No other copy write to `si` may overlap `[w_lo, w_hi)`.
                if writes[si]
                    .iter()
                    .enumerate()
                    .any(|(oi, ow)| oi != wi && ranges_overlap(w_lo, w_hi, ow.off_s, ow.off_s.saturating_add(ow.len)))
                {
                    continue;
                }
                // Collect every copy read overlapping `[w_lo, w_hi)`: every overlapping read must match `(w.off_s, w.len)`!
                let mut matching_reads: Vec<CopySite> = Vec::new();
                let mut partial_read_conflict = false;
                for &r in &reads[si] {
                    let r_lo = r.off_s;
                    let r_hi = r.off_s.saturating_add(r.len);
                    if ranges_overlap(w_lo, w_hi, r_lo, r_hi) {
                        if r.off_s != w.off_s || r.len != w.len {
                            partial_read_conflict = true;
                            break;
                        }
                        matching_reads.push(r);
                    }
                }
                if partial_read_conflict || matching_reads.is_empty() || matching_reads.len() > 4 {
                    continue;
                }

                let src_loc = match w.other {
                    CopyEnd::Ptr(v) => ptrs.loc_of_ptr(v, 0, w.len),
                    CopyEnd::Slot(ss, soff) => ptrs.loc_of_slot(ss, soff, w.len),
                };
                let src_is_owned_param = matches!(
                    src_loc.base,
                    MemBase::Param(pv)
                        if !param_escaped.contains(&pv)
                            && (param_has_lpad_use.contains(&pv)
                                || lpad_uses[si].iter().any(|lu| lu.off_s == w.off_s))
                );

                // Check every unwind-only `lpad` drop-glue use on `si`:
                // - Offset `>= w_hi` belongs to a disjoint object at a higher offset (safe).
                // - If `lu.off_s != w.off_s` and `lu.bb` is NOT reachable from `w.bb` (e.g. `w` is in `merge` AFTER
                //   `grow`, while `lu` is `grow`'s `lpad` on an earlier object `[sp+0]`), `lu` can never observe `w`.
                // - Otherwise `lu.off_s` MUST equal `w.off_s` (exact object start!), be dominated by `w.bb`, and have
                //   ZERO clobbers of `src_loc` on any path from `w` to the unwind call!
                let mut matching_lpads: Vec<LpadArgUse> = Vec::new();
                let mut lpad_ok = true;
                for &lu in &lpad_uses[si] {
                    if lu.off_s >= w_hi {
                        continue;
                    }
                    if lu.off_s != w.off_s {
                        if lu.bb != w.bb && !block_reaches(f, w.bb, lu.bb) {
                            continue;
                        }
                        lpad_ok = false;
                        break;
                    }
                    if touched_sites.contains(&(lu.bb.0, lu.idx))
                        || w.bb == lu.bb
                        || !dom.dominates(w.bb, lu.bb)
                    {
                        lpad_ok = false;
                        break;
                    }
                    between.fill(false);
                    worklist.clear();
                    for &p in &preds[lu.bb.index()] {
                        if p != w.bb && !between[p.index()] {
                            between[p.index()] = true;
                            worklist.push(p);
                        }
                    }
                    while let Some(cur) = worklist.pop() {
                        for &p in &preds[cur.index()] {
                            if p != w.bb && !between[p.index()] {
                                between[p.index()] = true;
                                worklist.push(p);
                            }
                        }
                    }
                    let tail_clobbers = f.blocks[w.bb.index()].insts[w.idx + 1..]
                        .iter()
                        .any(|inst| inst_may_clobber(inst, src_loc, src_is_owned_param));
                    let head_clobbers = f.blocks[lu.bb.index()].insts[..lu.idx]
                        .iter()
                        .any(|inst| inst_may_clobber(inst, src_loc, src_is_owned_param));
                    let mid_clobbers = (0..nb).any(|bi| {
                        between[bi]
                            && f.blocks[bi]
                                .insts
                                .iter()
                                .any(|inst| inst_may_clobber(inst, src_loc, src_is_owned_param))
                    });
                    if tail_clobbers || head_clobbers || mid_clobbers {
                        lpad_ok = false;
                        break;
                    }
                    matching_lpads.push(lu);
                }
                if !lpad_ok {
                    continue;
                }

                let mut read_plans: Vec<(CopySite, bool)> = Vec::with_capacity(matching_reads.len());
                let mut all_ok = true;
                for r in matching_reads {
                    if touched_sites.contains(&(r.bb.0, r.idx)) {
                        all_ok = false;
                        break;
                    }
                    if w.bb == r.bb {
                        if w.idx >= r.idx {
                            all_ok = false;
                            break;
                        }
                        if f.blocks[w.bb.index()].insts[w.idx + 1..r.idx]
                            .iter()
                            .any(|inst| inst_may_clobber(inst, src_loc, src_is_owned_param))
                        {
                            all_ok = false;
                            break;
                        }
                    } else {
                        if !dom.dominates(w.bb, r.bb) {
                            all_ok = false;
                            break;
                        }
                        between.fill(false);
                        worklist.clear();
                        for &p in &preds[r.bb.index()] {
                            if p != w.bb && !between[p.index()] {
                                between[p.index()] = true;
                                worklist.push(p);
                            }
                        }
                        while let Some(cur) = worklist.pop() {
                            for &p in &preds[cur.index()] {
                                if p != w.bb && !between[p.index()] {
                                    between[p.index()] = true;
                                    worklist.push(p);
                                }
                            }
                        }
                        if between[r.bb.index()] {
                            all_ok = false;
                            break;
                        }
                        let tail_clobbers = f.blocks[w.bb.index()].insts[w.idx + 1..]
                            .iter()
                            .any(|inst| inst_may_clobber(inst, src_loc, src_is_owned_param));
                        let head_clobbers = f.blocks[r.bb.index()].insts[..r.idx]
                            .iter()
                            .any(|inst| inst_may_clobber(inst, src_loc, src_is_owned_param));
                        let mid_clobbers = (0..nb).any(|bi| {
                            between[bi]
                                && f.blocks[bi]
                                    .insts
                                    .iter()
                                    .any(|inst| inst_may_clobber(inst, src_loc, src_is_owned_param))
                        });
                        if tail_clobbers || head_clobbers || mid_clobbers {
                            all_ok = false;
                            break;
                        }
                    }

                    let dst_loc = match r.other {
                        CopyEnd::Ptr(v) => ptrs.loc_of_ptr(v, 0, r.len),
                        CopyEnd::Slot(ds, doff) => ptrs.loc_of_slot(ds, doff, r.len),
                    };
                    let forward_safe = !locs_may_alias(dst_loc, src_loc)
                        || (src_is_owned_param && dst_loc.base != src_loc.base)
                        || (dst_loc.base == src_loc.base
                            && (dst_loc.off <= src_loc.off
                                || dst_loc.off >= src_loc.off.saturating_add(r.len as i64)));
                    if !forward_safe && r.len > 128 {
                        all_ok = false;
                        break;
                    }
                    read_plans.push((r, forward_safe));
                }
                if !all_ok {
                    continue;
                }

                touched_sites.insert((w.bb.0, w.idx));
                delete_sites.insert((w.bb.0, w.idx));
                for (r, forward_safe) in read_plans {
                    touched_sites.insert((r.bb.0, r.idx));
                    rewrite_sites.insert(
                        (r.bb.0, r.idx),
                        RewriteAction { src: w.other, dst: r.other, len: r.len, forward_safe },
                    );
                }
                for lu in matching_lpads {
                    touched_sites.insert((lu.bb.0, lu.idx));
                    lpad_rewrites.entry((lu.bb.0, lu.idx)).or_default().push((lu.arg_idx, w.other));
                }
                elided_slots.push(SlotId(si as u32));
            }
        }

        if elided_slots.is_empty() {
            break;
        }

        // 4. Apply planned deletions, copy rewrites, and unwind-lpad drop-glue argument rewrites.
        for bi in 0..nb {
            let bb_id = bi as u32;
            let blk_touched = (0..f.blocks[bi].insts.len()).any(|idx| {
                delete_sites.contains(&(bb_id, idx))
                    || rewrite_sites.contains_key(&(bb_id, idx))
                    || lpad_rewrites.contains_key(&(bb_id, idx))
            });
            if !blk_touched {
                continue;
            }
            let old = std::mem::take(&mut f.blocks[bi].insts);
            let mut out = Vec::with_capacity(old.len() + 8);
            for (idx, mut inst) in old.into_iter().enumerate() {
                if delete_sites.contains(&(bb_id, idx)) {
                    continue;
                }
                if let Some(arg_rews) = lpad_rewrites.get(&(bb_id, idx))
                    && let Inst::Call(ref mut ci) = inst
                {
                    for &(arg_idx, src_end) in arg_rews {
                        let new_v = match src_end {
                            CopyEnd::Ptr(v) => v,
                            CopyEnd::Slot(ss, soff) => {
                                let sp = f.new_val(Ty::Ptr);
                                f.slots[ss.index()].escaped = true;
                                out.push(Inst::StackAddr { dst: sp, slot: ss, off: soff as i32 });
                                sp
                            }
                        };
                        if let Some(arg) = ci.args.get_mut(arg_idx) {
                            arg.2 = new_v;
                        }
                    }
                    out.push(inst);
                    continue;
                }
                if let Some(act) = rewrite_sites.get(&(bb_id, idx)).copied() {
                    if act.forward_safe {
                        match (act.src, act.dst) {
                            (CopyEnd::Ptr(src), CopyEnd::Ptr(dst)) => {
                                if dst != src {
                                    out.push(Inst::MemCpy { dst, src, len: act.len });
                                }
                            }
                            (CopyEnd::Slot(ss, soff), CopyEnd::Slot(ds, doff)) => {
                                if ds != ss || doff != soff {
                                    out.push(Inst::SlotCopy {
                                        dst_slot: ds,
                                        dst_off: doff,
                                        src_slot: ss,
                                        src_off: soff,
                                        len: act.len,
                                    });
                                }
                            }
                            (CopyEnd::Slot(ss, soff), CopyEnd::Ptr(dst)) => {
                                let sp = f.new_val(Ty::Ptr);
                                f.slots[ss.index()].escaped = true;
                                out.push(Inst::StackAddr { dst: sp, slot: ss, off: soff as i32 });
                                out.push(Inst::MemCpy { dst, src: sp, len: act.len });
                            }
                            (CopyEnd::Ptr(src), CopyEnd::Slot(ds, doff)) => {
                                let dp = f.new_val(Ty::Ptr);
                                f.slots[ds.index()].escaped = true;
                                out.push(Inst::StackAddr { dst: dp, slot: ds, off: doff as i32 });
                                out.push(Inst::MemCpy { dst: dp, src, len: act.len });
                            }
                        }
                    } else {
                        // Overlap-safe load-all-then-store-all (`len <= 128`): 100% sound even when `src < dst < src + len`!
                        let src_ptr = match act.src {
                            CopyEnd::Ptr(v) => v,
                            CopyEnd::Slot(ss, soff) => {
                                let sp = f.new_val(Ty::Ptr);
                                f.slots[ss.index()].escaped = true;
                                out.push(Inst::StackAddr { dst: sp, slot: ss, off: soff as i32 });
                                sp
                            }
                        };
                        let dst_ptr = match act.dst {
                            CopyEnd::Ptr(v) => v,
                            CopyEnd::Slot(ds, doff) => {
                                let dp = f.new_val(Ty::Ptr);
                                f.slots[ds.index()].escaped = true;
                                out.push(Inst::StackAddr { dst: dp, slot: ds, off: doff as i32 });
                                dp
                            }
                        };
                        if dst_ptr != src_ptr {
                            let n = act.len;
                            if n >= 16 {
                                let mut chunks: Vec<(i32, Val)> = Vec::with_capacity(8);
                                let mut off = 0u32;
                                while off + 16 <= n {
                                    let v = f.new_val(Ty::V128);
                                    out.push(Inst::VecLoad { dst: v, ptr: src_ptr, off: off as i32 });
                                    chunks.push((off as i32, v));
                                    off += 16;
                                }
                                if off < n {
                                    let tail = (n - 16) as i32;
                                    let v = f.new_val(Ty::V128);
                                    out.push(Inst::VecLoad { dst: v, ptr: src_ptr, off: tail });
                                    chunks.push((tail, v));
                                }
                                for (o, v) in chunks {
                                    out.push(Inst::VecStore { ptr: dst_ptr, off: o, val: v });
                                }
                            } else {
                                let mut chunks: Vec<(i32, Ty, Val)> = Vec::with_capacity(4);
                                let mut off = 0u32;
                                for &(sz, ty) in &[(8u32, Ty::I64), (4, Ty::I32), (2, Ty::I16), (1, Ty::I8)] {
                                    if off + sz <= n {
                                        let v = f.new_val(ty);
                                        out.push(Inst::Load { dst: v, ty, ptr: src_ptr, off: off as i32 });
                                        chunks.push((off as i32, ty, v));
                                        off += sz;
                                    }
                                }
                                for (o, ty, v) in chunks {
                                    out.push(Inst::Store { ty, ptr: dst_ptr, off: o, val: v });
                                }
                            }
                        }
                    }
                    continue;
                }
                out.push(inst);
            }
            f.blocks[bi].insts = out;
        }

        // 5. DCE now-unused `StackAddr(s)` + pure address chains for elided slots, then mark unused elided slots dead!
        let mut is_elided = vec![false; ns];
        for &s in &elided_slots {
            is_elided[s.index()] = true;
        }
        let mut use_cnt = vec![0u32; f.val_ty.len()];
        for b in &f.blocks {
            for phi in &b.phis {
                for &(_, v) in &phi.args {
                    if v.is_valid() {
                        use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1);
                    }
                }
            }
            for inst in &b.insts {
                inst.for_each_use(|v| {
                    if v.is_valid() {
                        use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1);
                    }
                });
            }
            b.term.for_each_use(|v| {
                if v.is_valid() {
                    use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1);
                }
            });
        }
        for _dce_pass in 0..3 {
            let mut removed_any = false;
            for &bb in dom.rpo.iter().rev() {
                let blk = &mut f.blocks[bb.index()];
                let mut dead_inst = vec![false; blk.insts.len()];
                for ii in (0..blk.insts.len()).rev() {
                    let inst = &blk.insts[ii];
                    let is_pure_addr = matches!(
                        inst,
                        Inst::StackAddr { .. }
                            | Inst::Copy { .. }
                            | Inst::Bitcast { .. }
                            | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, .. }
                    );
                    if !is_pure_addr {
                        continue;
                    }
                    let Some(dst) = inst.dst() else { continue };
                    if use_cnt[dst.index()] != 0 {
                        continue;
                    }
                    let from_elided = dst.index() < slot_ptr.len()
                        && matches!(slot_ptr[dst.index()], Some((s, _)) if is_elided[s.index()]);
                    if from_elided {
                        dead_inst[ii] = true;
                        removed_any = true;
                        inst.for_each_use(|v| {
                            if v.is_valid() {
                                use_cnt[v.index()] = use_cnt[v.index()].saturating_sub(1);
                            }
                        });
                    }
                }
                if dead_inst.iter().any(|&d| d) {
                    let mut idx = 0;
                    blk.insts.retain(|_| {
                        let keep = !dead_inst[idx];
                        idx += 1;
                        keep
                    });
                }
            }
            if !removed_any {
                break;
            }
        }

        let mut still_used = vec![false; ns];
        let mut still_has_addr = vec![false; ns];
        for b in &f.blocks {
            for inst in &b.insts {
                match *inst {
                    Inst::StackAddr { slot, .. } => {
                        still_used[slot.index()] = true;
                        still_has_addr[slot.index()] = true;
                    }
                    Inst::SlotLoad { slot, .. } | Inst::SlotStore { slot, .. } => {
                        still_used[slot.index()] = true;
                    }
                    Inst::SlotCopy { dst_slot, src_slot, .. } => {
                        still_used[dst_slot.index()] = true;
                        still_used[src_slot.index()] = true;
                    }
                    _ => {}
                }
            }
        }
        for &s in &elided_slots {
            if !still_has_addr[s.index()] {
                f.slots[s.index()].escaped = false;
            }
            if !still_used[s.index()] {
                f.slots[s.index()].dead = true;
            }
        }

        any_changed = true;
    }

    *cfg_cache = Some((dom, preds));
    any_changed
}

/// Splits `header SlotStore(s, ...) + bulk MemCpy/SlotCopy(s + off, src, len)` -> `1..=2` super-range reads
/// (`MemCpy`/`SlotCopy` reading `[r_lo, r_hi)` from `s`, e.g. `Steal::new(mir)` / `Option::Some(Big)` / `Result::Ok(Big)`),
/// eliminating the intermediate `288 B` stack bounce on `alloc_steal_mir`!
#[cfg(test)]
fn split_header_and_bulk_copy(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> bool {
    let mut cfg_cache = None;
    split_header_and_bulk_copy_cached(f, attrs, &mut cfg_cache)
}

fn split_header_and_bulk_copy_cached(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> bool {
    crate::check::pass(f, "mem_opt.split_copy", |f| {
        split_header_and_bulk_copy_pass(f, attrs, cfg_cache)
    })
}

fn split_header_and_bulk_copy_pass(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> bool {
    if f.slots.is_empty() {
        return false;
    }
    let has_bulk = f.blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|i| matches!(i, Inst::MemCpy { len, .. } | Inst::SlotCopy { len, .. } if *len >= 64))
    });
    if !has_bulk {
        return false;
    }

    #[derive(Clone, Copy)]
    enum HEnd {
        Ptr(Val),
        Slot(SlotId, u32),
    }

    #[inline]
    fn ov(a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32) -> bool {
        a_lo < b_hi && b_lo < a_hi
    }

    let (dom, preds) = take_cfg_cache(f, cfg_cache);
    if dom.rpo.is_empty() {
        *cfg_cache = Some((dom, preds));
        return false;
    }
    let nb = f.blocks.len();
    let ns = f.slots.len();
    let mut any_changed = false;

    for _iter in 0..4 {
        let ptrs = PtrTable::build_with_rpo(f, &dom.rpo);
        let slot_min_cap = compute_slot_min_cap_off_with_preds(f, &ptrs, attrs, Some(&preds));

        let (slot_ptr, _) = trace_slot_ptrs(f, &dom.rpo);

        let mut bad_slot = vec![false; ns];
        let mut bulk_writes: Vec<Vec<(BlockId, usize, u32, u32, HEnd)>> = vec![Vec::new(); ns];
        let mut bulk_reads: Vec<Vec<(BlockId, usize, u32, u32, HEnd)>> = vec![Vec::new(); ns];
        let mut hdr_stores: Vec<Vec<(BlockId, usize, u32, Ty, Val)>> = vec![Vec::new(); ns];
        let mut scalar_loads: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ns];

        for (bi, blk) in f.blocks.iter().enumerate() {
            let bb = BlockId(bi as u32);
            for phi in &blk.phis {
                for &(_, v) in &phi.args {
                    if let Some((s, _)) = slot_ptr[v.index()] {
                        bad_slot[s.index()] = true;
                    }
                }
            }
            blk.term.for_each_use(|v| {
                if let Some((s, _)) = slot_ptr[v.index()] {
                    bad_slot[s.index()] = true;
                }
            });
            for (idx, inst) in blk.insts.iter().enumerate() {
                match *inst {
                    Inst::StackAddr { .. }
                    | Inst::Copy { .. }
                    | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, .. } => {}
                    Inst::Bitcast { dst_ty, src, .. }
                        if matches!(dst_ty, Ty::Ptr | Ty::I64)
                            && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) => {}
                    Inst::MemCpy { dst, src, len } => {
                        let dsp = slot_ptr[dst.index()];
                        let ssp = slot_ptr[src.index()];
                        if let (Some((ds, _)), Some((ss, _))) = (dsp, ssp)
                            && ds == ss
                        {
                            bad_slot[ds.index()] = true;
                            continue;
                        }
                        if let Some((ds, doff)) = dsp {
                            if doff < 0 || (doff as u64).saturating_add(len as u64) > f.slots[ds.index()].size as u64 {
                                bad_slot[ds.index()] = true;
                            } else {
                                bulk_writes[ds.index()].push((bb, idx, doff as u32, len, HEnd::Ptr(src)));
                            }
                        }
                        if let Some((ss, soff)) = ssp {
                            if soff < 0 || (soff as u64).saturating_add(len as u64) > f.slots[ss.index()].size as u64 {
                                bad_slot[ss.index()] = true;
                            } else {
                                bulk_reads[ss.index()].push((bb, idx, soff as u32, len, HEnd::Ptr(dst)));
                            }
                        }
                    }
                    Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                        if dst_slot == src_slot {
                            bad_slot[dst_slot.index()] = true;
                        } else {
                            bulk_writes[dst_slot.index()].push((bb, idx, dst_off, len, HEnd::Slot(src_slot, src_off)));
                            bulk_reads[src_slot.index()].push((bb, idx, src_off, len, HEnd::Slot(dst_slot, dst_off)));
                        }
                    }
                    Inst::SlotStore { ty, slot, off, val } => {
                        hdr_stores[slot.index()].push((bb, idx, off, ty, val));
                        if let Some((s, _)) = slot_ptr[val.index()] {
                            bad_slot[s.index()] = true;
                        }
                    }
                    Inst::SlotLoad { ty, slot, off, .. } => {
                        scalar_loads[slot.index()].push((off, off.saturating_add(ty.bytes())));
                    }
                    Inst::Store { ty, ptr, off, val } => {
                        if let Some((s, bo)) = slot_ptr[ptr.index()] {
                            let eff = bo.saturating_add(off as i64);
                            if eff >= 0 && (eff as u64).saturating_add(ty.bytes() as u64) <= f.slots[s.index()].size as u64 {
                                hdr_stores[s.index()].push((bb, idx, eff as u32, ty, val));
                            } else {
                                bad_slot[s.index()] = true;
                            }
                        }
                        if let Some((s, _)) = slot_ptr[val.index()] {
                            bad_slot[s.index()] = true;
                        }
                    }
                    Inst::Load { ty, ptr, off, .. } => {
                        if let Some((s, bo)) = slot_ptr[ptr.index()] {
                            let eff = bo.saturating_add(off as i64);
                            if eff >= 0 && (eff as u64).saturating_add(ty.bytes() as u64) <= f.slots[s.index()].size as u64 {
                                let lo = eff as u32;
                                scalar_loads[s.index()].push((lo, lo.saturating_add(ty.bytes())));
                            } else {
                                bad_slot[s.index()] = true;
                            }
                        }
                    }
                    _ => {
                        inst.for_each_use(|v| {
                            if let Some((s, _)) = slot_ptr[v.index()] {
                                bad_slot[s.index()] = true;
                            }
                        });
                    }
                }
            }
        }

        let na_info = NoaliasParamInfo::build(f, &dom.rpo, attrs);
        let inst_clobbers = |inst: &Inst, src_loc: MemLoc| -> bool {
            if ptrs.is_readonly_loc(f, src_loc) {
                return false;
            }
            match *inst {
                Inst::Store { ty, ptr, off, .. } => {
                    na_info.may_alias_loc(f, ptrs.loc_of_ptr(ptr, off, ty.bytes()), src_loc, &slot_min_cap)
                }
                Inst::VecStore { ptr, off, .. } => {
                    na_info.may_alias_loc(f, ptrs.loc_of_ptr(ptr, off, 16), src_loc, &slot_min_cap)
                }
                Inst::SlotStore { ty, slot, off, .. } => {
                    na_info.may_alias_loc(f, ptrs.loc_of_slot(slot, off, ty.bytes()), src_loc, &slot_min_cap)
                }
                Inst::SlotCopy { dst_slot, dst_off, len, .. } => {
                    na_info.may_alias_loc(f, ptrs.loc_of_slot(dst_slot, dst_off, len), src_loc, &slot_min_cap)
                }
                Inst::MemCpy { dst, len, .. } => {
                    na_info.may_alias_loc(f, ptrs.loc_of_ptr(dst, 0, len), src_loc, &slot_min_cap)
                }
                Inst::Call(ref ci) => {
                    if !call_may_write_mem(ci, attrs) {
                        false
                    } else if let MemBase::Param(p) = src_loc.base
                        && f.param_noalias.contains(p)
                        && !na_info.call_may_write_param(ci, p, attrs)
                    {
                        false
                    } else if let MemBase::Slot(s) = src_loc.base
                        && is_loc_uncaptured(f, src_loc, &slot_min_cap)
                    {
                        call_may_mutate_uncaptured_range(ci, s, src_loc.off, src_loc.size, &ptrs, attrs)
                    } else {
                        true
                    }
                }
                _ => inst.may_write_mem(),
            }
        };

        let end_slot = |end: HEnd| -> Option<SlotId> {
            match end {
                HEnd::Slot(s, _) => Some(s),
                HEnd::Ptr(v) => slot_ptr[v.index()].map(|(s, _)| s),
            }
        };

        let mut touched_sites: FxSet<(u32, usize)> = FxSet::default();
        let mut touched_slots = vec![false; ns];
        let mut delete_sites: FxSet<(u32, usize)> = FxSet::default();
        let mut replace_reads: FxMap<(u32, usize), (HEnd, u32, u32, HEnd, Vec<(u32, Ty, Val)>)> = FxMap::default();
        let mut elided_slots: Vec<SlotId> = Vec::new();
        let mut between = vec![false; nb];
        let mut wl: Vec<BlockId> = Vec::new();

        for si in 0..ns {
            if f.slots[si].dead || bad_slot[si] || touched_slots[si] || bulk_writes[si].len() != 1 || bulk_reads[si].is_empty() {
                continue;
            }
            let (w_bb, w_idx, w_lo, w_len, src_end) = bulk_writes[si][0];
            if w_len < 64 || touched_sites.contains(&(w_bb.0, w_idx)) {
                continue;
            }
            if let Some(ss) = end_slot(src_end)
                && touched_slots[ss.index()]
            {
                continue;
            }
            let w_hi = w_lo.saturating_add(w_len);

            // All overlapping reads must have the EXACT same super-range `[r_lo, r_hi)` strictly larger by `<= 32 B`.
            let mut reads_hit: Vec<(BlockId, usize, u32, u32, HEnd)> = Vec::new();
            let mut r_range: Option<(u32, u32)> = None;
            let mut ok = true;
            for &r in &bulk_reads[si] {
                let r_lo = r.2;
                let r_hi = r.2.saturating_add(r.3);
                if !ov(w_lo, w_hi, r_lo, r_hi) {
                    continue;
                }
                if r_lo > w_lo || w_hi > r_hi || r.3 <= w_len || r.3 - w_len > 32 {
                    ok = false;
                    break;
                }
                match r_range {
                    None => r_range = Some((r_lo, r_hi)),
                    Some(rr) if rr == (r_lo, r_hi) => {}
                    Some(_) => {
                        ok = false;
                        break;
                    }
                }
                reads_hit.push(r);
            }
            let Some((r_lo, r_hi)) = r_range else { continue };
            if !ok || reads_hit.is_empty() || reads_hit.len() > 2 {
                continue;
            }
            // Reject if any other bulk read (e.g. reading only the header bytes) overlaps `[r_lo, r_hi)`.
            if bulk_reads[si].iter().any(|r| {
                ov(r_lo, r_hi, r.2, r.2.saturating_add(r.3))
                    && !reads_hit.iter().any(|h| h.0 == r.0 && h.1 == r.1)
            }) {
                continue;
            }
            if scalar_loads[si].iter().any(|&(lo, hi)| ov(r_lo, r_hi, lo, hi)) {
                continue;
            }

            // Gather all `hdr_stores` overlapping `[r_lo, r_hi)`: must all be in `w_bb`, untouched, disjoint from
            // `[w_lo, w_hi)`, pairwise disjoint, and inside `[r_lo, r_hi)`.
            let mut h_list: Vec<(usize, u32, Ty, Val)> = Vec::new();
            for &(sb, sidx, soff, sty, sval) in &hdr_stores[si] {
                let shi = soff.saturating_add(sty.bytes());
                if !ov(r_lo, r_hi, soff, shi) {
                    continue;
                }
                if sb != w_bb
                    || touched_sites.contains(&(sb.0, sidx))
                    || soff < r_lo
                    || shi > r_hi
                    || ov(w_lo, w_hi, soff, shi)
                {
                    ok = false;
                    break;
                }
                if h_list.iter().any(|&(_, o2, t2, _)| ov(soff, shi, o2, o2.saturating_add(t2.bytes()))) {
                    ok = false;
                    break;
                }
                h_list.push((sidx, soff, sty, sval));
            }
            if !ok || h_list.is_empty() || h_list.len() > 4 {
                continue;
            }
            let max_w_idx = h_list.iter().map(|&(i, _, _, _)| i).fold(w_idx, usize::max);

            let src_loc = match src_end {
                HEnd::Ptr(v) => ptrs.loc_of_ptr(v, 0, w_len),
                HEnd::Slot(ss, soff) => ptrs.loc_of_slot(ss, soff, w_len),
            };
            // Check every read: untouched, destination slot untouched, dominated by `w_bb`, after `max_w_idx` if
            // same block, zero clobbers on `src_loc`, and non-aliasing `dst_loc` with `src_loc`.
            for &(r_bb, r_idx, _, r_len, dst_end) in &reads_hit {
                if touched_sites.contains(&(r_bb.0, r_idx))
                    || end_slot(dst_end).is_some_and(|ds| touched_slots[ds.index()])
                {
                    ok = false;
                    break;
                }
                let dst_loc = match dst_end {
                    HEnd::Ptr(v) => ptrs.loc_of_ptr(v, 0, r_len),
                    HEnd::Slot(ds, doff) => ptrs.loc_of_slot(ds, doff, r_len),
                };
                if may_alias_with_cap(f, dst_loc, src_loc, &slot_min_cap) {
                    ok = false;
                    break;
                }
                if r_bb == w_bb {
                    if r_idx <= max_w_idx
                        || f.blocks[w_bb.index()].insts[w_idx + 1..r_idx]
                            .iter()
                            .enumerate()
                            .any(|(off_i, inst)| {
                                let ii = w_idx + 1 + off_i;
                                !h_list.iter().any(|&(hi, _, _, _)| hi == ii) && inst_clobbers(inst, src_loc)
                            })
                    {
                        ok = false;
                        break;
                    }
                } else {
                    if !dom.dominates(w_bb, r_bb) {
                        ok = false;
                        break;
                    }
                    between.fill(false);
                    wl.clear();
                    for &p in &preds[r_bb.index()] {
                        if p != w_bb && !between[p.index()] {
                            between[p.index()] = true;
                            wl.push(p);
                        }
                    }
                    while let Some(cur) = wl.pop() {
                        for &p in &preds[cur.index()] {
                            if p != w_bb && !between[p.index()] {
                                between[p.index()] = true;
                                wl.push(p);
                            }
                        }
                    }
                    if between[r_bb.index()] {
                        ok = false;
                        break;
                    }
                    let tail_clob = f.blocks[w_bb.index()].insts[w_idx + 1..]
                        .iter()
                        .enumerate()
                        .any(|(off_i, inst)| {
                            let ii = w_idx + 1 + off_i;
                            !h_list.iter().any(|&(hi, _, _, _)| hi == ii) && inst_clobbers(inst, src_loc)
                        });
                    let head_clob = f.blocks[r_bb.index()].insts[..r_idx].iter().any(|inst| inst_clobbers(inst, src_loc));
                    let mid_clob =
                        (0..nb).any(|bi| between[bi] && f.blocks[bi].insts.iter().any(|inst| inst_clobbers(inst, src_loc)));
                    if tail_clob || head_clob || mid_clob {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }

            touched_slots[si] = true;
            if let Some(ss) = end_slot(src_end) {
                touched_slots[ss.index()] = true;
            }
            touched_sites.insert((w_bb.0, w_idx));
            delete_sites.insert((w_bb.0, w_idx));
            for &(sidx, _, _, _) in &h_list {
                touched_sites.insert((w_bb.0, sidx));
                delete_sites.insert((w_bb.0, sidx));
            }
            let rel_hdrs: Vec<(u32, Ty, Val)> = h_list.iter().map(|&(_, soff, sty, sval)| (soff - r_lo, sty, sval)).collect();
            let rel_bulk_off = w_lo - r_lo;
            for &(r_bb, r_idx, _, _, dst_end) in &reads_hit {
                touched_sites.insert((r_bb.0, r_idx));
                if let Some(ds) = end_slot(dst_end) {
                    touched_slots[ds.index()] = true;
                }
                replace_reads.insert((r_bb.0, r_idx), (dst_end, rel_bulk_off, w_len, src_end, rel_hdrs.clone()));
            }
            elided_slots.push(SlotId(si as u32));
        }

        if elided_slots.is_empty() {
            break;
        }

        for bi in 0..nb {
            let bb_id = bi as u32;
            let touched = (0..f.blocks[bi].insts.len())
                .any(|idx| delete_sites.contains(&(bb_id, idx)) || replace_reads.contains_key(&(bb_id, idx)));
            if !touched {
                continue;
            }
            let old = std::mem::take(&mut f.blocks[bi].insts);
            let mut out = Vec::with_capacity(old.len() + 8);
            for (idx, inst) in old.into_iter().enumerate() {
                if delete_sites.contains(&(bb_id, idx)) {
                    continue;
                }
                if let Some((dst_end, rel_bulk_off, w_len, src_end, rel_hdrs)) = replace_reads.remove(&(bb_id, idx)) {
                    match dst_end {
                        HEnd::Slot(ds, doff) => {
                            for (hoff, hty, hval) in rel_hdrs {
                                out.push(Inst::SlotStore { ty: hty, slot: ds, off: doff + hoff, val: hval });
                            }
                            match src_end {
                                HEnd::Slot(ss, soff) => {
                                    out.push(Inst::SlotCopy {
                                        dst_slot: ds,
                                        dst_off: doff + rel_bulk_off,
                                        src_slot: ss,
                                        src_off: soff,
                                        len: w_len,
                                    });
                                }
                                HEnd::Ptr(sp) => {
                                    let dp = f.new_val(Ty::Ptr);
                                    f.slots[ds.index()].escaped = true;
                                    out.push(Inst::StackAddr { dst: dp, slot: ds, off: (doff + rel_bulk_off) as i32 });
                                    out.push(Inst::MemCpy { dst: dp, src: sp, len: w_len });
                                }
                            }
                        }
                        HEnd::Ptr(dp) => {
                            for (hoff, hty, hval) in rel_hdrs {
                                out.push(Inst::Store { ty: hty, ptr: dp, off: hoff as i32, val: hval });
                            }
                            let dst_bulk = if rel_bulk_off == 0 {
                                dp
                            } else {
                                let v = f.new_val(Ty::Ptr);
                                out.push(Inst::IntBinImm {
                                    dst: v,
                                    ty: Ty::Ptr,
                                    op: IntBinOp::Add,
                                    lhs: dp,
                                    imm: rel_bulk_off as u64,
                                });
                                v
                            };
                            let src_bulk = match src_end {
                                HEnd::Ptr(sp) => sp,
                                HEnd::Slot(ss, soff) => {
                                    let v = f.new_val(Ty::Ptr);
                                    f.slots[ss.index()].escaped = true;
                                    out.push(Inst::StackAddr { dst: v, slot: ss, off: soff as i32 });
                                    v
                                }
                            };
                            out.push(Inst::MemCpy { dst: dst_bulk, src: src_bulk, len: w_len });
                        }
                    }
                    continue;
                }
                out.push(inst);
            }
            f.blocks[bi].insts = out;
        }

        // DCE now-unused `StackAddr(s)` + pure address chains for elided slots and mark completely unused slots dead!
        let mut is_elided = vec![false; ns];
        for &s in &elided_slots {
            is_elided[s.index()] = true;
        }
        let mut use_cnt = vec![0u32; f.val_ty.len()];
        for b in &f.blocks {
            for phi in &b.phis {
                for &(_, v) in &phi.args {
                    if v.is_valid() {
                        use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1);
                    }
                }
            }
            for inst in &b.insts {
                inst.for_each_use(|v| {
                    if v.is_valid() {
                        use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1);
                    }
                });
            }
            b.term.for_each_use(|v| {
                if v.is_valid() {
                    use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1);
                }
            });
        }
        for _ in 0..3 {
            let mut removed_any = false;
            for &bb in dom.rpo.iter().rev() {
                let blk = &mut f.blocks[bb.index()];
                let mut dead_inst = vec![false; blk.insts.len()];
                for ii in (0..blk.insts.len()).rev() {
                    let inst = &blk.insts[ii];
                    let is_pure_addr = matches!(
                        inst,
                        Inst::StackAddr { .. }
                            | Inst::Copy { .. }
                            | Inst::Bitcast { .. }
                            | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, .. }
                    );
                    if !is_pure_addr {
                        continue;
                    }
                    let Some(dst) = inst.dst() else { continue };
                    if use_cnt[dst.index()] != 0 {
                        continue;
                    }
                    if dst.index() < slot_ptr.len() && matches!(slot_ptr[dst.index()], Some((s, _)) if is_elided[s.index()]) {
                        dead_inst[ii] = true;
                        removed_any = true;
                        inst.for_each_use(|v| {
                            if v.is_valid() {
                                use_cnt[v.index()] = use_cnt[v.index()].saturating_sub(1);
                            }
                        });
                    }
                }
                if dead_inst.iter().any(|&d| d) {
                    let mut idx = 0;
                    blk.insts.retain(|_| {
                        let keep = !dead_inst[idx];
                        idx += 1;
                        keep
                    });
                }
            }
            if !removed_any {
                break;
            }
        }
        let mut still_used = vec![false; ns];
        let mut still_has_addr = vec![false; ns];
        for b in &f.blocks {
            for inst in &b.insts {
                match *inst {
                    Inst::StackAddr { slot, .. } => {
                        still_used[slot.index()] = true;
                        still_has_addr[slot.index()] = true;
                    }
                    Inst::SlotLoad { slot, .. } | Inst::SlotStore { slot, .. } => {
                        still_used[slot.index()] = true;
                    }
                    Inst::SlotCopy { dst_slot, src_slot, .. } => {
                        still_used[dst_slot.index()] = true;
                        still_used[src_slot.index()] = true;
                    }
                    _ => {}
                }
            }
        }
        for &s in &elided_slots {
            if !still_has_addr[s.index()] {
                f.slots[s.index()].escaped = false;
            }
            if !still_used[s.index()] {
                f.slots[s.index()].dead = true;
            }
        }

        any_changed = true;
    }

    *cfg_cache = Some((dom, preds));
    any_changed
}

/// Cold-Edge Copy Sinking for Arena/Bump Allocators (`hir::Arena::alloc<Expr>` 64B, `middle::Arena::alloc<TypeckResults>` 896B):
///
/// Transforms the classic diamond pattern:
/// ```text
/// w_bb:  MemCpy(&s, src, N);  if need_grow { goto slow_bb } else { goto r_bb }
/// slow_bb: ptr_slow = grow(self); goto r_bb          // cold slow path (may have unwind lpad drop(&s))
/// r_bb:  ptr = phi(w_bb: ptr_fast, slow_bb: ptr_slow); MemCpy(ptr, &s, N); ret ptr
/// ```
/// into a **zero-bounce hot path** (`w_bb -> fast_bb`: direct `src -> ptr_fast` with 0 writes/reads to `&s`!)
/// while sinking `MemCpy(&s, src, N)` into `slow_bb` before `grow()` (100% sound even under arbitrary raw-pointer
/// aliasing and unwind drop-glue!).
#[cfg(test)]
fn sink_hot_copy_to_cold_branch(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> bool {
    let mut cfg_cache = None;
    sink_hot_copy_to_cold_branch_cached(f, attrs, &mut cfg_cache)
}

fn sink_hot_copy_to_cold_branch_cached(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> bool {
    crate::check::pass(f, "mem_opt.sink_copy", |f| {
        sink_hot_copy_to_cold_branch_pass(f, attrs, cfg_cache)
    })
}

fn sink_hot_copy_to_cold_branch_pass(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> bool {
    let mut any = false;
    for _ in 0..4 {
        if !sink_hot_copy_to_cold_branch_once(f, attrs, cfg_cache) {
            break;
        }
        *cfg_cache = None;
        any = true;
    }
    any
}

fn sink_hot_copy_to_cold_branch_once(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> bool {
    if f.slots.is_empty() || f.blocks.len() < 3 {
        return false;
    }
    let has_memcpy = f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::MemCpy { len, .. } if *len >= 32)));
    if !has_memcpy {
        return false;
    }

    let (dom, preds) = take_cfg_cache(f, cfg_cache);
    if dom.rpo.is_empty() {
        *cfg_cache = Some((dom, preds));
        return false;
    }
    let unwind_only = compute_unwind_only_blocks_with_preds(f, &preds);
    let ptrs = PtrTable::build_with_rpo(f, &dom.rpo);
    let slot_min_cap = compute_slot_min_cap_off_with_preds(f, &ptrs, attrs, Some(&preds));
    let ns = f.slots.len();

    // Track `Param` pointers that never escape into memory or normal-path calls (only read via `Load`/`MemCpy`),
    // so an owned by-value indirect argument (`mir: Body` in `alloc_steal_mir`) is provably disjoint from
    // arena header stores reached through `MemBase::Ptr(_)` (e.g. `tcx.arena.mir`)!
    let mut param_escaped: FxSet<Val> = FxSet::default();
    for (bi, blk) in f.blocks.iter().enumerate() {
        if unwind_only[bi] {
            continue;
        }
        let mut mark_p = |v: Val| {
            if v.is_valid()
                && let MemBase::Param(pv) = ptrs.loc_of_ptr(v, 0, 1).base
            {
                param_escaped.insert(pv);
            }
        };
        for phi in &blk.phis {
            for &(_, v) in &phi.args {
                mark_p(v);
            }
        }
        for inst in &blk.insts {
            match *inst {
                Inst::Param { .. }
                | Inst::Copy { .. }
                | Inst::Bitcast { .. }
                | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, .. }
                | Inst::Load { .. }
                | Inst::VecLoad { .. }
                | Inst::ICmp { .. }
                | Inst::ICmpImm { .. } => {}
                Inst::MemCpy { dst, .. } => mark_p(dst),
                Inst::Store { ptr, val, .. } | Inst::VecStore { ptr, val, .. } => {
                    mark_p(ptr);
                    mark_p(val);
                }
                Inst::SlotStore { val, .. } => mark_p(val),
                _ => inst.for_each_use(&mut mark_p),
            }
        }
        match &blk.term {
            Terminator::Jump(_)
            | Terminator::BrIf { .. }
            | Terminator::BrICmp { .. }
            | Terminator::BrICmpImm { .. }
            | Terminator::Trap
            | Terminator::Unreachable => {}
            _ => blk.term.for_each_use(&mut mark_p),
        }
    }

    #[derive(Clone, Copy)]
    enum SinkSrc {
        Ptr(Val),
        Slot(SlotId, u32),
    }

    let (slot_ptr, _) = trace_slot_ptrs(f, &dom.rpo);

    // 2. Collect per-slot MemCpy/SlotCopy writes & MemCpy reads, header stores, scalar accesses, normal escapes, and unwind-only lpad uses.
    let mut writes: Vec<Vec<(BlockId, usize, u32, u32, SinkSrc)>> = vec![Vec::new(); ns];
    let mut reads: Vec<Vec<(BlockId, usize, u32, u32, Val)>> = vec![Vec::new(); ns];
    let mut hdr_stores: Vec<Vec<(BlockId, usize, u32, Ty, Val)>> = vec![Vec::new(); ns];
    let mut bad_slot = vec![false; ns];
    let mut scalar_ranges: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ns];
    let mut has_lpad_use = vec![false; ns];

    for (bi, blk) in f.blocks.iter().enumerate() {
        let bb = BlockId(bi as u32);
        let is_uw = unwind_only[bi];
        for phi in &blk.phis {
            for &(_, v) in &phi.args {
                if let Some((s, _)) = slot_ptr[v.index()] {
                    bad_slot[s.index()] = true;
                }
            }
        }
        blk.term.for_each_use(|v| {
            if let Some((s, _)) = slot_ptr[v.index()] {
                bad_slot[s.index()] = true;
            }
        });
        for (idx, inst) in blk.insts.iter().enumerate() {
            match *inst {
                Inst::StackAddr { .. }
                | Inst::Copy { .. }
                | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, .. } => {}
                Inst::Bitcast { dst_ty, src, .. }
                    if matches!(dst_ty, Ty::Ptr | Ty::I64)
                        && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) => {}
                Inst::MemCpy { dst, src, len } => {
                    let dsp = slot_ptr[dst.index()];
                    let ssp = slot_ptr[src.index()];
                    if let (Some((ds, _)), Some((ss, _))) = (dsp, ssp)
                        && ds == ss
                    {
                        bad_slot[ds.index()] = true;
                        continue;
                    }
                    if let Some((ds, doff)) = dsp {
                        if doff < 0 || (doff as u64).saturating_add(len as u64) > f.slots[ds.index()].size as u64 {
                            bad_slot[ds.index()] = true;
                        } else {
                            writes[ds.index()].push((bb, idx, doff as u32, len, SinkSrc::Ptr(src)));
                        }
                    }
                    if let Some((ss, soff)) = ssp {
                        if soff < 0 || (soff as u64).saturating_add(len as u64) > f.slots[ss.index()].size as u64 {
                            bad_slot[ss.index()] = true;
                        } else {
                            reads[ss.index()].push((bb, idx, soff as u32, len, dst));
                        }
                    }
                }
                Inst::SlotLoad { ty, slot, off, .. } => {
                    scalar_ranges[slot.index()].push((off, off.saturating_add(ty.bytes())));
                }
                Inst::SlotStore { ty, slot, off, val } => {
                    hdr_stores[slot.index()].push((bb, idx, off, ty, val));
                    if let Some((s, _)) = slot_ptr[val.index()] {
                        bad_slot[s.index()] = true;
                    }
                }
                Inst::Load { ty, ptr, off, .. } => {
                    if let Some((s, bo)) = slot_ptr[ptr.index()] {
                        let eff = bo.saturating_add(off as i64);
                        if eff >= 0 && (eff as u64).saturating_add(ty.bytes() as u64) <= f.slots[s.index()].size as u64 {
                            let lo = eff as u32;
                            scalar_ranges[s.index()].push((lo, lo.saturating_add(ty.bytes())));
                        } else {
                            bad_slot[s.index()] = true;
                        }
                    }
                }
                Inst::VecLoad { ptr, off, .. } => {
                    if let Some((s, bo)) = slot_ptr[ptr.index()] {
                        let eff = bo.saturating_add(off as i64);
                        if eff >= 0 && (eff as u64).saturating_add(16) <= f.slots[s.index()].size as u64 {
                            let lo = eff as u32;
                            scalar_ranges[s.index()].push((lo, lo.saturating_add(16)));
                        } else {
                            bad_slot[s.index()] = true;
                        }
                    }
                }
                Inst::Store { ty, ptr, off, val } => {
                    if let Some((s, bo)) = slot_ptr[ptr.index()] {
                        let eff = bo.saturating_add(off as i64);
                        if eff >= 0 && (eff as u64).saturating_add(ty.bytes() as u64) <= f.slots[s.index()].size as u64 {
                            hdr_stores[s.index()].push((bb, idx, eff as u32, ty, val));
                        } else {
                            bad_slot[s.index()] = true;
                        }
                    }
                    if let Some((s, _)) = slot_ptr[val.index()] {
                        bad_slot[s.index()] = true;
                    }
                }
                Inst::VecStore { ptr, off, val } => {
                    if let Some((s, bo)) = slot_ptr[ptr.index()] {
                        let eff = bo.saturating_add(off as i64);
                        if eff >= 0 && (eff as u64).saturating_add(16) <= f.slots[s.index()].size as u64 {
                            let lo = eff as u32;
                            scalar_ranges[s.index()].push((lo, lo.saturating_add(16)));
                        } else {
                            bad_slot[s.index()] = true;
                        }
                    }
                    if let Some((s, _)) = slot_ptr[val.index()] {
                        bad_slot[s.index()] = true;
                    }
                }
                Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                    if dst_slot != src_slot && len >= 32 {
                        writes[dst_slot.index()].push((bb, idx, dst_off, len, SinkSrc::Slot(src_slot, src_off)));
                        scalar_ranges[src_slot.index()].push((src_off, src_off.saturating_add(len)));
                    } else {
                        scalar_ranges[dst_slot.index()].push((dst_off, dst_off.saturating_add(len)));
                        scalar_ranges[src_slot.index()].push((src_off, src_off.saturating_add(len)));
                    }
                }
                Inst::Call(ref ci) if is_uw => {
                    for &(_, _, v) in &ci.args {
                        if let Some((s, _)) = slot_ptr[v.index()] {
                            has_lpad_use[s.index()] = true;
                        }
                    }
                }
                _ => {
                    inst.for_each_use(|v| {
                        if let Some((s, _)) = slot_ptr[v.index()] {
                            bad_slot[s.index()] = true;
                        }
                    });
                }
            }
        }
    }

    // 3. Find the first clean diamond `(w_bb -> slow_bb/r_bb, slow_bb -> r_bb)` OR retry-loop
    //    `(w_bb -> header -> ... -> r_bb, slow_bb -> header)` and apply the sink!
    let is_pure_or_load = |inst: &Inst| -> bool {
        matches!(
            inst,
            Inst::Const { .. }
                | Inst::Copy { .. }
                | Inst::Bitcast { .. }
                | Inst::StackAddr { .. }
                | Inst::GlobalAddr { .. }
                | Inst::IntBin { .. }
                | Inst::IntBinImm { .. }
                | Inst::IntUn { .. }
                | Inst::IntOvf { .. }
                | Inst::ICmp { .. }
                | Inst::ICmpImm { .. }
                | Inst::PtrIdx { .. }
                | Inst::ZExt { .. }
                | Inst::SExt { .. }
                | Inst::Trunc { .. }
                | Inst::Select { .. }
                | Inst::Load { .. }
        )
    };
    let w_tail_clobbers = |w_bb: BlockId,
                           w_idx: usize,
                           src_loc: MemLoc,
                           skip_hdrs: &[(usize, u32, Ty, Val)],
                           owned_src: bool|
     -> bool {
        f.blocks[w_bb.index()].insts[w_idx + 1..].iter().enumerate().any(|(rel, inst)| {
            let ii = w_idx + 1 + rel;
            if skip_hdrs.iter().any(|&(h_idx, _, _, _)| h_idx == ii) {
                return false;
            }
            if ptrs.is_readonly_loc(f, src_loc) {
                return matches!(inst, Inst::Call(ci) if ci.lpad.is_some());
            }
            match *inst {
                Inst::Store { ty, ptr, off, .. } => {
                    let sloc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                    !(owned_src && sloc.base != src_loc.base)
                        && may_alias_with_cap(f, sloc, src_loc, &slot_min_cap)
                }
                Inst::VecStore { ptr, off, .. } => {
                    let sloc = ptrs.loc_of_ptr(ptr, off, 16);
                    !(owned_src && sloc.base != src_loc.base)
                        && may_alias_with_cap(f, sloc, src_loc, &slot_min_cap)
                }
                Inst::SlotStore { ty, slot, off, .. } => {
                    may_alias_with_cap(f, ptrs.loc_of_slot(slot, off, ty.bytes()), src_loc, &slot_min_cap)
                }
                Inst::SlotCopy { dst_slot, dst_off, len, .. } => {
                    may_alias_with_cap(f, ptrs.loc_of_slot(dst_slot, dst_off, len), src_loc, &slot_min_cap)
                }
                Inst::MemCpy { dst, len, .. } => {
                    let sloc = ptrs.loc_of_ptr(dst, 0, len);
                    !(owned_src && sloc.base != src_loc.base)
                        && may_alias_with_cap(f, sloc, src_loc, &slot_min_cap)
                }
                Inst::Call(ref ci) => {
                    if ci.lpad.is_some() {
                        true
                    } else if !call_may_write_mem(ci, attrs) {
                        false
                    } else if let MemBase::Slot(ss) = src_loc.base
                        && (!f.slots[ss.index()].escaped
                            || (src_loc.off >= 0
                                && src_loc.off.saturating_add(src_loc.size as i64)
                                    <= slot_min_cap[ss.index()] as i64))
                    {
                        call_may_mutate_uncaptured_range(ci, ss, src_loc.off, src_loc.size, &ptrs, attrs)
                    } else {
                        true
                    }
                }
                Inst::StoreIdx { .. }
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::Fence { .. } => true,
                _ => false,
            }
        })
    };
    // Returns `true` iff local slot `ss` has ZERO normal-path accesses after `w_idx` in `w_bb` or in any
    // non-`unwind_only` block reachable from `w_bb` (and `w_bb` is not reachable from itself in a loop).
    // Combined with `has_lpad_use[si]` (proving a Rust by-value move of a `!Copy` `Drop` value into `si`),
    // this proves `ss` is a moved-out local with zero live borrows (disjoint from arena/heap pointers!).
    let is_slot_dead_after_w = |w_bb: BlockId, w_idx: usize, ss: SlotId| -> bool {
        let inst_touches_ss = |inst: &Inst| -> bool {
            let direct = match *inst {
                Inst::StackAddr { slot, .. } | Inst::SlotLoad { slot, .. } | Inst::SlotStore { slot, .. } => {
                    slot == ss
                }
                Inst::SlotCopy { dst_slot, src_slot, .. } => dst_slot == ss || src_slot == ss,
                _ => false,
            };
            if direct {
                return true;
            }
            let mut hit = false;
            inst.for_each_use(|v| {
                if v.is_valid() && matches!(slot_ptr[v.index()], Some((s, _)) if s == ss) {
                    hit = true;
                }
            });
            hit
        };
        if f.blocks[w_bb.index()].insts[w_idx + 1..].iter().any(inst_touches_ss) {
            return false;
        }
        let mut term_hit = false;
        f.blocks[w_bb.index()].term.for_each_use(|v| {
            if v.is_valid() && matches!(slot_ptr[v.index()], Some((s, _)) if s == ss) {
                term_hit = true;
            }
        });
        if term_hit {
            return false;
        }
        let nb = f.blocks.len();
        let mut vis = vec![false; nb];
        let mut wl: Vec<BlockId> = Vec::new();
        f.blocks[w_bb.index()].term.for_each_succ(|s| {
            if !unwind_only[s.index()] && !vis[s.index()] {
                vis[s.index()] = true;
                wl.push(s);
            }
        });
        while let Some(cur) = wl.pop() {
            if cur == w_bb {
                return false;
            }
            let blk = &f.blocks[cur.index()];
            for phi in &blk.phis {
                for &(_, v) in &phi.args {
                    if v.is_valid() && matches!(slot_ptr[v.index()], Some((s, _)) if s == ss) {
                        return false;
                    }
                }
            }
            if blk.insts.iter().any(inst_touches_ss) {
                return false;
            }
            let mut th = false;
            blk.term.for_each_use(|v| {
                if v.is_valid() && matches!(slot_ptr[v.index()], Some((s, _)) if s == ss) {
                    th = true;
                }
            });
            if th {
                return false;
            }
            blk.term.for_each_succ(|s| {
                if !unwind_only[s.index()] && !vis[s.index()] {
                    vis[s.index()] = true;
                    wl.push(s);
                }
            });
        }
        true
    };
    let check_r_bb_tail = |r_bb: BlockId,
                           r_idx: usize,
                           src_loc: MemLoc,
                           w_len: u32,
                           owned_indirect_arg: bool,
                           allow_split: bool|
     -> Option<(bool, bool, bool)> {
        let r_insts = &f.blocks[r_bb.index()].insts;
        let suffix_store_cnt = r_insts[r_idx + 1..]
            .iter()
            .filter(|i| matches!(i, Inst::Store { .. }))
            .count();
        let prefix_store_cnt = r_insts[..r_idx]
            .iter()
            .filter(|i| matches!(i, Inst::Store { .. }))
            .count();
        let clone_whole = matches!(f.blocks[r_bb.index()].term, Terminator::Ret(_))
            && r_insts.len() <= 16
            && (prefix_store_cnt + suffix_store_cnt) <= 1
            && r_insts[r_idx + 1..]
                .iter()
                .all(|i| is_pure_or_load(i) || matches!(i, Inst::Store { .. }));
        let scan_end = if clone_whole {
            r_insts.len()
        } else if allow_split && r_idx <= 12 {
            r_idx
        } else {
            return None;
        };
        let mut store_cnt = 0usize;
        let mut store_may_clobber_src = false;
        for (i, inst) in r_insts[..scan_end].iter().enumerate() {
            if i == r_idx {
                continue;
            }
            if let Inst::Store { ty, ptr, off, .. } = *inst {
                store_cnt += 1;
                if store_cnt > 1 {
                    return None;
                }
                let sloc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                let disjoint_param = owned_indirect_arg && sloc.base != src_loc.base;
                if !disjoint_param && may_alias_with_cap(f, sloc, src_loc, &slot_min_cap) {
                    store_may_clobber_src = true;
                }
            } else if !is_pure_or_load(inst) {
                return None;
            }
        }
        // If `store_may_clobber_src`, we MUST hoist overlap-safe `VecLoad`s of `src` BEFORE the store (`w_len <= 128`)!
        if store_may_clobber_src && w_len > 128 {
            return None;
        }
        Some((store_cnt > 0, store_may_clobber_src, !clone_whole))
    };

    // Traces a single-entry cold region `start_bb -> ... -> slow_last -> merge_bb` (1..=8 non-unwind blocks),
    // handling both 1-block `slow_bb -> r_bb` AND `lift.rs`-split unwinding `Call(grow, lpad)` chains
    // (`slow_bb -> slow_post_bb -> r_bb` + optional OOM trap)!
    let trace_cold_region = |start_bb: BlockId, entry_preds: &[BlockId], merge_bb: BlockId| -> Option<BlockId> {
        if start_bb == merge_bb
            || entry_preds.contains(&start_bb)
            || unwind_only[start_bb.index()]
            || preds[start_bb.index()].is_empty()
            || !preds[start_bb.index()].iter().all(|p| entry_preds.contains(p))
        {
            return None;
        }
        let mut region: Vec<BlockId> = vec![start_bb];
        let mut q_idx = 0usize;
        let mut slow_last: Option<BlockId> = None;
        while q_idx < region.len() {
            let cur = region[q_idx];
            q_idx += 1;
            if matches!(f.blocks[cur.index()].term, Terminator::Ret(_) | Terminator::TailCall { .. }) {
                return None;
            }
            let mut bad_edge = false;
            let mut nexts: Vec<BlockId> = Vec::new();
            f.blocks[cur.index()].term.for_each_succ(|s| nexts.push(s));
            for s in nexts {
                if unwind_only[s.index()] {
                    continue;
                }
                if s == merge_bb {
                    if f.blocks[cur.index()].term != Terminator::Jump(merge_bb) {
                        bad_edge = true;
                        break;
                    }
                    match slow_last {
                        None => slow_last = Some(cur),
                        Some(prev) if prev == cur => {}
                        Some(_) => {
                            bad_edge = true;
                            break;
                        }
                    }
                    continue;
                }
                if entry_preds.contains(&s) || s == start_bb {
                    bad_edge = true;
                    break;
                }
                if !region.contains(&s) {
                    if region.len() >= 8 {
                        bad_edge = true;
                        break;
                    }
                    region.push(s);
                }
            }
            if bad_edge {
                return None;
            }
        }
        let slow_last = slow_last?;
        // Every non-entry block in `region` must be entered ONLY from inside `region`.
        for &b in &region[1..] {
            if !preds[b.index()].iter().all(|p| region.contains(p)) {
                return None;
            }
        }
        let has_cold_or_call = region.iter().any(|&b| {
            f.blocks[b.index()].is_cold || f.blocks[b.index()].insts.iter().any(|i| matches!(i, Inst::Call(_)))
        });
        if !has_cold_or_call {
            return None;
        }
        Some(slow_last)
    };

    enum SinkPlan {
        Diamond {
            w_bb: BlockId,
            w_idx: usize,
            fast_pred: BlockId,
            slow_bb: BlockId,
            slow_last: BlockId,
            r_bb: BlockId,
            r_idx: usize,
            src: SinkSrc,
            bulk_rel: u32,
            len: u32,
            hdrs: Vec<(usize, u32, Ty, Val)>,
            forward_safe: bool,
            hoist_vecloads: bool,
            split_cont: bool,
        },
        RetryLoop {
            w_bb: BlockId,
            w_idx: usize,
            slow_bb: BlockId,
            chain: Vec<BlockId>,
            r_idx: usize,
            src: SinkSrc,
            bulk_rel: u32,
            len: u32,
            hdrs: Vec<(usize, u32, Ty, Val)>,
            forward_safe: bool,
            hoist_vecloads: bool,
        },
        SplitBranch {
            w_bb: BlockId,
            w_idx: usize,
            fast_bb: BlockId,
            fast_r_idx: usize,
            slow_bb: BlockId,
            src: SinkSrc,
            bulk_rel: u32,
            len: u32,
            hdrs: Vec<(usize, u32, Ty, Val)>,
            forward_safe: bool,
            hoist_vecloads: bool,
        },
    }

    let mut plan: Option<SinkPlan> = None;
    'slot_search: for si in 0..ns {
        if f.slots[si].dead || bad_slot[si] || writes[si].is_empty() || reads[si].is_empty() {
            continue;
        }
        for (wi, &(w_bb, w_idx, w_off, w_len, src)) in writes[si].iter().enumerate() {
            let w_hi = w_off.saturating_add(w_len);
            if w_len < 32 {
                continue;
            }
            // Collect 1 or 2 reads overlapping `[w_off, w_hi)` (1 = diamond/retry-loop, 2 = split-branch hot/cold!).
            let mut r_hits: Vec<(usize, (BlockId, usize, u32, u32, Val))> = Vec::with_capacity(2);
            let mut too_many_r = false;
            for (ri, &r) in reads[si].iter().enumerate() {
                let r_lo = r.2;
                let r_hi = r.2.saturating_add(r.3);
                if w_off < r_hi && r_lo < w_hi {
                    if r_hits.len() >= 2 {
                        too_many_r = true;
                        break;
                    }
                    r_hits.push((ri, r));
                }
            }
            if too_many_r || r_hits.is_empty() {
                continue;
            }
            let r_off = r_hits[0].1.2;
            let r_len = r_hits[0].1.3;
            let r_hi = r_off.saturating_add(r_len);
            if r_hits.iter().any(|&(_, (rb, _, ro, rl, _))| rb == w_bb || ro != r_off || rl != r_len) {
                continue;
            }
            if w_off < r_off || w_hi > r_hi || r_len.saturating_sub(w_len) > 32 {
                continue;
            }
            // Reject if any OTHER write or read on `si` overlaps `[r_off, r_hi)`.
            if writes[si]
                .iter()
                .enumerate()
                .any(|(j, &(_, _, lo, l, _))| j != wi && lo < r_hi && r_off < lo.saturating_add(l))
                || reads[si].iter().enumerate().any(|(j, &(_, _, lo, l, _))| {
                    !r_hits.iter().any(|&(ri, _)| ri == j) && lo < r_hi && r_off < lo.saturating_add(l)
                })
            {
                continue;
            }
            if scalar_ranges[si].iter().any(|&(lo, hi)| lo < r_hi && r_off < hi) {
                continue;
            }
            // Collect any header stores (`SlotStore`/`Store`) inside `[r_off, r_hi)` — e.g. `Steal::new(mir)`'s
            // 8-byte `RwLock` header alongside its 280-byte bulk `MemCpy`. Every store overlapping `[r_off, r_hi)`
            // MUST live in `w_bb`, sit strictly outside `[w_off, w_hi)` and inside `[r_off, r_hi)`, and be pairwise disjoint.
            let mut matching_hdrs: Vec<(usize, u32, Ty, Val)> = Vec::new();
            let mut hdrs_ok = true;
            for &(h_bb, h_idx, h_off, h_ty, h_val) in &hdr_stores[si] {
                let h_hi = h_off.saturating_add(h_ty.bytes());
                if !(h_off < r_hi && r_off < h_hi) {
                    continue;
                }
                if h_bb != w_bb
                    || h_off < r_off
                    || h_hi > r_hi
                    || (h_off < w_hi && w_off < h_hi)
                    || matching_hdrs.len() >= 4
                    || matching_hdrs
                        .iter()
                        .any(|&(_, o_off, o_ty, _)| h_off < o_off.saturating_add(o_ty.bytes()) && o_off < h_hi)
                {
                    hdrs_ok = false;
                    break;
                }
                matching_hdrs.push((h_idx, h_off - r_off, h_ty, h_val));
            }
            if !hdrs_ok || (matching_hdrs.is_empty() && (w_off != r_off || w_len != r_len)) {
                continue;
            }
            let bulk_rel = w_off - r_off;
            let src_loc = match src {
                SinkSrc::Ptr(v) => ptrs.loc_of_ptr(v, 0, w_len),
                SinkSrc::Slot(ss, soff) => ptrs.loc_of_slot(ss, soff, w_len),
            };
            let owned_indirect_arg =
                has_lpad_use[si] && matches!(src_loc.base, MemBase::Param(pv) if !param_escaped.contains(&pv));
            let owned_moved_local = has_lpad_use[si]
                && matches!(
                    src_loc.base,
                    MemBase::Slot(ss) if ss != SlotId(si as u32) && is_slot_dead_after_w(w_bb, w_idx, ss)
                );
            let owned_src = owned_indirect_arg || owned_moved_local;
            if w_tail_clobbers(w_bb, w_idx, src_loc, &matching_hdrs, owned_src) {
                continue;
            }

            if r_hits.len() == 2 {
                // Pattern C: Already-split hot/cold branch (`resolve_type_vars_in_body` 896B `TypedArena::alloc`!):
                // `w_bb` copies `src -> si`, branches to `fast_bb` (reading `si` once after `<= 1` bump store) vs
                // `slow_bb` (calling `grow` with unwind `lpad: drop_glue(&si)`, then reading `si` once).
                // Sink `w_inst` (+ `hdrs`) into the top of `slow_bb` (BEFORE `grow()`) and rewrite `fast_bb`'s read
                // in-place to copy directly from `src`!
                if let Terminator::BrIf { then_bb, else_bb, .. }
                | Terminator::BrICmp { then_bb, else_bb, .. }
                | Terminator::BrICmpImm { then_bb, else_bb, .. } = f.blocks[w_bb.index()].term
                    && then_bb != else_bb
                {
                    let mut cands: Vec<(BlockId, BlockId, BlockId, Vec<BlockId>)> = Vec::with_capacity(4);
                    cands.push((w_bb, then_bb, else_bb, vec![w_bb]));
                    cands.push((w_bb, else_bb, then_bb, vec![w_bb]));
                    for &(mid_bb, slow_bb) in &[(then_bb, else_bb), (else_bb, then_bb)] {
                        if mid_bb.index() != 0
                            && preds[mid_bb.index()].len() == 1
                            && preds[mid_bb.index()][0] == w_bb
                            && f.blocks[mid_bb.index()].phis.is_empty()
                            && f.blocks[mid_bb.index()].insts.len() <= 8
                            && f.blocks[mid_bb.index()].insts.iter().all(is_pure_or_load)
                            && let Terminator::BrIf { then_bb: t2, else_bb: e2, .. }
                            | Terminator::BrICmp { then_bb: t2, else_bb: e2, .. }
                            | Terminator::BrICmpImm { then_bb: t2, else_bb: e2, .. } =
                                f.blocks[mid_bb.index()].term
                            && t2 != e2
                        {
                            if e2 == slow_bb {
                                cands.push((mid_bb, t2, slow_bb, vec![w_bb, mid_bb]));
                            } else if t2 == slow_bb {
                                cands.push((mid_bb, e2, slow_bb, vec![w_bb, mid_bb]));
                            }
                        }
                    }
                    let r0 = r_hits[0].1;
                    let r1 = r_hits[1].1;
                    for (fast_pred, fast_bb, slow_bb, entry_preds) in cands {
                        if fast_bb == w_bb
                            || fast_bb == slow_bb
                            || unwind_only[fast_bb.index()]
                            || unwind_only[slow_bb.index()]
                            || fast_bb.index() == 0
                            || preds[fast_bb.index()].len() != 1
                            || preds[fast_bb.index()][0] != fast_pred
                            || !f.blocks[fast_bb.index()].phis.is_empty()
                            || preds[slow_bb.index()].is_empty()
                            || !preds[slow_bb.index()].iter().all(|p| entry_preds.contains(p))
                        {
                            continue;
                        }
                        let pair = if r0.0 == fast_bb && dom.dominates(slow_bb, r1.0) {
                            Some((r0, r1))
                        } else if r1.0 == fast_bb && dom.dominates(slow_bb, r0.0) {
                            Some((r1, r0))
                        } else {
                            None
                        };
                        let Some(((_, fast_r_idx, _, _, fast_dst), (slow_r_bb, _, _, _, _))) = pair else {
                            continue;
                        };
                        // Verify `slow_bb..=slow_r_bb` contains a cold block or `Call` (e.g. `TypedArena::grow`).
                        let mut slow_is_cold_or_call = false;
                        let mut cur = slow_r_bb;
                        for _ in 0..16 {
                            if f.blocks[cur.index()].is_cold
                                || f.blocks[cur.index()].insts.iter().any(|i| matches!(i, Inst::Call(_)))
                            {
                                slow_is_cold_or_call = true;
                                break;
                            }
                            if cur == slow_bb {
                                break;
                            }
                            let id = dom.idom[cur.index()];
                            if id == u32::MAX || id == cur.0 {
                                break;
                            }
                            cur = BlockId(id);
                        }
                        if !slow_is_cold_or_call {
                            continue;
                        }
                        // Check `fast_bb.insts[..fast_r_idx]` (`<= 12` insts, `<= 1` bump `Store`, rest pure/load).
                        let f_insts = &f.blocks[fast_bb.index()].insts;
                        if fast_r_idx > 12 {
                            continue;
                        }
                        let mut store_cnt = 0usize;
                        let mut store_clobbers_src = false;
                        let mut prefix_ok = true;
                        for inst in &f_insts[..fast_r_idx] {
                            if let Inst::Store { ty, ptr, off, .. } = *inst {
                                store_cnt += 1;
                                if store_cnt > 1 {
                                    prefix_ok = false;
                                    break;
                                }
                                let sloc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                                let disjoint = owned_src && sloc.base != src_loc.base;
                                if !disjoint && may_alias_with_cap(f, sloc, src_loc, &slot_min_cap) {
                                    store_clobbers_src = true;
                                }
                            } else if !is_pure_or_load(inst) {
                                prefix_ok = false;
                                break;
                            }
                        }
                        if !prefix_ok || (store_clobbers_src && w_len > 128) {
                            continue;
                        }
                        let dst_loc = ptrs.loc_of_ptr(fast_dst, 0, r_len);
                        let forward_safe = !store_clobbers_src
                            && (!may_alias_with_cap(f, dst_loc, src_loc, &slot_min_cap)
                                || (owned_src && dst_loc.base != src_loc.base));
                        if forward_safe || w_len <= 128 {
                            plan = Some(SinkPlan::SplitBranch {
                                w_bb,
                                w_idx,
                                fast_bb,
                                fast_r_idx,
                                slow_bb,
                                src,
                                bulk_rel,
                                len: w_len,
                                hdrs: matching_hdrs,
                                forward_safe,
                                hoist_vecloads: !forward_safe && store_cnt > 0,
                            });
                            break 'slot_search;
                        }
                    }
                }
                continue;
            }

            let (r_bb, r_idx, _, _, _dst_v) = r_hits[0].1;

            // Pattern A: Acyclic diamond (1-branch `w_bb -> (slow_bb, r_bb)` OR 2-branch `w_bb -> (slow_bb, mid_bb) -> r_bb`)
            // with single-entry cold `slow_bb -> ... -> slow_last -> r_bb` (1..=8 blocks, incl. `lift.rs`-split unwinding `grow()`!).
            if let Terminator::BrIf { then_bb, else_bb, .. }
            | Terminator::BrICmp { then_bb, else_bb, .. }
            | Terminator::BrICmpImm { then_bb, else_bb, .. } = f.blocks[w_bb.index()].term
                && then_bb != else_bb
            {
                // Resolve `(fast_pred, slow_bb, slow_last)` for either 1-branch or 2-branch fast check.
                let mut diamond_match: Option<(BlockId, BlockId, BlockId)> = None;
                if then_bb == r_bb || else_bb == r_bb {
                    let slow_bb = if then_bb == r_bb { else_bb } else { then_bb };
                    if let Some(slow_last) = trace_cold_region(slow_bb, &[w_bb], r_bb)
                        && preds[r_bb.index()].len() == 2
                        && preds[r_bb.index()].contains(&w_bb)
                        && preds[r_bb.index()].contains(&slow_last)
                    {
                        diamond_match = Some((w_bb, slow_bb, slow_last));
                    }
                } else {
                    for &(mid_bb, slow_bb) in &[(then_bb, else_bb), (else_bb, then_bb)] {
                        if mid_bb.index() != 0
                            && preds[mid_bb.index()].len() == 1
                            && preds[mid_bb.index()][0] == w_bb
                            && f.blocks[mid_bb.index()].phis.is_empty()
                            && f.blocks[mid_bb.index()].insts.len() <= 8
                            && f.blocks[mid_bb.index()].insts.iter().all(is_pure_or_load)
                            && let Terminator::BrIf { then_bb: t2, else_bb: e2, .. }
                            | Terminator::BrICmp { then_bb: t2, else_bb: e2, .. }
                            | Terminator::BrICmpImm { then_bb: t2, else_bb: e2, .. } =
                                f.blocks[mid_bb.index()].term
                            && ((t2 == r_bb && e2 == slow_bb) || (e2 == r_bb && t2 == slow_bb))
                            && let Some(slow_last) = trace_cold_region(slow_bb, &[w_bb, mid_bb], r_bb)
                            && preds[r_bb.index()].len() == 2
                            && preds[r_bb.index()].contains(&mid_bb)
                            && preds[r_bb.index()].contains(&slow_last)
                        {
                            diamond_match = Some((mid_bb, slow_bb, slow_last));
                            break;
                        }
                    }
                }
                if let Some((fast_pred, slow_bb, slow_last)) = diamond_match
                    && let Some((has_store, store_clobbers_src, split_cont)) =
                        check_r_bb_tail(r_bb, r_idx, src_loc, w_len, owned_src, true)
                    && let Inst::MemCpy { dst: r_dst, .. } = f.blocks[r_bb.index()].insts[r_idx]
                {
                    let fast_dst = f.blocks[r_bb.index()]
                        .phis
                        .iter()
                        .find(|p| p.dst == r_dst)
                        .and_then(|p| p.args.iter().find(|&&(pred, _)| pred == fast_pred).map(|&(_, v)| v))
                        .unwrap_or(r_dst);
                    let dst_loc = ptrs.loc_of_ptr(fast_dst, 0, r_len);
                    let forward_safe = !store_clobbers_src
                        && (!may_alias_with_cap(f, dst_loc, src_loc, &slot_min_cap)
                            || (owned_src && dst_loc.base != src_loc.base));
                    if forward_safe || w_len <= 128 {
                        plan = Some(SinkPlan::Diamond {
                            w_bb,
                            w_idx,
                            fast_pred,
                            slow_bb,
                            slow_last,
                            r_bb,
                            r_idx,
                            src,
                            bulk_rel,
                            len: w_len,
                            hdrs: matching_hdrs,
                            forward_safe,
                            hoist_vecloads: !forward_safe && has_store,
                            split_cont,
                        });
                        break 'slot_search;
                    }
                }
            }

            // Pattern B: Retry-loop (`w_bb -> header`, `header -> ... -> r_bb`, `slow_entry -> ... -> slow_last -> header`).
            if let Terminator::Jump(header_bb) = f.blocks[w_bb.index()].term
                && header_bb != w_bb
                && header_bb != r_bb
                && preds[header_bb.index()].len() == 2
                && preds[header_bb.index()].contains(&w_bb)
                && f.blocks[header_bb.index()].phis.is_empty()
            {
                let slow_last = if preds[header_bb.index()][0] == w_bb {
                    preds[header_bb.index()][1]
                } else {
                    preds[header_bb.index()][0]
                };
                if slow_last != w_bb
                    && slow_last != header_bb
                    && slow_last != r_bb
                    && f.blocks[slow_last.index()].term == Terminator::Jump(header_bb)
                {
                    // Walk backward from `slow_last` up to 6 single-pred blocks to find `slow_entry`
                    // (handles both 1-block `slow_bb -> header` AND `lift.rs`-split `slow_entry (Call, lpad) -> slow_post -> header`!).
                    let mut slow_chain: Vec<BlockId> = vec![slow_last];
                    let mut sc = slow_last;
                    let mut sc_ok = true;
                    while slow_chain.len() < 6 {
                        if sc.index() != 0 && preds[sc.index()].len() == 1 {
                            let p = preds[sc.index()][0];
                            if p == w_bb || p == header_bb || p == r_bb || slow_chain.contains(&p) {
                                break;
                            }
                            if f.blocks[p.index()].term == Terminator::Jump(sc)
                                && f.blocks[sc.index()].phis.is_empty()
                            {
                                slow_chain.push(p);
                                sc = p;
                                continue;
                            }
                        }
                        break;
                    }
                    let slow_bb = sc;
                    if !f.blocks[slow_bb.index()].phis.is_empty()
                        || !slow_chain.iter().any(|&b| {
                            f.blocks[b.index()].is_cold
                                || f.blocks[b.index()].insts.iter().any(|i| matches!(i, Inst::Call(_)))
                        })
                    {
                        sc_ok = false;
                    }
                    if sc_ok {
                        // Walk the non-`slow_bb` fast-path chain `header_bb -> ... -> r_bb` (max 4 blocks).
                        let mut chain: Vec<BlockId> = vec![header_bb];
                        let mut cur = header_bb;
                        let mut ok = true;
                        while cur != r_bb {
                            if chain.len() >= 4
                                || !f.blocks[cur.index()].phis.is_empty()
                                || f.blocks[cur.index()].insts.len() > 16
                                || !f.blocks[cur.index()].insts.iter().all(is_pure_or_load)
                            {
                                ok = false;
                                break;
                            }
                            let next = match f.blocks[cur.index()].term {
                                Terminator::BrIf { then_bb, else_bb, .. }
                                | Terminator::BrICmp { then_bb, else_bb, .. }
                                | Terminator::BrICmpImm { then_bb, else_bb, .. }
                                    if then_bb != else_bb =>
                                {
                                    if then_bb == slow_bb {
                                        else_bb
                                    } else if else_bb == slow_bb {
                                        then_bb
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                }
                                _ => {
                                    ok = false;
                                    break;
                                }
                            };
                            if next.index() == 0
                                || chain.contains(&next)
                                || preds[next.index()].len() != 1
                                || preds[next.index()][0] != cur
                            {
                                ok = false;
                                break;
                            }
                            chain.push(next);
                            cur = next;
                        }
                        if ok
                            && cur == r_bb
                            && f.blocks[r_bb.index()].phis.is_empty()
                            && !preds[slow_bb.index()].is_empty()
                            && preds[slow_bb.index()].iter().all(|p| chain[..chain.len() - 1].contains(p))
                            && let Some((has_store, store_clobbers_src, false)) =
                                check_r_bb_tail(r_bb, r_idx, src_loc, w_len, owned_src, false)
                            && let Inst::MemCpy { dst: r_dst, .. } = f.blocks[r_bb.index()].insts[r_idx]
                        {
                            let dst_loc = ptrs.loc_of_ptr(r_dst, 0, r_len);
                            let forward_safe = !store_clobbers_src
                                && (!may_alias_with_cap(f, dst_loc, src_loc, &slot_min_cap)
                                    || (owned_src && dst_loc.base != src_loc.base));
                            if forward_safe || w_len <= 128 {
                                plan = Some(SinkPlan::RetryLoop {
                                    w_bb,
                                    w_idx,
                                    slow_bb,
                                    chain,
                                    r_idx,
                                    src,
                                    bulk_rel,
                                    len: w_len,
                                    hdrs: matching_hdrs,
                                    forward_safe,
                                    hoist_vecloads: !forward_safe && has_store,
                                });
                                break 'slot_search;
                            }
                        }
                    }
                }
            }
        }
    }

    let Some(plan) = plan else {
        *cfg_cache = Some((dom, preds));
        return false;
    };

    // Helper: remap all destinations of a cloned pure/load/ovf/icmp instruction to fresh `Val`s.
    let remap_cloned_dsts = |f: &mut SsaFn, inst: &mut Inst, vmap: &mut FxMap<Val, Val>| {
        if let Inst::IntOvf { dst_val, dst_ovf, .. } = inst {
            let nv = f.new_val(f.val_ty[dst_val.index()]);
            let no = f.new_val(f.val_ty[dst_ovf.index()]);
            vmap.insert(*dst_val, nv);
            vmap.insert(*dst_ovf, no);
            *dst_val = nv;
            *dst_ovf = no;
            return;
        }
        if let Some(old_dst) = inst.dst() {
            let new_dst = f.new_val(f.val_ty[old_dst.index()]);
            vmap.insert(old_dst, new_dst);
            match inst {
                Inst::Const { dst, .. }
                | Inst::Copy { dst, .. }
                | Inst::Bitcast { dst, .. }
                | Inst::StackAddr { dst, .. }
                | Inst::GlobalAddr { dst, .. }
                | Inst::IntBin { dst, .. }
                | Inst::IntBinImm { dst, .. }
                | Inst::IntUn { dst, .. }
                | Inst::ICmp { dst, .. }
                | Inst::ICmpImm { dst, .. }
                | Inst::PtrIdx { dst, .. }
                | Inst::ZExt { dst, .. }
                | Inst::SExt { dst, .. }
                | Inst::Trunc { dst, .. }
                | Inst::Select { dst, .. }
                | Inst::Load { dst, .. } => *dst = new_dst,
                _ => {}
            }
        }
    };

    // Helper: remove `w_idx` and any header stores from `w_bb` in original order.
    let take_sunk_insts = |f: &mut SsaFn, w_bb: BlockId, w_idx: usize, hdrs: &[(usize, u32, Ty, Val)]| -> Vec<Inst> {
        let mut idxs: Vec<usize> = Vec::with_capacity(1 + hdrs.len());
        idxs.push(w_idx);
        for &(h_idx, _, _, _) in hdrs {
            idxs.push(h_idx);
        }
        idxs.sort_unstable();
        idxs.dedup();
        let mut out: Vec<Inst> = Vec::with_capacity(idxs.len());
        for &idx in idxs.iter().rev() {
            out.push(f.blocks[w_bb.index()].insts.remove(idx));
        }
        out.reverse();
        out
    };

    let emit_fast_r_block = |f: &mut SsaFn,
                             r_bb: BlockId,
                             r_idx: usize,
                             src: SinkSrc,
                             bulk_rel: u32,
                             len: u32,
                             hdrs: &[(usize, u32, Ty, Val)],
                             forward_safe: bool,
                             hoist_vecloads: bool,
                             vmap: &mut FxMap<Val, Val>|
     -> (Vec<Inst>, Terminator) {
        let r_insts_clone = f.blocks[r_bb.index()].insts.clone();
        let mut r_term_clone = f.blocks[r_bb.index()].term.clone();
        let mut fast_insts: Vec<Inst> = Vec::with_capacity(r_insts_clone.len() + hdrs.len() + 16);

        let src_v = match src {
            SinkSrc::Ptr(v) => v,
            SinkSrc::Slot(ss, soff) => {
                let sp = f.new_val(Ty::Ptr);
                f.slots[ss.index()].escaped = true;
                fast_insts.push(Inst::StackAddr { dst: sp, slot: ss, off: soff as i32 });
                sp
            }
        };

        // When `hoist_vecloads` is set (`!forward_safe && has_store`, `len <= 128`), load ALL bytes from `src_v`
        // BEFORE any `Inst::Store` in `r_bb` so even arbitrary aliasing between the bump-pointer store and `src_v`
        // is 100% sound!
        let mut hoisted_chunks: Vec<(i32, Val)> = Vec::new();
        if hoist_vecloads {
            let mut off = 0u32;
            while off + 16 <= len {
                let v = f.new_val(Ty::V128);
                fast_insts.push(Inst::VecLoad { dst: v, ptr: src_v, off: off as i32 });
                hoisted_chunks.push((off as i32, v));
                off += 16;
            }
            if off < len {
                let tail = (len - 16) as i32;
                let v = f.new_val(Ty::V128);
                fast_insts.push(Inst::VecLoad { dst: v, ptr: src_v, off: tail });
                hoisted_chunks.push((tail, v));
            }
        }

        for (idx, mut inst) in r_insts_clone.into_iter().enumerate() {
            inst.remap_uses(|v| {
                if let Some(&mv) = vmap.get(v) {
                    *v = mv;
                }
            });
            if idx == r_idx {
                if let Inst::MemCpy { dst: dst_fast, .. } = inst {
                    let dst_bulk = if bulk_rel == 0 {
                        dst_fast
                    } else {
                        let p = f.new_val(Ty::Ptr);
                        fast_insts.push(Inst::IntBinImm {
                            dst: p,
                            ty: Ty::Ptr,
                            op: IntBinOp::Add,
                            lhs: dst_fast,
                            imm: bulk_rel as u64,
                        });
                        p
                    };
                    if dst_bulk != src_v {
                        if forward_safe {
                            fast_insts.push(Inst::MemCpy { dst: dst_bulk, src: src_v, len });
                        } else if hoist_vecloads {
                            for &(o, v) in &hoisted_chunks {
                                fast_insts.push(Inst::VecStore { ptr: dst_bulk, off: o, val: v });
                            }
                        } else {
                            let mut chunks: Vec<(i32, Val)> = Vec::with_capacity(8);
                            let mut off = 0u32;
                            while off + 16 <= len {
                                let v = f.new_val(Ty::V128);
                                fast_insts.push(Inst::VecLoad { dst: v, ptr: src_v, off: off as i32 });
                                chunks.push((off as i32, v));
                                off += 16;
                            }
                            if off < len {
                                let tail = (len - 16) as i32;
                                let v = f.new_val(Ty::V128);
                                fast_insts.push(Inst::VecLoad { dst: v, ptr: src_v, off: tail });
                                chunks.push((tail, v));
                            }
                            for (o, v) in chunks {
                                fast_insts.push(Inst::VecStore { ptr: dst_bulk, off: o, val: v });
                            }
                        }
                    }
                    // Emit sunk header stores directly into `dst_fast` AFTER bulk copy (disjoint bytes!).
                    for &(_, h_rel, h_ty, h_val) in hdrs {
                        fast_insts.push(Inst::Store { ty: h_ty, ptr: dst_fast, off: h_rel as i32, val: h_val });
                    }
                }
                continue;
            }
            remap_cloned_dsts(f, &mut inst, vmap);
            fast_insts.push(inst);
        }
        r_term_clone.remap_uses(|v| {
            if let Some(&mv) = vmap.get(v) {
                *v = mv;
            }
        });
        (fast_insts, r_term_clone)
    };

    // 4. Execute the sound CFG transform.
    match plan {
        SinkPlan::Diamond {
            w_bb,
            w_idx,
            fast_pred,
            slow_bb,
            slow_last,
            r_bb,
            r_idx,
            src,
            bulk_rel,
            len,
            hdrs,
            forward_safe,
            hoist_vecloads,
            split_cont,
        } => {
            let moved_insts = take_sunk_insts(f, w_bb, w_idx, &hdrs);
            let insert_at = f.blocks[slow_bb.index()]
                .insts
                .iter()
                .take_while(|i| matches!(i, Inst::Param { .. }))
                .count();
            f.blocks[slow_bb.index()].insts.splice(insert_at..insert_at, moved_insts);

            if !split_cont {
                let fast_bb = f.new_block();
                f.blocks[fast_bb.index()].loop_depth = f.blocks[fast_pred.index()].loop_depth;
                f.blocks[fast_bb.index()].is_cold = f.blocks[fast_pred.index()].is_cold;

                let mut vmap: FxMap<Val, Val> = FxMap::default();
                for phi in &f.blocks[r_bb.index()].phis {
                    if let Some(&(_, in_v)) = phi.args.iter().find(|&&(p, _)| p == fast_pred) {
                        vmap.insert(phi.dst, in_v);
                    }
                }
                let (fast_insts, fast_term) = emit_fast_r_block(
                    f,
                    r_bb,
                    r_idx,
                    src,
                    bulk_rel,
                    len,
                    &hdrs,
                    forward_safe,
                    hoist_vecloads,
                    &mut vmap,
                );
                f.blocks[fast_bb.index()].insts = fast_insts;
                f.blocks[fast_bb.index()].term = fast_term;

                match &mut f.blocks[fast_pred.index()].term {
                    Terminator::BrIf { then_bb, else_bb, .. }
                    | Terminator::BrICmp { then_bb, else_bb, .. }
                    | Terminator::BrICmpImm { then_bb, else_bb, .. } => {
                        if *then_bb == r_bb {
                            *then_bb = fast_bb;
                        }
                        if *else_bb == r_bb {
                            *else_bb = fast_bb;
                        }
                    }
                    _ => {}
                }
                for phi in &mut f.blocks[r_bb.index()].phis {
                    phi.args.retain(|&(p, _)| p != fast_pred);
                }
                if f.blocks[slow_bb.index()].is_cold {
                    f.blocks[r_bb.index()].is_cold = true;
                }
            } else {
                // Inlined `Arena::alloc` merge (`r_bb` does NOT end in `Ret`): split `r_bb` at `r_idx + 1` into
                // `r_bb -> cont_bb` (slow merge) + `fast_bb -> cont_bb` (direct hot copy), preserving SSA via
                // `cont_bb.phis` for every `r_bb` Phi / prefix def used downstream!
                let cont_bb = f.new_block();
                f.blocks[cont_bb.index()].loop_depth = f.blocks[r_bb.index()].loop_depth;
                f.blocks[cont_bb.index()].is_cold = f.blocks[r_bb.index()].is_cold;
                let tail_insts = f.blocks[r_bb.index()].insts.split_off(r_idx + 1);
                let tail_term = std::mem::replace(&mut f.blocks[r_bb.index()].term, Terminator::Jump(cont_bb));
                f.blocks[cont_bb.index()].insts = tail_insts;
                f.blocks[cont_bb.index()].term = tail_term;

                // Rewrite all successor Phi edges `r_bb -> cont_bb`.
                let mut cont_succs: Vec<BlockId> = Vec::new();
                f.blocks[cont_bb.index()].for_each_succ(|s| {
                    if !cont_succs.contains(&s) {
                        cont_succs.push(s);
                    }
                });
                for succ in cont_succs {
                    for phi in &mut f.blocks[succ.index()].phis {
                        for arg in &mut phi.args {
                            if arg.0 == r_bb {
                                arg.0 = cont_bb;
                            }
                        }
                    }
                }

                // Clone `r_bb`'s prefix `0..=r_idx` into `fast_bb -> cont_bb` with direct copy + header stores.
                let fast_bb = f.new_block();
                f.blocks[fast_bb.index()].loop_depth = f.blocks[fast_pred.index()].loop_depth;
                f.blocks[fast_bb.index()].is_cold = f.blocks[fast_pred.index()].is_cold;
                let mut fast_vmap: FxMap<Val, Val> = FxMap::default();
                for phi in &f.blocks[r_bb.index()].phis {
                    if let Some(&(_, in_v)) = phi.args.iter().find(|&&(p, _)| p == fast_pred) {
                        fast_vmap.insert(phi.dst, in_v);
                    }
                }
                let (fast_insts, fast_term) = emit_fast_r_block(
                    f,
                    r_bb,
                    r_idx,
                    src,
                    bulk_rel,
                    len,
                    &hdrs,
                    forward_safe,
                    hoist_vecloads,
                    &mut fast_vmap,
                );
                f.blocks[fast_bb.index()].insts = fast_insts;
                f.blocks[fast_bb.index()].term = fast_term;

                // Determine which `r_bb` Phis and prefix defs are live outside `r_bb` (in `cont_bb` or elsewhere).
                let mut r_defs: FxSet<Val> = FxSet::default();
                for phi in &f.blocks[r_bb.index()].phis {
                    r_defs.insert(phi.dst);
                }
                for inst in &f.blocks[r_bb.index()].insts[..r_idx] {
                    if let Inst::IntOvf { dst_val, dst_ovf, .. } = *inst {
                        r_defs.insert(dst_val);
                        r_defs.insert(dst_ovf);
                    } else if let Some(d) = inst.dst() {
                        r_defs.insert(d);
                    }
                }
                let mut live_out: FxSet<Val> = FxSet::default();
                if !r_defs.is_empty() {
                    for (bi, blk) in f.blocks.iter().enumerate() {
                        if bi == r_bb.index() || bi == fast_bb.index() {
                            continue;
                        }
                        for phi in &blk.phis {
                            for &(_, v) in &phi.args {
                                if r_defs.contains(&v) {
                                    live_out.insert(v);
                                }
                            }
                        }
                        for inst in &blk.insts {
                            inst.for_each_use(|v| {
                                if r_defs.contains(&v) {
                                    live_out.insert(v);
                                }
                            });
                        }
                        blk.term.for_each_use(|v| {
                            if r_defs.contains(&v) {
                                live_out.insert(v);
                            }
                        });
                    }
                }

                // Collapse `r_bb.phis` to `slow_last` inputs, rename live-out prefix defs in `r_bb`, and merge in `cont_bb.phis`.
                let mut slow_vmap: FxMap<Val, Val> = FxMap::default();
                let mut cont_phis: Vec<Phi> = Vec::new();
                let old_r_phis = std::mem::take(&mut f.blocks[r_bb.index()].phis);
                for phi in old_r_phis {
                    let slow_in = phi.args.iter().find(|&&(p, _)| p == slow_last).map(|&(_, v)| v).unwrap();
                    slow_vmap.insert(phi.dst, slow_in);
                    if live_out.contains(&phi.dst) {
                        let fast_in = fast_vmap[&phi.dst];
                        cont_phis.push(Phi {
                            dst: phi.dst,
                            ty: phi.ty,
                            args: vec![(fast_bb, fast_in), (r_bb, slow_in)],
                        });
                    }
                }
                let mut r_insts = std::mem::take(&mut f.blocks[r_bb.index()].insts);
                for (ii, inst) in r_insts.iter_mut().enumerate() {
                    inst.remap_uses(|v| {
                        if let Some(&mv) = slow_vmap.get(v) {
                            *v = mv;
                        }
                    });
                    if ii >= r_idx {
                        continue;
                    }
                    if let Inst::IntOvf { dst_val, dst_ovf, .. } = inst {
                        if live_out.contains(dst_val) {
                            let orig = *dst_val;
                            let slow_d = f.new_val(f.val_ty[orig.index()]);
                            *dst_val = slow_d;
                            slow_vmap.insert(orig, slow_d);
                            cont_phis.push(Phi {
                                dst: orig,
                                ty: f.val_ty[orig.index()],
                                args: vec![(fast_bb, fast_vmap[&orig]), (r_bb, slow_d)],
                            });
                        }
                        if live_out.contains(dst_ovf) {
                            let orig = *dst_ovf;
                            let slow_d = f.new_val(f.val_ty[orig.index()]);
                            *dst_ovf = slow_d;
                            slow_vmap.insert(orig, slow_d);
                            cont_phis.push(Phi {
                                dst: orig,
                                ty: f.val_ty[orig.index()],
                                args: vec![(fast_bb, fast_vmap[&orig]), (r_bb, slow_d)],
                            });
                        }
                    } else if let Some(orig) = inst.dst()
                        && live_out.contains(&orig)
                    {
                        let slow_d = f.new_val(f.val_ty[orig.index()]);
                        slow_vmap.insert(orig, slow_d);
                        match inst {
                            Inst::Const { dst, .. }
                            | Inst::Copy { dst, .. }
                            | Inst::Bitcast { dst, .. }
                            | Inst::StackAddr { dst, .. }
                            | Inst::GlobalAddr { dst, .. }
                            | Inst::IntBin { dst, .. }
                            | Inst::IntBinImm { dst, .. }
                            | Inst::IntUn { dst, .. }
                            | Inst::ICmp { dst, .. }
                            | Inst::ICmpImm { dst, .. }
                            | Inst::PtrIdx { dst, .. }
                            | Inst::ZExt { dst, .. }
                            | Inst::SExt { dst, .. }
                            | Inst::Trunc { dst, .. }
                            | Inst::Select { dst, .. }
                            | Inst::Load { dst, .. } => *dst = slow_d,
                            _ => {}
                        }
                        cont_phis.push(Phi {
                            dst: orig,
                            ty: f.val_ty[orig.index()],
                            args: vec![(fast_bb, fast_vmap[&orig]), (r_bb, slow_d)],
                        });
                    }
                }
                f.blocks[r_bb.index()].insts = r_insts;
                f.blocks[cont_bb.index()].phis = cont_phis;

                match &mut f.blocks[fast_pred.index()].term {
                    Terminator::BrIf { then_bb, else_bb, .. }
                    | Terminator::BrICmp { then_bb, else_bb, .. }
                    | Terminator::BrICmpImm { then_bb, else_bb, .. } => {
                        if *then_bb == r_bb {
                            *then_bb = fast_bb;
                        }
                        if *else_bb == r_bb {
                            *else_bb = fast_bb;
                        }
                    }
                    _ => {}
                }
                if f.blocks[slow_bb.index()].is_cold {
                    f.blocks[r_bb.index()].is_cold = true;
                }
            }
        }
        SinkPlan::RetryLoop {
            w_bb,
            w_idx,
            slow_bb,
            chain,
            r_idx,
            src,
            bulk_rel,
            len,
            hdrs,
            forward_safe,
            hoist_vecloads,
        } => {
            let moved_insts = take_sunk_insts(f, w_bb, w_idx, &hdrs);
            let cold_spill_bb = f.new_block();
            f.blocks[cold_spill_bb.index()].is_cold = true;
            f.blocks[cold_spill_bb.index()].loop_depth = f.blocks[slow_bb.index()].loop_depth;
            f.blocks[cold_spill_bb.index()].insts = moved_insts;
            f.blocks[cold_spill_bb.index()].term = Terminator::Jump(slow_bb);

            let fast_chain: Vec<BlockId> = (0..chain.len())
                .map(|_| {
                    let b = f.new_block();
                    f.blocks[b.index()].loop_depth = f.blocks[w_bb.index()].loop_depth;
                    f.blocks[b.index()].is_cold = f.blocks[w_bb.index()].is_cold;
                    b
                })
                .collect();

            let mut vmap: FxMap<Val, Val> = FxMap::default();
            for ci in 0..chain.len() - 1 {
                let orig_bb = chain[ci];
                let fast_bb = fast_chain[ci];
                let next_orig = chain[ci + 1];
                let next_fast = fast_chain[ci + 1];
                let orig_insts = f.blocks[orig_bb.index()].insts.clone();
                let mut orig_term = f.blocks[orig_bb.index()].term.clone();
                let mut out_insts = Vec::with_capacity(orig_insts.len());
                for mut inst in orig_insts {
                    inst.remap_uses(|v| {
                        if let Some(&mv) = vmap.get(v) {
                            *v = mv;
                        }
                    });
                    remap_cloned_dsts(f, &mut inst, &mut vmap);
                    out_insts.push(inst);
                }
                orig_term.remap_uses(|v| {
                    if let Some(&mv) = vmap.get(v) {
                        *v = mv;
                    }
                });
                match &mut orig_term {
                    Terminator::BrIf { then_bb, else_bb, .. }
                    | Terminator::BrICmp { then_bb, else_bb, .. }
                    | Terminator::BrICmpImm { then_bb, else_bb, .. } => {
                        for tgt in [then_bb, else_bb] {
                            if *tgt == slow_bb {
                                *tgt = cold_spill_bb;
                            } else if *tgt == next_orig {
                                *tgt = next_fast;
                            }
                        }
                    }
                    _ => {}
                }
                f.blocks[fast_bb.index()].insts = out_insts;
                f.blocks[fast_bb.index()].term = orig_term;
            }

            let r_bb = *chain.last().unwrap();
            let fast_r = *fast_chain.last().unwrap();
            let (fast_insts, fast_term) = emit_fast_r_block(
                f,
                r_bb,
                r_idx,
                src,
                bulk_rel,
                len,
                &hdrs,
                forward_safe,
                hoist_vecloads,
                &mut vmap,
            );
            f.blocks[fast_r.index()].insts = fast_insts;
            f.blocks[fast_r.index()].term = fast_term;

            f.blocks[w_bb.index()].term = Terminator::Jump(fast_chain[0]);
            if f.blocks[slow_bb.index()].is_cold {
                for &orig_bb in &chain {
                    f.blocks[orig_bb.index()].is_cold = true;
                }
            }
        }
        SinkPlan::SplitBranch {
            w_bb,
            w_idx,
            fast_bb,
            fast_r_idx,
            slow_bb,
            src,
            bulk_rel,
            len,
            hdrs,
            forward_safe,
            hoist_vecloads,
        } => {
            let moved_insts = take_sunk_insts(f, w_bb, w_idx, &hdrs);
            let insert_at = f.blocks[slow_bb.index()]
                .insts
                .iter()
                .take_while(|i| matches!(i, Inst::Param { .. }))
                .count();
            f.blocks[slow_bb.index()].insts.splice(insert_at..insert_at, moved_insts);

            let old_fast = std::mem::take(&mut f.blocks[fast_bb.index()].insts);
            let mut out_fast: Vec<Inst> = Vec::with_capacity(old_fast.len() + hdrs.len() + 16);
            let src_v = match src {
                SinkSrc::Ptr(v) => v,
                SinkSrc::Slot(ss, soff) => {
                    let sp = f.new_val(Ty::Ptr);
                    f.slots[ss.index()].escaped = true;
                    out_fast.push(Inst::StackAddr { dst: sp, slot: ss, off: soff as i32 });
                    sp
                }
            };
            let mut hoisted_chunks: Vec<(i32, Val)> = Vec::new();
            if hoist_vecloads {
                let mut off = 0u32;
                while off + 16 <= len {
                    let v = f.new_val(Ty::V128);
                    out_fast.push(Inst::VecLoad { dst: v, ptr: src_v, off: off as i32 });
                    hoisted_chunks.push((off as i32, v));
                    off += 16;
                }
                if off < len {
                    let tail = (len - 16) as i32;
                    let v = f.new_val(Ty::V128);
                    out_fast.push(Inst::VecLoad { dst: v, ptr: src_v, off: tail });
                    hoisted_chunks.push((tail, v));
                }
            }
            for (idx, inst) in old_fast.into_iter().enumerate() {
                if idx == fast_r_idx {
                    if let Inst::MemCpy { dst: dst_fast, .. } = inst {
                        let dst_bulk = if bulk_rel == 0 {
                            dst_fast
                        } else {
                            let p = f.new_val(Ty::Ptr);
                            out_fast.push(Inst::IntBinImm {
                                dst: p,
                                ty: Ty::Ptr,
                                op: IntBinOp::Add,
                                lhs: dst_fast,
                                imm: bulk_rel as u64,
                            });
                            p
                        };
                        if dst_bulk != src_v {
                            if forward_safe {
                                out_fast.push(Inst::MemCpy { dst: dst_bulk, src: src_v, len });
                            } else if hoist_vecloads {
                                for &(o, v) in &hoisted_chunks {
                                    out_fast.push(Inst::VecStore { ptr: dst_bulk, off: o, val: v });
                                }
                            } else {
                                let mut chunks: Vec<(i32, Val)> = Vec::with_capacity(8);
                                let mut off = 0u32;
                                while off + 16 <= len {
                                    let v = f.new_val(Ty::V128);
                                    out_fast.push(Inst::VecLoad { dst: v, ptr: src_v, off: off as i32 });
                                    chunks.push((off as i32, v));
                                    off += 16;
                                }
                                if off < len {
                                    let tail = (len - 16) as i32;
                                    let v = f.new_val(Ty::V128);
                                    out_fast.push(Inst::VecLoad { dst: v, ptr: src_v, off: tail });
                                    chunks.push((tail, v));
                                }
                                for (o, v) in chunks {
                                    out_fast.push(Inst::VecStore { ptr: dst_bulk, off: o, val: v });
                                }
                            }
                        }
                        for &(_, h_rel, h_ty, h_val) in &hdrs {
                            out_fast.push(Inst::Store { ty: h_ty, ptr: dst_fast, off: h_rel as i32, val: h_val });
                        }
                    }
                    continue;
                }
                out_fast.push(inst);
            }
            f.blocks[fast_bb.index()].insts = out_fast;
        }
    }

    true
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct IdxKey {
    base: Val,
    idx: Val,
    scale: u8,
    ty: Ty,
}

/// Computes per-slot `min_cap_off[s]`: minimum byte offset of `StackSlot` `s` that may be captured into memory,
/// returned, or passed to a call argument not proven `no_capture` (`u32::MAX` = entire slot uncaptured; `0` =
/// entire slot may be captured). Any subrange `[off .. off + sz)` strictly below `min_cap_off[s]` CANNOT alias
/// any heap pointer, global, or call that does not directly receive a `MemBase::Slot(s)` pointer!
///
/// When `allow_ro_closure_stores` is `true` (sound ONLY for **write-aliasing** queries such as `forward_and_rle`
/// and `LICM`!), stores of stack pointers into local closure structs read strictly by `READ_ONLY` non-ptr-returning
/// calls (`Option::or_else`, `Iterator::any`, `RawTable::find`) do not poison `min_cap_off`. Callers performing
/// **read-liveness** / DSE (`compute_uncaptured_slots`) MUST pass `false` so DSE never deletes a store to a slot
/// read indirectly through a closure struct!
#[cfg(test)]
pub(crate) fn compute_slot_min_cap_off(f: &SsaFn, ptrs: &PtrTable, attrs: Option<&[FnAttrs]>) -> Vec<u32> {
    compute_slot_min_cap_off_opts(f, ptrs, attrs, true, None)
}

pub(crate) fn compute_slot_min_cap_off_with_preds(
    f: &SsaFn,
    ptrs: &PtrTable,
    attrs: Option<&[FnAttrs]>,
    preds_hint: Option<&[Vec<BlockId>]>,
) -> Vec<u32> {
    compute_slot_min_cap_off_opts(f, ptrs, attrs, true, preds_hint)
}

fn compute_slot_min_cap_off_opts(
    f: &SsaFn,
    ptrs: &PtrTable,
    attrs: Option<&[FnAttrs]>,
    allow_ro_closure_stores: bool,
    preds_hint: Option<&[Vec<BlockId>]>,
) -> Vec<u32> {
    let ns = f.slots.len();
    if ns == 0 {
        return Vec::new();
    }
    let at = attrs.unwrap_or(&[]);
    let mut min_cap = vec![u32::MAX; ns];
    // For normal-path alias/RLE/forwarding/copy-elision queries (`allow_ro_closure_stores == true`),
    // an `unwind_only` landing pad (`!reaches_ret`) can NEVER return to normal execution, so passing
    // `&mut guard` to `drop_in_place` inside an unwind-only `lpad` can NEVER alias normal-path ops!
    let unwind_only = if allow_ro_closure_stores
        && f.blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| matches!(i, Inst::Call(ci) if ci.lpad.is_some())))
    {
        if let Some(p) = preds_hint {
            Some(compute_unwind_only_blocks_with_preds(f, p))
        } else {
            let preds = f.preds();
            Some(compute_unwind_only_blocks_with_preds(f, &preds))
        }
    } else {
        None
    };
    let mark_cap = |v: Val, full_slot: bool, ptrs: &PtrTable, min_cap: &mut [u32]| {
        let loc = ptrs.loc_of_ptr(v, 0, 1);
        if let MemBase::Slot(s) = loc.base {
            let si = s.index();
            let orig = ptrs.slot_origin_off(v);
            if full_slot || orig <= 0 {
                min_cap[si] = 0;
            } else {
                let lim = (orig as u64).min(u32::MAX as u64) as u32;
                if lim < min_cap[si] {
                    min_cap[si] = lim;
                }
            }
        }
    };
    // Wave 101: When `allow_ro_closure_stores == true` (write-aliasing queries ONLY — never DSE!), a `StackAddr`
    // flowing through `Select`/`Phi`/`PtrIdx`/`Copy`/`Bitcast`/`IntBinImm(Add|Sub)` strictly into read-only sinks
    // (`Load`/`LoadIdx.base`/`VecLoad`/`MemCpy.src`/`ICmp`/`BrICmp`) can NEVER be written through, so it must NOT
    // poison `min_cap[s] = 0` (unlocking LICM & forwarding on `SmallVec::IntoIter` / local-array loops!).
    let ro_ptr_escape: Vec<bool> = if allow_ro_closure_stores {
        let has_cand = f.blocks.iter().enumerate().any(|(bi, blk)| {
            if unwind_only.as_ref().is_some_and(|u| u[bi]) {
                return false;
            }
            blk.phis.iter().any(|phi| {
                phi.args.iter().any(|&(_, v)| matches!(ptrs.loc_of_ptr(v, 0, 1).base, MemBase::Slot(_)))
            }) || blk.insts.iter().any(|inst| match *inst {
                Inst::Select { tval, fval, .. } => {
                    matches!(ptrs.loc_of_ptr(tval, 0, 1).base, MemBase::Slot(_))
                        || matches!(ptrs.loc_of_ptr(fval, 0, 1).base, MemBase::Slot(_))
                }
                Inst::PtrIdx { base, .. } => matches!(ptrs.loc_of_ptr(base, 0, 1).base, MemBase::Slot(_)),
                _ => false,
            })
        });
        if has_cand {
            let nv = f.val_ty.len();
            let mut esc = vec![false; nv];
            let mut rev_edges: Vec<Vec<Val>> = vec![Vec::new(); nv];
            for (bi, blk) in f.blocks.iter().enumerate() {
                if unwind_only.as_ref().is_some_and(|u| u[bi]) {
                    continue;
                }
                for phi in &blk.phis {
                    for &(_, v) in &phi.args {
                        rev_edges[phi.dst.index()].push(v);
                    }
                }
                for inst in &blk.insts {
                    match *inst {
                        Inst::Const { .. }
                        | Inst::Const128 { .. }
                        | Inst::Param { .. }
                        | Inst::StackAddr { .. }
                        | Inst::GlobalAddr { .. }
                        | Inst::ParamAddr { .. }
                        | Inst::SlotLoad { .. }
                        | Inst::SlotCopy { .. }
                        | Inst::Fence { .. }
                        | Inst::Load { .. }
                        | Inst::VecLoad { .. }
                        | Inst::ICmp { .. }
                        | Inst::ICmpImm { .. } => {}
                        Inst::LoadIdx { idx, .. } => {
                            esc[idx.index()] = true;
                        }
                        Inst::MemCpy { dst, .. } => {
                            // `src` is read-only (and if `src == dst`, marking `dst` marks both!).
                            esc[dst.index()] = true;
                        }
                        Inst::Copy { dst, src, .. } => {
                            rev_edges[dst.index()].push(src);
                        }
                        Inst::Bitcast { dst, dst_ty, src } => {
                            if matches!(dst_ty, Ty::Ptr | Ty::I64)
                                && matches!(f.val_ty.get(src.index()).copied(), Some(Ty::Ptr | Ty::I64))
                            {
                                rev_edges[dst.index()].push(src);
                            } else {
                                esc[src.index()] = true;
                            }
                        }
                        Inst::IntBinImm { dst, ty, op: IntBinOp::Add | IntBinOp::Sub, lhs, .. } => {
                            if matches!(ty, Ty::Ptr | Ty::I64) {
                                rev_edges[dst.index()].push(lhs);
                            } else {
                                esc[lhs.index()] = true;
                            }
                        }
                        Inst::Select { dst, cond, tval, fval, .. } => {
                            esc[cond.index()] = true;
                            rev_edges[dst.index()].push(tval);
                            rev_edges[dst.index()].push(fval);
                        }
                        Inst::PtrIdx { dst, base, idx, .. } => {
                            esc[idx.index()] = true;
                            rev_edges[dst.index()].push(base);
                        }
                        _ => {
                            inst.for_each_use(|v| esc[v.index()] = true);
                        }
                    }
                }
                match &blk.term {
                    Terminator::Jump(_)
                    | Terminator::BrIf { .. }
                    | Terminator::BrICmp { .. }
                    | Terminator::BrICmpImm { .. }
                    | Terminator::Trap
                    | Terminator::Unreachable => {}
                    _ => {
                        blk.term.for_each_use(|v| esc[v.index()] = true);
                    }
                }
            }
            let mut wl: Vec<Val> = (0..nv).filter(|&i| esc[i]).map(|i| Val(i as u32)).collect();
            while let Some(u) = wl.pop() {
                for &src in &rev_edges[u.index()] {
                    if !esc[src.index()] {
                        esc[src.index()] = true;
                        wl.push(src);
                    }
                }
            }
            esc
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    let is_ro_derived = |dst: Val| -> bool { !ro_ptr_escape.is_empty() && !ro_ptr_escape[dst.index()] };

    // Defer 8-byte stores of stack pointers into local stack slots (e.g. Rust `READ_ONLY` closure structs like
    // `Option::or_else`, `Iterator::any`, `RawTable::find` capturing `&si`/`&vec` into a local temp in `frame_slot`)
    // so read-only non-ptr-returning closures never poison `min_cap[s0]` for all sibling `Vec`s in the function!
    let mut deferred_ptr_stores: Vec<(SlotId, u32, Val)> = Vec::new();
    for (bi, blk) in f.blocks.iter().enumerate() {
        if unwind_only.as_ref().is_some_and(|u| u[bi]) {
            continue;
        }
        for phi in &blk.phis {
            if !is_ro_derived(phi.dst) {
                for &(_, v) in &phi.args {
                    mark_cap(v, true, ptrs, &mut min_cap);
                }
            }
        }
        for inst in &blk.insts {
            // Soundness invariant: EVERY operand of EVERY instruction MUST call `mark_cap` UNLESS either
            // (a) it is only dereferenced/compared without producing a new pointer, OR
            // (b) `PtrTable::build_with_rpo` (`mem_opt.rs:422-450`) unconditionally propagates `MemBase::Slot(s)`
            //     from that operand to `dst`!
            match *inst {
                Inst::Const { .. }
                | Inst::Const128 { .. }
                | Inst::Param { .. }
                | Inst::StackAddr { .. }
                | Inst::GlobalAddr { .. }
                | Inst::ParamAddr { .. }
                | Inst::SlotLoad { .. }
                | Inst::SlotCopy { .. }
                | Inst::Fence { .. }
                | Inst::Copy { .. }
                | Inst::Load { .. }
                | Inst::VecLoad { .. }
                | Inst::AtomicLoad { .. }
                | Inst::MemCpy { .. }
                | Inst::ICmp { .. }
                | Inst::ICmpImm { .. } => {}
                Inst::Bitcast { dst_ty, src, .. } => {
                    if !(matches!(dst_ty, Ty::Ptr | Ty::I64)
                        && matches!(f.val_ty.get(src.index()).copied(), Some(Ty::Ptr | Ty::I64)))
                    {
                        mark_cap(src, true, ptrs, &mut min_cap);
                    }
                }
                Inst::IntBinImm { ty, op: IntBinOp::Add | IntBinOp::Sub, lhs, .. } => {
                    if !matches!(ty, Ty::Ptr | Ty::I64) {
                        mark_cap(lhs, true, ptrs, &mut min_cap);
                    }
                }
                Inst::Select { dst, cond, tval, fval, .. } => {
                    mark_cap(cond, true, ptrs, &mut min_cap);
                    if !is_ro_derived(dst) {
                        mark_cap(tval, true, ptrs, &mut min_cap);
                        mark_cap(fval, true, ptrs, &mut min_cap);
                    }
                }
                // `PtrTable::build_with_rpo` does NOT track `PtrIdx`: `dst` becomes an opaque `MemBase::Ptr(dst)`,
                // so `base` (e.g. `buf[..len]` passed to `_memcpy`!) MUST be marked fully captured unless proven RO!
                Inst::PtrIdx { dst, base, idx, .. } => {
                    if !is_ro_derived(dst) {
                        mark_cap(base, true, ptrs, &mut min_cap);
                    }
                    mark_cap(idx, true, ptrs, &mut min_cap);
                }
                Inst::LoadIdx { idx, .. } => {
                    mark_cap(idx, true, ptrs, &mut min_cap);
                }
                Inst::SlotStore { ty, slot, off, val } => {
                    if allow_ro_closure_stores
                        && ty.bytes() == 8
                        && deferred_ptr_stores.len() < 64
                        && matches!(ptrs.loc_of_ptr(val, 0, 1).base, MemBase::Slot(_))
                    {
                        deferred_ptr_stores.push((slot, off, val));
                    } else {
                        mark_cap(val, false, ptrs, &mut min_cap);
                    }
                }
                Inst::Store { ty, ptr, off, val } => {
                    let dloc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                    if allow_ro_closure_stores
                        && ty.bytes() == 8
                        && deferred_ptr_stores.len() < 64
                        && let MemBase::Slot(ds) = dloc.base
                        && dloc.off >= 0
                        && dloc.off <= u32::MAX as i64 - 8
                        && matches!(ptrs.loc_of_ptr(val, 0, 1).base, MemBase::Slot(_))
                    {
                        deferred_ptr_stores.push((ds, dloc.off as u32, val));
                    } else {
                        mark_cap(val, false, ptrs, &mut min_cap);
                    }
                }
                Inst::VecStore { val, .. } | Inst::AtomicStore { val, .. } | Inst::AtomicRmw { val, .. } => {
                    mark_cap(val, false, ptrs, &mut min_cap);
                }
                Inst::StoreIdx { idx, val, .. } => {
                    mark_cap(idx, true, ptrs, &mut min_cap);
                    mark_cap(val, false, ptrs, &mut min_cap);
                }
                Inst::AtomicCas { expected, desired, .. } => {
                    mark_cap(expected, false, ptrs, &mut min_cap);
                    mark_cap(desired, false, ptrs, &mut min_cap);
                }
                Inst::Call(ref ci) => match ci.target {
                    CallTarget::Direct(cid) => {
                        let ca = at.get(cid as usize).copied().unwrap_or_default();
                        for &(reg, _, v) in &ci.args {
                            let ok = matches!(reg, AbiReg::Gpr(r) if ca.arg_no_capture(r));
                            if !ok {
                                mark_cap(v, false, ptrs, &mut min_cap);
                            }
                        }
                    }
                    CallTarget::Ext(_) | CallTarget::Indirect(_) => {
                        if let CallTarget::Indirect(fp) = ci.target {
                            mark_cap(fp, true, ptrs, &mut min_cap);
                        }
                        for &(_, _, v) in &ci.args {
                            mark_cap(v, false, ptrs, &mut min_cap);
                        }
                    }
                },
                _ => {
                    inst.for_each_use(|v| mark_cap(v, true, ptrs, &mut min_cap));
                }
            }
        }
        match &blk.term {
            Terminator::Ret(rets) => {
                for &(_, _, v) in rets {
                    mark_cap(v, false, ptrs, &mut min_cap);
                }
            }
            Terminator::TailCall { target, args } => {
                if let CallTarget::Indirect(fp) = *target {
                    mark_cap(fp, true, ptrs, &mut min_cap);
                }
                for &(_, _, v) in args {
                    mark_cap(v, false, ptrs, &mut min_cap);
                }
            }
            Terminator::Switch { val, .. } => mark_cap(*val, true, ptrs, &mut min_cap),
            Terminator::Jump(_)
            | Terminator::BrIf { .. }
            | Terminator::BrICmp { .. }
            | Terminator::BrICmpImm { .. }
            | Terminator::Trap
            | Terminator::Unreachable => {}
        }
    }

    if !deferred_ptr_stores.is_empty() {
        // Count uses of each `Val` so 1-hop closure copies (`SlotLoad(v, s, off)` -> `SlotStore(s2, off2, v)`)
        // are recognized as pure closure-field moves rather than escaping loads.
        let mut use_cnt = vec![0u32; f.val_ty.len()];
        for blk in &f.blocks {
            for phi in &blk.phis {
                for &(_, v) in &phi.args {
                    use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1);
                }
            }
            for inst in &blk.insts {
                inst.for_each_use(|v| use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1));
            }
            blk.term.for_each_use(|v| use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1));
        }
        let mut sole_store_dst: Vec<Option<(SlotId, u32)>> = vec![None; f.val_ty.len()];
        for blk in &f.blocks {
            for inst in &blk.insts {
                match *inst {
                    Inst::SlotStore { ty, slot, off, val } if ty.bytes() == 8 && use_cnt[val.index()] == 1 => {
                        sole_store_dst[val.index()] = Some((slot, off));
                    }
                    Inst::Store { ty, ptr, off, val } if ty.bytes() == 8 && use_cnt[val.index()] == 1 => {
                        let dloc = ptrs.loc_of_ptr(ptr, off, 8);
                        if let MemBase::Slot(ds) = dloc.base
                            && dloc.off >= 0
                            && dloc.off <= u32::MAX as i64 - 8
                        {
                            sole_store_dst[val.index()] = Some((ds, dloc.off as u32));
                        }
                    }
                    _ => {}
                }
            }
        }

        // Build per-candidate location set (up to 8 hops/locs) + set of allowed copy-load Vals.
        // Soundness: loop until true fixed point; if any candidate fails to converge or exceeds 8 locs, disqualify it!
        let mut cands: Vec<(Val, Vec<(SlotId, u32)>)> =
            deferred_ptr_stores.into_iter().map(|(s, off, v)| (v, vec![(s, off)])).collect();
        let mut allowed_copy_loads: FxSet<u32> = FxSet::default();
        let mut cand_ok = vec![true; cands.len()];
        let mut copy_converged = false;
        for _ in 0..8 {
            let mut grew = false;
            for blk in &f.blocks {
                for inst in &blk.insts {
                    match *inst {
                        Inst::SlotLoad { dst, ty, slot, off } if ty.bytes() == 8 => {
                            if let Some((ds, doff)) = sole_store_dst[dst.index()] {
                                for (ci, (_, locs)) in cands.iter_mut().enumerate() {
                                    if cand_ok[ci] && locs.contains(&(slot, off)) {
                                        allowed_copy_loads.insert(dst.0);
                                        if !locs.contains(&(ds, doff)) {
                                            if locs.len() < 8 {
                                                locs.push((ds, doff));
                                                grew = true;
                                            } else {
                                                cand_ok[ci] = false;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                            let slo = src_off as u64;
                            let shi = slo.saturating_add(len as u64);
                            let mut to_add: Vec<(SlotId, u32)> = Vec::new();
                            for (ci, (_, locs)) in cands.iter_mut().enumerate() {
                                if !cand_ok[ci] {
                                    continue;
                                }
                                to_add.clear();
                                for &(ls, loff) in locs.iter() {
                                    if ls == src_slot {
                                        let clo = loff as u64;
                                        let chi = clo + 8;
                                        if clo < shi && slo < chi {
                                            if slo <= clo && chi <= shi {
                                                let noff = dst_off.saturating_add((clo - slo) as u32);
                                                let pair = (dst_slot, noff);
                                                if !locs.contains(&pair) && !to_add.contains(&pair) {
                                                    to_add.push(pair);
                                                }
                                            } else {
                                                cand_ok[ci] = false;
                                                break;
                                            }
                                        }
                                    }
                                }
                                if cand_ok[ci] && !to_add.is_empty() {
                                    if locs.len() + to_add.len() <= 8 {
                                        locs.extend_from_slice(&to_add);
                                        grew = true;
                                    } else {
                                        cand_ok[ci] = false;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !grew {
                copy_converged = true;
                break;
            }
        }
        if !copy_converged {
            cand_ok.fill(false);
        }

        // Wave 135 (`#4124` P0 `expect-test-1.5.1` soundness guard):
        // A read-only `Phi`/`Select`/`PtrIdx` over `StackAddr(s)` (`!ro_ptr_escape[dst]`) cannot mutate `s` itself,
        // so `mark_cap` was skipped on `s`, BUT it CAN load pointers (`StackAddr(s0)`) stored inside `s` via opaque
        // `Load(phi)` and mutate `s0` through them (`for pos in &mut [&mut range.start, &mut range.end]`)!
        // Disqualify any deferred pointer store residing in such a slot `s`.
        if !ro_ptr_escape.is_empty() {
            for (bi, blk) in f.blocks.iter().enumerate() {
                if unwind_only.as_ref().is_some_and(|u| u[bi]) {
                    continue;
                }
                let mut disq_slot = |v: Val| {
                    if let MemBase::Slot(s) = ptrs.loc_of_ptr(v, 0, 1).base {
                        for (ci, (_, locs)) in cands.iter().enumerate() {
                            if cand_ok[ci] && locs.iter().any(|&(ls, _)| ls == s) {
                                cand_ok[ci] = false;
                            }
                        }
                    }
                };
                for phi in &blk.phis {
                    if !ro_ptr_escape[phi.dst.index()] {
                        for &(_, v) in &phi.args {
                            disq_slot(v);
                        }
                    }
                }
                for inst in &blk.insts {
                    match *inst {
                        Inst::Select { dst, tval, fval, .. } if !ro_ptr_escape[dst.index()] => {
                            disq_slot(tval);
                            disq_slot(fval);
                        }
                        Inst::PtrIdx { dst, base, .. } if !ro_ptr_escape[dst.index()] => {
                            disq_slot(base);
                        }
                        _ => {}
                    }
                }
            }
        }

        // Verify EVERY reader of every candidate location (including `AtomicRmw`/`AtomicCas` and `Terminator::TailCall`/`Ret`)
        // is strictly read-only & non-ptr-returning.
        for blk in &f.blocks {
            for inst in &blk.insts {
                match *inst {
                    Inst::SlotLoad { dst, ty, slot, off } => {
                        let lo = off as u64;
                        let hi = lo.saturating_add(ty.bytes() as u64);
                        for (ci, (_, locs)) in cands.iter().enumerate() {
                            if !cand_ok[ci] {
                                continue;
                            }
                            for &(ls, loff) in locs {
                                if ls == slot && lo < (loff as u64) + 8 && (loff as u64) < hi {
                                    if !(ty.bytes() == 8 && off == loff && allowed_copy_loads.contains(&dst.0)) {
                                        cand_ok[ci] = false;
                                    }
                                }
                            }
                        }
                    }
                    Inst::Load { ty, ptr, off, .. } => {
                        let loc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                        if let MemBase::Slot(s) = loc.base {
                            let lo = loc.off;
                            let hi = lo.saturating_add(ty.bytes() as i64);
                            for (ci, (_, locs)) in cands.iter().enumerate() {
                                if cand_ok[ci]
                                    && locs.iter().any(|&(ls, loff)| {
                                        ls == s && (lo < 0 || (lo < (loff as i64) + 8 && (loff as i64) < hi))
                                    })
                                {
                                    cand_ok[ci] = false;
                                }
                            }
                        }
                    }
                    Inst::VecLoad { ptr, off, .. } => {
                        let loc = ptrs.loc_of_ptr(ptr, off, 16);
                        if let MemBase::Slot(s) = loc.base {
                            let lo = loc.off;
                            let hi = lo.saturating_add(16);
                            for (ci, (_, locs)) in cands.iter().enumerate() {
                                if cand_ok[ci]
                                    && locs.iter().any(|&(ls, loff)| {
                                        ls == s && (lo < 0 || (lo < (loff as i64) + 8 && (loff as i64) < hi))
                                    })
                                {
                                    cand_ok[ci] = false;
                                }
                            }
                        }
                    }
                    Inst::AtomicLoad { ptr, .. }
                    | Inst::AtomicRmw { ptr, .. }
                    | Inst::AtomicCas { ptr, .. }
                    | Inst::LoadIdx { base: ptr, .. } => {
                        if let MemBase::Slot(s) = ptrs.loc_of_ptr(ptr, 0, 1).base {
                            for (ci, (_, locs)) in cands.iter().enumerate() {
                                if cand_ok[ci] && locs.iter().any(|&(ls, _)| ls == s) {
                                    cand_ok[ci] = false;
                                }
                            }
                        }
                    }
                    Inst::MemCpy { src, len, .. } => {
                        let loc = ptrs.loc_of_ptr(src, 0, len);
                        if let MemBase::Slot(s) = loc.base {
                            let lo = loc.off;
                            let hi = lo.saturating_add(len as i64);
                            for (ci, (_, locs)) in cands.iter().enumerate() {
                                if cand_ok[ci]
                                    && locs.iter().any(|&(ls, loff)| {
                                        ls == s && (lo < 0 || (lo < (loff as i64) + 8 && (loff as i64) < hi))
                                    })
                                {
                                    cand_ok[ci] = false;
                                }
                            }
                        }
                    }
                    Inst::Call(ref call_info) => {
                        let ca_opt = match call_info.target {
                            CallTarget::Direct(cid) => at.get(cid as usize).copied(),
                            _ => None,
                        };
                        let ro_no_ptr_ret = ca_opt.is_some_and(|ca| {
                            (ca.is_readonly() || ca.is_nomem())
                                && call_info
                                    .rets
                                    .iter()
                                    .all(|&(_, ty, _)| matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::F32 | Ty::F64))
                        });
                        for &(reg, _, v) in &call_info.args {
                            let aloc = ptrs.loc_of_ptr(v, 0, 1);
                            let MemBase::Slot(s) = aloc.base else { continue };
                            let orig = ptrs.slot_origin_off(v);
                            let acc_max = match (ca_opt, reg) {
                                (Some(ca), AbiReg::Gpr(r)) if aloc.off >= 0 => ca.arg_access_max_bytes(r),
                                _ => None,
                            };
                            let arg_nc = matches!((ca_opt, reg), (Some(ca), AbiReg::Gpr(r)) if ca.arg_no_capture(r));
                            for (ci, (_, locs)) in cands.iter().enumerate() {
                                if !cand_ok[ci] {
                                    continue;
                                }
                                for &(ls, loff) in locs {
                                    if ls != s {
                                        continue;
                                    }
                                    let clo = loff as i64;
                                    let chi = clo + 8;
                                    // Disjoint: callee arg starts at a strictly higher local offset.
                                    if orig > 0 && chi <= orig {
                                        continue;
                                    }
                                    // Disjoint: callee proves exact read+write access bound not overlapping `[clo..chi)`.
                                    if let Some(max_b) = acc_max {
                                        let ahi = aloc.off.saturating_add(max_b as i64);
                                        if max_b == 0 || ahi <= clo || chi <= aloc.off {
                                            continue;
                                        }
                                    }
                                    if ro_no_ptr_ret && arg_nc {
                                        continue;
                                    }
                                    cand_ok[ci] = false;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            match &blk.term {
                Terminator::TailCall { args, .. } | Terminator::Ret(args) => {
                    for &(_, _, v) in args {
                        let aloc = ptrs.loc_of_ptr(v, 0, 1);
                        let MemBase::Slot(s) = aloc.base else { continue };
                        let orig = ptrs.slot_origin_off(v);
                        for (ci, (_, locs)) in cands.iter().enumerate() {
                            if !cand_ok[ci] {
                                continue;
                            }
                            if locs.iter().any(|&(ls, loff)| {
                                ls == s && !(orig > 0 && (loff as i64) + 8 <= orig)
                            }) {
                                cand_ok[ci] = false;
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // Apply all already-disqualified candidates BEFORE the fixed-point cascade so lowered `min_cap`
        // immediately disqualifies any sibling candidate stored at or above the new `min_cap`!
        for (ci, (val, _)) in cands.iter().enumerate() {
            if !cand_ok[ci] {
                mark_cap(*val, false, ptrs, &mut min_cap);
            }
        }
        loop {
            let mut ch = false;
            for (ci, (val, locs)) in cands.iter().enumerate() {
                if !cand_ok[ci] {
                    continue;
                }
                if locs.iter().any(|&(ls, loff)| (loff as u64) + 8 > min_cap[ls.index()] as u64) {
                    cand_ok[ci] = false;
                    mark_cap(*val, false, ptrs, &mut min_cap);
                    ch = true;
                }
            }
            if !ch {
                break;
            }
        }
    }
    min_cap
}

/// Computes strict per-slot `uncaptured[s]`: true iff the entire `StackSlot` `s` is NEVER stored into any other
/// slot/memory (even a `READ_ONLY` closure struct), returned, or passed to a non-`no_capture` call.
/// Sound for both write-aliasing AND read-liveness / DSE (`dead_store_elim`)!
pub(crate) fn compute_uncaptured_slots(f: &SsaFn, ptrs: &PtrTable, attrs: Option<&[FnAttrs]>) -> Vec<bool> {
    compute_slot_min_cap_off_opts(f, ptrs, attrs, false, None).into_iter().map(|c| c == u32::MAX).collect()
}

#[inline]
pub(crate) fn is_loc_uncaptured(f: &SsaFn, loc: MemLoc, slot_min_cap: &[u32]) -> bool {
    match loc.base {
        MemBase::Slot(s) => {
            !f.slots[s.index()].escaped
                || (loc.off >= 0
                    && (loc.off as u64).saturating_add(loc.size as u64) <= slot_min_cap[s.index()] as u64)
        }
        _ => false,
    }
}

#[cfg(test)]
fn forward_and_rle(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> bool {
    let mut cfg_cache = None;
    forward_and_rle_with_ro(f, attrs, None, &mut cfg_cache)
}

fn forward_and_rle_with_ro(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    ro_data: Option<&crate::sccp::ReadOnlyData<'_>>,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> bool {
    crate::check::pass(f, "mem_opt.forward", |f| forward_and_rle_pass(f, attrs, ro_data, cfg_cache))
}

fn forward_and_rle_pass(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    ro_data: Option<&crate::sccp::ReadOnlyData<'_>>,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> bool {
    let has_load = f.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            matches!(
                i,
                Inst::Load { .. } | Inst::SlotLoad { .. } | Inst::LoadIdx { .. } | Inst::VecLoad { .. }
            )
        })
    });
    if !has_load {
        return false;
    }
    let (dom, preds) = cfg_cache
        .take()
        .filter(|(d, _)| d.idom.len() == f.blocks.len())
        .unwrap_or_else(|| DomTree::compute_with_preds(f));
    if dom.rpo.is_empty() {
        *cfg_cache = Some((dom, preds));
        return false;
    }
    let ptrs = PtrTable::build_with_rpo_and_ro(f, &dom.rpo, ro_data);
    let na_info = NoaliasParamInfo::build(f, &dom.rpo, attrs);
    let nv = f.val_ty.len();
    let mut repl: Vec<Val> = (0..nv as u32).map(Val).collect();
    let mut cval: Vec<Option<u64>> = vec![None; nv];
    let mut vec_const: Vec<Option<(u64, u64)>> = vec![None; nv];
    for &bb in &dom.rpo {
        for inst in &f.blocks[bb.index()].insts {
            match *inst {
                Inst::Const { dst, ty, val } if ty.is_scalar_gpr() => {
                    cval[dst.index()] = Some(val & ty.mask_u64());
                }
                Inst::VecConst { dst, lo, hi } => {
                    vec_const[dst.index()] = Some((lo, hi));
                }
                Inst::VecSplat { dst, elem, src } => {
                    if let Some(k) = cval[src.index()] {
                        let w = match elem {
                            VecElem::I8 => (k & 0xFF).wrapping_mul(0x0101_0101_0101_0101),
                            VecElem::I16 => (k & 0xFFFF).wrapping_mul(0x0001_0001_0001_0001),
                            VecElem::I32 | VecElem::F32 => {
                                let lo32 = k & 0xFFFF_FFFF;
                                lo32 | (lo32 << 32)
                            }
                            VecElem::I64 | VecElem::F64 => k,
                        };
                        vec_const[dst.index()] = Some((w, w));
                    }
                }
                Inst::Copy { dst, src, .. } => {
                    cval[dst.index()] = cval[src.index()];
                    vec_const[dst.index()] = vec_const[src.index()];
                }
                Inst::Bitcast { dst, dst_ty, src }
                    if dst_ty.is_scalar_gpr() && f.val_ty[src.index()].bytes() == dst_ty.bytes() =>
                {
                    cval[dst.index()] = cval[src.index()];
                }
                _ => {}
            }
        }
    }
    let mut changed = false;

    fn resolve(v: Val, repl: &[Val]) -> Val {
        if !v.is_valid() {
            return v;
        }
        let mut cur = v;
        for _ in 0..32 {
            let next = repl[cur.index()];
            if next == cur {
                break;
            }
            cur = next;
        }
        cur
    }

    let nb = f.blocks.len();
    let ns = f.slots.len();
    // Precompute per-block memory write / lpad-call summary + per-slot write count + interprocedural
    // `no_capture` slot escape & live-mutation counts for sound cross-block / cross-loop forwarding!
    let mut blk_writes_mem = vec![false; nb];
    let mut blk_has_atomic_load = vec![false; nb];
    let mut blk_has_ro_call = vec![false; nb];
    let mut fn_readonly_heap = true;
    let mut blk_has_lpad = vec![false; nb];
    let mut any_lpad = false;
    let mut slot_write_cnt = vec![0u32; ns];
    let mut slot_write_blk = vec![u32::MAX; ns];
    let mut sole_write_site: Vec<Option<(u32, u32)>> = vec![None; ns];
    let slot_min_cap = compute_slot_min_cap_off_with_preds(f, &ptrs, attrs, Some(&preds));
    let slot_uncaptured = compute_uncaptured_slots(f, &ptrs, attrs);
    let record_slot_write = |si: usize, bi: u32, ii: u32, cnt: &mut [u32], blk: &mut [u32], site: &mut [Option<(u32, u32)>]| {
        cnt[si] = cnt[si].saturating_add(1);
        if blk[si] == u32::MAX {
            blk[si] = bi;
            site[si] = Some((bi, ii));
        } else if blk[si] == bi {
            if let Some((_, prev_ii)) = site[si]
                && ii > prev_ii
            {
                site[si] = Some((bi, ii));
            }
        } else {
            blk[si] = u32::MAX - 1;
            site[si] = None;
        }
    };

    // Track calls that receive an uncaptured slot so we can count only LIVE mutating calls (ignoring dead
    // post-read `drop_in_place` calls at function exit / unwind-only landing pads!).
    let mut uncap_mut_calls: Vec<(usize, usize, usize)> = Vec::new(); // (slot_idx, bi, ii)
    for (bi, blk) in f.blocks.iter().enumerate() {
        for (ii, inst) in blk.insts.iter().enumerate() {
            let writes = match inst {
                Inst::Call(ci) => {
                    if ci.lpad.is_some() {
                        blk_has_lpad[bi] = true;
                        any_lpad = true;
                    }
                    let cw = call_may_write_mem(ci, attrs);
                    let is_nomem = matches!(
                        ci.target,
                        CallTarget::Direct(cid) if attrs.and_then(|a| a.get(cid as usize)).is_some_and(|a| a.is_nomem())
                    );
                    if !is_nomem {
                        fn_readonly_heap = false;
                        if !cw {
                            blk_has_ro_call[bi] = true;
                        }
                    }
                    if cw && ns > 0 {
                        let callee_a = match ci.target {
                            CallTarget::Direct(cid) => attrs.and_then(|a| a.get(cid as usize)).copied(),
                            _ => None,
                        };
                        let mut seen: [u32; 8] = [u32::MAX; 8];
                        let mut n_seen = 0usize;
                        for &(reg, _, v) in &ci.args {
                            if let MemBase::Slot(s) = ptrs.loc_of_ptr(v, 0, 1).base
                                && (!f.slots[s.index()].escaped || slot_min_cap[s.index()] > 0)
                                && !matches!((callee_a, reg), (Some(ca), AbiReg::Gpr(r)) if ca.arg_readonly(r))
                                && !seen[..n_seen].contains(&s.0)
                            {
                                if n_seen < 8 {
                                    seen[n_seen] = s.0;
                                    n_seen += 1;
                                }
                                if !f.slots[s.index()].escaped || slot_uncaptured[s.index()] {
                                    uncap_mut_calls.push((s.index(), bi, ii));
                                } else {
                                    // Partially-captured or RO-closure-deferred slot (`slot_min_cap[s] > 0` but
                                    // `!slot_uncaptured[s]`): ALWAYS count every mutating call directly in
                                    // `slot_write_cnt[s]` so `clear_on_merge` never sees a stale `slot_write_cnt == 0`
                                    // (or `1`) and forwards a pre-loop `sret_zero` (`Vec::with_capacity`) across a
                                    // loop `Vec::push`!
                                    record_slot_write(
                                        s.index(),
                                        bi as u32,
                                        ii as u32,
                                        &mut slot_write_cnt,
                                        &mut slot_write_blk,
                                        &mut sole_write_site,
                                    );
                                }
                            }
                        }
                    }
                    cw
                }
                _ => {
                    let w = inst.may_write_mem();
                    match *inst {
                        Inst::AtomicLoad { .. } => {
                            blk_has_atomic_load[bi] = true;
                            fn_readonly_heap = false;
                        }
                        Inst::AtomicStore { .. }
                        | Inst::AtomicRmw { .. }
                        | Inst::AtomicCas { .. }
                        | Inst::Fence { .. } => {
                            fn_readonly_heap = false;
                        }
                        Inst::Store { ty, ptr, off, .. } => {
                            let wloc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                            if !is_loc_uncaptured(f, wloc, &slot_min_cap) {
                                fn_readonly_heap = false;
                            }
                        }
                        Inst::SlotStore { ty, slot, off, .. } => {
                            let wloc = ptrs.loc_of_slot(slot, off, ty.bytes());
                            if !is_loc_uncaptured(f, wloc, &slot_min_cap) {
                                fn_readonly_heap = false;
                            }
                        }
                        Inst::SlotCopy { dst_slot, dst_off, len, .. } => {
                            let wloc = ptrs.loc_of_slot(dst_slot, dst_off, len);
                            if !is_loc_uncaptured(f, wloc, &slot_min_cap) {
                                fn_readonly_heap = false;
                            }
                        }
                        Inst::MemCpy { dst, len, .. } => {
                            let wloc = ptrs.loc_of_ptr(dst, 0, len);
                            if !is_loc_uncaptured(f, wloc, &slot_min_cap) {
                                fn_readonly_heap = false;
                            }
                        }
                        Inst::VecStore { ptr, off, .. } => {
                            let wloc = ptrs.loc_of_ptr(ptr, off, 16);
                            if !is_loc_uncaptured(f, wloc, &slot_min_cap) {
                                fn_readonly_heap = false;
                            }
                        }
                        Inst::StoreIdx { base, .. } => {
                            let whole_uncap = matches!(
                                ptrs.info.get(base.index()).map_or(MemBase::Ptr(base), |x| x.0),
                                MemBase::Slot(ws) if !f.slots[ws.index()].escaped || slot_min_cap[ws.index()] == u32::MAX
                            );
                            if !whole_uncap {
                                fn_readonly_heap = false;
                            }
                        }
                        _ if w => {
                            fn_readonly_heap = false;
                        }
                        _ => {}
                    }
                    w
                }
            };
            if writes {
                blk_writes_mem[bi] = true;
            }
            let written_slot = match *inst {
                Inst::SlotStore { slot, .. } => Some(slot),
                Inst::SlotCopy { dst_slot, .. } => Some(dst_slot),
                Inst::Store { ptr, .. }
                | Inst::VecStore { ptr, .. }
                | Inst::AtomicStore { ptr, .. }
                | Inst::AtomicRmw { ptr, .. }
                | Inst::AtomicCas { ptr, .. } => match ptrs.loc_of_ptr(ptr, 0, 1).base {
                    MemBase::Slot(s) => Some(s),
                    _ => None,
                },
                Inst::MemCpy { dst, .. } => match ptrs.loc_of_ptr(dst, 0, 1).base {
                    MemBase::Slot(s) => Some(s),
                    _ => None,
                },
                Inst::StoreIdx { base, .. } => match ptrs.loc_of_ptr(base, 0, 1).base {
                    MemBase::Slot(s) => Some(s),
                    _ => None,
                },
                _ => None,
            };
            if let Some(s) = written_slot {
                record_slot_write(s.index(), bi as u32, ii as u32, &mut slot_write_cnt, &mut slot_write_blk, &mut sole_write_site);
            }
        }
    }

    let (unwind_only, reaches_ret) = if any_lpad {
        compute_unwind_info_with_preds(f, &preds)
    } else {
        (vec![false; nb], vec![false; nb])
    };
    let mut blk_has_catching_lpad = vec![false; nb];
    if any_lpad {
        for (bi, blk) in f.blocks.iter().enumerate() {
            for inst in &blk.insts {
                if let Inst::Call(ci) = inst
                    && let Some(lp) = ci.lpad
                    && !unwind_only[lp.index()]
                {
                    blk_has_catching_lpad[bi] = true;
                    break;
                }
            }
        }
    }

    if !uncap_mut_calls.is_empty() {
        // For each distinct uncaptured slot mentioned in mutating calls, check whether each call can reach
        // any subsequent read/use of that slot; dead exit/unwind `drop_in_place` calls do not increment `slot_write_cnt`!
        let mut by_slot: FxMap<usize, Vec<(usize, usize)>> = FxMap::default();
        for (si, bi, ii) in uncap_mut_calls {
            by_slot.entry(si).or_default().push((bi, ii));
        }
        let mut blk_uses_s = vec![false; nb];
        let mut reaches_use = vec![false; nb];
        let mut work: Vec<usize> = Vec::new();
        for (si, sites) in by_slot {
            if slot_write_blk[si] == u32::MAX - 1 {
                continue;
            }
            // Fast path: if there's only 1 mutating call and 0 direct writes, it's already count 1!
            if slot_write_cnt[si] == 0 && sites.len() == 1 {
                record_slot_write(
                    si,
                    sites[0].0 as u32,
                    sites[0].1 as u32,
                    &mut slot_write_cnt,
                    &mut slot_write_blk,
                    &mut sole_write_site,
                );
                continue;
            }
            blk_uses_s.fill(false);
            reaches_use.fill(false);
            work.clear();
            let slot_id = SlotId(si as u32);
            let inst_reads_slot = |inst: &Inst| -> bool {
                match *inst {
                    Inst::SlotLoad { slot, .. } => slot == slot_id,
                    Inst::SlotCopy { src_slot, .. } => src_slot == slot_id,
                    Inst::Load { ptr, .. }
                    | Inst::VecLoad { ptr, .. }
                    | Inst::AtomicLoad { ptr, .. }
                    | Inst::AtomicRmw { ptr, .. }
                    | Inst::AtomicCas { ptr, .. } => {
                        ptrs.loc_of_ptr(ptr, 0, 1).base == MemBase::Slot(slot_id)
                    }
                    Inst::LoadIdx { base, .. } => ptrs.loc_of_ptr(base, 0, 1).base == MemBase::Slot(slot_id),
                    Inst::MemCpy { src, .. } => ptrs.loc_of_ptr(src, 0, 1).base == MemBase::Slot(slot_id),
                    Inst::Call(ref ci) => {
                        ci.args.iter().any(|&(_, _, v)| ptrs.loc_of_ptr(v, 0, 1).base == MemBase::Slot(slot_id))
                    }
                    _ => false,
                }
            };
            let term_reads_slot = |term: &Terminator| -> bool {
                matches!(term, Terminator::TailCall { args, .. }
                    if args.iter().any(|&(_, _, v)| ptrs.loc_of_ptr(v, 0, 1).base == MemBase::Slot(slot_id)))
            };
            for (bi, blk) in f.blocks.iter().enumerate() {
                if !unwind_only[bi] && (blk.insts.iter().any(inst_reads_slot) || term_reads_slot(&blk.term)) {
                    blk_uses_s[bi] = true;
                }
            }
            // Backward BFS: `reaches_use[b]` = some successor of `b` contains or can reach a non-unwind read of `slot_id`.
            for bi in 0..nb {
                if blk_uses_s[bi] {
                    for &p in &preds[bi] {
                        let pi = p.index();
                        if !reaches_use[pi] {
                            reaches_use[pi] = true;
                            work.push(pi);
                        }
                    }
                }
            }
            while let Some(b) = work.pop() {
                for &p in &preds[b] {
                    let pi = p.index();
                    if !reaches_use[pi] {
                        reaches_use[pi] = true;
                        work.push(pi);
                    }
                }
            }
            for (bi, ii) in sites {
                let tail_reads = term_reads_slot(&f.blocks[bi].term);
                let live_after = if unwind_only[bi] {
                    tail_reads || f.blocks[bi].insts[ii + 1..].iter().any(inst_reads_slot)
                } else {
                    reaches_use[bi] || tail_reads || f.blocks[bi].insts[ii + 1..].iter().any(inst_reads_slot)
                };
                if live_after {
                    record_slot_write(
                        si,
                        bi as u32,
                        ii as u32,
                        &mut slot_write_cnt,
                        &mut slot_write_blk,
                        &mut sole_write_site,
                    );
                }
            }
        }
    }

    // Identify once-written read-only-after-init slots (`slot_once_written[s] == Some((w_bi, w_ii))`):
    // unescaped/uncaptured slot with `slot_write_cnt == 1` whose sole live write block `w_bi` is NOT in any CFG
    // cycle and has NO catching landing pad. Every load of `s` dominated by `(w_bi, w_ii)` is then 100% invariant
    // Identify once-written read-only-after-init slots (`slot_once_written[s] == Some((w_bi, w_ii))`) AND per-field
    // once-written subranges (`field_once_written[(s, off)] == (w_bi, w_ii)`) inside shared `lift.rs` frame slots
    // (e.g. all 17 parallel `vec![init; ns]`s in `mem2reg::run` at disjoint offsets `#0x50`, `#0x68`, `#0x80` of `s0`,
    // plus scalar locals like `n_slots` at `#0x950`!).
    let mut slot_once_written: Vec<Option<(u32, u32)>> = vec![None; ns];
    let mut field_once_written: FxMap<(u32, u32), (u32, u32)> = FxMap::default();
    if ns > 0 {
        let mut blk_in_cycle: Vec<Option<bool>> = vec![None; nb];
        let mut seen = vec![false; nb];
        let mut q: Vec<usize> = Vec::new();
        let mut is_in_cycle = |wbi: usize| -> bool {
            match blk_in_cycle[wbi] {
                Some(v) => v,
                None => {
                    seen.fill(false);
                    q.clear();
                    f.blocks[wbi].for_each_succ(|s| {
                        let s_i = s.index();
                        if s_i < nb && !seen[s_i] {
                            seen[s_i] = true;
                            q.push(s_i);
                        }
                    });
                    let mut found = false;
                    while let Some(cur) = q.pop() {
                        if cur == wbi {
                            found = true;
                            break;
                        }
                        f.blocks[cur].for_each_succ(|s| {
                            let s_i = s.index();
                            if s_i < nb && !seen[s_i] {
                                seen[s_i] = true;
                                q.push(s_i);
                            }
                        });
                    }
                    blk_in_cycle[wbi] = Some(found);
                    found
                }
            }
        };
        for si in 0..ns {
            if slot_write_cnt[si] == 0
                || slot_write_blk[si] >= u32::MAX - 1
                || (f.slots[si].escaped && !slot_uncaptured[si])
            {
                continue;
            }
            let Some((wb, wi)) = sole_write_site[si] else { continue };
            let wbi = wb as usize;
            if blk_has_catching_lpad[wbi] {
                continue;
            }
            if !is_in_cycle(wbi) {
                slot_once_written[si] = Some((wb, wi));
            }
        }

        // Per-field once-written analysis for shared multi-object `frame_slot`s (`slot_once_written[si].is_none()`
        // and `slot_min_cap[si] > 0`): tracks individual 8-byte fields initialized by `sret` calls (`from_elem`,
        // `with_capacity_in`, `extend_with`) or direct 8-byte stores (`n_slots`) so disjoint `Vec`s in the same
        // frame slot never clobber each other across loops and merges!
        let mut cand_by_slot: FxMap<u32, Vec<(u32, u32, u32)>> = FxMap::default(); // slot -> Vec<(off, w_blk, last_ii)>
        let mut n_cands = 0usize;
        let add_cand = |s: SlotId, off: i64, cands: &mut FxMap<u32, Vec<(u32, u32, u32)>>, cnt: &mut usize| {
            let si = s.index();
            if *cnt >= 512
                || !f.slots[si].escaped
                || slot_once_written[si].is_some()
                || off < 0
                || (off as u64).saturating_add(8) > slot_min_cap[si] as u64
            {
                return;
            }
            let off_u = off as u32;
            let entry = cands.entry(s.0).or_default();
            if !entry.iter().any(|&(o, _, _)| o == off_u) {
                entry.push((off_u, u32::MAX, 0));
                *cnt += 1;
            }
        };
        if attrs.is_some() {
            // Pass 1: prioritize `sret` (`from_elem`/`with_capacity_in`/`extend_with`) fields so they are never
            // starved by ordinary scalar `SlotStore`s in large functions like `mem2reg::run`!
            for blk in &f.blocks {
                for inst in &blk.insts {
                    if let Inst::Call(ref ci) = *inst
                        && let CallTarget::Direct(cid) = ci.target
                        && let Some(&ca) = attrs.and_then(|a| a.get(cid as usize))
                    {
                        if let Some((zg, zmask)) = ca.sret_zero_effect()
                            && let Some(&(_, _, sv)) = ci.args.iter().find(|&&(r, _, _)| r == AbiReg::Gpr(zg))
                        {
                            let base = ptrs.loc_of_ptr(sv, 0, 8);
                            if let MemBase::Slot(s) = base.base {
                                for w in 0..8i64 {
                                    if (zmask & (1u8 << w)) != 0 {
                                        add_cand(s, base.off + w * 8, &mut cand_by_slot, &mut n_cands);
                                    }
                                }
                            }
                        }
                        if let Some((_, sc, wmask)) = ca.sret_param_effect()
                            && let Some(&(_, _, sv)) =
                                ci.args.iter().find(|&&(r, _, _)| r == AbiReg::Gpr(sc.sret_gpr))
                        {
                            let base = ptrs.loc_of_ptr(sv, 0, 8);
                            if let MemBase::Slot(s) = base.base {
                                add_cand(s, base.off + sc.off as i64, &mut cand_by_slot, &mut n_cands);
                                for w in 0..8i64 {
                                    if (wmask & (1u8 << w)) != 0 {
                                        add_cand(s, base.off + w * 8, &mut cand_by_slot, &mut n_cands);
                                    }
                                }
                                // Also track sibling `Vec` header words (`ptr`/`cap`/`len` at +0, +8, +16)
                                // when `from_elem` writes a 24B `Vec` so `vec.ptr` is hoisted too!
                                if sc.off == 16 && ca.arg_write_max_bytes(sc.sret_gpr) == Some(24) {
                                    add_cand(s, base.off, &mut cand_by_slot, &mut n_cands);
                                    add_cand(s, base.off + 8, &mut cand_by_slot, &mut n_cands);
                                }
                            }
                        }
                    }
                }
            }
            // Pass 2: 8-byte scalar `SlotStore`/`Store` candidates (`n_slots`, etc.).
            for blk in &f.blocks {
                for inst in &blk.insts {
                    if n_cands >= 512 {
                        break;
                    }
                    match *inst {
                        Inst::SlotStore { ty, slot, off, .. } if ty.bytes() == 8 => {
                            add_cand(slot, off as i64, &mut cand_by_slot, &mut n_cands);
                        }
                        Inst::Store { ty, ptr, off, .. } if ty.bytes() == 8 => {
                            let loc = ptrs.loc_of_ptr(ptr, off, 8);
                            if let MemBase::Slot(s) = loc.base {
                                add_cand(s, loc.off, &mut cand_by_slot, &mut n_cands);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        if !cand_by_slot.is_empty() {
            let rec_field_write = |item: &mut (u32, u32, u32), bi: u32, ii: u32| {
                if item.1 == u32::MAX {
                    item.1 = bi;
                    item.2 = ii;
                } else if item.1 == bi {
                    if ii > item.2 {
                        item.2 = ii;
                    }
                } else {
                    item.1 = u32::MAX - 1;
                }
            };
            for (bi, blk) in f.blocks.iter().enumerate() {
                let bi_u = bi as u32;
                for (ii, inst) in blk.insts.iter().enumerate() {
                    let ii_u = ii as u32;
                    match *inst {
                        Inst::SlotStore { ty, slot, off, .. } => {
                            if let Some(list) = cand_by_slot.get_mut(&slot.0) {
                                let wlo = off as i64;
                                let whi = wlo.saturating_add(ty.bytes() as i64);
                                for item in list {
                                    let flo = item.0 as i64;
                                    if flo < whi && wlo < flo + 8 {
                                        rec_field_write(item, bi_u, ii_u);
                                    }
                                }
                            }
                        }
                        Inst::SlotCopy { dst_slot, dst_off, len, .. } => {
                            if let Some(list) = cand_by_slot.get_mut(&dst_slot.0) {
                                let wlo = dst_off as i64;
                                let whi = wlo.saturating_add(len as i64);
                                for item in list {
                                    let flo = item.0 as i64;
                                    if flo < whi && wlo < flo + 8 {
                                        rec_field_write(item, bi_u, ii_u);
                                    }
                                }
                            }
                        }
                        Inst::Store { ty, ptr, off, .. } => {
                            let loc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                            if let MemBase::Slot(s) = loc.base
                                && let Some(list) = cand_by_slot.get_mut(&s.0)
                            {
                                let wlo = loc.off;
                                let whi = loc.off.saturating_add(ty.bytes() as i64);
                                for item in list {
                                    let flo = item.0 as i64;
                                    if wlo < 0 || (flo < whi && wlo < flo + 8) {
                                        rec_field_write(item, bi_u, ii_u);
                                    }
                                }
                            }
                        }
                        Inst::VecStore { ptr, off, .. } => {
                            let loc = ptrs.loc_of_ptr(ptr, off, 16);
                            if let MemBase::Slot(s) = loc.base
                                && let Some(list) = cand_by_slot.get_mut(&s.0)
                            {
                                let wlo = loc.off;
                                let whi = loc.off.saturating_add(16);
                                for item in list {
                                    let flo = item.0 as i64;
                                    if wlo < 0 || (flo < whi && wlo < flo + 8) {
                                        rec_field_write(item, bi_u, ii_u);
                                    }
                                }
                            }
                        }
                        Inst::MemCpy { dst, len, .. } => {
                            let loc = ptrs.loc_of_ptr(dst, 0, len);
                            if let MemBase::Slot(s) = loc.base
                                && let Some(list) = cand_by_slot.get_mut(&s.0)
                            {
                                let wlo = loc.off;
                                let whi = loc.off.saturating_add(len as i64);
                                for item in list {
                                    let flo = item.0 as i64;
                                    if wlo < 0 || (flo < whi && wlo < flo + 8) {
                                        rec_field_write(item, bi_u, ii_u);
                                    }
                                }
                            }
                        }
                        Inst::StoreIdx { base, .. }
                        | Inst::AtomicStore { ptr: base, .. }
                        | Inst::AtomicRmw { ptr: base, .. }
                        | Inst::AtomicCas { ptr: base, .. } => {
                            if let MemBase::Slot(s) = ptrs.loc_of_ptr(base, 0, 1).base
                                && let Some(list) = cand_by_slot.get_mut(&s.0)
                            {
                                for item in list {
                                    item.1 = u32::MAX - 1;
                                }
                            }
                        }
                        Inst::Call(ref ci) => {
                            if call_may_write_mem(ci, attrs) {
                                let mut seen_s = [u32::MAX; 8];
                                let mut n_seen = 0usize;
                                for &(_, _, v) in &ci.args {
                                    if let MemBase::Slot(s) = ptrs.loc_of_ptr(v, 0, 1).base
                                        && !seen_s[..n_seen].contains(&s.0)
                                        && let Some(list) = cand_by_slot.get_mut(&s.0)
                                    {
                                        if n_seen < 8 {
                                            seen_s[n_seen] = s.0;
                                            n_seen += 1;
                                        }
                                        // Unwind-only calls with no later reads in this block can never affect any normal path.
                                        if unwind_only[bi] && !blk.insts[ii + 1..].iter().any(|ni| match *ni {
                                            Inst::SlotLoad { slot, .. } => slot == s,
                                            Inst::SlotCopy { src_slot, .. } => src_slot == s,
                                            Inst::Load { ptr, .. }
                                            | Inst::VecLoad { ptr, .. }
                                            | Inst::AtomicLoad { ptr, .. }
                                            | Inst::AtomicRmw { ptr, .. }
                                            | Inst::AtomicCas { ptr, .. } => {
                                                ptrs.loc_of_ptr(ptr, 0, 1).base == MemBase::Slot(s)
                                            }
                                            Inst::LoadIdx { base, .. } => {
                                                ptrs.loc_of_ptr(base, 0, 1).base == MemBase::Slot(s)
                                            }
                                            Inst::MemCpy { src, .. } => {
                                                ptrs.loc_of_ptr(src, 0, 1).base == MemBase::Slot(s)
                                            }
                                            Inst::Call(ref ci2) => ci2
                                                .args
                                                .iter()
                                                .any(|&(_, _, v2)| ptrs.loc_of_ptr(v2, 0, 1).base == MemBase::Slot(s)),
                                            _ => false,
                                        }) {
                                            continue;
                                        }
                                        for item in list {
                                            if item.1 != u32::MAX - 1
                                                && call_may_mutate_uncaptured_range(
                                                    ci,
                                                    s,
                                                    item.0 as i64,
                                                    8,
                                                    &ptrs,
                                                    attrs,
                                                )
                                            {
                                                rec_field_write(item, bi_u, ii_u);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            for (s_raw, list) in cand_by_slot {
                for (off, wb, wi) in list {
                    if wb < u32::MAX - 1 && !blk_has_catching_lpad[wb as usize] && !is_in_cycle(wb as usize) {
                        field_once_written.insert((s_raw, off), (wb, wi));
                    }
                }
            }
        }
    }

    #[derive(Clone, Default)]
    struct MemState {
        /// `(loc, ty, val, from_single_store)`: `from_single_store` is true ONLY when this entry was recorded
        /// directly by the sole live write (`SlotStore` or `sret_copy` `Call`) to a non-escaping or uncaptured slot
        /// (`slot_write_cnt == 1`) before any catching lpad exit — guaranteeing no later branch or merge can overwrite `loc`!
        known: Vec<(MemLoc, Ty, Val, bool)>,
        idx_known: FxMap<IdxKey, Val>,
        /// Active byte-identical non-overlapping copy pairs `(src, dst)` from `SlotCopy`/`MemCpy`
        /// (capped at 16) so post-copy `Load`/`SlotLoad` on either side forwards to the peer side!
        copies: Vec<(MemLoc, MemLoc)>,
        /// Wave 127 (`#3145`): Active freshly zero-initialized heap allocations (`FnAttrs::RET_ZEROED`)
        /// `(alloc_root, written_byte_mask_0_63)` so untouched scalar loads in `[0..64)` fold to `0`!
        zeroed_ptrs: Vec<(Val, u64)>,
    }

    #[inline]
    fn idx_bases_disjoint(f: &SsaFn, na_info: &NoaliasParamInfo, kb: MemBase, wb: MemBase, is_call: bool) -> bool {
        if is_call && let MemBase::Slot(ws) = wb {
            return kb != MemBase::Slot(ws);
        }
        match (kb, wb) {
            (MemBase::Slot(s), wb) if !is_call && !f.slots[s.index()].escaped && wb != MemBase::Slot(s) => true,
            (MemBase::Slot(_), MemBase::Global(_)) | (MemBase::Global(_), MemBase::Slot(_)) if !is_call => true,
            (MemBase::Param(p1), MemBase::Param(p2)) => {
                p1 != p2 && (f.param_noalias.contains(p1) || f.param_noalias.contains(p2))
            }
            (MemBase::Global(_), MemBase::Param(p)) => f.param_noalias.contains(p),
            (MemBase::Param(p), MemBase::Global(_)) if !is_call => f.param_noalias.contains(p),
            (MemBase::Ptr(v), MemBase::Param(p)) => na_info.is_disjoint_from_ptr(p, v) || na_info.is_unescaped_fresh_alloc(v),
            (MemBase::Param(p), MemBase::Ptr(v)) if !is_call => na_info.is_disjoint_from_ptr(p, v) || na_info.is_unescaped_fresh_alloc(v),
            (MemBase::Slot(_) | MemBase::Global(_) | MemBase::Param(_), MemBase::Ptr(r)) if na_info.is_unescaped_fresh_alloc(r) => true,
            (MemBase::Ptr(r), MemBase::Slot(_) | MemBase::Global(_)) if !is_call && na_info.is_unescaped_fresh_alloc(r) => true,
            (MemBase::Ptr(v), MemBase::Ptr(r)) if na_info.is_fresh_alloc(r) && na_info.is_disjoint_from_ptr(r, v) => true,
            (MemBase::Ptr(r), MemBase::Ptr(v)) if !is_call && na_info.is_fresh_alloc(r) && na_info.is_disjoint_from_ptr(r, v) => true,
            (MemBase::Slot(_), MemBase::Param(_)) => true,
            (MemBase::Param(_), MemBase::Slot(_)) if !is_call => true,
            _ => false,
        }
    }

    #[inline]
    fn byte_mask_0_63(off: i64, size: u32) -> Option<u64> {
        if off < 0 || size == 0 {
            return None;
        }
        let end = (off as u64).checked_add(size as u64)?;
        if end > 64 {
            return None;
        }
        let m = if size >= 64 { u64::MAX } else { (1u64 << size) - 1 };
        Some(m << (off as u64))
    }

    impl MemState {
        fn clear_on_merge(
            &mut self,
            f: &SsaFn,
            ptrs: &PtrTable,
            slot_write_cnt: &[u32],
            slot_min_cap: &[u32],
            keep_non_slot: bool,
        ) {
            // Sound merge retention: ONLY preserve read-only data / `PARAM_READONLY` loads, never-written
            // unescaped/uncaptured slots (`cnt == 0`), a value proven invariant by `slot_once_written` /
            // `field_once_written` (`from_single_store == true`), OR non-slot (`Param`/`Ptr`/`Global`) entries
            // when `keep_non_slot` proves no non-uncaptured write or synchronization occurred on any path to this merge!
            self.known.retain(|(loc, _, _, from_single_store)| {
                ptrs.is_readonly_loc(f, *loc)
                    || (keep_non_slot && !matches!(loc.base, MemBase::Slot(_)))
                    || matches!(
                        loc.base,
                        MemBase::Slot(s)
                            if is_loc_uncaptured(f, *loc, slot_min_cap)
                                && (slot_write_cnt[s.index()] == 0 || *from_single_store)
                    )
            });
            if keep_non_slot {
                self.idx_known.retain(|key, _| {
                    ptrs.is_readonly_ptr(key.base)
                        || !matches!(
                            ptrs.info.get(key.base.index()).map_or(MemBase::Ptr(key.base), |x| x.0),
                            MemBase::Slot(_)
                        )
                });
            } else {
                self.idx_known.retain(|key, _| {
                    ptrs.is_readonly_ptr(key.base)
                        || matches!(
                            ptrs.info.get(key.base.index()).map_or(MemBase::Ptr(key.base), |x| x.0),
                            MemBase::Slot(s) if !f.slots[s.index()].escaped && slot_write_cnt[s.index()] == 0
                        )
                });
            }
            self.zeroed_ptrs.clear();
            self.copies.clear();
        }

        fn kill_aliasing(
            &mut self,
            f: &SsaFn,
            wloc: MemLoc,
            ptrs: &PtrTable,
            na_info: &NoaliasParamInfo,
            slot_min_cap: &[u32],
        ) {
            self.known.retain(|(loc, _, _, _)| {
                ptrs.is_readonly_loc(f, *loc) || !na_info.may_alias_loc_ptrs(f, ptrs, *loc, wloc, slot_min_cap)
            });
            self.copies.retain(|&(a, b)| {
                !na_info.may_alias_loc_ptrs(f, ptrs, a, wloc, slot_min_cap)
                    && !na_info.may_alias_loc_ptrs(f, ptrs, b, wloc, slot_min_cap)
            });
            if !self.zeroed_ptrs.is_empty() {
                self.zeroed_ptrs.retain_mut(|(r, wmask)| {
                    if wloc.base == MemBase::Ptr(*r) {
                        if let Some(bm) = byte_mask_0_63(wloc.off, wloc.size) {
                            *wmask |= bm;
                            true
                        } else {
                            false
                        }
                    } else {
                        !na_info.may_alias_loc_ptrs(
                            f,
                            ptrs,
                            MemLoc { base: MemBase::Ptr(*r), off: 0, size: 64 },
                            wloc,
                            slot_min_cap,
                        )
                    }
                });
            }
            if let MemBase::Slot(ws) = wloc.base
                && is_loc_uncaptured(f, wloc, slot_min_cap)
            {
                self.idx_known.retain(|key, _| {
                    ptrs.is_readonly_ptr(key.base)
                        || ptrs.info.get(key.base.index()).map_or(MemBase::Ptr(key.base), |x| x.0) != MemBase::Slot(ws)
                });
            } else if !wloc.is_unescaped_slot(f) {
                self.idx_known.retain(|key, _| {
                    ptrs.is_readonly_ptr(key.base) || {
                        let kb = ptrs.info.get(key.base.index()).map_or(MemBase::Ptr(key.base), |x| x.0);
                        idx_bases_disjoint(f, na_info, kb, wloc.base, false)
                    }
                });
            }
        }

        fn kill_on_call(
            &mut self,
            f: &SsaFn,
            ci_opt: Option<&CallInfo>,
            ptrs: &PtrTable,
            na_info: &NoaliasParamInfo,
            attrs: Option<&[FnAttrs]>,
            slot_min_cap: &[u32],
        ) {
            if let Some(ci) = ci_opt
                && let Some((nw, wlocs)) = call_bounded_write_locs(f, ci, ptrs, attrs, slot_min_cap)
            {
                let loc_hit = |loc: MemLoc| -> bool {
                    for &(wbase, wlo, whi) in &wlocs[..nw] {
                        match wbase {
                            MemBase::Slot(ws) => {
                                if loc.base == MemBase::Slot(ws)
                                    && loc.off < whi
                                    && wlo < loc.off.saturating_add(loc.size as i64)
                                {
                                    return true;
                                }
                            }
                            MemBase::Param(wp) => match loc.base {
                                MemBase::Param(p2) if p2 == wp => {
                                    if loc.off < whi && wlo < loc.off.saturating_add(loc.size as i64) {
                                        return true;
                                    }
                                }
                                MemBase::Param(p2) => {
                                    if !f.param_noalias.contains(wp) && !f.param_noalias.contains(p2) {
                                        return true;
                                    }
                                }
                                MemBase::Slot(_) => {}
                                MemBase::Global(_) => {
                                    if !f.param_noalias.contains(wp) {
                                        return true;
                                    }
                                }
                                MemBase::Ptr(v) => {
                                    if !na_info.is_disjoint_from_ptr(wp, v) && !na_info.is_unescaped_fresh_alloc(v) {
                                        return true;
                                    }
                                }
                            },
                            MemBase::Ptr(wr) if na_info.is_unescaped_fresh_alloc(wr) => match loc.base {
                                MemBase::Ptr(v) if v == wr => {
                                    if loc.off < whi && wlo < loc.off.saturating_add(loc.size as i64) {
                                        return true;
                                    }
                                }
                                MemBase::Slot(_) | MemBase::Global(_) | MemBase::Param(_) => {}
                                MemBase::Ptr(v) if na_info.is_disjoint_from_ptr(wr, v) => {}
                                _ => return true,
                            },
                            _ => return true,
                        }
                    }
                    false
                };
                self.known.retain(|(loc, _, _, _)| ptrs.is_readonly_loc(f, *loc) || !loc_hit(*loc));
                self.copies.retain(|&(a, b)| !loc_hit(a) && !loc_hit(b));
                self.idx_known.retain(|key, _| {
                    ptrs.is_readonly_ptr(key.base) || {
                        let kb = ptrs.info.get(key.base.index()).map_or(MemBase::Ptr(key.base), |x| x.0);
                        wlocs[..nw].iter().all(|&(wb, _, _)| idx_bases_disjoint(f, na_info, kb, wb, true))
                    }
                });
                self.zeroed_ptrs
                    .retain(|&(r, _)| !loc_hit(MemLoc { base: MemBase::Ptr(r), off: 0, size: 64 }));
                return;
            }
            let loc_survives_call = |loc: MemLoc| -> bool {
                if ptrs.is_readonly_loc(f, loc) || loc.is_unescaped_slot(f) {
                    return true;
                }
                if let MemBase::Param(p) = loc.base
                    && f.param_noalias.contains(p)
                    && let Some(ci) = ci_opt
                    && !na_info.call_may_write_param(ci, p, attrs)
                {
                    return true;
                }
                if let MemBase::Ptr(r) = loc.base
                    && let Some(ci) = ci_opt
                {
                    if na_info.is_fresh_alloc(r) && !na_info.call_may_write_param(ci, r, attrs) {
                        return true;
                    }
                    if let Some(p) = ptrs.noalias_param_root(r) && !na_info.call_may_write_param(ci, p, attrs) {
                        return true;
                    }
                }
                if let MemBase::Slot(s) = loc.base
                    && is_loc_uncaptured(f, loc, slot_min_cap)
                    && let Some(ci) = ci_opt
                {
                    return !call_may_mutate_uncaptured_range(ci, s, loc.off, loc.size, ptrs, attrs);
                }
                false
            };
            self.known.retain(|(loc, _, _, _)| loc_survives_call(*loc));
            self.idx_known.retain(|key, _| {
                if ptrs.is_readonly_ptr(key.base) {
                    return true;
                }
                let kb = ptrs.info.get(key.base.index()).map_or(MemBase::Ptr(key.base), |x| x.0);
                match kb {
                    MemBase::Slot(s) => {
                        !f.slots[s.index()].escaped
                            || (slot_min_cap[s.index()] == u32::MAX
                                && ci_opt.is_some_and(|ci| {
                                    !call_may_mutate_uncaptured_range(
                                        ci,
                                        s,
                                        0,
                                        f.slots[s.index()].size,
                                        ptrs,
                                        attrs,
                                    )
                                }))
                    }
                    MemBase::Param(p) => {
                        f.param_noalias.contains(p)
                            && ci_opt.is_some_and(|ci| !na_info.call_may_write_param(ci, p, attrs))
                    }
                    MemBase::Ptr(r) => {
                        ci_opt.is_some_and(|ci| {
                            (na_info.is_fresh_alloc(r) && !na_info.call_may_write_param(ci, r, attrs))
                                || ptrs
                                    .noalias_param_root(r)
                                    .is_some_and(|p| !na_info.call_may_write_param(ci, p, attrs))
                        })
                    }
                    _ => false,
                }
            });
            self.copies.retain(|&(a, b)| loc_survives_call(a) && loc_survives_call(b));
            self.zeroed_ptrs.retain(|&(r, _)| {
                ci_opt.is_some_and(|ci| na_info.is_fresh_alloc(r) && !na_info.call_may_write_param(ci, r, attrs))
            });
        }

        fn kill_store_idx(
            &mut self,
            f: &SsaFn,
            base: Val,
            idx: Val,
            scale: u8,
            ptrs: &PtrTable,
            na_info: &NoaliasParamInfo,
            slot_min_cap: &[u32],
        ) {
            let wbase = ptrs.info.get(base.index()).map_or(MemBase::Ptr(base), |x| x.0);
            let w_whole_uncap_slot = match wbase {
                MemBase::Slot(ws)
                    if !f.slots[ws.index()].escaped || slot_min_cap[ws.index()] == u32::MAX =>
                {
                    Some(ws)
                }
                _ => None,
            };
            let base_disjoint_from_write = |loc_base: MemBase, loc_opt: Option<MemLoc>| -> bool {
                if let Some(loc) = loc_opt {
                    if ptrs.idx_strictly_above_loc(base, idx, scale, loc) {
                        return true;
                    }
                    if (loc.is_unescaped_slot(f) && loc_base != wbase)
                        || (matches!(loc_base, MemBase::Slot(_))
                            && loc_base != wbase
                            && is_loc_uncaptured(f, loc, slot_min_cap))
                    {
                        return true;
                    }
                }
                if w_whole_uncap_slot.is_some_and(|ws| loc_base != MemBase::Slot(ws)) {
                    return true;
                }
                if idx_bases_disjoint(f, na_info, loc_base, wbase, false) {
                    return true;
                }
                match (loc_base, wbase) {
                    (MemBase::Slot(s1), MemBase::Slot(s2)) => s1 != s2,
                    (MemBase::Global(g1), MemBase::Global(g2)) => !matches!(
                        (g1, g2),
                        (GlobalKind::Data(_), GlobalKind::Data(_))
                            | (GlobalKind::Rodata(_), GlobalKind::Rodata(_))
                            | (GlobalKind::Tls(_), GlobalKind::Tls(_))
                            | (GlobalKind::ExtDataGot(_), GlobalKind::ExtDataGot(_))
                    ),
                    _ => false,
                }
            };
            self.known.retain(|(loc, _, _, _)| {
                ptrs.is_readonly_loc(f, *loc) || base_disjoint_from_write(loc.base, Some(*loc))
            });
            self.idx_known.retain(|key, _| {
                if ptrs.is_readonly_ptr(key.base) {
                    return true;
                }
                let kb = ptrs.info.get(key.base.index()).map_or(MemBase::Ptr(key.base), |x| x.0);
                base_disjoint_from_write(kb, None)
            });
            self.copies.retain(|&(a, b)| {
                base_disjoint_from_write(a.base, Some(a)) && base_disjoint_from_write(b.base, Some(b))
            });
            self.zeroed_ptrs.retain(|&(r, _)| base_disjoint_from_write(MemBase::Ptr(r), None));
        }

        /// Acquire-synchronization kill (`AtomicLoad`, or `READ_ONLY` call inside a loop):
        /// concurrent Release stores may modify shared memory, but NEVER rodata, `PARAM_READONLY` freeze `&T`,
        /// uncaptured local stack ranges, or thread-private unescaped `RET_FRESH` allocations!
        fn kill_sync_non_uncap(
            &mut self,
            f: &SsaFn,
            ptrs: &PtrTable,
            na_info: &NoaliasParamInfo,
            slot_min_cap: &[u32],
        ) {
            let survives_sync = |loc: MemLoc| -> bool {
                ptrs.is_readonly_loc(f, loc)
                    || is_loc_uncaptured(f, loc, slot_min_cap)
                    || matches!(loc.base, MemBase::Ptr(r) if na_info.is_unescaped_fresh_alloc(r))
            };
            self.known.retain(|(loc, _, _, _)| survives_sync(*loc));
            self.copies.retain(|&(a, b)| survives_sync(a) && survives_sync(b));
            self.idx_known.retain(|key, _| {
                if ptrs.is_readonly_ptr(key.base) {
                    return true;
                }
                match ptrs.info.get(key.base.index()).map_or(MemBase::Ptr(key.base), |x| x.0) {
                    MemBase::Slot(s) => !f.slots[s.index()].escaped || slot_min_cap[s.index()] == u32::MAX,
                    MemBase::Ptr(r) => na_info.is_unescaped_fresh_alloc(r),
                    _ => false,
                }
            });
            self.zeroed_ptrs.retain(|&(r, _)| na_info.is_unescaped_fresh_alloc(r));
        }

        /// Applies the exact memory-kill effect of an intervening instruction `inst` along a path `idom -> B`.
        #[allow(clippy::too_many_arguments)]
        fn kill_for_inst(
            &mut self,
            f: &SsaFn,
            inst: &Inst,
            ptrs: &PtrTable,
            na_info: &NoaliasParamInfo,
            attrs: Option<&[FnAttrs]>,
            slot_min_cap: &[u32],
            in_loop: bool,
        ) {
            match *inst {
                Inst::Store { ty, ptr, off, .. } => {
                    self.kill_aliasing(f, ptrs.loc_of_ptr(ptr, off, ty.bytes()), ptrs, na_info, slot_min_cap);
                }
                Inst::SlotStore { ty, slot, off, .. } => {
                    self.kill_aliasing(f, ptrs.loc_of_slot(slot, off, ty.bytes()), ptrs, na_info, slot_min_cap);
                }
                Inst::SlotCopy { dst_slot, dst_off, len, .. } => {
                    self.kill_aliasing(f, ptrs.loc_of_slot(dst_slot, dst_off, len), ptrs, na_info, slot_min_cap);
                }
                Inst::MemCpy { dst, len, .. } => {
                    self.kill_aliasing(f, ptrs.loc_of_ptr(dst, 0, len), ptrs, na_info, slot_min_cap);
                }
                Inst::VecStore { ptr, off, .. } => {
                    self.kill_aliasing(f, ptrs.loc_of_ptr(ptr, off, 16), ptrs, na_info, slot_min_cap);
                }
                Inst::StoreIdx { base, idx, scale, .. } => {
                    self.kill_store_idx(f, base, idx, scale, ptrs, na_info, slot_min_cap);
                }
                Inst::Call(ref ci) => {
                    if call_may_write_mem(ci, attrs) {
                        self.kill_on_call(f, Some(ci), ptrs, na_info, attrs, slot_min_cap);
                    } else if in_loop {
                        let is_nomem = matches!(
                            ci.target,
                            CallTarget::Direct(cid)
                                if attrs.and_then(|a| a.get(cid as usize)).is_some_and(|a| a.is_nomem())
                        );
                        if !is_nomem {
                            self.kill_sync_non_uncap(f, ptrs, na_info, slot_min_cap);
                        }
                    }
                }
                Inst::AtomicLoad { .. } => {
                    self.kill_sync_non_uncap(f, ptrs, na_info, slot_min_cap);
                }
                Inst::AtomicStore { ty, ptr, .. }
                | Inst::AtomicRmw { ty, ptr, .. }
                | Inst::AtomicCas { ty, ptr, .. } => {
                    self.kill_aliasing(f, ptrs.loc_of_ptr(ptr, 0, ty.bytes()), ptrs, na_info, slot_min_cap);
                    self.kill_on_call(f, None, ptrs, na_info, attrs, slot_min_cap);
                }
                Inst::Fence { .. } => {
                    self.kill_on_call(f, None, ptrs, na_info, attrs, slot_min_cap);
                }
                _ if inst.may_write_mem() => {
                    self.kill_on_call(f, None, ptrs, na_info, attrs, slot_min_cap);
                }
                _ => {}
            }
        }

        fn is_untouched_zeroed_alloc(&self, loc: MemLoc) -> bool {
            if self.zeroed_ptrs.is_empty() {
                return false;
            }
            let MemBase::Ptr(r) = loc.base else {
                return false;
            };
            let Some(bm) = byte_mask_0_63(loc.off, loc.size) else {
                return false;
            };
            self.zeroed_ptrs.iter().any(|&(zr, wmask)| zr == r && (wmask & bm) == 0)
        }

        fn lookup(&self, loc: MemLoc, ty: Ty) -> Option<Val> {
            self.known
                .iter()
                .rev()
                .find(|&&(l, t, _, _)| l == loc && t == ty)
                .map(|&(_, _, v, _)| v)
        }

        /// Wave 126: True iff `sloc` and `wloc` are already proven byte-identical (same location or
        /// connected via active `MemCpy`/`SlotCopy`/`VecLoad->VecStore` copy pairs).
        fn are_copy_peers(&self, sloc: MemLoc, wloc: MemLoc) -> bool {
            if sloc == wloc {
                return true;
            }
            if self.copies.is_empty() || sloc.size != wloc.size {
                return false;
            }
            let (peers, n) = self.collect_copy_peers(sloc);
            peers[..n].contains(&wloc)
        }

        /// Wave 126: Same-size bitcast-compatible store-to-load forwarding (`I64 <-> Ptr`, `I64 <-> F64`, `I32 <-> F32`).
        fn lookup_bitcast(&self, loc: MemLoc, ty: Ty) -> Option<Val> {
            self.known
                .iter()
                .rev()
                .find(|&&(l, t, _, _)| {
                    l == loc
                        && t != ty
                        && matches!(
                            (t, ty),
                            (Ty::I64, Ty::Ptr)
                                | (Ty::Ptr, Ty::I64)
                                | (Ty::I64, Ty::F64)
                                | (Ty::F64, Ty::I64)
                                | (Ty::I32, Ty::F32)
                                | (Ty::F32, Ty::I32)
                        )
                })
                .map(|&(_, _, v, _)| v)
        }

        fn lookup_bitcast_via_copy(&self, loc: MemLoc, ty: Ty) -> Option<Val> {
            if self.copies.is_empty() {
                return None;
            }
            let (peers, n) = self.collect_copy_peers(loc);
            for &peer in &peers[..n] {
                if let Some(v) = self.lookup_bitcast(peer, ty) {
                    return Some(v);
                }
            }
            None
        }

        /// Wave 126: Extracts exact little-endian constant scalar bytes from a covering `VecConst` / `VecSplat(const)`
        /// `VecStore` (eliminates loads + 12-cycle partial-width store-forwarding stalls after 16B zero/const inits!).
        fn lookup_vec_const(&self, loc: MemLoc, ty: Ty, vec_const: &[Option<(u64, u64)>]) -> Option<u64> {
            if !ty.is_scalar_gpr() || loc.size == 0 || loc.size > 8 {
                return None;
            }
            let loc_end = loc.off.saturating_add(loc.size as i64);
            for &(l, t, v, _) in self.known.iter().rev() {
                if t != Ty::V128 || l.base != loc.base || l.off > loc.off || loc_end > l.off.saturating_add(16) {
                    continue;
                }
                if let Some((lo, hi)) = vec_const.get(v.index()).copied().flatten() {
                    let shift = ((loc.off - l.off) as u32) * 8;
                    let bits = u128::from(lo) | (u128::from(hi) << 64);
                    return Some(((bits >> shift) as u64) & ty.mask_u64());
                }
            }
            None
        }

        fn lookup_vec_const_via_copy(&self, loc: MemLoc, ty: Ty, vec_const: &[Option<(u64, u64)>]) -> Option<u64> {
            if self.copies.is_empty() || !ty.is_scalar_gpr() {
                return None;
            }
            let (peers, n) = self.collect_copy_peers(loc);
            for &peer in &peers[..n] {
                if let Some(k) = self.lookup_vec_const(peer, ty, vec_const) {
                    return Some(k);
                }
            }
            None
        }

        /// Wave 119 (#B): Collects up to 8 byte-identical peer locations reachable from `loc` across
        /// active `MemCpy`/`SlotCopy` pairs via bounded multi-hop BFS (up to 3 hops, zero heap allocations).
        fn collect_copy_peers(&self, loc: MemLoc) -> ([MemLoc; 8], usize) {
            let mut peers = [loc; 8];
            let mut n = 0usize;
            if self.copies.is_empty() {
                return (peers, 0);
            }
            // BFS frontier: index 0 is the seed `loc`; `peers[0..n]` are discovered peers (`!= loc`).
            let mut frontier = [loc; 9];
            let mut f_len = 1usize;
            let mut f_head = 0usize;
            let mut hops = [0u8; 9];
            while f_head < f_len {
                let cur = frontier[f_head];
                let cur_hop = hops[f_head];
                f_head += 1;
                if cur_hop >= 3 {
                    continue;
                }
                let cur_end = cur.off.saturating_add(cur.size as i64);
                for &(a, b) in self.copies.iter().rev() {
                    let next = if cur.base == a.base
                        && cur.off >= a.off
                        && cur_end <= a.off.saturating_add(a.size as i64)
                    {
                        MemLoc { base: b.base, off: b.off.saturating_add(cur.off - a.off), size: cur.size }
                    } else if cur.base == b.base
                        && cur.off >= b.off
                        && cur_end <= b.off.saturating_add(b.size as i64)
                    {
                        MemLoc { base: a.base, off: a.off.saturating_add(cur.off - b.off), size: cur.size }
                    } else {
                        continue;
                    };
                    if next == loc || peers[..n].contains(&next) {
                        continue;
                    }
                    if n < peers.len() {
                        peers[n] = next;
                        n += 1;
                    }
                    if f_len < frontier.len() {
                        frontier[f_len] = next;
                        hops[f_len] = cur_hop + 1;
                        f_len += 1;
                    }
                    if n == peers.len() {
                        return (peers, n);
                    }
                }
            }
            (peers, n)
        }

        /// Translates `loc` across active byte-identical `(src, dst)` copy chains (up to 3 hops, either direction)
        /// and checks exact known values on peer sides!
        fn lookup_via_copy(&self, loc: MemLoc, ty: Ty) -> Option<Val> {
            let (peers, n) = self.collect_copy_peers(loc);
            for &peer in &peers[..n] {
                if let Some(v) = self.lookup(peer, ty) {
                    return Some(v);
                }
            }
            None
        }

        /// Translates a narrow scalar GPR load across active byte-identical `(src, dst)` copy chains (up to 3 hops)
        /// and checks wider known values on peer sides (`lookup_narrow`).
        fn lookup_narrow_via_copy(&self, loc: MemLoc, ty: Ty) -> Option<(Ty, Val, u32)> {
            if self.copies.is_empty() || !ty.is_scalar_gpr() {
                return None;
            }
            let (peers, n) = self.collect_copy_peers(loc);
            for &peer in &peers[..n] {
                if let Some(res) = self.lookup_narrow(peer, ty) {
                    return Some(res);
                }
            }
            None
        }

        /// Wave 119 (#B): Translates a composed/straddling load (`2×I32 -> I64`, `4×I8 -> I32`, `Option<(u64,u64)>`)
        /// across active byte-identical `MemCpy`/`SlotCopy` chains!
        fn lookup_composed_via_copy(&self, loc: MemLoc, ty: Ty, cval: &[Option<u64>]) -> Option<ComposedLoad> {
            if self.copies.is_empty() {
                return None;
            }
            let (peers, n) = self.collect_copy_peers(loc);
            for &peer in &peers[..n] {
                if let Some(comp) = self.lookup_composed(peer, ty, cval) {
                    return Some(comp);
                }
            }
            None
        }

        fn record_copy(&mut self, sloc: MemLoc, wloc: MemLoc) {
            if sloc.size == 0 || sloc.size != wloc.size || sloc == wloc {
                return;
            }
            if self.copies.iter().any(|&(a, b)| (a == sloc && b == wloc) || (a == wloc && b == sloc)) {
                return;
            }
            if self.copies.len() >= 24 {
                self.copies.remove(0);
            }
            self.copies.push((sloc, wloc));
        }

        /// Little-endian narrow-load forwarding: a wider scalar GPR stored containing `loc`
        /// (`l.off <= loc.off && loc.end <= l.end`) can be forwarded directly via optional `LShr` + `Trunc`!
        fn lookup_narrow(&self, loc: MemLoc, ty: Ty) -> Option<(Ty, Val, u32)> {
            if !ty.is_scalar_gpr() {
                return None;
            }
            let loc_end = loc.off.saturating_add(loc.size as i64);
            self.known
                .iter()
                .rev()
                .find(|&&(l, t, _, _)| {
                    l.base == loc.base
                        && t.is_scalar_gpr()
                        && t.bytes() > ty.bytes()
                        && l.off <= loc.off
                        && loc_end <= l.off.saturating_add(l.size as i64)
                })
                .map(|&(l, t, v, _)| (t, v, (loc.off - l.off) as u32))
        }

        /// Little-endian multi-piece sub-width store-to-load composition:
        /// - Folds `8×I8 -> I64`, `4×I8 -> I32`, `4×I16 -> I64`, etc. directly to `Inst::Const` when all covering
        ///   sub-stores are constants (e.g. `[0u8; 8]` in `hashbrown::Group::match_empty_or_deleted` -> `Const(0)`,
        ///   eliminating 8 `strb` + `ldr` 10-cycle store-forwarding stalls and unlocking 15->2 insn SWAR folding!).
        /// - Also composes up to 2 dynamic sub-pieces (+ optional constant bytes) via `ZExt` + `Shl` + `Or`
        ///   (subsuming `2×I8->I16`, `2×I16->I32`, `2×I32->I64`, and mixed `Option`/`Span` layouts).
        fn lookup_composed(
            &self,
            loc: MemLoc,
            ty: Ty,
            cval: &[Option<u64>],
        ) -> Option<ComposedLoad> {
            let sz = match ty {
                Ty::I16 => 2usize,
                Ty::I32 => 4,
                Ty::I64 | Ty::Ptr => 8,
                _ => return None,
            };
            let full_mask: u8 = if sz == 8 { 0xFF } else { ((1u16 << sz) - 1) as u8 };
            let mut covered = 0u8;
            let mut const_acc = 0u64;
            let mut dyn_pieces = [(0u8, Ty::I8, Val::INVALID); 2];
            let mut n_dyn = 0usize;
            for &(l, t, v, _) in self.known.iter().rev() {
                if l.base != loc.base || !t.is_scalar_gpr() || l.off < loc.off {
                    continue;
                }
                let es = l.size as usize;
                if es == 0 || es >= sz {
                    continue;
                }
                let rel = (l.off - loc.off) as usize;
                if rel + es > sz {
                    continue;
                }
                let bm = (((1u16 << es) - 1) << rel) as u8;
                if (covered & bm) != 0 {
                    continue;
                }
                if let Some(k) = cval.get(v.index()).copied().flatten() {
                    const_acc |= (k & t.mask_u64()) << (rel * 8);
                    covered |= bm;
                } else if n_dyn < 2 && ty != Ty::Ptr {
                    dyn_pieces[n_dyn] = (rel as u8, t, v);
                    n_dyn += 1;
                    covered |= bm;
                }
                if covered == full_mask {
                    return Some(if n_dyn == 0 {
                        ComposedLoad::Const(const_acc)
                    } else {
                        ComposedLoad::Mixed { const_acc, dyn_pieces, n_dyn }
                    });
                }
            }
            // Wave 101: Little-endian unaligned 8-byte load straddling two adjacent 8-byte scalar stores
            // (`[lo_off, lo_off+8)` and `[lo_off+8, lo_off+16)` with `lo_off < loc.off < lo_off+8`, e.g.
            // `Option<(u64, u64)>` returned in `(x0, x1, x2)` -> `(x0 >> 8) | (x1 << 56)` in 2 insns instead of 10!).
            // Soundness: `kill_aliasing` removes any overlapping entry on every intervening write, so both entries
            // remaining in `self.known` hold the exact live bytes of `[lo_off, lo_off+16)`.
            if sz == 8 {
                for &(l_lo, t_lo, v_lo, _) in self.known.iter().rev() {
                    if l_lo.base != loc.base
                        || l_lo.size != 8
                        || !matches!(t_lo, Ty::I64 | Ty::Ptr)
                        || l_lo.off >= loc.off
                        || l_lo.off.saturating_add(8) <= loc.off
                    {
                        continue;
                    }
                    let shift_bytes = (loc.off - l_lo.off) as u8;
                    let hi_off = l_lo.off.saturating_add(8);
                    if let Some(&(_, t_hi, v_hi, _)) = self.known.iter().rev().find(|&&(l_hi, t_hi, _, _)| {
                        l_hi.base == loc.base
                            && l_hi.size == 8
                            && matches!(t_hi, Ty::I64 | Ty::Ptr)
                            && l_hi.off == hi_off
                    }) {
                        let lo_k = cval.get(v_lo.index()).copied().flatten();
                        let hi_k = cval.get(v_hi.index()).copied().flatten();
                        if let (Some(lk), Some(hk)) = (lo_k, hi_k) {
                            let sb = (shift_bytes as u32) * 8;
                            return Some(ComposedLoad::Const((lk >> sb) | (hk << (64 - sb))));
                        }
                        return Some(ComposedLoad::Straddle {
                            lo_v: v_lo,
                            lo_ty: t_lo,
                            hi_v: v_hi,
                            hi_ty: t_hi,
                            shift_bytes,
                        });
                    }
                }
            }
            None
        }

        /// Snapshots all known entries fully contained within `[src.off, src.off + len)` on `src.base`
        /// (AND any active copy-chain peers of `src`), translated onto `dst.base` at `dst.off + (entry.off - src.off)`
        /// for forwarding across `SlotCopy`/`MemCpy` even if `src` is later overwritten!
        fn snapshot_copy(&self, src: MemLoc, dst: MemLoc) -> Vec<(MemLoc, Ty, Val)> {
            let mut out: Vec<(MemLoc, Ty, Val)> = Vec::new();
            let mut scan = |s: MemLoc| {
                let s_end = s.off.saturating_add(s.size as i64);
                for &(l, t, v, _) in &self.known {
                    if l.base == s.base && l.off >= s.off && l.off.saturating_add(l.size as i64) <= s_end {
                        let rel = l.off - s.off;
                        let dst_l = MemLoc { base: dst.base, off: dst.off.saturating_add(rel), size: l.size };
                        if !out.iter().any(|&(el, et, _)| el == dst_l && et == t) {
                            out.push((dst_l, t, v));
                        }
                    }
                }
            };
            scan(src);
            let (peers, n_peers) = self.collect_copy_peers(src);
            for &peer in &peers[..n_peers] {
                scan(peer);
            }
            out
        }

        fn record(&mut self, loc: MemLoc, ty: Ty, val: Val, from_single_store: bool) {
            if let Some(entry) = self.known.iter_mut().find(|(l, t, _, _)| *l == loc && *t == ty) {
                entry.2 = val;
                entry.3 = from_single_store;
            } else {
                if self.known.len() >= 128 {
                    self.known.remove(0);
                }
                self.known.push((loc, ty, val, from_single_store));
            }
        }
    }

    #[derive(Clone, Copy)]
    enum ComposedLoad {
        Const(u64),
        Mixed { const_acc: u64, dyn_pieces: [(u8, Ty, Val); 2], n_dyn: usize },
        Straddle { lo_v: Val, lo_ty: Ty, hi_v: Val, hi_ty: Ty, shift_bytes: u8 },
    }

    fn emit_composed_load(
        f: &mut SsaFn,
        out: &mut Vec<Inst>,
        repl: &mut Vec<Val>,
        cval: &mut Vec<Option<u64>>,
        dst: Val,
        ty: Ty,
        comp: ComposedLoad,
    ) -> Inst {
        match comp {
            ComposedLoad::Const(k) => {
                if dst.index() < cval.len() {
                    cval[dst.index()] = Some(k);
                }
                Inst::Const { dst, ty, val: k }
            }
            ComposedLoad::Straddle { lo_v, lo_ty, hi_v, hi_ty, shift_bytes } => {
                let lo_64 = if lo_ty == Ty::I64 {
                    lo_v
                } else {
                    let v = f.new_val(Ty::I64);
                    repl.push(v);
                    cval.push(None);
                    out.push(Inst::Bitcast { dst: v, dst_ty: Ty::I64, src: lo_v });
                    v
                };
                let hi_64 = if hi_ty == Ty::I64 {
                    hi_v
                } else {
                    let v = f.new_val(Ty::I64);
                    repl.push(v);
                    cval.push(None);
                    out.push(Inst::Bitcast { dst: v, dst_ty: Ty::I64, src: hi_v });
                    v
                };
                let sb = (shift_bytes as u64) * 8;
                let lo_sh = f.new_val(Ty::I64);
                repl.push(lo_sh);
                cval.push(None);
                out.push(Inst::IntBinImm { dst: lo_sh, ty: Ty::I64, op: IntBinOp::LShr, lhs: lo_64, imm: sb });
                let hi_sh = f.new_val(Ty::I64);
                repl.push(hi_sh);
                cval.push(None);
                out.push(Inst::IntBinImm { dst: hi_sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: hi_64, imm: 64 - sb });
                if ty == Ty::I64 {
                    Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Or, lhs: lo_sh, rhs: hi_sh }
                } else {
                    let comb = f.new_val(Ty::I64);
                    repl.push(comb);
                    cval.push(None);
                    out.push(Inst::IntBin { dst: comb, ty: Ty::I64, op: IntBinOp::Or, lhs: lo_sh, rhs: hi_sh });
                    Inst::Bitcast { dst, dst_ty: ty, src: comb }
                }
            }
            ComposedLoad::Mixed { const_acc, dyn_pieces, n_dyn } => {
                let mut acc: Option<Val> = None;
                let has_const = const_acc != 0;
                for i in 0..n_dyn {
                    let (rel, pt, pv) = dyn_pieces[i];
                    let is_last = i + 1 == n_dyn && !has_const;
                    let z = if rel == 0 && acc.is_none() && is_last {
                        return Inst::ZExt { dst, dst_ty: ty, src_ty: pt, src: pv };
                    } else {
                        let v = f.new_val(ty);
                        repl.push(v);
                        cval.push(None);
                        out.push(Inst::ZExt { dst: v, dst_ty: ty, src_ty: pt, src: pv });
                        v
                    };
                    let part = if rel > 0 {
                        let sh = if acc.is_none() && is_last {
                            return Inst::IntBinImm { dst, ty, op: IntBinOp::Shl, lhs: z, imm: (rel as u64) * 8 };
                        } else {
                            let v = f.new_val(ty);
                            repl.push(v);
                            cval.push(None);
                            out.push(Inst::IntBinImm { dst: v, ty, op: IntBinOp::Shl, lhs: z, imm: (rel as u64) * 8 });
                            v
                        };
                        sh
                    } else {
                        z
                    };
                    acc = match acc {
                        None => Some(part),
                        Some(prev) => {
                            if is_last {
                                return Inst::IntBin { dst, ty, op: IntBinOp::Or, lhs: prev, rhs: part };
                            }
                            let v = f.new_val(ty);
                            repl.push(v);
                            cval.push(None);
                            out.push(Inst::IntBin { dst: v, ty, op: IntBinOp::Or, lhs: prev, rhs: part });
                            Some(v)
                        }
                    };
                }
                let prev = acc.unwrap();
                Inst::IntBinImm { dst, ty, op: IntBinOp::Or, lhs: prev, imm: const_acc }
            }
        }
    }

    struct ForwardCtx<'a> {
        f: &'a mut SsaFn,
        dom: &'a DomTree,
        preds: &'a [Vec<BlockId>],
        ptrs: &'a PtrTable,
        na_info: &'a NoaliasParamInfo,
        attrs: Option<&'a [FnAttrs]>,
        blk_writes_mem: &'a [bool],
        blk_has_atomic_load: &'a [bool],
        blk_has_ro_call: &'a [bool],
        fn_readonly_heap: bool,
        blk_has_lpad: &'a [bool],
        blk_has_catching_lpad: &'a [bool],
        reaches_ret: &'a [bool],
        unwind_only: &'a [bool],
        slot_write_cnt: &'a [u32],
        slot_min_cap: &'a [u32],
        slot_once_written: &'a [Option<(u32, u32)>],
        field_once_written: &'a FxMap<(u32, u32), (u32, u32)>,
        repl: &'a mut Vec<Val>,
        cval: &'a mut Vec<Option<u64>>,
        vec_const: &'a [Option<(u64, u64)>],
        bfs_seen: &'a mut [u32],
        bfs_stamp: &'a mut u32,
        bfs_queue: &'a mut Vec<u32>,
        changed: &'a mut bool,
    }

    fn dfs(ctx: &mut ForwardCtx<'_>, b: BlockId, mut state: MemState, from_lpad: bool) {
        let bi = b.index();
        let mut lpad_states: FxMap<BlockId, MemState> = FxMap::default();
        let mut saw_lpad_call = false;
        let mut saw_catching_lpad = false;
        {
            let ForwardCtx {
                f,
                dom,
                preds,
                ptrs,
                na_info,
                attrs,
                blk_writes_mem,
                blk_has_atomic_load,
                blk_has_ro_call,
                fn_readonly_heap,
                blk_has_lpad,
                blk_has_catching_lpad,
                reaches_ret,
                unwind_only,
                slot_write_cnt,
                slot_min_cap,
                slot_once_written,
                field_once_written,
                repl,
                cval,
                vec_const,
                bfs_seen,
                bfs_stamp,
                bfs_queue,
                changed,
            } = ctx;
            let fn_readonly_heap = *fn_readonly_heap;
            let attrs = *attrs;
            let f: &mut SsaFn = f;
            let repl: &mut Vec<Val> = repl;
            let cval: &mut Vec<Option<u64>> = cval;
            let bfs_seen: &mut [u32] = bfs_seen;
            let bfs_stamp: &mut u32 = bfs_stamp;
            let bfs_queue: &mut Vec<u32> = bfs_queue;
            let changed: &mut bool = changed;
            if bi != 0 && (preds[bi].len() != 1 || preds[bi][0].0 != dom.idom[bi]) {
            // Sound Dominator-Tree multi-block read-only-path & exact-kill Load CSE:
            // Walk backward from reachable `preds[bi]` stopping strictly at `id = dom.idom[bi]` (bounded to 48
            // blocks, zero heap allocs). Because `id` dominates `bi`, every reachable block strictly after `id`
            // on ANY path `id -> ... -> bi` (including `bi` itself & the full loop body when `bi` is a loop header!)
            // is visited. Replaying only the memory-killing instructions in writing blocks preserves every
            // non-aliasing `Param`/`Ptr`/`Global`/disjoint-`Slot` load across deep `if`/`match` trees & loops!
            // When `reaches_ret[bi]` holds, NO `unwind_only` drop-glue pad can ever reach `bi`, so only
            // catching landing pads (`blk_has_catching_lpad`) need to block DomTree merge forwarding!
            let id = dom.idom[bi];
            if !state.known.is_empty() || !state.idx_known.is_empty() || !state.copies.is_empty() {
                let mut handled_via_bfs = false;
                let lpad_guard = if reaches_ret[bi] { *blk_has_catching_lpad } else { *blk_has_lpad };
                if !from_lpad && !lpad_guard[id as usize] && !preds[bi].is_empty() {
                    const MAX_MERGE_BFS_BLOCKS: usize = 48;
                    *bfs_stamp = bfs_stamp.wrapping_add(1);
                    if *bfs_stamp == 0 {
                        bfs_seen.fill(0);
                        *bfs_stamp = 1;
                    }
                    let stamp = *bfs_stamp;
                    bfs_queue.clear();
                    let mut bfs_ok = true;
                    let mut has_loop = false;
                    let mut any_writes_mem = false;
                    let mut any_atomic_load = false;
                    let mut any_ro_call = false;

                    for &p in &preds[bi] {
                        let pi = p.index();
                        if p.0 == id || !dom.is_reachable(p) {
                            continue;
                        }
                        if pi == 0 || lpad_guard[pi] {
                            bfs_ok = false;
                            break;
                        }
                        if bfs_seen[pi] != stamp {
                            if bfs_queue.len() >= MAX_MERGE_BFS_BLOCKS {
                                bfs_ok = false;
                                break;
                            }
                            bfs_seen[pi] = stamp;
                            bfs_queue.push(p.0);
                            if pi == bi {
                                has_loop = true;
                            }
                        }
                    }
                    let mut head = 0usize;
                    while bfs_ok && head < bfs_queue.len() {
                        let u = bfs_queue[head] as usize;
                        head += 1;
                        if blk_writes_mem[u] {
                            any_writes_mem = true;
                        }
                        if blk_has_atomic_load[u] {
                            any_atomic_load = true;
                        }
                        if blk_has_ro_call[u] {
                            any_ro_call = true;
                        }
                        for &q in &preds[u] {
                            let qi = q.index();
                            if q.0 == id || !dom.is_reachable(q) {
                                continue;
                            }
                            if qi == 0 || lpad_guard[qi] {
                                bfs_ok = false;
                                break;
                            }
                            if bfs_seen[qi] != stamp {
                                if bfs_queue.len() >= MAX_MERGE_BFS_BLOCKS {
                                    bfs_ok = false;
                                    break;
                                }
                                bfs_seen[qi] = stamp;
                                bfs_queue.push(q.0);
                                if qi == bi {
                                    has_loop = true;
                                }
                            }
                        }
                    }
                    if bfs_ok {
                        handled_via_bfs = true;
                        if any_writes_mem || any_atomic_load || (has_loop && any_ro_call) {
                            for &ub in bfs_queue.iter() {
                                let u = ub as usize;
                                if !(blk_writes_mem[u] || blk_has_atomic_load[u] || (has_loop && blk_has_ro_call[u])) {
                                    continue;
                                }
                                for inst in &f.blocks[u].insts {
                                    state.kill_for_inst(f, inst, ptrs, na_info, attrs, slot_min_cap, has_loop);
                                    if state.known.is_empty() && state.idx_known.is_empty() && state.copies.is_empty() {
                                        break;
                                    }
                                }
                                if state.known.is_empty() && state.idx_known.is_empty() && state.copies.is_empty() {
                                    break;
                                }
                            }
                        }
                    }
                }
                if !handled_via_bfs {
                    state.clear_on_merge(f, ptrs, slot_write_cnt, slot_min_cap, fn_readonly_heap);
                }
            }
        }

        let old = std::mem::take(&mut f.blocks[bi].insts);
        let mut out = Vec::with_capacity(old.len());
        for (cur_ii, mut inst) in old.into_iter().enumerate() {
            inst.remap_uses(|v| {
                let r = resolve(*v, repl);
                if r != *v {
                    *v = r;
                    *changed = true;
                }
            });
            let is_ro_after_init = |loc: MemLoc, saw_catch: bool| -> bool {
                if saw_catch {
                    return false;
                }
                match loc.base {
                    MemBase::Slot(s) => {
                        let site = slot_once_written[s.index()].or_else(|| {
                            if loc.off >= 0 && loc.size <= 8 {
                                field_once_written.get(&(s.0, loc.off as u32)).copied()
                            } else {
                                None
                            }
                        });
                        site.is_some_and(|(wb, wi)| {
                            (bi == wb as usize && cur_ii > wi as usize)
                                || (bi != wb as usize && dom.dominates(BlockId(wb), b))
                        })
                    }
                    _ => false,
                }
            };
            match inst {
                Inst::Load { dst, ty, ptr, off } => {
                    let loc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                    if let Some(v) = state.lookup(loc, ty).or_else(|| state.lookup_via_copy(loc, ty)) {
                        repl[dst.index()] = v;
                        *changed = true;
                        continue;
                    }
                    let ro_inv = is_ro_after_init(loc, saw_catching_lpad);
                    if let Some(bv) = state.lookup_bitcast(loc, ty).or_else(|| state.lookup_bitcast_via_copy(loc, ty)) {
                        if ty.is_scalar_gpr()
                            && let Some(k) = cval.get(bv.index()).copied().flatten()
                        {
                            let m = k & ty.mask_u64();
                            if dst.index() < cval.len() {
                                cval[dst.index()] = Some(m);
                            }
                            inst = Inst::Const { dst, ty, val: m };
                        } else {
                            if matches!(ty, Ty::Ptr | Ty::I64) && f.nonnull.contains(bv) {
                                f.nonnull.insert(dst);
                            }
                            inst = Inst::Bitcast { dst, dst_ty: ty, src: bv };
                        }
                        state.record(loc, ty, dst, ro_inv);
                        *changed = true;
                    } else if let Some(k) = state
                        .lookup_vec_const(loc, ty, vec_const)
                        .or_else(|| state.lookup_vec_const_via_copy(loc, ty, vec_const))
                    {
                        if dst.index() < cval.len() {
                            cval[dst.index()] = Some(k);
                        }
                        inst = Inst::Const { dst, ty, val: k };
                        state.record(loc, ty, dst, ro_inv);
                        *changed = true;
                    } else if let Some((wty, wv, rel)) =
                        state.lookup_narrow(loc, ty).or_else(|| state.lookup_narrow_via_copy(loc, ty))
                    {
                        let src_val = if rel == 0 {
                            wv
                        } else {
                            let shifted = f.new_val(wty);
                            repl.push(shifted);
                            cval.push(None);
                            out.push(Inst::IntBinImm {
                                dst: shifted,
                                ty: wty,
                                op: IntBinOp::LShr,
                                lhs: wv,
                                imm: (rel * 8) as u64,
                            });
                            shifted
                        };
                        inst = Inst::Trunc { dst, dst_ty: ty, src_ty: wty, src: src_val };
                        state.record(loc, ty, dst, ro_inv);
                        *changed = true;
                    } else if let Some(comp) = state
                        .lookup_composed(loc, ty, cval)
                        .or_else(|| state.lookup_composed_via_copy(loc, ty, cval))
                    {
                        inst = emit_composed_load(f, &mut out, repl, cval, dst, ty, comp);
                        state.record(loc, ty, dst, ro_inv);
                        *changed = true;
                    } else if ty.is_scalar_gpr() && state.is_untouched_zeroed_alloc(loc) {
                        if dst.index() < cval.len() {
                            cval[dst.index()] = Some(0);
                        }
                        inst = Inst::Const { dst, ty, val: 0 };
                        state.record(loc, ty, dst, ro_inv);
                        *changed = true;
                    } else {
                        state.record(loc, ty, dst, ro_inv);
                    }
                }
                Inst::SlotLoad { dst, ty, slot, off } => {
                    let loc = ptrs.loc_of_slot(slot, off, ty.bytes());
                    if let Some(v) = state.lookup(loc, ty).or_else(|| state.lookup_via_copy(loc, ty)) {
                        repl[dst.index()] = v;
                        *changed = true;
                        continue;
                    }
                    let ro_inv = is_ro_after_init(loc, saw_catching_lpad);
                    if let Some(bv) = state.lookup_bitcast(loc, ty).or_else(|| state.lookup_bitcast_via_copy(loc, ty)) {
                        if ty.is_scalar_gpr()
                            && let Some(k) = cval.get(bv.index()).copied().flatten()
                        {
                            let m = k & ty.mask_u64();
                            if dst.index() < cval.len() {
                                cval[dst.index()] = Some(m);
                            }
                            inst = Inst::Const { dst, ty, val: m };
                        } else {
                            if matches!(ty, Ty::Ptr | Ty::I64) && f.nonnull.contains(bv) {
                                f.nonnull.insert(dst);
                            }
                            inst = Inst::Bitcast { dst, dst_ty: ty, src: bv };
                        }
                        state.record(loc, ty, dst, ro_inv);
                        *changed = true;
                    } else if let Some(k) = state
                        .lookup_vec_const(loc, ty, vec_const)
                        .or_else(|| state.lookup_vec_const_via_copy(loc, ty, vec_const))
                    {
                        if dst.index() < cval.len() {
                            cval[dst.index()] = Some(k);
                        }
                        inst = Inst::Const { dst, ty, val: k };
                        state.record(loc, ty, dst, ro_inv);
                        *changed = true;
                    } else if let Some((wty, wv, rel)) =
                        state.lookup_narrow(loc, ty).or_else(|| state.lookup_narrow_via_copy(loc, ty))
                    {
                        let src_val = if rel == 0 {
                            wv
                        } else {
                            let shifted = f.new_val(wty);
                            repl.push(shifted);
                            cval.push(None);
                            out.push(Inst::IntBinImm {
                                dst: shifted,
                                ty: wty,
                                op: IntBinOp::LShr,
                                lhs: wv,
                                imm: (rel * 8) as u64,
                            });
                            shifted
                        };
                        inst = Inst::Trunc { dst, dst_ty: ty, src_ty: wty, src: src_val };
                        state.record(loc, ty, dst, ro_inv);
                        *changed = true;
                    } else if let Some(comp) = state
                        .lookup_composed(loc, ty, cval)
                        .or_else(|| state.lookup_composed_via_copy(loc, ty, cval))
                    {
                        inst = emit_composed_load(f, &mut out, repl, cval, dst, ty, comp);
                        state.record(loc, ty, dst, ro_inv);
                        *changed = true;
                    } else if ty.is_scalar_gpr() && state.is_untouched_zeroed_alloc(loc) {
                        if dst.index() < cval.len() {
                            cval[dst.index()] = Some(0);
                        }
                        inst = Inst::Const { dst, ty, val: 0 };
                        state.record(loc, ty, dst, ro_inv);
                        *changed = true;
                    } else {
                        state.record(loc, ty, dst, ro_inv);
                    }
                }
                Inst::Store { ty, ptr, off, val } => {
                    let loc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                    if state.lookup(loc, ty) == Some(val) {
                        *changed = true;
                        continue;
                    }
                    state.kill_aliasing(f, loc, ptrs, na_info, slot_min_cap);
                    let single_store = match loc.base {
                        MemBase::Slot(s) => {
                            !saw_catching_lpad
                                && is_loc_uncaptured(f, loc, slot_min_cap)
                                && (slot_write_cnt[s.index()] == 1
                                    || slot_once_written[s.index()] == Some((bi as u32, cur_ii as u32))
                                    || (loc.off >= 0
                                        && loc.size <= 8
                                        && field_once_written.get(&(s.0, loc.off as u32))
                                            == Some(&(bi as u32, cur_ii as u32))))
                        }
                        _ => false,
                    };
                    state.record(loc, ty, val, single_store);
                }
                Inst::SlotStore { ty, slot, off, val } => {
                    let loc = ptrs.loc_of_slot(slot, off, ty.bytes());
                    if state.lookup(loc, ty) == Some(val) {
                        *changed = true;
                        continue;
                    }
                    state.kill_aliasing(f, loc, ptrs, na_info, slot_min_cap);
                    let single_store = !saw_catching_lpad
                        && is_loc_uncaptured(f, loc, slot_min_cap)
                        && (slot_write_cnt[slot.index()] == 1
                            || slot_once_written[slot.index()] == Some((bi as u32, cur_ii as u32))
                            || (loc.size <= 8
                                && field_once_written.get(&(slot.0, off)) == Some(&(bi as u32, cur_ii as u32))));
                    state.record(loc, ty, val, single_store);
                }
                Inst::LoadIdx { dst, ty, base, idx, scale } => {
                    let key = IdxKey { base, idx, scale, ty };
                    if let Some(&v) = state.idx_known.get(&key) {
                        repl[dst.index()] = v;
                        *changed = true;
                        continue;
                    }
                    state.idx_known.insert(key, dst);
                }
                Inst::StoreIdx { ty, base, idx, scale, val } => {
                    state.kill_store_idx(f, base, idx, scale, ptrs, na_info, slot_min_cap);
                    state.idx_known.insert(IdxKey { base, idx, scale, ty }, val);
                }
                Inst::SlotCopy { .. } | Inst::MemCpy { .. } => {
                    let (sloc, wloc, len) = match inst {
                        Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => (
                            ptrs.loc_of_slot(src_slot, src_off, len),
                            ptrs.loc_of_slot(dst_slot, dst_off, len),
                            len,
                        ),
                        Inst::MemCpy { dst, src, len } => (
                            ptrs.loc_of_ptr(src, 0, len),
                            ptrs.loc_of_ptr(dst, 0, len),
                            len,
                        ),
                        _ => unreachable!(),
                    };
                    if len == 0 || state.are_copy_peers(sloc, wloc) {
                        *changed = true;
                        continue;
                    }
                    let forwarded = state.snapshot_copy(sloc, wloc);
                    let (trans_peers, n_trans) = state.collect_copy_peers(sloc);
                    state.kill_aliasing(f, wloc, ptrs, na_info, slot_min_cap);
                    for (floc, fty, fval) in forwarded {
                        state.record(floc, fty, fval, false);
                    }
                    if !na_info.may_alias_loc_ptrs(f, ptrs, sloc, wloc, slot_min_cap) {
                        state.record_copy(sloc, wloc);
                        for &orig in &trans_peers[..n_trans] {
                            if !na_info.may_alias_loc_ptrs(f, ptrs, orig, wloc, slot_min_cap) {
                                state.record_copy(orig, wloc);
                            }
                        }
                    }
                }
                Inst::VecLoad { dst, ptr, off } => {
                    let loc = ptrs.loc_of_ptr(ptr, off, 16);
                    let ro_inv = ptrs.is_readonly_loc(f, loc);
                    if let Some(v) = state.lookup(loc, Ty::V128).or_else(|| state.lookup_via_copy(loc, Ty::V128)) {
                        repl[dst.index()] = v;
                        *changed = true;
                        continue;
                    }
                    state.record(loc, Ty::V128, dst, ro_inv);
                }
                Inst::VecStore { ptr, off, val } => {
                    let wloc = ptrs.loc_of_ptr(ptr, off, 16);
                    if state.lookup(wloc, Ty::V128) == Some(val) {
                        *changed = true;
                        continue;
                    }
                    // Wave 126: If `val` is STILL the live `V128` value of some non-aliasing `src_loc`
                    // (e.g. a 16-byte struct copy lowered to `VecLoad(src) -> VecStore(dst)`), snapshot scalar
                    // fields from `src_loc` onto `wloc` and record `(src_loc, wloc)` as a 16B copy pair!
                    let copy_src = state.known.iter().rev().find_map(|&(l, t, v, _)| {
                        (t == Ty::V128
                            && v == val
                            && l != wloc
                            && !na_info.may_alias_loc_ptrs(f, ptrs, l, wloc, slot_min_cap))
                            .then_some(l)
                    });
                    let (forwarded, trans_peers, n_trans) = if let Some(sloc) = copy_src {
                        let fwd = state.snapshot_copy(sloc, wloc);
                        let (tp, nt) = state.collect_copy_peers(sloc);
                        (fwd, tp, nt)
                    } else {
                        (Vec::new(), [wloc; 8], 0)
                    };
                    state.kill_aliasing(f, wloc, ptrs, na_info, slot_min_cap);
                    for (floc, fty, fval) in forwarded {
                        state.record(floc, fty, fval, false);
                    }
                    if let Some(sloc) = copy_src {
                        state.record_copy(sloc, wloc);
                        for &orig in &trans_peers[..n_trans] {
                            if !na_info.may_alias_loc_ptrs(f, ptrs, orig, wloc, slot_min_cap) {
                                state.record_copy(orig, wloc);
                            }
                        }
                    }
                    state.record(wloc, Ty::V128, val, false);
                }
                Inst::Call(ref ci) => {
                    // Snapshot pre-call `0` fields for `SretOp::AddParam` (`0 + n == n`, e.g. inlined `with_capacity_in`
                    // followed by `Vec::extend_with`!).
                    let mut add_from_zero: Vec<(MemLoc, Val)> = Vec::new();
                    let callee_a = match ci.target {
                        CallTarget::Direct(cid) => attrs.and_then(|a| a.get(cid as usize)).copied(),
                        _ => None,
                    };
                    if let Some(ca) = callee_a
                        && let Some((SretOp::AddParam, sc, wmask)) = ca.sret_param_effect()
                        && let Some(&(_, _, sv)) = ci.args.iter().find(|&&(r, _, _)| r == AbiReg::Gpr(sc.sret_gpr))
                        && let Some(&(_, _, av)) = ci.args.iter().find(|&&(r, _, _)| r == AbiReg::Gpr(sc.arg_gpr))
                    {
                        let mut offs = [0u16; 9];
                        let mut noffs = 0usize;
                        for w in 0..8u16 {
                            if (wmask & (1u8 << w)) != 0 {
                                offs[noffs] = w * 8;
                                noffs += 1;
                            }
                        }
                        if !offs[..noffs].contains(&sc.off) {
                            offs[noffs] = sc.off;
                            noffs += 1;
                        }
                        for &off in &offs[..noffs] {
                            let loc = ptrs.loc_of_ptr(sv, off as i32, 8);
                            if let Some(prev_v) = state.lookup(loc, Ty::I64)
                                && cval.get(prev_v.index()).copied().flatten() == Some(0)
                            {
                                add_from_zero.push((loc, av));
                            }
                        }
                    }

                    if call_may_write_mem(ci, attrs) {
                        state.kill_on_call(f, Some(ci), ptrs, na_info, attrs, slot_min_cap);
                    }
                    // Snapshot `lpad` state BEFORE recording normal-return `sret` effects (unwinding calls do not return!).
                    if let Some(lp) = ci.lpad {
                        saw_lpad_call = true;
                        if !unwind_only[lp.index()] {
                            saw_catching_lpad = true;
                        }
                        match lpad_states.get_mut(&lp) {
                            Some(existing) => existing.clear_on_merge(f, ptrs, slot_write_cnt, slot_min_cap, false),
                            None => {
                                lpad_states.insert(lp, state.clone());
                            }
                        }
                    }
                    // Record proven interprocedural `sret_zero` (`Vec::with_capacity_in` -> `len = 0`) and `sret_param`
                    // (`alloc::vec::from_elem(_, n)` -> `len == n`, `Vec::extend_with` on `0` -> `len == n`)!
                    if let Some(ca) = callee_a {
                        if ca.returns_zeroed_alloc() {
                            for &(reg, rty, rv) in &ci.rets {
                                if reg == AbiReg::Gpr(0)
                                    && matches!(rty, Ty::Ptr | Ty::I64)
                                    && na_info.is_fresh_alloc(rv)
                                {
                                    if state.zeroed_ptrs.len() >= 8 {
                                        state.zeroed_ptrs.remove(0);
                                    }
                                    state.zeroed_ptrs.push((rv, 0));
                                }
                            }
                        }
                        let is_final_init = |f: &SsaFn, loc: MemLoc| -> bool {
                            match loc.base {
                                MemBase::Slot(s) => {
                                    !saw_catching_lpad
                                        && is_loc_uncaptured(f, loc, slot_min_cap)
                                        && (slot_write_cnt[s.index()] == 1
                                            || slot_once_written[s.index()] == Some((bi as u32, cur_ii as u32))
                                            || (loc.off >= 0
                                                && loc.size <= 8
                                                && field_once_written.get(&(s.0, loc.off as u32))
                                                    == Some(&(bi as u32, cur_ii as u32))))
                                }
                                _ => false,
                            }
                        };
                        if let Some((zg, zmask)) = ca.sret_zero_effect()
                            && let Some(&(_, _, sv)) = ci.args.iter().find(|&&(r, _, _)| r == AbiReg::Gpr(zg))
                        {
                            let mut z_val: Option<Val> = None;
                            for w in 0..8u16 {
                                if (zmask & (1u8 << w)) != 0 {
                                    let z = match z_val {
                                        Some(v) => v,
                                        None => {
                                            let v = f.new_val(Ty::I64);
                                            repl.push(v);
                                            cval.push(Some(0));
                                            out.push(Inst::Const { dst: v, ty: Ty::I64, val: 0 });
                                            z_val = Some(v);
                                            v
                                        }
                                    };
                                    let loc = ptrs.loc_of_ptr(sv, (w * 8) as i32, 8);
                                    state.record(loc, Ty::I64, z, is_final_init(f, loc));
                                }
                            }
                        }
                        if let Some((op, sc, wmask)) = ca.sret_param_effect() {
                            match op {
                                SretOp::SetParam => {
                                    if let Some(&(_, _, sv)) =
                                        ci.args.iter().find(|&&(r, _, _)| r == AbiReg::Gpr(sc.sret_gpr))
                                        && let Some(&(_, _, av)) =
                                            ci.args.iter().find(|&&(r, _, _)| r == AbiReg::Gpr(sc.arg_gpr))
                                    {
                                        let mut offs = [0u16; 9];
                                        let mut noffs = 0usize;
                                        for w in 0..8u16 {
                                            if (wmask & (1u8 << w)) != 0 {
                                                offs[noffs] = w * 8;
                                                noffs += 1;
                                            }
                                        }
                                        if !offs[..noffs].contains(&sc.off) {
                                            offs[noffs] = sc.off;
                                            noffs += 1;
                                        }
                                        for &off in &offs[..noffs] {
                                            let loc = ptrs.loc_of_ptr(sv, off as i32, 8);
                                            state.record(loc, Ty::I64, av, is_final_init(f, loc));
                                        }
                                    }
                                }
                                SretOp::AddParam => {
                                    for (loc, av) in add_from_zero {
                                        state.record(loc, Ty::I64, av, is_final_init(f, loc));
                                    }
                                }
                            }
                        }
                    }
                }
                Inst::AtomicLoad { .. } => {
                    state.kill_sync_non_uncap(f, ptrs, na_info, slot_min_cap);
                }
                Inst::AtomicStore { ty, ptr, .. }
                | Inst::AtomicRmw { ty, ptr, .. }
                | Inst::AtomicCas { ty, ptr, .. } => {
                    state.kill_aliasing(f, ptrs.loc_of_ptr(ptr, 0, ty.bytes()), ptrs, na_info, slot_min_cap);
                    state.kill_on_call(f, None, ptrs, na_info, attrs, slot_min_cap);
                }
                Inst::Fence { .. } => {
                    state.kill_on_call(f, None, ptrs, na_info, attrs, slot_min_cap);
                }
                _ => {}
            }
            out.push(inst);
        }
        f.blocks[bi].insts = out;
        f.blocks[bi].term.remap_uses(|v| {
            let r = resolve(*v, repl);
            if r != *v {
                *v = r;
                *changed = true;
            }
        });
        }

        let n_children = ctx.dom.children[bi].len();
        for ci in 0..n_children {
            let child = ctx.dom.children[bi][ci];
            let (mut child_state, child_from_lpad) = if let Some(lp_st) = lpad_states.remove(&child) {
                let mut also_norm = false;
                ctx.f.blocks[bi].term.for_each_succ(|s| {
                    if s == child {
                        also_norm = true;
                    }
                });
                let mut st = lp_st;
                if also_norm {
                    st.clear_on_merge(ctx.f, ctx.ptrs, ctx.slot_write_cnt, ctx.slot_min_cap, false);
                }
                (st, true)
            } else {
                (state.clone(), false)
            };
            let need_lpad_clear = if ctx.reaches_ret[child.index()] {
                saw_catching_lpad
            } else {
                saw_lpad_call
            };
            if need_lpad_clear && !child_from_lpad {
                // If `child` is not a direct normal successor of `bi` (e.g. a merge reachable via BOTH `bi`'s
                // normal exit and `bi`'s unwind `lpad`), `child` has >= 2 preds and will merge conservatively.
                let mut is_norm_succ = false;
                ctx.f.blocks[bi].term.for_each_succ(|s| {
                    if s == child {
                        is_norm_succ = true;
                    }
                });
                if !is_norm_succ {
                    child_state.clear_on_merge(ctx.f, ctx.ptrs, ctx.slot_write_cnt, ctx.slot_min_cap, false);
                }
            }
            dfs(ctx, child, child_state, child_from_lpad);
        }
    }

    let mut bfs_seen = vec![0u32; nb];
    let mut bfs_stamp = 0u32;
    let mut bfs_queue: Vec<u32> = Vec::new();
    let mut ctx = ForwardCtx {
        f,
        dom: &dom,
        preds: &preds,
        ptrs: &ptrs,
        na_info: &na_info,
        attrs,
        blk_writes_mem: &blk_writes_mem,
        blk_has_atomic_load: &blk_has_atomic_load,
        blk_has_ro_call: &blk_has_ro_call,
        fn_readonly_heap,
        blk_has_lpad: &blk_has_lpad,
        blk_has_catching_lpad: &blk_has_catching_lpad,
        reaches_ret: &reaches_ret,
        unwind_only: &unwind_only,
        slot_write_cnt: &slot_write_cnt,
        slot_min_cap: &slot_min_cap,
        slot_once_written: &slot_once_written,
        field_once_written: &field_once_written,
        repl: &mut repl,
        cval: &mut cval,
        vec_const: &vec_const,
        bfs_seen: &mut bfs_seen,
        bfs_stamp: &mut bfs_stamp,
        bfs_queue: &mut bfs_queue,
        changed: &mut changed,
    };
    crate::deep::walk(nb, || dfs(&mut ctx, BlockId::ENTRY, MemState::default(), false));
    *cfg_cache = Some((dom, preds));
    if changed {
        apply_val_replacements(f, &mut repl);
    }
    changed
}

#[inline]
fn is_covered_by(overwritten: &[MemLoc], loc: MemLoc) -> bool {
    if loc.size == 0 {
        return false;
    }
    let loc_end = loc.off.saturating_add(loc.size as i64);
    overwritten.iter().any(|&w| {
        w.base == loc.base && w.off <= loc.off && w.off.saturating_add(w.size as i64) >= loc_end
    })
}

/// Inserts `loc` into `overwritten`, coalescing adjacent/overlapping byte ranges on the same `MemBase`
/// so e.g. two 4-byte stores `[0, 4)` + `[4, 8)` kill an earlier 8-byte store `[0, 8)`.
fn add_overwritten(overwritten: &mut Vec<MemLoc>, mut loc: MemLoc) {
    if loc.size == 0 {
        return;
    }
    let mut lo = loc.off;
    let mut hi = loc.off.saturating_add(loc.size as i64);
    let mut i = 0;
    while i < overwritten.len() {
        let w = overwritten[i];
        if w.base == loc.base {
            let wlo = w.off;
            let whi = w.off.saturating_add(w.size as i64);
            if wlo <= hi && lo <= whi {
                lo = lo.min(wlo);
                hi = hi.max(whi);
                overwritten.swap_remove(i);
                continue;
            }
        }
        i += 1;
    }
    if let Ok(sz) = u32::try_from(hi.saturating_sub(lo))
        && sz > 0
    {
        loc.off = lo;
        loc.size = sz;
        overwritten.push(loc);
    }
}

/// Removes or splits any intervals in `overwritten` that may alias a read `rloc`.
/// For exact same-base partial reads, subtracts `[rloc.off, rloc.end)` so untouched sibling fields remain killable!
fn kill_read_overlap(
    f: &SsaFn,
    overwritten: &mut Vec<MemLoc>,
    rloc: MemLoc,
    slot_min_cap_strict: &[u32],
    na_info: &NoaliasParamInfo,
) {
    let rlo = rloc.off;
    let rhi = rloc.off.saturating_add(rloc.size as i64);
    let mut extra: Vec<MemLoc> = Vec::new();
    let mut i = 0;
    while i < overwritten.len() {
        let w = overwritten[i];
        if w.base == rloc.base {
            let wlo = w.off;
            let whi = w.off.saturating_add(w.size as i64);
            if wlo < rhi && rlo < whi {
                overwritten.swap_remove(i);
                if wlo < rlo
                    && let Ok(sz) = u32::try_from(rlo - wlo)
                    && sz > 0
                {
                    extra.push(MemLoc { base: w.base, off: wlo, size: sz });
                }
                if rhi < whi
                    && let Ok(sz) = u32::try_from(whi - rhi)
                    && sz > 0
                {
                    extra.push(MemLoc { base: w.base, off: rhi, size: sz });
                }
                continue;
            }
            i += 1;
        } else if na_info.may_alias_loc(f, w, rloc, slot_min_cap_strict) {
            overwritten.swap_remove(i);
        } else {
            i += 1;
        }
    }
    overwritten.extend(extra);
}

/// Whole-function dead store & dead slot elimination on stack slots:
/// - Eliminates completely unread non-escaping slots and per-byte-range dead `SlotStore`s / `SlotCopy`s.
/// - Also eliminates unread `SlotStore`s / `SlotCopy`s strictly below `min_esc_off[si]` on escaped/monolithic slots
///   (clamping `min_esc_off` to `0` if any negative or dynamic pointer arithmetic touches that slot!).
fn elim_dead_unescaped_slots(f: &mut SsaFn) -> bool {
    let ns = f.slots.len();
    if ns == 0 {
        return false;
    }
    let mut changed = false;
    for _ in 0..3 {
        let mut read_ranges: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ns];
        let mut slot_touched = vec![false; ns];
        let mut min_esc_off = vec![u32::MAX; ns];
        let mut ptr_slot: Vec<Option<(SlotId, i64)>> = vec![None; f.val_ty.len()];
        for b in &f.blocks {
            for inst in &b.insts {
                match *inst {
                    Inst::SlotLoad { ty, slot, off, .. } => {
                        let si = slot.index();
                        slot_touched[si] = true;
                        read_ranges[si].push((off, off.saturating_add(ty.bytes())));
                    }
                    Inst::StackAddr { dst, slot, off } => {
                        let si = slot.index();
                        slot_touched[si] = true;
                        let eo = if off <= 0 { 0 } else { off as u32 };
                        min_esc_off[si] = min_esc_off[si].min(eo);
                        ptr_slot[dst.index()] = Some((slot, off as i64));
                    }
                    Inst::Copy { dst, src, .. } => {
                        ptr_slot[dst.index()] = ptr_slot[src.index()];
                    }
                    Inst::Bitcast { dst, dst_ty, src }
                        if matches!(dst_ty, Ty::Ptr | Ty::I64)
                            && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                    {
                        ptr_slot[dst.index()] = ptr_slot[src.index()];
                    }
                    Inst::IntBinImm { dst, op: IntBinOp::Add, lhs, imm, .. } => {
                        if let Some((s, o)) = ptr_slot[lhs.index()] {
                            let no = o.wrapping_add(imm as i64);
                            ptr_slot[dst.index()] = Some((s, no));
                            if no < o {
                                min_esc_off[s.index()] = 0;
                            }
                        }
                    }
                    Inst::IntBinImm { dst, op: IntBinOp::Sub, lhs, imm, .. } => {
                        if let Some((s, o)) = ptr_slot[lhs.index()] {
                            let no = o.wrapping_sub(imm as i64);
                            ptr_slot[dst.index()] = Some((s, no));
                            let eo = if no <= 0 { 0 } else { (no as u64).min(u32::MAX as u64) as u32 };
                            min_esc_off[s.index()] = min_esc_off[s.index()].min(eo);
                        }
                    }
                    Inst::IntBin { op: IntBinOp::Add | IntBinOp::Sub, lhs, rhs, .. } => {
                        if let Some((s, _)) = ptr_slot[lhs.index()] {
                            min_esc_off[s.index()] = 0;
                        }
                        if let Some((s, _)) = ptr_slot[rhs.index()] {
                            min_esc_off[s.index()] = 0;
                        }
                    }
                    Inst::SlotCopy { src_slot, src_off, len, .. } => {
                        let si = src_slot.index();
                        slot_touched[si] = true;
                        read_ranges[si].push((src_off, src_off.saturating_add(len)));
                    }
                    _ => {}
                }
            }
        }
        // Any `Phi` combining a `StackAddr` could hide a backedge pointer decrement -> conservatively clamp to 0.
        for b in &f.blocks {
            for phi in &b.phis {
                for &(_, v) in &phi.args {
                    if let Some((s, _)) = ptr_slot[v.index()] {
                        min_esc_off[s.index()] = 0;
                    }
                }
            }
        }
        // Also respect `f.slots[s].escaped` when no `StackAddr` is visible (conservative `0`).
        for s in 0..ns {
            if f.slots[s].escaped && min_esc_off[s] == u32::MAX {
                min_esc_off[s] = 0;
            }
        }
        let mut pass_changed = false;
        for s in 0..ns {
            if !f.slots[s].escaped && !f.slots[s].dead && !slot_touched[s] {
                f.slots[s].dead = true;
                pass_changed = true;
            }
        }
        let range_is_read = |si: usize, lo: u32, hi: u32| -> bool {
            read_ranges[si].iter().any(|&(rlo, rhi)| rlo < hi && lo < rhi)
        };
        for b in &mut f.blocks {
            let before = b.insts.len();
            b.insts.retain(|inst| match *inst {
                Inst::SlotStore { ty, slot, off, .. } => {
                    let si = slot.index();
                    if f.slots[si].dead {
                        return false;
                    }
                    let hi = off.saturating_add(ty.bytes());
                    if hi <= min_esc_off[si] && !range_is_read(si, off, hi) {
                        return false;
                    }
                    true
                }
                Inst::SlotCopy { dst_slot, dst_off, len, .. } => {
                    let si = dst_slot.index();
                    if f.slots[si].dead {
                        return false;
                    }
                    let hi = dst_off.saturating_add(len);
                    if hi <= min_esc_off[si] && !range_is_read(si, dst_off, hi) {
                        return false;
                    }
                    true
                }
                _ => true,
            });
            if b.insts.len() != before {
                pass_changed = true;
            }
        }
        if !pass_changed {
            break;
        }
        changed = true;
    }
    changed
}

/// Backward intra-block DSE + whole-function & cross-block dead non-escaped slot store elimination.
#[cfg(test)]
fn dead_store_elim(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> bool {
    dead_store_elim_with_rpo(f, attrs, None)
}

fn dead_store_elim_with_rpo(f: &mut SsaFn, attrs: Option<&[FnAttrs]>, rpo_hint: Option<&[BlockId]>) -> bool {
    crate::check::pass(f, "mem_opt.dse", |f| dead_store_elim_pass(f, attrs, rpo_hint))
}

fn dead_store_elim_pass(f: &mut SsaFn, attrs: Option<&[FnAttrs]>, rpo_hint: Option<&[BlockId]>) -> bool {
    let mut changed = false;

    // 1. Whole-function dead non-escaped stack slot elimination.
    if elim_dead_unescaped_slots(f) {
        changed = true;
    }

    let has_any_store = f.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            matches!(
                i,
                Inst::Store { .. }
                    | Inst::StoreIdx { .. }
                    | Inst::SlotStore { .. }
                    | Inst::VecStore { .. }
                    | Inst::SlotCopy { .. }
                    | Inst::MemCpy { .. }
            )
        })
    });
    if !has_any_store {
        return changed;
    }

    let owned_rpo;
    let rpo: &[BlockId] = match rpo_hint {
        Some(r) => r,
        None => {
            owned_rpo = f.rpo();
            &owned_rpo
        }
    };
    let ptrs = PtrTable::build_with_rpo(f, rpo);
    let na_info = NoaliasParamInfo::build(f, rpo, attrs);
    let slot_min_cap_strict = compute_slot_min_cap_off_opts(f, &ptrs, attrs, false, None);
    let slot_uncaptured: Vec<bool> = slot_min_cap_strict.iter().map(|&c| c == u32::MAX).collect();

    // 1b. Cross-block sound backward liveness for strictly unescaped AND interprocedurally uncaptured stack slots!
    // Because no address of a tracked slot ever escapes memory/returns, ONLY direct slot ops or pointer ops/calls
    // with base `MemBase::Slot(s)` can ever read `s`. Dataflow follows BOTH normal terminator edges AND `Call::lpad`
    // unwind edges so `#2029` drop-flag unwind invariants are 100% preserved while dead stores vanish!
    let nb = f.blocks.len();
    let ns = f.slots.len();
    let mut slot_to_track = vec![u16::MAX; ns];
    let mut n_track = 0usize;
    if ns > 0 && nb > 1 {
        let mut slot_has_addr = vec![false; ns];
        let mut slot_has_write = vec![false; ns];
        for b in &f.blocks {
            for inst in &b.insts {
                match *inst {
                    Inst::StackAddr { slot, .. } => slot_has_addr[slot.index()] = true,
                    Inst::SlotStore { slot, .. } => slot_has_write[slot.index()] = true,
                    Inst::SlotCopy { dst_slot, .. } => slot_has_write[dst_slot.index()] = true,
                    Inst::Store { ptr, .. } | Inst::VecStore { ptr, .. } => {
                        if let MemBase::Slot(s) = ptrs.loc_of_ptr(ptr, 0, 1).base {
                            slot_has_write[s.index()] = true;
                        }
                    }
                    Inst::MemCpy { dst, .. } => {
                        if let MemBase::Slot(s) = ptrs.loc_of_ptr(dst, 0, 1).base {
                            slot_has_write[s.index()] = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        for si in 0..ns {
            let trackable = (!f.slots[si].escaped && !slot_has_addr[si]) || slot_uncaptured[si];
            if !f.slots[si].dead && trackable && slot_has_write[si] {
                if n_track >= 512 {
                    break;
                }
                slot_to_track[si] = n_track as u16;
                n_track += 1;
            }
        }
    }
    let mark_slot_live = |s: SlotId, slot_to_track: &[u16], bits: &mut [u64]| {
        let ti = slot_to_track[s.index()];
        if ti != u16::MAX {
            let t = ti as usize;
            bits[t >> 6] |= 1u64 << (t & 63);
        }
    };
    let n_words = n_track.div_ceil(64);
    let mut slot_live_in = if n_track > 0 { vec![0u64; nb * n_words] } else { Vec::new() };
    if n_track > 0 {
        let mut cur = vec![0u64; n_words];
        let mut df_changed = true;
        let mut iter = 0usize;
        while df_changed && iter < 64 {
            df_changed = false;
            iter += 1;
            for &bb in rpo.iter().rev() {
                let bi = bb.index();
                cur.fill(0);
                f.blocks[bi].term.for_each_succ(|s| {
                    let si = s.index();
                    if si < nb {
                        let sbase = si * n_words;
                        for w in 0..n_words {
                            cur[w] |= slot_live_in[sbase + w];
                        }
                    }
                });
                if let Terminator::TailCall { ref args, .. } = f.blocks[bi].term {
                    for &(_, _, v) in args {
                        if let MemBase::Slot(s) = ptrs.loc_of_ptr(v, 0, 1).base {
                            mark_slot_live(s, &slot_to_track, &mut cur);
                        }
                    }
                }
                for inst in f.blocks[bi].insts.iter().rev() {
                    match *inst {
                        Inst::Call(ref ci) => {
                            if let Some(lp) = ci.lpad {
                                let lpi = lp.index();
                                if lpi < nb {
                                    let lbase = lpi * n_words;
                                    for w in 0..n_words {
                                        cur[w] |= slot_live_in[lbase + w];
                                    }
                                }
                            }
                            if call_may_read_mem(ci, attrs) {
                                for &(_, _, v) in &ci.args {
                                    if let MemBase::Slot(s) = ptrs.loc_of_ptr(v, 0, 1).base {
                                        mark_slot_live(s, &slot_to_track, &mut cur);
                                    }
                                }
                            }
                        }
                        Inst::SlotStore { ty, slot, off, .. } => {
                            let ti = slot_to_track[slot.index()];
                            if ti != u16::MAX && off == 0 && ty.bytes() == f.slots[slot.index()].size {
                                let t = ti as usize;
                                cur[t >> 6] &= !(1u64 << (t & 63));
                            }
                        }
                        Inst::Store { ty, ptr, off, .. } => {
                            let loc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                            if let MemBase::Slot(s) = loc.base {
                                let ti = slot_to_track[s.index()];
                                if ti != u16::MAX && loc.off == 0 && ty.bytes() == f.slots[s.index()].size {
                                    let t = ti as usize;
                                    cur[t >> 6] &= !(1u64 << (t & 63));
                                }
                            }
                        }
                        Inst::SlotCopy { dst_slot, dst_off, src_slot, len, .. } => {
                            let dti = slot_to_track[dst_slot.index()];
                            if dti != u16::MAX && dst_off == 0 && len == f.slots[dst_slot.index()].size {
                                let t = dti as usize;
                                cur[t >> 6] &= !(1u64 << (t & 63));
                            }
                            mark_slot_live(src_slot, &slot_to_track, &mut cur);
                        }
                        Inst::MemCpy { dst, src, len } => {
                            let dloc = ptrs.loc_of_ptr(dst, 0, len);
                            if let MemBase::Slot(s) = dloc.base {
                                let dti = slot_to_track[s.index()];
                                if dti != u16::MAX && dloc.off == 0 && len == f.slots[s.index()].size {
                                    let t = dti as usize;
                                    cur[t >> 6] &= !(1u64 << (t & 63));
                                }
                            }
                            if let MemBase::Slot(s) = ptrs.loc_of_ptr(src, 0, len).base {
                                mark_slot_live(s, &slot_to_track, &mut cur);
                            }
                        }
                        Inst::SlotLoad { slot, .. } => {
                            mark_slot_live(slot, &slot_to_track, &mut cur);
                        }
                        Inst::Load { ptr, .. }
                        | Inst::VecLoad { ptr, .. }
                        | Inst::AtomicLoad { ptr, .. }
                        | Inst::AtomicRmw { ptr, .. }
                        | Inst::AtomicCas { ptr, .. } => {
                            if let MemBase::Slot(s) = ptrs.loc_of_ptr(ptr, 0, 1).base {
                                mark_slot_live(s, &slot_to_track, &mut cur);
                            }
                        }
                        Inst::LoadIdx { base, .. } => {
                            if let MemBase::Slot(s) = ptrs.loc_of_ptr(base, 0, 1).base {
                                mark_slot_live(s, &slot_to_track, &mut cur);
                            }
                        }
                        _ => {}
                    }
                }
                let base = bi * n_words;
                for w in 0..n_words {
                    if slot_live_in[base + w] != cur[w] {
                        slot_live_in[base + w] = cur[w];
                        df_changed = true;
                    }
                }
            }
        }
        if df_changed {
            // Did not converge within cap: fall back conservatively to all-live for cross-block tracking.
            slot_live_in.fill(u64::MAX);
        }
    }

    // 2. Intra-block + cross-block backward DSE: kill stores overwritten before any aliasing read,
    //    stores to tracked unescaped slots not live-out along any normal or unwind path, and
    //    stores to unescaped stack slots at function exit (`Ret`/`Trap`/`Unreachable`/`TailCall`).
    let mut killed_slot_copy = false;
    let mut cur_slot_live = vec![0u64; n_words];
    for bi in 0..nb {
        let mut exit_kills_unescaped = matches!(
            f.blocks[bi].term,
            Terminator::Ret(_) | Terminator::Trap | Terminator::Unreachable | Terminator::TailCall { .. }
        );
        let n = f.blocks[bi].insts.len();
        if n == 0 || (n < 2 && !exit_kills_unescaped && n_track == 0) {
            continue;
        }
            if n_track > 0 {
                cur_slot_live.fill(0);
                f.blocks[bi].term.for_each_succ(|s| {
                    let si = s.index();
                    if si < nb {
                        let sbase = si * n_words;
                        for w in 0..n_words {
                            cur_slot_live[w] |= slot_live_in[sbase + w];
                        }
                    }
                });
                if let Terminator::TailCall { ref args, .. } = f.blocks[bi].term {
                    for &(_, _, v) in args {
                        if let MemBase::Slot(s) = ptrs.loc_of_ptr(v, 0, 1).base {
                            mark_slot_live(s, &slot_to_track, &mut cur_slot_live);
                        }
                    }
                }
            }
            let mut dead = vec![false; n];
            let mut overwritten: Vec<MemLoc> = Vec::new();
            let mut overwritten_idx: Vec<(Val, Val, u8, u32)> = Vec::new();
            let mut live_unescaped_slots: FxSet<u32> = FxSet::default();
            for ii in (0..n).rev() {
                match f.blocks[bi].insts[ii] {
                    Inst::StoreIdx { ty, base, idx, scale, .. } => {
                        let covered = overwritten_idx.iter().any(|&(b, i, sc, sz)| {
                            b == base && i == idx && sc == scale && sz >= ty.bytes()
                        });
                        if covered {
                            dead[ii] = true;
                            changed = true;
                        } else if overwritten_idx.len() < 16 {
                            overwritten_idx.push((base, idx, scale, ty.bytes()));
                        }
                    }
                    Inst::Store { ty, ptr, off, .. } => {
                        let loc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                        let dead_cross_block = matches!(
                            loc.base,
                            MemBase::Slot(s)
                                if slot_to_track[s.index()] != u16::MAX
                                    && (cur_slot_live[(slot_to_track[s.index()] as usize) >> 6]
                                        & (1u64 << ((slot_to_track[s.index()] as usize) & 63)))
                                        == 0
                        );
                        let dead_at_exit = exit_kills_unescaped
                            && matches!(loc.base, MemBase::Slot(s) if !f.slots[s.index()].escaped && !live_unescaped_slots.contains(&s.0));
                        if dead_cross_block || dead_at_exit || is_covered_by(&overwritten, loc) {
                            dead[ii] = true;
                            changed = true;
                        } else {
                            add_overwritten(&mut overwritten, loc);
                            if let MemBase::Slot(s) = loc.base {
                                let ti = slot_to_track[s.index()];
                                if ti != u16::MAX && loc.off == 0 && ty.bytes() == f.slots[s.index()].size {
                                    let t = ti as usize;
                                    cur_slot_live[t >> 6] &= !(1u64 << (t & 63));
                                }
                            }
                        }
                    }
                Inst::SlotStore { ty, slot, off, .. } => {
                    let loc = ptrs.loc_of_slot(slot, off, ty.bytes());
                    let ti = slot_to_track[slot.index()];
                    let dead_cross_block = ti != u16::MAX && (cur_slot_live[(ti as usize) >> 6] & (1u64 << ((ti as usize) & 63))) == 0;
                    let dead_at_exit = exit_kills_unescaped
                        && !f.slots[slot.index()].escaped
                        && !live_unescaped_slots.contains(&slot.0);
                    if dead_cross_block || dead_at_exit || is_covered_by(&overwritten, loc) {
                        dead[ii] = true;
                        changed = true;
                    } else {
                        add_overwritten(&mut overwritten, loc);
                        if ti != u16::MAX && off == 0 && ty.bytes() == f.slots[slot.index()].size {
                            let t = ti as usize;
                            cur_slot_live[t >> 6] &= !(1u64 << (t & 63));
                        }
                    }
                }
                Inst::VecStore { ptr, off, .. } => {
                    let loc = ptrs.loc_of_ptr(ptr, off, 16);
                    let dead_at_exit = exit_kills_unescaped
                        && matches!(loc.base, MemBase::Slot(s) if !f.slots[s.index()].escaped && !live_unescaped_slots.contains(&s.0));
                    if dead_at_exit || is_covered_by(&overwritten, loc) {
                        dead[ii] = true;
                        changed = true;
                    } else {
                        add_overwritten(&mut overwritten, loc);
                    }
                }
                Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                    let wloc = ptrs.loc_of_slot(dst_slot, dst_off, len);
                    let dti = slot_to_track[dst_slot.index()];
                    let dead_cross_block = dti != u16::MAX && (cur_slot_live[(dti as usize) >> 6] & (1u64 << ((dti as usize) & 63))) == 0;
                    let dead_at_exit = exit_kills_unescaped
                        && !f.slots[dst_slot.index()].escaped
                        && !live_unescaped_slots.contains(&dst_slot.0);
                    if dead_cross_block || dead_at_exit || is_covered_by(&overwritten, wloc) {
                        dead[ii] = true;
                        killed_slot_copy = true;
                        changed = true;
                    } else {
                        // Execution order is read `src`, then write `dst`; backward order records `dst` write
                        // first, then kills anything aliasing `src` read (handles self-overlap soundly).
                        add_overwritten(&mut overwritten, wloc);
                        if dti != u16::MAX && dst_off == 0 && len == f.slots[dst_slot.index()].size {
                            let t = dti as usize;
                            cur_slot_live[t >> 6] &= !(1u64 << (t & 63));
                        }
                        let rloc = ptrs.loc_of_slot(src_slot, src_off, len);
                        kill_read_overlap(f, &mut overwritten, rloc, &slot_min_cap_strict, &na_info);
                        overwritten_idx.retain(|&(b, i, sc, _)| {
                            ptrs.idx_strictly_above_loc(b, i, sc, rloc)
                        });
                        let sti = slot_to_track[src_slot.index()];
                        if sti != u16::MAX {
                            let t = sti as usize;
                            cur_slot_live[t >> 6] |= 1u64 << (t & 63);
                        }
                        if exit_kills_unescaped && !f.slots[src_slot.index()].escaped {
                            live_unescaped_slots.insert(src_slot.0);
                        }
                    }
                }
                Inst::MemCpy { dst, src, len } => {
                    let wloc = ptrs.loc_of_ptr(dst, 0, len);
                    let dead_cross_block = matches!(
                        wloc.base,
                        MemBase::Slot(s)
                            if slot_to_track[s.index()] != u16::MAX
                                && (cur_slot_live[(slot_to_track[s.index()] as usize) >> 6]
                                    & (1u64 << ((slot_to_track[s.index()] as usize) & 63)))
                                    == 0
                    );
                    let dead_at_exit = exit_kills_unescaped
                        && matches!(wloc.base, MemBase::Slot(s) if !f.slots[s.index()].escaped && !live_unescaped_slots.contains(&s.0));
                    if len == 0 || dead_cross_block || dead_at_exit || is_covered_by(&overwritten, wloc) {
                        dead[ii] = true;
                        killed_slot_copy = true;
                        changed = true;
                    } else {
                        add_overwritten(&mut overwritten, wloc);
                        if let MemBase::Slot(s) = wloc.base {
                            let dti = slot_to_track[s.index()];
                            if dti != u16::MAX && wloc.off == 0 && len == f.slots[s.index()].size {
                                let t = dti as usize;
                                cur_slot_live[t >> 6] &= !(1u64 << (t & 63));
                            }
                        }
                        let rloc = ptrs.loc_of_ptr(src, 0, len);
                        kill_read_overlap(f, &mut overwritten, rloc, &slot_min_cap_strict, &na_info);
                        overwritten_idx.retain(|&(b, i, sc, _)| {
                            ptrs.idx_strictly_above_loc(b, i, sc, rloc)
                        });
                        if let MemBase::Slot(s) = rloc.base {
                            mark_slot_live(s, &slot_to_track, &mut cur_slot_live);
                            if exit_kills_unescaped && !f.slots[s.index()].escaped {
                                live_unescaped_slots.insert(s.0);
                            }
                        }
                    }
                }
                Inst::Load { ty, ptr, off, .. } => {
                    let rloc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                    kill_read_overlap(f, &mut overwritten, rloc, &slot_min_cap_strict, &na_info);
                    overwritten_idx.retain(|&(b, i, sc, _)| {
                        ptrs.idx_strictly_above_loc(b, i, sc, rloc)
                    });
                    if let MemBase::Slot(s) = rloc.base {
                        mark_slot_live(s, &slot_to_track, &mut cur_slot_live);
                        if exit_kills_unescaped && !f.slots[s.index()].escaped {
                            live_unescaped_slots.insert(s.0);
                        }
                    }
                }
                Inst::SlotLoad { ty, slot, off, .. } => {
                    let rloc = ptrs.loc_of_slot(slot, off, ty.bytes());
                    kill_read_overlap(f, &mut overwritten, rloc, &slot_min_cap_strict, &na_info);
                    overwritten_idx.retain(|&(b, i, sc, _)| {
                        ptrs.idx_strictly_above_loc(b, i, sc, rloc)
                    });
                    let ti = slot_to_track[slot.index()];
                    if ti != u16::MAX {
                        let t = ti as usize;
                        cur_slot_live[t >> 6] |= 1u64 << (t & 63);
                    }
                    if exit_kills_unescaped && !f.slots[slot.index()].escaped {
                        live_unescaped_slots.insert(slot.0);
                    }
                }
                Inst::StackAddr { slot, .. } => {
                    if exit_kills_unescaped {
                        live_unescaped_slots.insert(slot.0);
                    }
                }
                Inst::Call(ref ci) => {
                    if let Some(lp) = ci.lpad {
                        overwritten.clear();
                        overwritten_idx.clear();
                        exit_kills_unescaped = false;
                        if n_track > 0 && lp.index() < nb {
                            let lbase = lp.index() * n_words;
                            for w in 0..n_words {
                                cur_slot_live[w] |= slot_live_in[lbase + w];
                            }
                        }
                    } else if call_may_read_mem(ci, attrs) {
                        overwritten_idx.clear();
                        overwritten.retain(|w| {
                            w.is_unescaped_slot(f)
                                || matches!(
                                    w.base,
                                    MemBase::Param(p)
                                        if f.param_noalias.contains(p)
                                            && !na_info.call_may_read_param(ci, p, attrs)
                                )
                                || matches!(
                                    w.base,
                                    MemBase::Ptr(r)
                                        if na_info.is_fresh_alloc(r)
                                            && !na_info.call_may_read_param(ci, r, attrs)
                                )
                                || matches!(
                                    w.base,
                                    MemBase::Slot(ws)
                                        if is_loc_uncaptured(f, *w, &slot_min_cap_strict)
                                            && ci.args.iter().all(|&(_, _, v)| {
                                                ptrs.loc_of_ptr(v, 0, 1).base != MemBase::Slot(ws)
                                            })
                                )
                        });
                    }
                    if n_track > 0 && call_may_read_mem(ci, attrs) {
                        for &(_, _, v) in &ci.args {
                            if let MemBase::Slot(s) = ptrs.loc_of_ptr(v, 0, 1).base {
                                mark_slot_live(s, &slot_to_track, &mut cur_slot_live);
                            }
                        }
                    }
                }
                Inst::LoadIdx { base, idx, scale, .. } => {
                    overwritten_idx.clear();
                    let rbase = ptrs.loc_of_ptr(base, 0, 1).base;
                    overwritten.retain(|w| {
                        ptrs.idx_strictly_above_loc(base, idx, scale, *w)
                            || (w.is_unescaped_slot(f) && w.base != rbase)
                            || (is_loc_uncaptured(f, *w, &slot_min_cap_strict) && w.base != rbase)
                            || match (w.base, rbase) {
                                (MemBase::Slot(s1), MemBase::Slot(s2)) => s1 != s2,
                                (MemBase::Slot(_), MemBase::Param(_))
                                | (MemBase::Param(_), MemBase::Slot(_))
                                | (MemBase::Slot(_), MemBase::Global(_))
                                | (MemBase::Global(_), MemBase::Slot(_)) => true,
                                (MemBase::Param(p1), MemBase::Param(p2)) => {
                                    p1 != p2
                                        && (f.param_noalias.contains(p1)
                                            || f.param_noalias.contains(p2))
                                }
                                (MemBase::Param(p), MemBase::Global(_))
                                | (MemBase::Global(_), MemBase::Param(p)) => {
                                    f.param_noalias.contains(p)
                                }
                                (MemBase::Param(p), MemBase::Ptr(v))
                                | (MemBase::Ptr(v), MemBase::Param(p)) => {
                                    na_info.is_disjoint_from_ptr(p, v)
                                }
                                _ => false,
                            }
                    });
                    if let MemBase::Slot(s) = rbase {
                        mark_slot_live(s, &slot_to_track, &mut cur_slot_live);
                        if exit_kills_unescaped && !f.slots[s.index()].escaped {
                            live_unescaped_slots.insert(s.0);
                        }
                    }
                }
                Inst::VecLoad { ptr, off, .. } => {
                    let rloc = ptrs.loc_of_ptr(ptr, off, 16);
                    kill_read_overlap(f, &mut overwritten, rloc, &slot_min_cap_strict, &na_info);
                    overwritten_idx.retain(|&(b, i, sc, _)| {
                        ptrs.idx_strictly_above_loc(b, i, sc, rloc)
                    });
                    if let MemBase::Slot(s) = rloc.base {
                        mark_slot_live(s, &slot_to_track, &mut cur_slot_live);
                        if exit_kills_unescaped && !f.slots[s.index()].escaped {
                            live_unescaped_slots.insert(s.0);
                        }
                    }
                }
                Inst::AtomicLoad { ptr, .. }
                | Inst::AtomicRmw { ptr, .. }
                | Inst::AtomicCas { ptr, .. } => {
                    overwritten_idx.clear();
                    let rbase = ptrs.loc_of_ptr(ptr, 0, 1).base;
                    overwritten.retain(|w| w.is_unescaped_slot(f) && w.base != rbase);
                    if let MemBase::Slot(s) = rbase {
                        mark_slot_live(s, &slot_to_track, &mut cur_slot_live);
                        if exit_kills_unescaped && !f.slots[s.index()].escaped {
                            live_unescaped_slots.insert(s.0);
                        }
                    }
                }
                Inst::Fence { .. } => {
                    overwritten_idx.clear();
                    overwritten.retain(|w| w.is_unescaped_slot(f));
                }
                _ => {}
            }
        }
        if dead.iter().any(|&d| d) {
            let mut idx = 0;
            f.blocks[bi].insts.retain(|_| {
                let keep = !dead[idx];
                idx += 1;
                keep
            });
        }
    }

    // If intra-block DSE deleted a dead `SlotCopy`, its `src_slot` may now be completely unread!
    if killed_slot_copy && elim_dead_unescaped_slots(f) {
        changed = true;
    }

    changed
}

/// Wave 135: Combines adjacent 64-bit stores of the two `I64` lanes of the same `V128` vector
/// (`Store(I64, p, o, VecExtract(I64, v, 0))` + `Store(I64, p, o+8, VecExtract(I64, v, 1))`, in either order,
/// with zero intervening memory operations) into a single `Inst::VecStore { ptr: p, off: o, val: v }`.
/// Eliminates `2× mov.d + stp/2× str` in `Option<V128>` / `Result<(V128, V128), E>`
/// (e.g. `uuid-simd`, `base64-simd`).
#[cfg(target_endian = "little")]
fn combine_vec_extract_stores(f: &mut SsaFn) -> bool {
    crate::check::pass(f, "mem_opt.combine_vec_extract_stores", combine_vec_extract_stores_pass)
}

#[cfg(not(target_endian = "little"))]
fn combine_vec_extract_stores(_f: &mut SsaFn) -> bool {
    false
}

#[cfg(target_endian = "little")]
fn combine_vec_extract_stores_pass(f: &mut SsaFn) -> bool {
    let mut has_ve = false;
    let mut has_pair_block = false;
    for b in &f.blocks {
        let mut i64_stores = 0u32;
        for inst in &b.insts {
            match *inst {
                Inst::VecExtract { dst_ty: Ty::I64, elem: VecElem::I64, lane: 0 | 1, .. } => {
                    has_ve = true;
                }
                Inst::Store { ty: Ty::I64, .. } => i64_stores += 1,
                _ => {}
            }
        }
        if i64_stores >= 2 {
            has_pair_block = true;
        }
    }
    if !has_ve || !has_pair_block {
        return false;
    }

    let rpo = f.rpo();
    let mut vec_lane: FxMap<u32, (Val, u8)> = FxMap::default();
    let mut ptr_off: FxMap<u32, (Val, i64)> = FxMap::default();
    for &bid in &rpo {
        for inst in &f.blocks[bid.index()].insts {
            match *inst {
                Inst::VecExtract { dst, dst_ty: Ty::I64, elem: VecElem::I64, vec, lane }
                    if lane <= 1 && f.val_ty[vec.index()] == Ty::V128 =>
                {
                    vec_lane.insert(dst.0, (vec, lane));
                }
                Inst::Copy { dst, ty, src } => {
                    if let Some(&vl) = vec_lane.get(&src.0) {
                        vec_lane.insert(dst.0, vl);
                    }
                    if matches!(ty, Ty::Ptr | Ty::I64) {
                        let (base, off) = ptr_off.get(&src.0).copied().unwrap_or((src, 0));
                        ptr_off.insert(dst.0, (base, off));
                    }
                }
                Inst::Bitcast { dst, dst_ty, src } => {
                    if dst_ty == Ty::I64
                        && let Some(&vl) = vec_lane.get(&src.0)
                    {
                        vec_lane.insert(dst.0, vl);
                    }
                    if matches!(dst_ty, Ty::Ptr | Ty::I64) && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) {
                        let (base, off) = ptr_off.get(&src.0).copied().unwrap_or((src, 0));
                        ptr_off.insert(dst.0, (base, off));
                    }
                }
                Inst::IntBinImm { dst, ty, op: op @ (IntBinOp::Add | IntBinOp::Sub), lhs, imm }
                    if matches!(ty, Ty::Ptr | Ty::I64) && imm <= 4096 =>
                {
                    let delta = if op == IntBinOp::Add { imm as i64 } else { -(imm as i64) };
                    let (base, prev) = ptr_off.get(&lhs.0).copied().unwrap_or((lhs, 0));
                    if let Some(sum) = prev.checked_add(delta) {
                        ptr_off.insert(dst.0, (base, sum));
                    }
                }
                _ => {}
            }
        }
    }
    if vec_lane.is_empty() {
        return false;
    }

    let resolve_ptr = |ptr: Val, off: i32| -> Option<(Val, i64)> {
        let (base, po) = ptr_off.get(&ptr.0).copied().unwrap_or((ptr, 0));
        po.checked_add(off as i64).map(|tot| (base, tot))
    };

    let mut changed = false;
    for bi in 0..f.blocks.len() {
        #[derive(Clone, Copy)]
        struct PendingLaneStore {
            idx: usize,
            base: Val,
            off: i64,
            vec: Val,
            lane: u8,
        }
        let mut pending: Option<PendingLaneStore> = None;
        let mut kills: Vec<usize> = Vec::new();
        let mut replacements: Vec<(usize, Inst)> = Vec::new();

        for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
            match *inst {
                Inst::Store { ty: Ty::I64, ptr, off, val } => {
                    if let (Some(&(vec, lane)), Some((base, eff_off))) =
                        (vec_lane.get(&val.0), resolve_ptr(ptr, off))
                    {
                        if let Some(prev) = pending
                            && prev.base == base
                            && prev.vec == vec
                            && prev.lane != lane
                        {
                            let lo_off = if prev.lane == 0 && prev.off.checked_add(8) == Some(eff_off) {
                                Some(prev.off)
                            } else if prev.lane == 1 && eff_off.checked_add(8) == Some(prev.off) {
                                Some(eff_off)
                            } else {
                                None
                            };
                            if let Some(lo) = lo_off
                                && f.val_ty[base.index()] == Ty::Ptr
                                && let Ok(lo_i32) = i32::try_from(lo)
                            {
                                kills.push(prev.idx);
                                replacements.push((ii, Inst::VecStore { ptr: base, off: lo_i32, val: vec }));
                                pending = None;
                                continue;
                            }
                        }
                        pending = Some(PendingLaneStore { idx: ii, base, off: eff_off, vec, lane });
                    } else {
                        pending = None;
                    }
                }
                Inst::Load { .. }
                | Inst::LoadIdx { .. }
                | Inst::VecLoad { .. }
                | Inst::SlotLoad { .. }
                | Inst::Store { .. }
                | Inst::StoreIdx { .. }
                | Inst::VecStore { .. }
                | Inst::SlotStore { .. }
                | Inst::SlotCopy { .. }
                | Inst::MemCpy { .. }
                | Inst::Call(_)
                | Inst::AtomicLoad { .. }
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::Fence { .. } => {
                    pending = None;
                }
                _ => {}
            }
        }

        if !replacements.is_empty() {
            changed = true;
            let insts = &mut f.blocks[bi].insts;
            for (ii, new_inst) in replacements {
                insts[ii] = new_inst;
            }
            let mut kill_mask = vec![false; insts.len()];
            for ki in kills {
                kill_mask[ki] = true;
            }
            let mut idx = 0usize;
            insts.retain(|_| {
                let keep = !kill_mask[idx];
                idx += 1;
                keep
            });
        }
    }
    changed
}

/// Wave 136: Combines two adjacent 64-bit little-endian loads (`Load(I64|F64, p, o)` + `Load(I64|F64, p, o+8)`)
/// packed into a 128-bit vector via `VecSplat(I64|F64, lo) + VecInsert(1, hi)` (or `VecInsert(0, lo) +`
/// `VecInsert(1, hi)`, in either lane order, same block, same memory epoch, single-use loads/intermediates)
/// into a single `Inst::VecLoad { dst, ptr: p, off: o }`. Eliminates `2× ldr + dup + ins` cross-domain overhead!
#[cfg(target_endian = "little")]
fn combine_adjacent_vec_loads(f: &mut SsaFn) -> bool {
    crate::check::pass(f, "mem_opt.combine_vec_loads", combine_adjacent_vec_loads_pass)
}

#[cfg(not(target_endian = "little"))]
fn combine_adjacent_vec_loads(_f: &mut SsaFn) -> bool {
    false
}

#[cfg(target_endian = "little")]
fn combine_adjacent_vec_loads_pass(f: &mut SsaFn) -> bool {
    let mut has_pair = false;
    for b in &f.blocks {
        let mut loads64 = 0u32;
        let mut has_ins = false;
        for inst in &b.insts {
            match *inst {
                Inst::Load { ty: Ty::I64 | Ty::F64, .. } => loads64 += 1,
                Inst::VecInsert { elem: VecElem::I64 | VecElem::F64, lane: 0 | 1, .. } => has_ins = true,
                _ => {}
            }
        }
        if loads64 >= 2 && has_ins {
            has_pair = true;
            break;
        }
    }
    if !has_pair {
        return false;
    }

    let nv = f.val_ty.len();
    let mut use_cnt = vec![0u32; nv];
    for b in &f.blocks {
        for phi in &b.phis {
            for &(_, v) in &phi.args {
                use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1);
            }
        }
        for inst in &b.insts {
            inst.for_each_use(|v| use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1));
        }
        b.term.for_each_use(|v| use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1));
    }

    let rpo = f.rpo();
    let mut ptr_off: FxMap<u32, (Val, i64)> = FxMap::default();
    for &bid in &rpo {
        for inst in &f.blocks[bid.index()].insts {
            match *inst {
                Inst::Copy { dst, ty, src } if matches!(ty, Ty::Ptr | Ty::I64) => {
                    let (base, off) = ptr_off.get(&src.0).copied().unwrap_or((src, 0));
                    ptr_off.insert(dst.0, (base, off));
                }
                Inst::Bitcast { dst, dst_ty, src }
                    if matches!(dst_ty, Ty::Ptr | Ty::I64)
                        && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                {
                    let (base, off) = ptr_off.get(&src.0).copied().unwrap_or((src, 0));
                    ptr_off.insert(dst.0, (base, off));
                }
                Inst::IntBinImm { dst, ty, op: op @ (IntBinOp::Add | IntBinOp::Sub), lhs, imm }
                    if matches!(ty, Ty::Ptr | Ty::I64) && imm <= 4096 =>
                {
                    let delta = if op == IntBinOp::Add { imm as i64 } else { -(imm as i64) };
                    let (base, prev) = ptr_off.get(&lhs.0).copied().unwrap_or((lhs, 0));
                    if let Some(sum) = prev.checked_add(delta) {
                        ptr_off.insert(dst.0, (base, sum));
                    }
                }
                _ => {}
            }
        }
    }

    let resolve_ptr = |ptr: Val, off: i32| -> Option<(Val, i64)> {
        let (base, po) = ptr_off.get(&ptr.0).copied().unwrap_or((ptr, 0));
        if f.val_ty[base.index()] != Ty::Ptr {
            return None;
        }
        po.checked_add(off as i64).map(|tot| (base, tot))
    };

    #[derive(Clone, Copy)]
    struct LoadRec {
        kill_iis: [usize; 3],
        kill_len: u8,
        base: Val,
        off: i64,
        epoch: u32,
        single_chain: bool,
    }

    let mut changed = false;
    for bi in 0..f.blocks.len() {
        let mut epoch = 0u32;
        let mut loads: FxMap<u32, LoadRec> = FxMap::default();
        let mut splats: FxMap<u32, (usize, VecElem, Val)> = FxMap::default();
        let mut inserts: FxMap<u32, (usize, VecElem, u8, Val)> = FxMap::default();
        let mut kills: Vec<usize> = Vec::new();
        let mut replacements: Vec<(usize, Inst)> = Vec::new();

        for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
            match *inst {
                Inst::Load { dst, ty: Ty::I64 | Ty::F64, ptr, off } => {
                    if let Some((base, eff_off)) = resolve_ptr(ptr, off) {
                        loads.insert(
                            dst.0,
                            LoadRec {
                                kill_iis: [ii, 0, 0],
                                kill_len: 1,
                                base,
                                off: eff_off,
                                epoch,
                                single_chain: use_cnt[dst.index()] == 1,
                            },
                        );
                    }
                }
                Inst::Copy { dst, src, .. } => {
                    if let Some(&lr) = loads.get(&src.0)
                        && (lr.kill_len as usize) < 3
                    {
                        let mut next = lr;
                        next.kill_iis[next.kill_len as usize] = ii;
                        next.kill_len += 1;
                        next.single_chain = lr.single_chain && use_cnt[dst.index()] == 1;
                        loads.insert(dst.0, next);
                    }
                }
                Inst::Bitcast { dst, dst_ty: Ty::I64 | Ty::F64, src }
                    if matches!(f.val_ty[src.index()], Ty::I64 | Ty::F64) =>
                {
                    if let Some(&lr) = loads.get(&src.0)
                        && (lr.kill_len as usize) < 3
                    {
                        let mut next = lr;
                        next.kill_iis[next.kill_len as usize] = ii;
                        next.kill_len += 1;
                        next.single_chain = lr.single_chain && use_cnt[dst.index()] == 1;
                        loads.insert(dst.0, next);
                    }
                }
                Inst::VecSplat { dst, elem: elem @ (VecElem::I64 | VecElem::F64), src } => {
                    splats.insert(dst.0, (ii, elem, src));
                }
                Inst::VecInsert { dst, elem: elem @ (VecElem::I64 | VecElem::F64), vec, lane: lane @ (0 | 1), val } => {
                    let prev_info = if use_cnt[vec.index()] == 1 {
                        if let Some(&(s_ii, s_elem, s_src)) = splats.get(&vec.0)
                            && s_elem == elem
                        {
                            Some((s_ii, s_src))
                        } else if let Some(&(i_ii, i_elem, i_lane, i_val)) = inserts.get(&vec.0)
                            && i_elem == elem
                            && i_lane == (1 - lane)
                        {
                            Some((i_ii, i_val))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some((mid_ii, other_val)) = prev_info {
                        let (lo_v, hi_v) = if lane == 1 { (other_val, val) } else { (val, other_val) };
                        if lo_v != hi_v
                            && let (Some(&lo_r), Some(&hi_r)) = (loads.get(&lo_v.0), loads.get(&hi_v.0))
                            && lo_r.single_chain
                            && hi_r.single_chain
                            && lo_r.epoch == epoch
                            && hi_r.epoch == epoch
                            && lo_r.base == hi_r.base
                            && lo_r.off.checked_add(8) == Some(hi_r.off)
                            && let Ok(lo_i32) = i32::try_from(lo_r.off)
                        {
                            for k in 0..(lo_r.kill_len as usize) {
                                kills.push(lo_r.kill_iis[k]);
                            }
                            for k in 0..(hi_r.kill_len as usize) {
                                kills.push(hi_r.kill_iis[k]);
                            }
                            kills.push(mid_ii);
                            replacements.push((ii, Inst::VecLoad { dst, ptr: lo_r.base, off: lo_i32 }));
                            continue;
                        }
                    }
                    inserts.insert(dst.0, (ii, elem, lane, val));
                }
                Inst::Store { .. }
                | Inst::StoreIdx { .. }
                | Inst::VecStore { .. }
                | Inst::SlotStore { .. }
                | Inst::SlotCopy { .. }
                | Inst::MemCpy { .. }
                | Inst::Call(_)
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::Fence { .. } => {
                    epoch += 1;
                }
                Inst::IntBin { op, .. } | Inst::IntBinImm { op, .. } if op.divides() => {
                    epoch += 1;
                }
                _ => {}
            }
        }

        if !replacements.is_empty() {
            changed = true;
            let insts = &mut f.blocks[bi].insts;
            for (ii, new_inst) in replacements {
                insts[ii] = new_inst;
            }
            let mut kill_mask = vec![false; insts.len()];
            for ki in kills {
                kill_mask[ki] = true;
            }
            let mut idx = 0usize;
            insts.retain(|_| {
                let keep = !kill_mask[idx];
                idx += 1;
                keep
            });
        }
    }
    changed
}

/// Wave 134 + Wave 135: Combines adjacent little-endian byte/halfword/word loads joined by arbitrary `Or`/`Add`
/// trees (2B, 4B, or 8B contiguous little-endian coverage, e.g. `u16::from_le_bytes`, `u32::from_le_bytes`,
/// `u64::from_le_bytes`, or mixed `I32 + I16 + I8 + I8` trees) within the same basic block (zero intervening
/// writes/calls/barriers and single-use narrow loads/intermediates) into a single wide `Load` or `LoadIdx`
/// (`I16` / `I32` / `I64`).
#[cfg(target_endian = "little")]
fn combine_adjacent_le_loads(f: &mut SsaFn) -> bool {
    crate::check::pass(f, "mem_opt.combine_le_loads", combine_adjacent_le_loads_pass)
}

#[cfg(not(target_endian = "little"))]
fn combine_adjacent_le_loads(_f: &mut SsaFn) -> bool {
    false
}

#[cfg(target_endian = "little")]
fn combine_adjacent_le_loads_pass(f: &mut SsaFn) -> bool {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum LeBase {
        Ptr(Val),
        Idx { base: Val, idx_base: Val },
    }

    #[derive(Clone, Copy)]
    struct LeTree {
        base: LeBase,
        epoch: u32,
        /// Byte offset of bit-0 relative to `base` (`off - shift_bytes`).
        origin: i64,
        /// Bitmask of covered bytes in `0..8` (bit `i` = byte `origin + i` at bits `8*i..8*i+8`).
        mask: u8,
        /// Index `Val` for `LeBase::Idx` at byte 0 (`mask & 1 != 0`).
        origin_idx: Val,
        n_loads: u8,
        load_vals: [Val; 8],
    }

    let mut has_cand = false;
    for b in &f.blocks {
        let mut n_loads = 0u32;
        let mut has_comb = false;
        for inst in &b.insts {
            match *inst {
                Inst::Load { ty: Ty::I8 | Ty::I16 | Ty::I32, .. }
                | Inst::LoadIdx { ty: Ty::I8 | Ty::I16 | Ty::I32, scale: 0, .. } => n_loads += 1,
                Inst::IntBin { op: IntBinOp::Or | IntBinOp::Add, ty: Ty::I16 | Ty::I32 | Ty::I64, .. } => {
                    has_comb = true;
                }
                _ => {}
            }
        }
        if n_loads >= 2 && has_comb {
            has_cand = true;
            break;
        }
    }
    if !has_cand {
        return false;
    }

    // Count total uses of every value across `f` so absorbed narrow loads & intermediates are strictly single-use.
    let nv = f.val_ty.len();
    let mut use_cnt = vec![0u32; nv];
    for b in &f.blocks {
        for phi in &b.phis {
            for &(_, v) in &phi.args {
                if v.is_valid() {
                    use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1);
                }
            }
        }
        for inst in &b.insts {
            inst.for_each_use(|v| {
                if v.is_valid() {
                    use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1);
                }
            });
        }
        b.term.for_each_use(|v| {
            if v.is_valid() {
                use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1);
            }
        });
    }

    // Normalize single-hop `AddImm`/`SubImm`/`Copy`/`Bitcast` offsets for both scalar indices and pointers.
    let rpo = f.rpo();
    let mut idx_off: FxMap<u32, (Val, i64)> = FxMap::default();
    let mut ptr_off: FxMap<u32, (Val, i64)> = FxMap::default();
    for &bid in &rpo {
        for inst in &f.blocks[bid.index()].insts {
            match *inst {
                Inst::Copy { dst, ty, src } if matches!(ty, Ty::Ptr | Ty::I64) => {
                    let (base, off) = ptr_off.get(&src.0).copied().unwrap_or((src, 0));
                    ptr_off.insert(dst.0, (base, off));
                }
                Inst::Bitcast { dst, dst_ty, src }
                    if matches!(dst_ty, Ty::Ptr | Ty::I64)
                        && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                {
                    let (base, off) = ptr_off.get(&src.0).copied().unwrap_or((src, 0));
                    ptr_off.insert(dst.0, (base, off));
                }
                Inst::IntBinImm { dst, ty, op: op @ (IntBinOp::Add | IntBinOp::Sub), lhs, imm }
                    if matches!(ty, Ty::Ptr | Ty::I64 | Ty::I32) && imm <= 64 =>
                {
                    let delta = if op == IntBinOp::Add { imm as i64 } else { -(imm as i64) };
                    if matches!(ty, Ty::I64 | Ty::I32) {
                        idx_off.insert(dst.0, (lhs, delta));
                    }
                    if matches!(ty, Ty::Ptr | Ty::I64) {
                        let (base, prev) = ptr_off.get(&lhs.0).copied().unwrap_or((lhs, 0));
                        if let Some(sum) = prev.checked_add(delta) {
                            ptr_off.insert(dst.0, (base, sum));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut any_changed = false;
    for bi in 0..f.blocks.len() {
        let mut n_loads = 0u32;
        let mut has_comb = false;
        for inst in &f.blocks[bi].insts {
            match *inst {
                Inst::Load { ty: Ty::I8 | Ty::I16 | Ty::I32, .. }
                | Inst::LoadIdx { ty: Ty::I8 | Ty::I16 | Ty::I32, scale: 0, .. } => n_loads += 1,
                Inst::IntBin { op: IntBinOp::Or | IntBinOp::Add, ty: Ty::I16 | Ty::I32 | Ty::I64, .. } => {
                    has_comb = true;
                }
                _ => {}
            }
        }
        if n_loads < 2 || !has_comb {
            continue;
        }

        let mut tree_of: FxMap<u32, LeTree> = FxMap::default();
        let mut epoch = 0u32;
        let mut cands: Vec<(usize, Val, Ty, Ty, LeTree)> = Vec::new();

        for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
            match *inst {
                Inst::Store { .. }
                | Inst::StoreIdx { .. }
                | Inst::VecStore { .. }
                | Inst::SlotStore { .. }
                | Inst::SlotCopy { .. }
                | Inst::MemCpy { .. }
                | Inst::Call(_)
                | Inst::AtomicLoad { .. }
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::Fence { .. } => {
                    epoch = epoch.wrapping_add(1);
                }
                Inst::Load { dst, ty: ty @ (Ty::I8 | Ty::I16 | Ty::I32), ptr, off } => {
                    let (base_ptr, po) = ptr_off.get(&ptr.0).copied().unwrap_or((ptr, 0));
                    if let Some(eff_off) = po.checked_add(off as i64) {
                        let mask = ((1u16 << ty.bytes()) - 1) as u8;
                        let mut load_vals = [Val::INVALID; 8];
                        load_vals[0] = dst;
                        tree_of.insert(
                            dst.0,
                            LeTree {
                                base: LeBase::Ptr(base_ptr),
                                epoch,
                                origin: eff_off,
                                mask,
                                origin_idx: Val::INVALID,
                                n_loads: 1,
                                load_vals,
                            },
                        );
                    }
                }
                Inst::LoadIdx { dst, ty: ty @ (Ty::I8 | Ty::I16 | Ty::I32), base, idx, scale: 0 } => {
                    let (idx_base, idx_delta) = idx_off.get(&idx.0).copied().unwrap_or((idx, 0));
                    let mask = ((1u16 << ty.bytes()) - 1) as u8;
                    let mut load_vals = [Val::INVALID; 8];
                    load_vals[0] = dst;
                    tree_of.insert(
                        dst.0,
                        LeTree {
                            base: LeBase::Idx { base, idx_base },
                            epoch,
                            origin: idx_delta,
                            mask,
                            origin_idx: idx,
                            n_loads: 1,
                            load_vals,
                        },
                    );
                }
                Inst::Copy { dst, src, .. } | Inst::ZExt { dst, src, .. } => {
                    if use_cnt.get(src.index()).copied().unwrap_or(99) == 1
                        && let Some(&t) = tree_of.get(&src.0)
                        && t.epoch == epoch
                    {
                        tree_of.insert(dst.0, t);
                    }
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::Shl, lhs, imm }
                    if matches!(ty, Ty::I16 | Ty::I32 | Ty::I64)
                        && imm > 0
                        && imm < ty.bits() as u64
                        && imm % 8 == 0
                        && use_cnt.get(lhs.index()).copied().unwrap_or(99) == 1 =>
                {
                    if let Some(&t) = tree_of.get(&lhs.0)
                        && t.epoch == epoch
                    {
                        let sb = (imm / 8) as u32;
                        let ty_bytes = ty.bytes() as u32;
                        let shifted = (t.mask as u16) << sb;
                        let limit = ((1u32 << ty_bytes) - 1) as u16;
                        if shifted <= limit
                            && (shifted >> sb) == (t.mask as u16)
                            && let Some(new_origin) = t.origin.checked_sub(sb as i64)
                        {
                            tree_of.insert(
                                dst.0,
                                LeTree {
                                    origin: new_origin,
                                    mask: shifted as u8,
                                    origin_idx: Val::INVALID,
                                    ..t
                                },
                            );
                        }
                    }
                }
                Inst::IntBin { dst, ty, op: IntBinOp::Or | IntBinOp::Add, lhs, rhs }
                    if matches!(ty, Ty::I16 | Ty::I32 | Ty::I64)
                        && lhs != rhs
                        && use_cnt.get(lhs.index()).copied().unwrap_or(99) == 1
                        && use_cnt.get(rhs.index()).copied().unwrap_or(99) == 1 =>
                {
                    if let (Some(&tl), Some(&tr)) = (tree_of.get(&lhs.0), tree_of.get(&rhs.0))
                        && tl.epoch == epoch
                        && tr.epoch == epoch
                        && tl.base == tr.base
                        && tl.origin == tr.origin
                        && (tl.mask & tr.mask) == 0
                        && (tl.n_loads as usize) + (tr.n_loads as usize) <= 8
                    {
                        let mut load_vals = tl.load_vals;
                        let nl = tl.n_loads as usize;
                        for k in 0..(tr.n_loads as usize) {
                            load_vals[nl + k] = tr.load_vals[k];
                        }
                        let combined_mask = tl.mask | tr.mask;
                        let origin_idx = if (tl.mask & 1) != 0 {
                            tl.origin_idx
                        } else if (tr.mask & 1) != 0 {
                            tr.origin_idx
                        } else {
                            Val::INVALID
                        };
                        let comb = LeTree {
                            base: tl.base,
                            epoch,
                            origin: tl.origin,
                            mask: combined_mask,
                            origin_idx,
                            n_loads: tl.n_loads + tr.n_loads,
                            load_vals,
                        };
                        tree_of.insert(dst.0, comb);
                        let wide_ty = match combined_mask {
                            0x03 => Some(Ty::I16),
                            0x0F => Some(Ty::I32),
                            0xFF => Some(Ty::I64),
                            _ => None,
                        };
                        if let Some(wty) = wide_ty
                            && wty.bits() <= ty.bits()
                        {
                            let addr_ok = match comb.base {
                                LeBase::Ptr(_) => i32::try_from(comb.origin).is_ok(),
                                LeBase::Idx { .. } => comb.origin_idx.is_valid(),
                            };
                            if addr_ok {
                                cands.push((ii, dst, ty, wty, comb));
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if cands.is_empty() {
            continue;
        }
        // Greedily pick outermost (largest) non-overlapping replacements in reverse instruction order.
        let mut claimed: FxSet<u32> = FxSet::default();
        let mut chosen: Vec<(usize, Val, Ty, Ty, LeTree)> = Vec::new();
        for cand in cands.into_iter().rev() {
            let t = cand.4;
            let nl = t.n_loads as usize;
            if t.load_vals[..nl].iter().any(|v| claimed.contains(&v.0)) {
                continue;
            }
            for v in &t.load_vals[..nl] {
                claimed.insert(v.0);
            }
            chosen.push(cand);
        }
        if chosen.is_empty() {
            continue;
        }
        chosen.sort_by_key(|c| c.0);
        any_changed = true;

        let mut new_insts = Vec::with_capacity(f.blocks[bi].insts.len() + chosen.len());
        let mut citer = chosen.into_iter().peekable();
        let old_insts = std::mem::take(&mut f.blocks[bi].insts);
        for (ii, inst) in old_insts.into_iter().enumerate() {
            if citer.peek().is_some_and(|c| c.0 == ii) {
                let (_, dst, dst_ty, wty, t) = citer.next().unwrap();
                let wide_v = f.new_val(wty);
                let ld_inst = match t.base {
                    LeBase::Ptr(ptr) => Inst::Load { dst: wide_v, ty: wty, ptr, off: t.origin as i32 },
                    LeBase::Idx { base, .. } => {
                        Inst::LoadIdx { dst: wide_v, ty: wty, base, idx: t.origin_idx, scale: 0 }
                    }
                };
                let ext_inst = if dst_ty == wty {
                    Inst::Copy { dst, ty: dst_ty, src: wide_v }
                } else {
                    Inst::ZExt { dst, dst_ty, src_ty: wty, src: wide_v }
                };
                new_insts.push(ld_inst);
                new_insts.push(ext_inst);
            } else {
                new_insts.push(inst);
            }
        }
        f.blocks[bi].insts = new_insts;
    }
    any_changed
}

/// Wave 134: Sinks `Load` / `LoadIdx` / `VecLoad` / `SlotLoad` out of a multi-successor branch block `B`
/// into a single-predecessor successor `S` (`preds[S] == [B]`, non-lpad) when EVERY use of the loaded value
/// is dominated by `S` and NO memory-modifying instruction/call/barrier executes after the load in `B`.
/// Eliminates cold-exit / slow-path loads executing on hot loop iterations (e.g. `fast_utf8_valid_up_to`).
fn sink_branch_only_loads_cached(
    f: &mut SsaFn,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> bool {
    crate::check::pass(f, "mem_opt.sink_branch_loads", |f| {
        sink_branch_only_loads_pass(f, cfg_cache)
    })
}

fn sink_branch_only_loads_pass(
    f: &mut SsaFn,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> bool {
    let nb = f.blocks.len();
    if nb < 2 {
        return false;
    }
    let has_cand = f.blocks.iter().any(|b| {
        matches!(
            b.term,
            Terminator::BrIf { .. }
                | Terminator::BrICmp { .. }
                | Terminator::BrICmpImm { .. }
                | Terminator::Switch { .. }
        ) && b.insts.iter().any(|i| {
            matches!(
                i,
                Inst::Load { .. } | Inst::LoadIdx { .. } | Inst::VecLoad { .. } | Inst::SlotLoad { .. }
            )
        })
    });
    if !has_cand {
        return false;
    }

    let (dom, preds) = take_cfg_cache(f, cfg_cache);
    if dom.rpo.is_empty() {
        *cfg_cache = Some((dom, preds));
        return false;
    }

    let mut is_lpad = vec![false; nb];
    for b in &f.blocks {
        for inst in &b.insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
            {
                is_lpad[lp.index()] = true;
            }
        }
    }

    // Collect single-predecessor branch targets per multi-successor block `B`.
    let mut sp_succs: Vec<Vec<BlockId>> = vec![Vec::new(); nb];
    for bi in 0..nb {
        let mut succs: Vec<BlockId> = Vec::new();
        f.blocks[bi].term.for_each_succ(|s| {
            if !succs.contains(&s) {
                succs.push(s);
            }
        });
        if succs.len() < 2 {
            continue;
        }
        let pb = BlockId(bi as u32);
        for s in succs {
            let si = s.index();
            if si != 0 && si != bi && !is_lpad[si] && preds[si].len() == 1 && preds[si][0] == pb {
                sp_succs[bi].push(s);
            }
        }
    }

    // Map each candidate load's `dst` Val -> `(def_bb, inst_idx)`.
    let nv = f.val_ty.len();
    let mut cand_def_bb: Vec<u32> = vec![u32::MAX; nv];
    let mut any_eligible = false;
    for (bi, b) in f.blocks.iter().enumerate() {
        if sp_succs[bi].is_empty() {
            continue;
        }
        for inst in &b.insts {
            match *inst {
                Inst::Load { dst, .. }
                | Inst::LoadIdx { dst, .. }
                | Inst::VecLoad { dst, .. }
                | Inst::SlotLoad { dst, .. } => {
                    cand_def_bb[dst.index()] = bi as u32;
                    any_eligible = true;
                }
                _ => {}
            }
        }
    }
    if !any_eligible {
        *cfg_cache = Some((dom, preds));
        return false;
    }

    // For every candidate `dst`, verify every use lies strictly inside the dominance subtree of ONE
    // single-predecessor successor `S` of `def_bb`.
    const TGT_NONE: u32 = u32::MAX;
    const TGT_BAD: u32 = u32::MAX - 1;
    let mut sink_tgt: Vec<u32> = vec![TGT_NONE; nv];
    let mut record_use = |v: Val, use_bb: BlockId| {
        if !v.is_valid() {
            return;
        }
        let def_bi = cand_def_bb[v.index()];
        if def_bi == u32::MAX {
            return;
        }
        let cur = sink_tgt[v.index()];
        if cur == TGT_BAD {
            return;
        }
        if use_bb.0 == def_bi {
            sink_tgt[v.index()] = TGT_BAD;
            return;
        }
        let mut matched = TGT_BAD;
        for &s in &sp_succs[def_bi as usize] {
            if dom.dominates(s, use_bb) {
                matched = s.0;
                break;
            }
        }
        if matched == TGT_BAD {
            sink_tgt[v.index()] = TGT_BAD;
        } else if cur == TGT_NONE {
            sink_tgt[v.index()] = matched;
        } else if cur != matched {
            sink_tgt[v.index()] = TGT_BAD;
        }
    };

    for (bi, b) in f.blocks.iter().enumerate() {
        let bb = BlockId(bi as u32);
        for phi in &b.phis {
            for &(pred_bb, v) in &phi.args {
                record_use(v, pred_bb);
            }
        }
        for inst in &b.insts {
            inst.for_each_use(|v| record_use(v, bb));
        }
        b.term.for_each_use(|v| record_use(v, bb));
    }

    // Walk each candidate block backwards so we never sink a load past a memory write/call/barrier.
    let mut to_prepend: Vec<Vec<Inst>> = Vec::new();
    let mut any_sunk = false;
    for bi in 0..nb {
        if sp_succs[bi].is_empty() {
            continue;
        }
        let h_depth = f.blocks[bi].loop_depth;
        let is_worthwhile_sink = |ti: usize, require_cold_or_exit: bool| -> bool {
            let tb = &f.blocks[ti];
            let cold_or_trap =
                tb.is_cold || matches!(tb.term, Terminator::Trap | Terminator::Unreachable);
            let is_loop_exit = tb.loop_depth < h_depth;
            if require_cold_or_exit {
                return is_loop_exit || cold_or_trap;
            }
            let in_same_loop = preds[bi].iter().any(|&p| dom.dominates(BlockId(ti as u32), p));
            !in_same_loop
                || is_loop_exit
                || cold_or_trap
                || tb.insts.iter().any(|i| matches!(i, Inst::Call(_)))
        };
        let len = f.blocks[bi].insts.len();
        let mut remove = vec![false; len];
        let mut seen_mem_write = false;
        let mut written_slots: FxSet<u32> = FxSet::default();
        let mut sunk_here: Vec<(usize, Inst)> = Vec::new();

        for idx in (0..len).rev() {
            let inst = &f.blocks[bi].insts[idx];
            match *inst {
                Inst::Store { .. }
                | Inst::StoreIdx { .. }
                | Inst::VecStore { .. }
                | Inst::MemCpy { .. }
                | Inst::Call(_)
                | Inst::AtomicLoad { .. }
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::Fence { .. } => {
                    seen_mem_write = true;
                }
                Inst::SlotStore { slot, .. } => {
                    written_slots.insert(slot.0);
                    if f.slots[slot.index()].escaped {
                        seen_mem_write = true;
                    }
                }
                Inst::SlotCopy { dst_slot, .. } => {
                    written_slots.insert(dst_slot.0);
                    if f.slots[dst_slot.index()].escaped {
                        seen_mem_write = true;
                    }
                }
                Inst::Load { dst, .. } | Inst::VecLoad { dst, .. } if !seen_mem_write => {
                    let tgt = sink_tgt[dst.index()];
                    if tgt < TGT_BAD && is_worthwhile_sink(tgt as usize, false) {
                        remove[idx] = true;
                        sunk_here.push((tgt as usize, inst.clone()));
                    }
                }
                Inst::LoadIdx { dst, .. } if !seen_mem_write => {
                    let tgt = sink_tgt[dst.index()];
                    if tgt < TGT_BAD && is_worthwhile_sink(tgt as usize, true) {
                        remove[idx] = true;
                        sunk_here.push((tgt as usize, inst.clone()));
                    }
                }
                Inst::SlotLoad { dst, slot, .. } => {
                    let tgt = sink_tgt[dst.index()];
                    let slot_safe = !written_slots.contains(&slot.0)
                        && (!f.slots[slot.index()].escaped || !seen_mem_write);
                    if tgt < TGT_BAD && slot_safe && is_worthwhile_sink(tgt as usize, false) {
                        remove[idx] = true;
                        sunk_here.push((tgt as usize, inst.clone()));
                    }
                }
                _ => {}
            }
        }

        if !sunk_here.is_empty() {
            any_sunk = true;
            if to_prepend.is_empty() {
                to_prepend.resize_with(nb, Vec::new);
            }
            // Reverse so instructions keep their original relative order when prepended to `S`.
            for (ti, inst) in sunk_here.into_iter().rev() {
                to_prepend[ti].push(inst);
            }
            let mut ii = 0usize;
            f.blocks[bi].insts.retain(|_| {
                let keep = !remove[ii];
                ii += 1;
                keep
            });
        }
    }

    if any_sunk {
        for (ti, mut moved) in to_prepend.into_iter().enumerate() {
            if !moved.is_empty() {
                let tail = std::mem::take(&mut f.blocks[ti].insts);
                moved.extend(tail);
                f.blocks[ti].insts = moved;
            }
        }
    }
    *cfg_cache = Some((dom, preds));
    any_sunk
}
#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "aarch64")]
    fn jit_load_natives(fns: Vec<(&str, concorde_codegen::ir::NativeFn)>) -> concorde_codegen::jit::JitImage {
        use concorde_codegen::{ir::{Caps, ModuleBuf}, jit::{JitConfig, JitImage}};
        let ctx = concorde_gpu::MetalContext::host_only();
        let n = fns.len();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: n.max(1), blocks: n.max(1) }).unwrap();
        m.n_funcs = n;
        for (i, (name, nf)) in fns.into_iter().enumerate() {
            m.names.push(name.into());
            m.exports.push((name.into(), i as u32));
            m.native_fns.push(Some(nf));
        }
        JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load")
    }
    use crate::ir::CallInfo;
    fn new_blocks<const N: usize>(f: &mut SsaFn) -> [BlockId; N] { core::array::from_fn(|_| f.new_block()) }
    fn new_vals<const N: usize>(f: &mut SsaFn, ty: Ty) -> [Val; N] { core::array::from_fn(|_| f.new_val(ty)) }
    fn mk_call(target: CallTarget, args: Vec<(AbiReg, Ty, Val)>, rets: Vec<(AbiReg, Ty, Val)>) -> Inst {
        Inst::Call(Box::new(CallInfo { target, args, rets, lpad: None, lpad_catch: false }))
    }
    fn mk_call_lp(target: CallTarget, args: Vec<(AbiReg, Ty, Val)>, rets: Vec<(AbiReg, Ty, Val)>, lpad: BlockId, lpad_catch: bool) -> Inst {
        Inst::Call(Box::new(CallInfo { target, args, rets, lpad: Some(lpad), lpad_catch }))
    }
    use crate::ir::{AbiReg, Terminator};

    #[test]
    fn mem_opt_forwards_store_to_load_and_eliminates_dead_store() {
        let mut f = SsaFn::new(0, "mem_fwd_dse".into());
        let b0 = f.new_block();
        let p = f.new_val(Ty::Ptr);
        let [a, b, ld] = new_vals(&mut f, Ty::I64);
        let s = f.new_slot(8, 8, 0);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I64, a), (AbiReg::Gpr(2), Ty::I64, b)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: a },
            Inst::SlotStore { ty: Ty::I64, slot: s, off: 0, val: b },
            Inst::Load { dst: ld, ty: Ty::I64, ptr: p, off: 0 },
            Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: b },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ld)]);
        assert!(run(&mut f));
        assert!(f.verify().is_ok());
        assert_eq!(f.blocks[0].term, Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, a)]));
        assert_eq!(f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Store { .. })).count(), 1, "first store overwritten by second must be eliminated by DSE");
        assert!(!f.blocks[0].insts.iter().any(|i| matches!(i, Inst::SlotStore { .. })));
    }

    #[test]
    fn mem_opt_preserves_rodata_and_unescaped_slots_across_calls_but_kills_escaped() {
        let mut f = SsaFn::new(0, "mem_alias_sound".into());
        let b0 = f.new_block();
        let (p, a, ro) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::Ptr));
        let [ld_ro1, ld_ro2, ld_u, ld_p, t1, t2, final_sum] = new_vals(&mut f, Ty::I64);
        let s_unesc = f.new_slot(8, 8, 0);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I64, a)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::GlobalAddr { dst: ro, kind: GlobalKind::Rodata(0) },
            Inst::Load { dst: ld_ro1, ty: Ty::I64, ptr: ro, off: 0 },
            Inst::SlotStore { ty: Ty::I64, slot: s_unesc, off: 0, val: a },
            Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: a },
            Inst::Call(Box::new(crate::ir::CallInfo { target: crate::ir::CallTarget::Direct(99), args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)], rets: vec![], lpad: None, lpad_catch: false })),
            Inst::Load { dst: ld_ro2, ty: Ty::I64, ptr: ro, off: 0 },
            Inst::SlotLoad { dst: ld_u, ty: Ty::I64, slot: s_unesc, off: 0 },
            Inst::Load { dst: ld_p, ty: Ty::I64, ptr: p, off: 0 },
            Inst::IntBin { dst: t1, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: ld_ro1, rhs: ld_ro2 },
            Inst::IntBin { dst: t2, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: ld_u, rhs: ld_p },
            Inst::IntBin { dst: final_sum, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: t1, rhs: t2 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, final_sum)]);
        assert!(run(&mut f));
        assert!(f.verify().is_ok());
        assert_eq!(f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Load { .. })).count(), 2);
        assert!(!f.blocks[0].insts.iter().any(|i| matches!(i, Inst::SlotLoad { .. } | Inst::SlotStore { .. })));
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::Load { dst, .. } if *dst == ld_p)));
    }

    #[test]
    fn mem_opt_forwards_wider_slot_store_to_narrow_load_via_trunc_and_eliminates_slot() {
        let mut f = SsaFn::new(0, "narrow_fwd".into());
        let b0 = f.new_block();
        let (x, ld32) = (f.new_val(Ty::I64), f.new_val(Ty::I32));
        let s = f.new_slot(8, 8, 0);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::SlotStore { ty: Ty::I64, slot: s, off: 0, val: x },
            Inst::SlotLoad { dst: ld32, ty: Ty::I32, slot: s, off: 0 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, ld32)]);
        assert!(run(&mut f));
        assert!(f.verify().is_ok());
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::Trunc { dst, dst_ty: Ty::I32, src_ty: Ty::I64, src } if *dst == ld32 && *src == x)));
        assert!(!f.blocks[0].insts.iter().any(|i| matches!(i, Inst::SlotStore { .. } | Inst::SlotLoad { .. })), "slot store & load must both be eliminated for 0-byte frameless leaf");
    }

    #[test]
    fn mem_opt_preserves_dominating_load_and_single_write_tag_across_clean_diamond_merge() {
        let mut f = SsaFn::new(0, "cross_merge_rle".into());
        let [b0, b1, b2, b3] = new_blocks(&mut f);
        let table = f.new_val(Ty::Ptr);
        let [flag, c1] = new_vals(&mut f, Ty::I8);
        let [mask1, v1, v2, p, mask2] = new_vals(&mut f, Ty::I64);
        let tag = f.new_val(Ty::I8);
        let [tag64, s1, s2] = new_vals(&mut f, Ty::I64);
        let opt_slot = f.new_slot(16, 8, 0);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, table), (AbiReg::Gpr(1), Ty::I8, flag)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: table, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: flag, ty: Ty::I8, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c1, ty: Ty::I8, val: 1 },
            Inst::SlotStore { ty: Ty::I8, slot: opt_slot, off: 0, val: c1 },
            Inst::Load { dst: mask1, ty: Ty::I64, ptr: table, off: 8 },
        ];
        f.blocks[b0.index()].term = Terminator::BrIf { cond: flag, then_bb: b1, else_bb: b2 };
        f.blocks[b1.index()].insts = vec![Inst::Const { dst: v1, ty: Ty::I64, val: 10 }];
        f.blocks[b1.index()].term = Terminator::Jump(b3);
        f.blocks[b2.index()].insts = vec![Inst::Const { dst: v2, ty: Ty::I64, val: 20 }];
        f.blocks[b2.index()].term = Terminator::Jump(b3);
        f.blocks[b3.index()].phis = vec![crate::ir::Phi { dst: p, ty: Ty::I64, args: vec![(b1, v1), (b2, v2)] }];
        f.blocks[b3.index()].insts = vec![
            Inst::Load { dst: mask2, ty: Ty::I64, ptr: table, off: 8 },
            Inst::SlotLoad { dst: tag, ty: Ty::I8, slot: opt_slot, off: 0 },
            Inst::ZExt { dst: tag64, dst_ty: Ty::I64, src_ty: Ty::I8, src: tag },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: mask1, rhs: mask2 },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: s1, rhs: tag64 },
        ];
        let out = f.new_val(Ty::I64);
        f.blocks[b3.index()].insts.push(Inst::IntBin { dst: out, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: s2, rhs: p });
        f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        assert!(run(&mut f));
        assert!(f.verify().is_ok());
        assert_eq!(f.blocks[b3.index()].insts.iter().filter(|i| matches!(i, Inst::Load { .. })).count(), 0);
        assert!(!f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::SlotLoad { .. } | Inst::SlotStore { .. }))));
    }

    #[test]
    fn mem_opt_dse_coalesces_adjacent_stores_splits_partial_reads_handles_slotcopy_and_exit_dead_stores() {
        let mut f = SsaFn::new(0, "dse_coalesce_partial".into());
        let [b0, b1, b2] = new_blocks(&mut f);
        let (p, flag) = (f.new_val(Ty::Ptr), f.new_val(Ty::I8));
        let [a, b] = new_vals(&mut f, Ty::I64);
        let [lo32, hi32] = new_vals(&mut f, Ty::I32);
        let [ld0, ld_sl] = new_vals(&mut f, Ty::I64);
        let (sl, src_sl) = (f.new_slot(16, 8, 0), f.new_slot(16, 8, 0));
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I8, flag), (AbiReg::Gpr(2), Ty::I64, a), (AbiReg::Gpr(3), Ty::I64, b)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: flag, ty: Ty::I8, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Trunc { dst: lo32, dst_ty: Ty::I32, src_ty: Ty::I64, src: a },
            Inst::Trunc { dst: hi32, dst_ty: Ty::I32, src_ty: Ty::I64, src: b },
            Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: a },
            Inst::Store { ty: Ty::I32, ptr: p, off: 0, val: lo32 },
            Inst::Store { ty: Ty::I32, ptr: p, off: 4, val: hi32 },
            Inst::Store { ty: Ty::I64, ptr: p, off: 8, val: a },
            Inst::Store { ty: Ty::I64, ptr: p, off: 16, val: b },
            Inst::Load { dst: ld0, ty: Ty::I64, ptr: p, off: 16 },
            Inst::Store { ty: Ty::I64, ptr: p, off: 8, val: b },
            Inst::Store { ty: Ty::I64, ptr: p, off: 16, val: a },
            Inst::SlotStore { ty: Ty::I64, slot: src_sl, off: 0, val: a },
            Inst::SlotStore { ty: Ty::I64, slot: sl, off: 0, val: b },
            Inst::SlotCopy { dst_slot: sl, dst_off: 0, src_slot: src_sl, src_off: 0, len: 16 },
        ];
        f.blocks[b0.index()].term = Terminator::BrIf { cond: flag, then_bb: b1, else_bb: b2 };
        f.blocks[b1.index()].insts = vec![Inst::SlotLoad { dst: ld_sl, ty: Ty::I64, slot: sl, off: 0 }];
        let sum1 = f.new_val(Ty::I64);
        f.blocks[b1.index()].insts.push(Inst::IntBin { dst: sum1, ty: Ty::I64, op: IntBinOp::Add, lhs: ld_sl, rhs: ld0 });
        f.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum1)]);
        f.blocks[b2.index()].insts = vec![Inst::SlotStore { ty: Ty::I64, slot: sl, off: 0, val: b }];
        f.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ld0)]);
        assert!(dead_store_elim(&mut f, None));
        assert!(f.verify().is_ok());
        assert!(!f.blocks[b0.index()] .insts .iter() .any(|i| matches!(i, Inst::Store { ty: Ty::I64, off: 0, .. })), "earlier I64 store at +0 must be killed by coalesced [0,4)+[4,8) stores");
        assert_eq!(f.blocks[b0.index()] .insts .iter() .filter(|i| matches!(i, Inst::Store { ty: Ty::I64, off: 8, .. })) .count(), 1, "first I64 store at +8 must be killed despite intervening read at +16");
        assert_eq!(f.blocks[b0.index()] .insts .iter() .filter(|i| matches!(i, Inst::Store { ty: Ty::I64, off: 16, .. })) .count(), 2, "store at +16 before Load(+16) must stay live");
        assert!(!f.blocks[b0.index()] .insts .iter() .any(|i| matches!(i, Inst::SlotStore { slot, .. } if *slot == sl)), "SlotStore to `sl` before overwriting SlotCopy must be eliminated");
        assert!(f.blocks[b2.index()].insts.is_empty(), "dead SlotStore to unescaped slot before Ret must be eliminated" );
    }

    #[test]
    fn mem_opt_forwards_through_slotcopy_suboffset_narrow_load_and_kills_unread_fields() {
        let mut f = SsaFn::new(0, "slotcopy_suboff_dse".into());
        let b0 = f.new_block();
        let [packed, unused_field] = new_vals(&mut f, Ty::I64);
        let hi32 = f.new_val(Ty::I32);
        let (s0, s1) = (f.new_slot(16, 8, 0), f.new_slot(16, 8, 16));
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, packed), (AbiReg::Gpr(1), Ty::I64, unused_field)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: packed, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: unused_field, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 0, val: packed },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 0, val: packed },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 8, val: unused_field },
            Inst::SlotCopy { dst_slot: s1, dst_off: 0, src_slot: s0, src_off: 0, len: 16 },
            Inst::SlotLoad { dst: hi32, ty: Ty::I32, slot: s1, off: 4 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, hi32)]);
        assert!(run(&mut f));
        assert!(f.verify().is_ok());
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::LShr, lhs, imm: 32, .. } if *lhs == packed)), "expected sub-offset LShr(32) forwarding, got {:?}", f.blocks[0].insts);
        assert!(!f.blocks[0].insts.iter().any(|i| matches!(i, Inst::SlotLoad { .. } | Inst::SlotStore { .. } | Inst::SlotCopy { .. })), "all dead slot stores/copies must be eliminated: {:?}", f.blocks[0].insts);
    }

    #[test]
    fn wave69_inline_memcpy_memmove_memset_zero_calls_and_executes_bit_exact() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::Caps;
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{OP_RET, TY_I8};
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;
        let ids = MemImportIds {
            memcpy: Some(0),
            memmove: Some(1),
            memset: Some(2),
            ..MemImportIds::default()
        };
        let make_copy_fn = |fid: u32, name: &str, imp: u32, len: u64| -> SsaFn {
            let mut f = SsaFn::new(fid, name.into());
            let b0 = f.new_block();
            let [dst, src] = new_vals(&mut f, Ty::Ptr);
            let (k, ret) = (f.new_val(Ty::I64), f.new_val(Ty::Ptr));
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, dst), (AbiReg::Gpr(1), Ty::Ptr, src)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: src, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: k, ty: Ty::I64, val: len },
                mk_call(CallTarget::Ext(imp), vec![ (AbiReg::Gpr(0), Ty::Ptr, dst), (AbiReg::Gpr(1), Ty::Ptr, src), (AbiReg::Gpr(2), Ty::I64, k), ], vec![(AbiReg::Gpr(0), Ty::Ptr, ret)]),
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ret)]);
            f
        };
        let make_memset_const_fn = |fid: u32, name: &str, byte: u8, len: u64| -> SsaFn {
            let mut f = SsaFn::new(fid, name.into());
            let b0 = f.new_block();
            let (dst, bv, k, ret) = (f.new_val(Ty::Ptr), f.new_val(Ty::I32), f.new_val(Ty::I64), f.new_val(Ty::Ptr));
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, dst)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: bv, ty: Ty::I32, val: byte as u64 },
                Inst::Const { dst: k, ty: Ty::I64, val: len },
                mk_call(CallTarget::Ext(2), vec![ (AbiReg::Gpr(0), Ty::Ptr, dst), (AbiReg::Gpr(1), Ty::I32, bv), (AbiReg::Gpr(2), Ty::I64, k), ], vec![(AbiReg::Gpr(0), Ty::Ptr, ret)]),
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ret)]);
            f
        };
        let make_memset_dyn_fn = |fid: u32, name: &str, len: u64| -> SsaFn {
            let mut f = SsaFn::new(fid, name.into());
            let b0 = f.new_block();
            let dst = f.new_val(Ty::Ptr);
            let [bv, k] = new_vals(&mut f, Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, dst), (AbiReg::Gpr(1), Ty::I64, bv)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: bv, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: k, ty: Ty::I64, val: len },
                mk_call(CallTarget::Ext(2), vec![ (AbiReg::Gpr(0), Ty::Ptr, dst), (AbiReg::Gpr(1), Ty::I64, bv), (AbiReg::Gpr(2), Ty::I64, k), ], vec![]),
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, dst)]);
            f
        };
        let mut fns = vec![
            make_copy_fn(0, "_w69_memcpy48", 0, 48),
            make_copy_fn(1, "_w69_memcpy96", 0, 96),
            make_copy_fn(2, "_w69_memmove32", 1, 32),
            make_copy_fn(3, "_w69_memmove64", 1, 64),
            make_memset_const_fn(4, "_w69_memset0_64", 0, 64),
            make_memset_const_fn(5, "_w69_memset5a_48", 0x5A, 48),
            make_memset_const_fn(6, "_w69_memset0_16", 0, 16),
            make_memset_dyn_fn(7, "_w69_memset_dyn53", 53),
        ];
        let mut compiled = Vec::new();
        for f in &mut fns {
            assert!(lower_mem_intrinsics(f, ids, 3), "expected lowering in {}", f.name);
            f.verify().unwrap_or_else(|e| panic!("verify failed on {}: {e}", f.name));
            let nf = crate::emit_a64::compile_fn(f).unwrap_or_else(|| panic!("compile_fn failed on {}", f.name));
            assert!(nf.relocs.is_empty(), "{} must have 0 external relocs, got {:?}", f.name, nf.relocs);
            let has_bl_or_blr = nf.words.iter().any(|&w| { (w & 0xFC00_0000) == 0x9400_0000 || (w & 0xFFFF_FC1F) == 0xD63F_0000 });
            assert!(!has_bl_or_blr, "{} must emit ZERO bl/blr instructions: {:08x?}", f.name, nf.words);
            compiled.push((f.name.clone(), nf));
        }
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: compiled.len(), blocks: 8 }).expect("ModuleBuf");
        let mut names = Vec::new();
        let mut native_fns = Vec::new();
        for (name, nf) in compiled {
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
            names.push(name.into_boxed_str());
            native_fns.push(Some(nf));
        }
        m.names = names;
        m.native_fns = native_fns;
        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage");
        let src: Vec<u8> = (0..128u8).map(|i| i.wrapping_mul(7).wrapping_add(3)).collect();
        let mut dst = vec![0xEEu8; 128];
        let r = jit.call_i64(sym_hash("_w69_memcpy48"), dst.as_mut_ptr() as i64, src.as_ptr() as i64).unwrap();
        assert_eq!(r, dst.as_mut_ptr() as i64);
        assert_eq!(&dst[..48], &src[..48]);
        assert_eq!(&dst[48..], &vec![0xEEu8; 80][..]);
        dst.fill(0xDD);
        let r = jit.call_i64(sym_hash("_w69_memcpy96"), dst.as_mut_ptr() as i64, src.as_ptr() as i64).unwrap();
        assert_eq!(r, dst.as_mut_ptr() as i64);
        assert_eq!(&dst[..96], &src[..96]);
        assert_eq!(&dst[96..], &vec![0xDDu8; 32][..]);
        for &(sym, len) in &[("_w69_memmove32", 32usize), ("_w69_memmove64", 64usize)] {
            let h = sym_hash(sym);
            let mut buf: Vec<u8> = (0..96u8).map(|i| i.wrapping_mul(13).wrapping_add(1)).collect();
            let mut want = buf.clone();
            want.copy_within(0..len, 8);
            let base = buf.as_mut_ptr() as i64;
            let ret = jit.call_i64(h, base + 8, base).unwrap();
            assert_eq!(ret, base + 8);
            assert_eq!(buf, want, "{sym} forward overlap mismatch");
            let mut buf2: Vec<u8> = (0..96u8).map(|i| i.wrapping_mul(19).wrapping_add(5)).collect();
            let mut want2 = buf2.clone();
            want2.copy_within(8..8 + len, 0);
            let base2 = buf2.as_mut_ptr() as i64;
            let ret2 = jit.call_i64(h, base2, base2 + 8).unwrap();
            assert_eq!(ret2, base2);
            assert_eq!(buf2, want2, "{sym} backward overlap mismatch");
        }
        let mut zbuf = vec![0xFFu8; 80];
        let ret = jit.call_i64(sym_hash("_w69_memset0_64"), zbuf.as_mut_ptr() as i64, 0).unwrap();
        assert_eq!(ret, zbuf.as_mut_ptr() as i64);
        assert_eq!(&zbuf[..64], &[0u8; 64]);
        assert_eq!(&zbuf[64..], &[0xFFu8; 16]);
        zbuf.fill(0x11);
        jit.call_i64(sym_hash("_w69_memset5a_48"), zbuf.as_mut_ptr() as i64, 0).unwrap();
        assert_eq!(&zbuf[..48], &[0x5Au8; 48]);
        assert_eq!(&zbuf[48..], &[0x11u8; 32]);
        zbuf.fill(0x22);
        jit.call_i64(sym_hash("_w69_memset0_16"), zbuf.as_mut_ptr() as i64, 0).unwrap();
        assert_eq!(&zbuf[..16], &[0u8; 16]);
        assert_eq!(&zbuf[16..], &[0x22u8; 64]);
        zbuf.fill(0x33);
        jit.call_i64(sym_hash("_w69_memset_dyn53"), zbuf.as_mut_ptr() as i64, 0x1234_00A7).unwrap();
        assert_eq!(&zbuf[..53], &[0xA7u8; 53]);
        assert_eq!(&zbuf[53..], &[0x33u8; 27]);
    }

    #[test]
    fn mem_opt_readonly_call_param_slot_sep_and_atomic_cas_pair_forward() {
        let mut f = SsaFn::new(0, "ro_and_pair".into());
        let b0 = f.new_block();
        let (s0, s1, s_esc) = (f.new_slot(2, 2, 0), f.new_slot(2, 2, 2), f.new_slot(8, 8, 8));
        f.slots[s_esc.index()].escaped = true;
        let p = f.new_val(Ty::Ptr);
        let [b_lo, b_hi] = new_vals(&mut f, Ty::I8);
        let [h1, h2, call_r] = new_vals(&mut f, Ty::I64);
        let pair16 = f.new_val(Ty::I16);
        let [back_lo, back_hi] = new_vals(&mut f, Ty::I8);
        let [z0, z1, s_a, s_b, out] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I8, b_lo), (AbiReg::Gpr(2), Ty::I8, b_hi)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: b_lo, ty: Ty::I8, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: b_hi, ty: Ty::I8, reg: AbiReg::Gpr(2) },
            Inst::Load { dst: h1, ty: Ty::I64, ptr: p, off: 0 },
            Inst::SlotStore { ty: Ty::I64, slot: s_esc, off: 0, val: h1 },
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, call_r)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Load { dst: h2, ty: Ty::I64, ptr: p, off: 0 },
            Inst::SlotStore { ty: Ty::I8, slot: s0, off: 0, val: b_lo },
            Inst::SlotStore { ty: Ty::I8, slot: s0, off: 1, val: b_hi },
            Inst::SlotLoad { dst: pair16, ty: Ty::I16, slot: s0, off: 0 },
            Inst::SlotStore { ty: Ty::I16, slot: s1, off: 0, val: pair16 },
            Inst::SlotLoad { dst: back_lo, ty: Ty::I8, slot: s1, off: 0 },
            Inst::SlotLoad { dst: back_hi, ty: Ty::I8, slot: s1, off: 1 },
            Inst::ZExt { dst: z0, dst_ty: Ty::I64, src_ty: Ty::I8, src: back_lo },
            Inst::ZExt { dst: z1, dst_ty: Ty::I64, src_ty: Ty::I8, src: back_hi },
            Inst::IntBin { dst: s_a, ty: Ty::I64, op: IntBinOp::Add, lhs: h1, rhs: h2 },
            Inst::IntBin { dst: s_b, ty: Ty::I64, op: IntBinOp::Add, lhs: call_r, rhs: z0 },
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: s_a, rhs: s_b },
            Inst::IntBin { dst: z0, ty: Ty::I64, op: IntBinOp::Add, lhs: out, rhs: z1 },
        ];
        let out2 = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.pop();
        f.blocks[b0.index()].insts.push(Inst::IntBin { dst: out2, ty: Ty::I64, op: IntBinOp::Add, lhs: out, rhs: z1 });
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out2)]);
        let attrs = vec![FnAttrs::from_bits(0), FnAttrs::from_bits(FnAttrs::NO_UNWIND | FnAttrs::READ_ONLY)];
        assert!(run_with_attrs(&mut f, Some(&attrs)));
        assert!(crate::gvn::run_with_attrs(&mut f, 3, Some(&attrs)));
        assert!(f.verify().is_ok());
        let load_cnt = f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Load { .. })).count();
        assert_eq!(load_cnt, 1, "READ_ONLY call + Param-vs-Slot separation must eliminate redundant Load!");
        assert!(f.slots[s0.index()].dead && f.slots[s1.index()].dead, "both CAS temp slots must be dead!");
        assert!(!f.blocks[0].insts.iter().any(|i| matches!(i, Inst::SlotLoad { .. } | Inst::Trunc { .. })), "2×I8 -> I16 -> 2×I8 must completely cancel to b_lo & b_hi! insts={:?}", f.blocks[0].insts);
    }

    #[test]
    fn wave71_forward_88b_memcpy_copy_elision_zero_stack_bytes_live_jit() {
        {
            let mut f = SsaFn::new(0, "w71_arena_alloc_88b".into());
            let [b0, b_grow, b_fast, b_write] = new_blocks(&mut f);
            let (flag, fast_ptr, field0) = (f.new_val(Ty::I8), f.new_val(Ty::Ptr), f.new_val(Ty::I64));
            let [p_val, p_tmp0, p_tmp1, grow_ptr, dst_phi] = new_vals(&mut f, Ty::Ptr);
            let (s_val, s_tmp) = (f.new_slot(88, 8, 0), f.new_slot(88, 8, 88));
            f.params = vec![(AbiReg::Gpr(0), Ty::I8, flag), (AbiReg::Gpr(1), Ty::Ptr, fast_ptr), (AbiReg::Gpr(2), Ty::I64, field0)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: flag, ty: Ty::I8, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: fast_ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: field0, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::SlotStore { ty: Ty::I64, slot: s_val, off: 0, val: field0 },
                Inst::StackAddr { dst: p_val, slot: s_val, off: 0 },
                Inst::StackAddr { dst: p_tmp0, slot: s_tmp, off: 0 },
                Inst::MemCpy { dst: p_tmp0, src: p_val, len: 88 },
            ];
            f.blocks[b0.index()].term = Terminator::BrIf { cond: flag, then_bb: b_grow, else_bb: b_fast };
            f.blocks[b_grow.index()].insts = vec![mk_call(CallTarget::Direct(7), vec![], vec![(AbiReg::Gpr(0), Ty::Ptr, grow_ptr)])];
            f.blocks[b_grow.index()].term = Terminator::Jump(b_write);
            f.blocks[b_fast.index()].term = Terminator::Jump(b_write);
            f.blocks[b_write.index()].phis = vec![crate::ir::Phi { dst: dst_phi, ty: Ty::Ptr, args: vec![(b_grow, grow_ptr), (b_fast, fast_ptr)] }];
            f.blocks[b_write.index()].insts = vec![Inst::StackAddr { dst: p_tmp1, slot: s_tmp, off: 0 }, Inst::MemCpy { dst: dst_phi, src: p_tmp1, len: 88 }];
            f.blocks[b_write.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, dst_phi)]);
            assert!(run(&mut f));
            f.verify().expect("valid SSA after cross-cold-branch 88B MemCpy copy elision");
            let memcpy_cnt: usize = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::MemCpy { .. })).count();
            assert_eq!(memcpy_cnt, 1, "88B double-MemCpy across cold grow must collapse to 1 MemCpy!");
            assert!(f.slots[s_tmp.index()].dead, "elided 88B temp slot must be marked dead!");
            assert!(!f.blocks .iter() .flat_map(|b| &b.insts) .any(|i| matches!(i, Inst::StackAddr { slot, .. } if *slot == s_tmp)), "all StackAddr(s_tmp) must be deleted!");
            assert!(f.blocks[b_write.index()] .insts .iter() .any(|i| matches!(i, Inst::MemCpy { dst, src, len: 88 } if *dst == dst_phi && *src == p_val)), "final MemCpy must copy directly from s_val into dst_phi!");
        }
        {
            let mut f = SsaFn::new(0, "w71_ro_88b".into());
            let b0 = f.new_block();
            let [dst, ro, p_s] = new_vals(&mut f, Ty::Ptr);
            let s = f.new_slot(88, 8, 0);
            f.slots[s.index()].escaped = true;
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, dst)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::GlobalAddr { dst: ro, kind: GlobalKind::Rodata(0) },
                Inst::StackAddr { dst: p_s, slot: s, off: 0 },
                Inst::MemCpy { dst: p_s, src: ro, len: 88 },
                Inst::MemCpy { dst, src: p_s, len: 88 },
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![]);
            assert!(run(&mut f));
            f.verify().expect("valid SSA after 88B rodata copy elision");
            assert_eq!(f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::MemCpy { .. })).count(), 1, "must collapse to exactly 1 MemCpy" );
            assert!(f.slots[s.index()].dead, "temp slot s must be dead (0 stack bytes)");
            assert!(!f.blocks[0].insts.iter().any(|i| matches!(i, Inst::StackAddr { .. })), "0 StackAddr instructions must remain" );
        }
        {
            let mut f = SsaFn::new(0, "w71_clobber_blocks_elision".into());
            let b0 = f.new_block();
            let [dst, src] = new_vals(&mut f, Ty::Ptr);
            let (v, p_s) = (f.new_val(Ty::I64), f.new_val(Ty::Ptr));
            let s = f.new_slot(88, 8, 0);
            f.slots[s.index()].escaped = true;
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, dst), (AbiReg::Gpr(1), Ty::Ptr, src), (AbiReg::Gpr(2), Ty::I64, v)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: src, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: v, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::StackAddr { dst: p_s, slot: s, off: 0 },
                Inst::MemCpy { dst: p_s, src, len: 88 },
                Inst::Store { ty: Ty::I64, ptr: src, off: 0, val: v },
                Inst::MemCpy { dst, src: p_s, len: 88 },
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![]);
            assert!(!elide_forward_copies(&mut f, None), "clobbered src must NOT elide temp slot!");
            assert_eq!(f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::MemCpy { .. })).count(), 2);
            assert!(!f.slots[s.index()].dead);
        }
        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::opcodes::*;
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 2, blocks: 8 }).unwrap();
            let fid = m.declare_func();
            m.entry_func = fid.0;
            m.names = vec!["_w71_copy88_double".into()];
            m.exports = vec![("_w71_copy88_double".into(), fid.0)];
            {
                let mut b = FuncBuilder::new(&mut m, fid, 0);
                let dst = b.param(TY_PTR, 0);
                let src = b.param(TY_PTR, 1);
                let s_tmp = b.slot_bytes(88, 8);
                let p_tmp = b.slot(TY_PTR);
                b.frame_addr(p_tmp, s_tmp);
                b.op(OP_MEMCPY, TY_I8, 0, p_tmp, src, 88);
                b.op(OP_MEMCPY, TY_I8, 0, dst, p_tmp, 88);
                b.ret();
                b.finish();
            }
            let stats = crate::optimize_module(&mut m, crate::OptConfig::for_mode(3));
            assert_eq!(stats.native_fns, 1);
            let nf = m.native_fns[0].as_ref().expect("native fn");
            assert!(nf.unwind.frameless && !nf.words.iter().any(|&w| (w & 0xFF00_03FF) == 0xD100_03FF), "88B double-MemCpy must elide temp slot to 0 stack bytes! words={:08x?}", nf.words);
            let jit = JitImage::load(&m, JitConfig::default()).expect("JIT load");
            let addr = jit.fn_addr(sym_hash("_w71_copy88_double")).expect("sym");
            let fptr: extern "C" fn(*mut u8, *const u8) = unsafe { std::mem::transmute(addr as *const ()) };
            let mut src_buf = [0u8; 96];
            for (i, b) in src_buf.iter_mut().enumerate() { *b = ((i as u8).wrapping_mul(37)).wrapping_add(11); }
            let mut dst_buf = [0xEEu8; 96];
            fptr(dst_buf.as_mut_ptr(), src_buf.as_ptr());
            assert_eq!(&dst_buf[..88], &src_buf[..88], "88B disjoint copy must be bit-exact!");
            assert_eq!(&dst_buf[88..], &[0xEEu8; 8], "bytes past 88 must stay untouched!");
            let mut ov = src_buf;
            let expected_ov = src_buf;
            fptr(unsafe { ov.as_mut_ptr().add(8) }, ov.as_ptr());
            assert_eq!(&ov[..8], &expected_ov[..8]);
            assert_eq!(&ov[8..96], &expected_ov[..88], "overlapping forward 88B copy must be 100% sound!");
        }
    }

    #[test]
    fn wave76_arena_896b_lpad_elision_and_cold_edge_copy_sinking() {
        let mut f = SsaFn::new(0, "_w76_arena_896b".into());
        let [b_entry, b_slow, b_merge, b_lpad] = new_blocks(&mut f);
        f.blocks[b_slow.index()].is_cold = true;
        f.blocks[b_lpad.index()].is_cold = true;
        let [self_p, arg_p, ptr_fast] = new_vals(&mut f, Ty::Ptr);
        let need_grow = f.new_val(Ty::I8);
        let (s0, s1) = (f.new_slot(896, 8, 0), f.new_slot(896, 8, 896));
        let [p_s0, p_s1, ptr_slow, ptr_phi, exc] = new_vals(&mut f, Ty::Ptr);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, self_p), (AbiReg::Gpr(1), Ty::Ptr, arg_p), (AbiReg::Gpr(2), Ty::Ptr, ptr_fast), (AbiReg::Gpr(3), Ty::I8, need_grow)];
        f.blocks[b_entry.index()].insts = vec![
            Inst::Param { dst: self_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: arg_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: ptr_fast, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: need_grow, ty: Ty::I8, reg: AbiReg::Gpr(3) },
            Inst::StackAddr { dst: p_s0, slot: s0, off: 0 },
            Inst::StackAddr { dst: p_s1, slot: s1, off: 0 },
            Inst::MemCpy { dst: p_s0, src: arg_p, len: 896 },
            Inst::MemCpy { dst: p_s1, src: p_s0, len: 896 },
        ];
        f.blocks[b_entry.index()].term = Terminator::BrIf { cond: need_grow, then_bb: b_slow, else_bb: b_merge };
        f.blocks[b_slow.index()].insts = vec![mk_call_lp(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, self_p)], vec![(AbiReg::Gpr(0), Ty::Ptr, ptr_slow)], b_lpad, false)];
        f.blocks[b_slow.index()].term = Terminator::Jump(b_merge);
        f.blocks[b_merge.index()].phis = vec![crate::ir::Phi { dst: ptr_phi, ty: Ty::Ptr, args: vec![(b_entry, ptr_fast), (b_slow, ptr_slow)] }];
        f.blocks[b_merge.index()].insts = vec![Inst::MemCpy { dst: ptr_phi, src: p_s1, len: 896 }];
        f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ptr_phi)]);
        f.blocks[b_lpad.index()].insts = vec![
            Inst::Param { dst: exc, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2), // drop_in_place(&s1)
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_s1)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0), // _Unwind_Resume
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, exc)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f.blocks[b_lpad.index()].term = Terminator::Trap;
        assert!(elide_copies(&mut f, None));
        f.verify().expect("valid SSA after 896B lpad elision + cold-edge copy sinking");
        assert!(f.slots[s0.index()].dead, "896B bounce slot s0 must be dead!");
        assert!(!f.blocks[b_entry.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { .. })), "entry block must do ZERO stack bounce copies on hot path: {:?}", f.blocks[b_entry.index()].insts);
        let fast_bb = match f.blocks[b_entry.index()].term { Terminator::BrIf { else_bb,.. } => else_bb, _ => panic!("expected BrIf") };
        assert_ne!(fast_bb, b_merge);
        assert!(f.blocks[fast_bb.index()] .insts .iter() .any(|i| matches!(*i, Inst::MemCpy { dst, src, len: 896 } if dst == ptr_fast && src == arg_p)), "hot path must copy 896B directly from arg_p -> ptr_fast: {:?}", f.blocks[fast_bb.index()].insts);
        assert!(matches!(f.blocks[b_slow.index()].insts.first(), Some(Inst::MemCpy { src, len: 896, .. }) if *src == arg_p), "cold grow block must preserve arg_p -> &s1 before grow(): {:?}", f.blocks[b_slow.index()].insts);
        let mut f2 = SsaFn::new(1, "_w76_arena_lpad_rewrite".into());
        let [e2, sl2, m2, lp2] = new_blocks(&mut f2);
        f2.blocks[sl2.index()].is_cold = true;
        f2.blocks[lp2.index()].is_cold = true;
        let [sp2, pf2] = new_vals(&mut f2, Ty::Ptr);
        let (ng2, v_init) = (f2.new_val(Ty::I8), f2.new_val(Ty::I64));
        let (s_init, s_tmp) = (f2.new_slot(896, 8, 0), f2.new_slot(896, 8, 896));
        let [p_init, p_tmp, ps2, phi2, exc2] = new_vals(&mut f2, Ty::Ptr);
        f2.params = vec![(AbiReg::Gpr(0), Ty::Ptr, sp2), (AbiReg::Gpr(1), Ty::Ptr, pf2), (AbiReg::Gpr(2), Ty::I8, ng2), (AbiReg::Gpr(3), Ty::I64, v_init)];
        f2.blocks[e2.index()].insts = vec![
            Inst::Param { dst: sp2, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pf2, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: ng2, ty: Ty::I8, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: v_init, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::SlotStore { slot: s_init, off: 0, ty: Ty::I64, val: v_init },
            Inst::StackAddr { dst: p_init, slot: s_init, off: 0 },
            Inst::StackAddr { dst: p_tmp, slot: s_tmp, off: 0 },
            Inst::MemCpy { dst: p_tmp, src: p_init, len: 896 },
        ];
        f2.blocks[e2.index()].term = Terminator::BrIf { cond: ng2, then_bb: sl2, else_bb: m2 };
        f2.blocks[sl2.index()].insts = vec![mk_call_lp(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, sp2)], vec![(AbiReg::Gpr(0), Ty::Ptr, ps2)], lp2, false)];
        f2.blocks[sl2.index()].term = Terminator::Jump(m2);
        f2.blocks[m2.index()].phis = vec![crate::ir::Phi { dst: phi2, ty: Ty::Ptr, args: vec![(e2, pf2), (sl2, ps2)] }];
        f2.blocks[m2.index()].insts = vec![Inst::MemCpy { dst: phi2, src: p_tmp, len: 896 }];
        f2.blocks[m2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, phi2)]);
        f2.blocks[lp2.index()].insts = vec![
            Inst::Param { dst: exc2, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            mk_call(CallTarget::Direct(2), vec![(AbiReg::Gpr(0), Ty::Ptr, p_tmp)], vec![]),
            mk_call(CallTarget::Ext(0), vec![(AbiReg::Gpr(0), Ty::Ptr, exc2)], vec![]),
        ];
        f2.blocks[lp2.index()].term = Terminator::Trap;
        assert!(elide_copies(&mut f2, None));
        f2.verify().expect("valid SSA after lpad drop_in_place rewrite");
        assert!(f2.slots[s_tmp.index()].dead, "bounce slot s_tmp must be dead after lpad rewrite!");
        assert!(f2.blocks[lp2.index()] .insts .iter() .any(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(2) && ci.args[0].2 == p_init)), "unwind lpad drop_in_place must be rewritten to &s_init: {:?}", f2.blocks[lp2.index()].insts);
    }

    #[test]
    fn wave77_middle_arena_896b_same_frame_slot_triple_copy_to_zero_bounce() {
        let mut f = SsaFn::new(0, "_w77_middle_arena_896b".into());
        let [b_entry, b_slow, b_merge, b_lpad] = new_blocks(&mut f);
        f.blocks[b_slow.index()].is_cold = true;
        f.blocks[b_lpad.index()].is_cold = true;
        let [self_p, arg_p] = new_vals(&mut f, Ty::Ptr);
        let s_frame = f.new_slot(1792, 8, 0);
        let [p_s0, p_s1, ptr_field, end_field, cur_ptr, cur_end, ptr_m, ptr_next] = new_vals(&mut f, Ty::Ptr);
        let (one, exc) = (f.new_val(Ty::I64), f.new_val(Ty::Ptr));
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, self_p), (AbiReg::Gpr(1), Ty::Ptr, arg_p)];
        f.blocks[b_entry.index()].insts = vec![
            Inst::Param { dst: self_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: arg_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::StackAddr { dst: p_s0, slot: s_frame, off: 0 },
            Inst::MemCpy { dst: p_s0, src: arg_p, len: 896 },
            Inst::IntBinImm { dst: ptr_field, ty: Ty::Ptr, op: IntBinOp::Add, lhs: self_p, imm: 0x200 },
            Inst::IntBinImm { dst: end_field, ty: Ty::Ptr, op: IntBinOp::Add, lhs: self_p, imm: 0x208 },
            Inst::Load { dst: cur_ptr, ty: Ty::Ptr, ptr: ptr_field, off: 0 },
            Inst::Load { dst: cur_end, ty: Ty::Ptr, ptr: end_field, off: 0 },
        ];
        f.blocks[b_entry.index()].term = Terminator::BrICmp { ty: Ty::Ptr, op: crate::ir::ICmpOp::Eq, lhs: cur_ptr, rhs: cur_end, then_bb: b_slow, else_bb: b_merge };
        f.blocks[b_slow.index()].insts = vec![
            Inst::Const { dst: one, ty: Ty::I64, val: 1 },
            mk_call_lp(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, self_p), (AbiReg::Gpr(1), Ty::I64, one)], vec![], b_lpad, false),
        ];
        f.blocks[b_slow.index()].term = Terminator::Jump(b_merge);
        f.blocks[b_merge.index()].insts = vec![
            Inst::Load { dst: ptr_m, ty: Ty::Ptr, ptr: ptr_field, off: 0 },
            Inst::IntBinImm { dst: ptr_next, ty: Ty::Ptr, op: IntBinOp::Add, lhs: ptr_m, imm: 896 },
            Inst::Store { ty: Ty::Ptr, ptr: ptr_field, off: 0, val: ptr_next },
            Inst::StackAddr { dst: p_s1, slot: s_frame, off: 896 },
            Inst::SlotCopy { dst_slot: s_frame, dst_off: 896, src_slot: s_frame, src_off: 0, len: 896 },
            Inst::MemCpy { dst: ptr_m, src: p_s1, len: 896 },
        ];
        f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ptr_m)]);
        f.blocks[b_lpad.index()].insts = vec![
            Inst::Param { dst: exc, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            mk_call(CallTarget::Direct(2), vec![(AbiReg::Gpr(0), Ty::Ptr, p_s0)], vec![]),
            mk_call(CallTarget::Ext(0), vec![(AbiReg::Gpr(0), Ty::Ptr, exc)], vec![]),
        ];
        f.blocks[b_lpad.index()].term = Terminator::Trap;
        assert!(elide_copies(&mut f, None));
        f.verify().expect("valid SSA after 896B same-frame-slot elision + cold-edge sink");
        assert!(!f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::SlotCopy { .. })), "896B same-frame-slot bounce SlotCopy must be completely eliminated!");
        assert!(!f.blocks[b_entry.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { .. })), "entry block must do ZERO stack copies on hot path: {:?}", f.blocks[b_entry.index()].insts);
        let fast_bb = match f.blocks[b_entry.index()].term { Terminator::BrICmp { else_bb,.. } => else_bb, _ => panic!("expected BrICmp") };
        assert_ne!(fast_bb, b_merge);
        assert!(f.blocks[fast_bb.index()] .insts .iter() .any(|i| matches!(*i, Inst::MemCpy { src, len: 896, .. } if src == arg_p)), "hot path must copy 896B directly from arg_p -> arena ptr: {:?}", f.blocks[fast_bb.index()].insts);
    }

    #[test]
    fn wave77_hir_arena_64b_retry_loop_peels_to_zero_bounce() {
        let mut f = SsaFn::new(0, "_w77_hir_arena_64b".into());
        let [b_entry, b_hdr, b_chk2, b_write, b_slow] = new_blocks(&mut f);
        f.blocks[b_slow.index()].is_cold = true;
        let [self_p, arg_p] = new_vals(&mut f, Ty::Ptr);
        let s0 = f.new_slot(64, 8, 0);
        let [p_s0, end_field] = new_vals(&mut f, Ty::Ptr);
        let [start_v, end_v, c64, sub_v] = new_vals(&mut f, Ty::I64);
        let (ovf_v, aln_v, ptr_v) = (f.new_val(Ty::I8), f.new_val(Ty::I64), f.new_val(Ty::Ptr));
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, self_p), (AbiReg::Gpr(1), Ty::Ptr, arg_p)];
        f.blocks[b_entry.index()].insts = vec![
            Inst::Param { dst: self_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: arg_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::StackAddr { dst: p_s0, slot: s0, off: 0 },
            Inst::MemCpy { dst: p_s0, src: arg_p, len: 64 },
            Inst::IntBinImm { dst: end_field, ty: Ty::Ptr, op: IntBinOp::Add, lhs: self_p, imm: 0x28 },
        ];
        f.blocks[b_entry.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_hdr.index()].insts = vec![
            Inst::Load { dst: start_v, ty: Ty::I64, ptr: self_p, off: 0x20 },
            Inst::Load { dst: end_v, ty: Ty::I64, ptr: self_p, off: 0x28 },
            Inst::Const { dst: c64, ty: Ty::I64, val: 64 },
            Inst::IntOvf { dst_val: sub_v, dst_ovf: ovf_v, ty: Ty::I64, op: crate::ir::OvfOp::SubU, lhs: end_v, rhs: c64 },
        ];
        f.blocks[b_hdr.index()].term = Terminator::BrIf { cond: ovf_v, then_bb: b_slow, else_bb: b_chk2 };
        f.blocks[b_chk2.index()].insts = vec![Inst::IntBinImm { dst: aln_v, ty: Ty::I64, op: IntBinOp::And, lhs: sub_v, imm: !7u64 }];
        f.blocks[b_chk2.index()].term = Terminator::BrICmp { ty: Ty::I64, op: crate::ir::ICmpOp::UGt, lhs: start_v, rhs: aln_v, then_bb: b_slow, else_bb: b_write };
        f.blocks[b_write.index()].insts = vec![
            Inst::Bitcast { dst: ptr_v, dst_ty: Ty::Ptr, src: aln_v },
            Inst::Store { ty: Ty::Ptr, ptr: end_field, off: 0, val: ptr_v },
            Inst::MemCpy { dst: ptr_v, src: p_s0, len: 64 },
        ];
        f.blocks[b_write.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ptr_v)]);
        f.blocks[b_slow.index()].insts = vec![mk_call(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, self_p)], vec![])];
        f.blocks[b_slow.index()].term = Terminator::Jump(b_hdr);
        assert!(elide_copies(&mut f, None));
        f.verify().expect("valid SSA after hir::Arena 64B retry-loop peel + cold-edge copy sink");
        assert!(!f.blocks[b_entry.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy {.. })), "entry block must have ZERO stack bounce copies!");
        let fast_hdr = match f.blocks[b_entry.index()].term { Terminator::Jump(bb) => bb, _ => panic!("expected Jump(fast_hdr)") };
        assert_ne!(fast_hdr, b_hdr);
        let fast_chk2 = match f.blocks[fast_hdr.index()].term { Terminator::BrIf { else_bb, .. } => else_bb, _ => panic!("expected BrIf in fast_hdr") };
        let fast_write = match f.blocks[fast_chk2.index()].term { Terminator::BrICmp { else_bb, .. } => else_bb, _ => panic!("expected BrICmp in fast_chk2") };
        let fw = &f.blocks[fast_write.index()].insts;
        let first_store = fw.iter().position(|i| matches!(i, Inst::Store { .. })).expect("bump store");
        let n_vloads_before_store = fw[..first_store].iter().filter(|i| matches!(i, Inst::VecLoad { ptr,.. } if *ptr == arg_p)).count();
        let n_vstores_after_store = fw[first_store + 1..].iter().filter(|i| matches!(i, Inst::VecStore { .. })).count();
        assert_eq!(n_vloads_before_store, 4, "all 4 16B VecLoads must execute BEFORE the bump Store: {:?}", fw);
        assert_eq!(n_vstores_after_store, 4, "all 4 16B VecStores must execute AFTER the bump Store: {:?}", fw);
        assert!(!fw.iter().any(|i| matches!(i, Inst::MemCpy { .. })), "fast_write must have zero MemCpy stack reads!" );
    }

    #[test]
    fn wave77_mem_opt_soundness_drop_flag_merge_clean_diamond_and_lpad_dse() {
        {
            let mut f = SsaFn::new(0, "_w77_drop_flag_merge".into());
            let [b0, b1, bm] = new_blocks(&mut f);
            let cond = f.new_val(Ty::I8);
            let s_flag = f.new_slot(1, 1, 0);
            let [v0, z, v1, sum] = new_vals(&mut f, Ty::I8);
            f.params = vec![(AbiReg::Gpr(0), Ty::I8, cond)];
            f.blocks[b0.index()].insts = vec![Inst::Param { dst: cond, ty: Ty::I8, reg: AbiReg::Gpr(0) }, Inst::SlotLoad { dst: v0, ty: Ty::I8, slot: s_flag, off: 0 }];
            f.blocks[b0.index()].term = Terminator::BrIf { cond, then_bb: b1, else_bb: bm };
            f.blocks[b1.index()].insts = vec![Inst::Const { dst: z, ty: Ty::I8, val: 0 }, Inst::SlotStore { slot: s_flag, off: 0, ty: Ty::I8, val: z }];
            f.blocks[b1.index()].term = Terminator::Jump(bm);
            f.blocks[bm.index()].insts = vec![Inst::SlotLoad { dst: v1, ty: Ty::I8, slot: s_flag, off: 0 }, Inst::IntBin { dst: sum, ty: Ty::I8, op: IntBinOp::Add, lhs: v0, rhs: v1 }];
            f.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, sum)]);
            run_with_attrs(&mut f, None);
            f.verify().expect("valid SSA");
            assert!(f.blocks[b1.index()].insts.iter().any(|i| matches!(i, Inst::SlotStore { slot, .. } if *slot == s_flag)), "B1's drop-flag SlotStore MUST NOT be eliminated!");
            assert!(f.blocks[bm.index()].insts.iter().any(|i| matches!(i, Inst::SlotLoad { slot, .. } if *slot == s_flag)), "B_merge MUST reload s_flag instead of forwarding stale pre-store v0!");
        }
        {
            let mut f = SsaFn::new(1, "_w77_clean_diamond_2hop".into());
            let [b0, b_left, b1, b3, bm] = new_blocks(&mut f);
            let [c0, c1] = new_vals(&mut f, Ty::I8);
            let s = f.new_slot(8, 8, 0);
            let [k1, k2, v_out] = new_vals(&mut f, Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::I8, c0), (AbiReg::Gpr(1), Ty::I8, c1)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: c0, ty: Ty::I8, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: c1, ty: Ty::I8, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: k1, ty: Ty::I64, val: 1 },
                Inst::SlotStore { slot: s, off: 0, ty: Ty::I64, val: k1 },
            ];
            f.blocks[b0.index()].term = Terminator::BrIf { cond: c0, then_bb: b_left, else_bb: b3 };
            f.blocks[b_left.index()].term = Terminator::BrIf { cond: c1, then_bb: b1, else_bb: bm };
            f.blocks[b1.index()].insts = vec![Inst::Const { dst: k2, ty: Ty::I64, val: 2 }, Inst::SlotStore { slot: s, off: 0, ty: Ty::I64, val: k2 }];
            f.blocks[b1.index()].term = Terminator::Jump(b3);
            f.blocks[b3.index()].term = Terminator::Jump(bm);
            f.blocks[bm.index()].insts = vec![Inst::SlotLoad { dst: v_out, ty: Ty::I64, slot: s, off: 0 }];
            f.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v_out)]);
            run_with_attrs(&mut f, None);
            f.verify().expect("valid SSA");
            assert!(f.blocks[b1.index()].insts.iter().any(|i| matches!(i, Inst::SlotStore { slot, .. } if *slot == s)), "B1's SlotStore(2) MUST survive 2-hop clean_diamond check!");
            assert!(f.blocks[bm.index()].insts.iter().any(|i| matches!(i, Inst::SlotLoad { slot, .. } if *slot == s)), "B_merge MUST NOT forward B0's stale 1 past B1's hidden 2-hop write!");
        }
        {
            let mut f = SsaFn::new(2, "_w77_lpad_store_dse".into());
            let [b0, b_lp] = new_blocks(&mut f);
            f.blocks[b_lp.index()].is_cold = true;
            let s_flag = f.new_slot(1, 1, 0);
            let [one, zero, v_lp] = new_vals(&mut f, Ty::I8);
            f.blocks[b0.index()].insts = vec![
                Inst::Const { dst: one, ty: Ty::I8, val: 1 },
                Inst::SlotStore { slot: s_flag, off: 0, ty: Ty::I8, val: one },
                mk_call_lp(CallTarget::Direct(10), vec![], vec![], b_lp, false),
                Inst::Const { dst: zero, ty: Ty::I8, val: 0 },
                Inst::SlotStore { slot: s_flag, off: 0, ty: Ty::I8, val: zero },
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![]);
            f.blocks[b_lp.index()].insts = vec![Inst::SlotLoad { dst: v_lp, ty: Ty::I8, slot: s_flag, off: 0 }, mk_call(CallTarget::Direct(11), vec![(AbiReg::Gpr(0), Ty::I8, v_lp)], vec![])];
            f.blocks[b_lp.index()].term = Terminator::Trap;
            run_with_attrs(&mut f, None);
            f.verify_step().expect("valid SSA");
            let drop_arg = f.blocks[b_lp.index()]
                .insts
                .iter()
                .find_map(|i| match i { Inst::Call(ci) if ci.target == CallTarget::Direct(11) => Some(ci.args[0].2), _ => None })
                .expect("drop call in lpad");
            assert_ne!(drop_arg, zero, "post-call SlotStore(0) MUST NEVER leak into lpad!");
            if drop_arg == v_lp {
                assert!(f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::SlotStore { val, .. } if *val == one)), "pre-call SlotStore(1) MUST NOT be killed by DSE when lpad still loads s_flag!");
            }
        }
    }

    #[test]
    fn wave78_cross_block_unescaped_dse_kills_dead_stores_and_preserves_lpad_reads() {
        let mut f = SsaFn::new(0, "_wave78_xblk_dse".into());
        let [b0, b_ret, b_lp] = new_blocks(&mut f);
        let (s_dead_after_call, s_lpad_read) = (f.new_slot(8, 8, 0), f.new_slot(8, 8, 8));
        let [one, two, v_lp] = new_vals(&mut f, Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::Const { dst: one, ty: Ty::I64, val: 1 },
            Inst::Const { dst: two, ty: Ty::I64, val: 2 },
            Inst::SlotStore { ty: Ty::I64, slot: s_lpad_read, off: 0, val: one },
            Inst::SlotStore { ty: Ty::I64, slot: s_dead_after_call, off: 0, val: one },
            mk_call_lp(CallTarget::Direct(9), vec![], vec![], b_lp, false),
            Inst::SlotStore { ty: Ty::I64, slot: s_lpad_read, off: 0, val: two },
        ];
        f.blocks[b0.index()].term = Terminator::Jump(b_ret);
        f.blocks[b_ret.index()].term = Terminator::Ret(vec![]);
        f.blocks[b_lp.index()].insts = vec![Inst::SlotLoad { dst: v_lp, ty: Ty::I64, slot: s_lpad_read, off: 0 }, mk_call(CallTarget::Direct(10), vec![(AbiReg::Gpr(0), Ty::I64, v_lp)], vec![])];
        f.blocks[b_lp.index()].term = Terminator::Trap;
        dead_store_elim(&mut f, None);
        f.verify().expect("valid SSA");
        let stores: Vec<(SlotId, Val)> = f.blocks[b0.index()].insts.iter().filter_map(|i| match *i { Inst::SlotStore { slot, val, .. } => Some((slot, val)), _ => None, }).collect();
        assert_eq!(stores, vec![(s_lpad_read, one)], "only pre-call SlotStore(s_lpad_read, 1) readable by lpad must remain; post-call Jump->Ret store and unread slot store must be killed!");
    }

    #[test]
    fn wave79_kills_unread_stores_below_min_esc_off_on_monolithic_slot() {
        let mut f = SsaFn::new(0, "_w79_min_esc_off_dse".into());
        let b0 = f.new_block();
        let slot = f.new_slot(128, 16, 0);
        f.slots[slot.index()].escaped = true;
        let [c1, c2, c3] = new_vals(&mut f, Ty::I64);
        let (p_esc, ld) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64));
        f.blocks[b0.index()].insts = vec![
            Inst::Const { dst: c1, ty: Ty::I64, val: 11 },
            Inst::Const { dst: c2, ty: Ty::I64, val: 22 },
            Inst::Const { dst: c3, ty: Ty::I64, val: 33 },
            Inst::SlotStore { ty: Ty::I64, slot, off: 8, val: c1 },
            Inst::SlotStore { ty: Ty::I64, slot, off: 16, val: c2 },
            Inst::SlotStore { ty: Ty::I64, slot, off: 72, val: c3 },
            Inst::StackAddr { dst: p_esc, slot, off: 64 },
            mk_call(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, p_esc)], vec![]),
            Inst::SlotLoad { dst: ld, ty: Ty::I64, slot, off: 16 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ld)]);
        assert!(dead_store_elim(&mut f, None));
        f.verify().expect("valid SSA");
        let store_offs: Vec<u32> = f.blocks[b0.index()].insts.iter().filter_map(|i| match *i { Inst::SlotStore { off, .. } => Some(off), _ => None, }).collect();
        assert_eq!(store_offs, vec![16, 72], "unread store at off=8 (< min_esc_off=64) must vanish while read off=16 and escaped off=72 survive!");
    }

    #[test]
    fn wave81_ptridx_and_phi_derived_slot_addr_not_uncaptured_across_memcpy() {
        let mut f = SsaFn::new(0, "_w81_sigins_ptridx_memcpy".into());
        let buf = f.new_slot(32, 4, 0);
        f.slots[buf.index()].escaped = true;
        let b0 = f.new_block();
        let src = f.new_val(Ty::Ptr);
        let [idx, len] = new_vals(&mut f, Ty::I64);
        let z = f.new_val(Ty::I32);
        let [base_p, slice_p] = new_vals(&mut f, Ty::Ptr);
        let loaded = f.new_val(Ty::I32);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, src), (AbiReg::Gpr(1), Ty::I64, idx), (AbiReg::Gpr(2), Ty::I64, len)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: src, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z, ty: Ty::I32, val: 0 },
            Inst::SlotStore { ty: Ty::I32, slot: buf, off: 0, val: z },
            Inst::StackAddr { dst: base_p, slot: buf, off: 0 },
            Inst::PtrIdx { dst: slice_p, base: base_p, idx, scale: 2 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0), // _memcpy
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, slice_p), (AbiReg::Gpr(1), Ty::Ptr, src), (AbiReg::Gpr(2), Ty::I64, len)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::SlotLoad { dst: loaded, ty: Ty::I32, slot: buf, off: 0 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, loaded)]);
        let attrs = vec![FnAttrs::default()];
        let ptrs = PtrTable::build(&f);
        assert!(!compute_uncaptured_slots(&f, &ptrs, Some(&attrs))[buf.index()], "PtrIdx(StackAddr(buf), ...) MUST mark `buf` captured!" );
        run_with_attrs(&mut f, Some(&attrs));
        f.verify().expect("valid SSA");
        assert!(f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::SlotLoad { slot, .. } if *slot == buf)), "SlotLoad(buf) after _memcpy(PtrIdx(StackAddr(buf))) MUST NOT forward 0: {:?}", f.blocks[b0.index()].insts);
        let mut f2 = SsaFn::new(1, "_w81_phi_bitcast_cap".into());
        let (s_phi, s_bc) = (f2.new_slot(8, 8, 0), f2.new_slot(8, 8, 8));
        f2.slots[s_phi.index()].escaped = true;
        f2.slots[s_bc.index()].escaped = true;
        let [e0, e1] = new_blocks(&mut f2);
        let cond = f2.new_val(Ty::I8);
        let [p_in, sp1, sp2] = new_vals(&mut f2, Ty::Ptr);
        let (bc_f, phi_p) = (f2.new_val(Ty::F64), f2.new_val(Ty::Ptr));
        f2.params = vec![(AbiReg::Gpr(0), Ty::I8, cond), (AbiReg::Gpr(1), Ty::Ptr, p_in)];
        f2.blocks[e0.index()].insts = vec![
            Inst::Param { dst: cond, ty: Ty::I8, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_in, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::StackAddr { dst: sp1, slot: s_phi, off: 0 },
            Inst::StackAddr { dst: sp2, slot: s_bc, off: 0 },
            Inst::Bitcast { dst: bc_f, dst_ty: Ty::F64, src: sp2 },
        ];
        f2.blocks[e0.index()].term = Terminator::Jump(e1);
        f2.blocks[e1.index()].phis = vec![crate::ir::Phi { dst: phi_p, ty: Ty::Ptr, args: vec![(e0, sp1)] }];
        f2.blocks[e1.index()].term = Terminator::Ret(vec![(AbiReg::Fpr(0), Ty::F64, bc_f)]);
        let ptrs2 = PtrTable::build(&f2);
        let uncap2 = compute_uncaptured_slots(&f2, &ptrs2, Some(&attrs));
        assert!(!uncap2[s_phi.index()], "Phi-merged StackAddr MUST mark slot captured!");
        assert!(!uncap2[s_bc.index()], "non-I64/Ptr Bitcast of StackAddr MUST mark slot captured!");
    }

    #[test]
    fn wave84_composed_8x_i8_load_forwarding_and_uncaptured_slot_dse() {
        let mut f = SsaFn::new(0, "_w84_composed_8xi8".into());
        let b0 = f.new_block();
        let (s0, s1) = (f.new_slot(8, 8, 0), f.new_slot(8, 8, 8));
        let [z8, h8] = new_vals(&mut f, Ty::I8);
        let [ld0, ld1, sum] = new_vals(&mut f, Ty::I64);
        let mut insts = vec![Inst::Const { dst: z8, ty: Ty::I8, val: 0 }, Inst::Const { dst: h8, ty: Ty::I8, val: 0x80 }];
        for off in 0..8u32 {
            insts.push(Inst::SlotStore { ty: Ty::I8, slot: s0, off, val: z8 });
            insts.push(Inst::SlotStore { ty: Ty::I8, slot: s1, off, val: h8 });
        }
        insts.push(Inst::SlotLoad { dst: ld0, ty: Ty::I64, slot: s0, off: 0 });
        insts.push(Inst::SlotLoad { dst: ld1, ty: Ty::I64, slot: s1, off: 0 });
        insts.push(Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: ld0, rhs: ld1 });
        f.blocks[b0.index()].insts = insts;
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        assert!(run(&mut f));
        f.verify().expect("valid SSA");
        assert!(!f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::SlotStore { .. } | Inst::SlotLoad { .. })), "all 16 byte stores and both wide loads must vanish via composed forwarding + DSE: {:?}", f.blocks[b0.index()].insts);
        assert!(f.blocks[b0.index()] .insts .iter() .any(|i| matches!(*i, Inst::Const { ty: Ty::I64, val: 0x8080_8080_8080_8080, .. })), "8x 0x80 byte stores must fold to Const(0x8080_8080_8080_8080): {:?}", f.blocks[b0.index()].insts);
        let mut f2 = SsaFn::new(1, "_w84_uncap_dse".into());
        let [e0, e1] = new_blocks(&mut f2);
        let su = f2.new_slot(8, 8, 0);
        f2.slots[su.index()].escaped = true;
        let [c1, c2] = new_vals(&mut f2, Ty::I64);
        let pu = f2.new_val(Ty::Ptr);
        f2.blocks[e0.index()].insts = vec![
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Const { dst: c2, ty: Ty::I64, val: 2 },
            Inst::SlotStore { ty: Ty::I64, slot: su, off: 0, val: c1 },
            Inst::StackAddr { dst: pu, slot: su, off: 0 },
            mk_call(CallTarget::Direct(0), vec![(AbiReg::Gpr(0), Ty::Ptr, pu)], vec![]),
        ];
        f2.blocks[e0.index()].term = Terminator::Jump(e1);
        f2.blocks[e1.index()].insts = vec![Inst::SlotStore { ty: Ty::I64, slot: su, off: 0, val: c2 }];
        f2.blocks[e1.index()].term = Terminator::Ret(vec![]);
        let mut nc_attr = FnAttrs::default();
        nc_attr.no_capture = FnAttrs::ALL_NC_MASK;
        let attrs = vec![nc_attr];
        assert!(dead_store_elim(&mut f2, Some(&attrs)));
        f2.verify().expect("valid SSA");
        assert!(f2.blocks[e0.index()].insts.iter().any(|i| matches!(i, Inst::SlotStore { .. })), "live pre-call SlotStore must survive!" );
        assert!(f2.blocks[e1.index()].insts.is_empty(), "dead post-call SlotStore on uncaptured escaped slot must be eliminated: {:?}", f2.blocks[e1.index()].insts);
    }

    #[test]
    fn wave86_partially_captured_and_ro_closure_slot_sret_zero_not_forwarded_past_loop_push() {
        let mut with_cap = FnAttrs::default();
        with_cap.no_capture = FnAttrs::ALL_NC_MASK;
        with_cap.sret_zero_words = 1u8 << 2; // [Gpr(0) + 16] == 0
        with_cap.arg_write_bounds = 4; // 24B write bound on Gpr(0)
        let mut vec_push = FnAttrs::default();
        vec_push.no_capture = FnAttrs::ALL_NC_MASK;
        vec_push.arg_write_bounds = 4; // 24B write bound on Gpr(0)
        let unknown_cap = FnAttrs::default(); // captures Gpr(0)
        let mut ro_closure = FnAttrs::from_bits(FnAttrs::READ_ONLY | FnAttrs::NO_UNWIND);
        ro_closure.no_capture = FnAttrs::ALL_NC_MASK;
        ro_closure.arg_readonly = FnAttrs::ALL_NC_MASK;
        let attrs = vec![with_cap, vec_push, unknown_cap, ro_closure];
        for case in 0..2 {
            let mut f = SsaFn::new(case, format!("_w86_bug3_case_{case}"));
            let [b_init, b_hdr, b_push, b_exit] = new_blocks(&mut f);
            let s = f.new_slot(48, 8, 0);
            f.slots[s.index()].escaped = true;
            let s_cl = f.new_slot(8, 8, 48);
            f.slots[s_cl.index()].escaped = true;
            let cond = f.new_val(Ty::I64);
            let [p_vec, p_hi, p_cl] = new_vals(&mut f, Ty::Ptr);
            let (cl_ret, len_out) = (f.new_val(Ty::I32), f.new_val(Ty::I64));
            let mut init_insts = vec![
                Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::StackAddr { dst: p_vec, slot: s, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(0), // Vec::with_capacity
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_vec)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            if case == 0 {
                init_insts.push(Inst::StackAddr { dst: p_hi, slot: s, off: 24 });
                init_insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2), // unknown_cap
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_hi)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })));
            } else {
                init_insts.push(Inst::SlotStore { ty: Ty::Ptr, slot: s_cl, off: 0, val: p_vec });
                init_insts.push(Inst::StackAddr { dst: p_cl, slot: s_cl, off: 0 });
                init_insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(3), // ro_closure
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_cl)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I32, cl_ret)],
                    lpad: None,
                    lpad_catch: false,
                })));
            }
            f.blocks[b_init.index()].insts = init_insts;
            f.blocks[b_init.index()].term = Terminator::Jump(b_hdr);
            f.blocks[b_hdr.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: crate::ir::ICmpOp::Ne, lhs: cond, imm: 0, then_bb: b_push, else_bb: b_exit };
            f.blocks[b_push.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1), // Vec::push
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_vec)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            }))];
            f.blocks[b_push.index()].term = Terminator::Jump(b_hdr);
            f.blocks[b_exit.index()].insts = vec![Inst::SlotLoad { dst: len_out, ty: Ty::I64, slot: s, off: 16 }];
            f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, len_out)]);
            let ptrs = PtrTable::build(&f);
            let min_cap = compute_slot_min_cap_off(&f, &ptrs, Some(&attrs));
            let uncap = compute_uncaptured_slots(&f, &ptrs, Some(&attrs));
            assert!(min_cap[s.index()] >= 24, "case {case}: expected min_cap >= 24, got {}", min_cap[s.index()]);
            assert!(!uncap[s.index()], "case {case}: expected !slot_uncaptured[s]");
            run_with_attrs(&mut f, Some(&attrs));
            f.verify().expect("valid SSA");
            assert!(
                f.blocks[b_exit.index()]
                    .insts
                    .iter()
                    .any(|i| matches!(*i, Inst::SlotLoad { dst, slot, off: 16, .. } if dst == len_out && slot == s)),
                "case {case}: post-loop SlotLoad(s, 16) MUST NOT be folded to Const(0) across Vec::push! insts={:?} term={:?}",
                f.blocks[b_exit.index()].insts,
                f.blocks[b_exit.index()].term
            );
        }
    }

    #[test]
    fn wave89_disjoint_base_load_cse_uncap_slot_writes_g0_g8_only_diamond_and_redundant_store() {
        let mut with_cap = FnAttrs::from_bits(FnAttrs::WRITES_G0_G8_ONLY | FnAttrs::NO_UNWIND);
        with_cap.no_capture = FnAttrs::ALL_NC_MASK;
        with_cap.arg_write_bounds = 4; // 24B write bound on Gpr(0)
        let unknown_cap = FnAttrs::default(); // captures Gpr(0)
        let attrs = vec![with_cap, unknown_cap];
        {
            let mut f = SsaFn::new(0, "_w89_disjoint_pos".into());
            let [b0, b1, b2] = new_blocks(&mut f);
            let s_esc = f.new_slot(48, 8, 0);
            f.slots[s_esc.index()].escaped = true;
            let [p_tcx, p_slice] = new_vals(&mut f, Ty::Ptr);
            let [idx, cond] = new_vals(&mut f, Ty::I64);
            let [heap_p, p_hi, p_vec] = new_vals(&mut f, Ty::Ptr);
            let [c7, h1, h2, h3, idx1, idx2, sl_v, sum1, sum2, sum3] = new_vals(&mut f, Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_tcx), (AbiReg::Gpr(1), Ty::Ptr, p_slice), (AbiReg::Gpr(2), Ty::I64, idx), (AbiReg::Gpr(3), Ty::I64, cond)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p_tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: p_slice, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(3) },
                Inst::Const { dst: c7, ty: Ty::I64, val: 7 },
                Inst::StackAddr { dst: p_hi, slot: s_esc, off: 32 },
                mk_call(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, p_hi)], vec![]),
                Inst::Load { dst: heap_p, ty: Ty::Ptr, ptr: p_tcx, off: 8 },
                Inst::Store { ty: Ty::Ptr, ptr: p_tcx, off: 8, val: heap_p },
                Inst::Load { dst: h1, ty: Ty::I64, ptr: heap_p, off: 0 },
                Inst::LoadIdx { dst: idx1, ty: Ty::I64, base: p_slice, idx, scale: 3 },
                Inst::SlotStore { ty: Ty::I64, slot: s_esc, off: 0, val: c7 },
                Inst::StackAddr { dst: p_vec, slot: s_esc, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(0), // with_cap (WRITES_G0_G8_ONLY, 24B)
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_vec)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Load { dst: h2, ty: Ty::I64, ptr: heap_p, off: 0 },
                Inst::LoadIdx { dst: idx2, ty: Ty::I64, base: p_slice, idx, scale: 3 },
                Inst::SlotLoad { dst: sl_v, ty: Ty::I64, slot: s_esc, off: 0 },
            ];
            f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: crate::ir::ICmpOp::Ne, lhs: cond, imm: 0, then_bb: b1, else_bb: b2 };
            f.blocks[b1.index()].insts = vec![Inst::SlotStore { ty: Ty::I64, slot: s_esc, off: 8, val: h1 }];
            f.blocks[b1.index()].term = Terminator::Jump(b2);
            f.blocks[b2.index()].insts = vec![
                Inst::Load { dst: h3, ty: Ty::I64, ptr: heap_p, off: 0 },
                Inst::IntBin { dst: sum1, ty: Ty::I64, op: IntBinOp::Add, lhs: h2, rhs: idx2 },
                Inst::IntBin { dst: sum2, ty: Ty::I64, op: IntBinOp::Add, lhs: sum1, rhs: h3 },
                Inst::IntBin { dst: sum3, ty: Ty::I64, op: IntBinOp::Add, lhs: sum2, rhs: sl_v },
            ];
            f.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum3)]);
            assert!(run_with_attrs(&mut f, Some(&attrs)));
            f.verify().expect("valid SSA");
            assert!(!f.blocks[b0.index()].insts.iter().any(|i| matches!(*i, Inst::Store { ptr, off: 8, .. } if ptr == p_tcx)), "redundant writeback Store(p_tcx, 8, heap_p) must be eliminated");
            assert!(!f.blocks[b0.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == h2)), "h2 must be CSE'd across uncaptured SlotStore + WRITES_G0_G8_ONLY call");
            assert!(!f.blocks[b0.index()].insts.iter().any(|i| matches!(*i, Inst::LoadIdx { dst, .. } if dst == idx2)), "idx2 must be CSE'd across uncaptured SlotStore + WRITES_G0_G8_ONLY call");
            assert!(f.blocks[b0.index()].insts.iter().any(|i| matches!(*i, Inst::SlotLoad { dst, .. } if dst == sl_v)), "sl_v in [0..24) MUST NOT forward c7 across with_cap(&mut s_esc+0)");
            assert!(!f.blocks[b2.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == h3)), "h3 must be CSE'd across uncaptured-only 1-hop diamond");
        }
        {
            let mut f = SsaFn::new(1, "_w89_disjoint_neg".into());
            let b0 = f.new_block();
            let s_esc = f.new_slot(48, 8, 0);
            f.slots[s_esc.index()].escaped = true;
            let [p_tcx, heap_p, p_hi] = new_vals(&mut f, Ty::Ptr);
            let [c9, h1, h2, h3, s1, s2] = new_vals(&mut f, Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_tcx)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p_tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: c9, ty: Ty::I64, val: 9 },
                Inst::StackAddr { dst: p_hi, slot: s_esc, off: 32 },
                mk_call(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, p_hi)], vec![(AbiReg::Gpr(0), Ty::Ptr, heap_p)]),
                Inst::Load { dst: h1, ty: Ty::I64, ptr: heap_p, off: 0 },
                Inst::SlotStore { ty: Ty::I64, slot: s_esc, off: 32, val: c9 }, // CAPTURED suffix!
                Inst::Load { dst: h2, ty: Ty::I64, ptr: heap_p, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(0), // with_cap on Param(p_tcx), NOT an uncaptured slot!
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_tcx)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Load { dst: h3, ty: Ty::I64, ptr: heap_p, off: 0 },
                Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: h1, rhs: h2 },
                Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: h3 },
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s2)]);
            run_with_attrs(&mut f, Some(&attrs));
            f.verify().expect("valid SSA");
            assert!(f.blocks[b0.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == h2)), "h2 MUST survive after store to captured suffix s_esc+32");
            assert!(f.blocks[b0.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == h3)), "h3 MUST survive after WRITES_G0_G8_ONLY call taking Param(p_tcx)");
        }
        {
            let mut f = SsaFn::new(2, "_w89_dse_disjoint".into());
            let b0 = f.new_block();
            let s_esc = f.new_slot(48, 8, 0);
            f.slots[s_esc.index()].escaped = true;
            let [p_tcx, heap_p, p_hi] = new_vals(&mut f, Ty::Ptr);
            let [v1, v2, sl] = new_vals(&mut f, Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_tcx)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p_tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: v1, ty: Ty::I64, val: 11 },
                Inst::Const { dst: v2, ty: Ty::I64, val: 22 },
                Inst::StackAddr { dst: p_hi, slot: s_esc, off: 32 },
                mk_call(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, p_hi)], vec![(AbiReg::Gpr(0), Ty::Ptr, heap_p)]),
                Inst::Store { ty: Ty::I64, ptr: heap_p, off: 0, val: v1 },
                Inst::SlotLoad { dst: sl, ty: Ty::I64, slot: s_esc, off: 0 },
                Inst::Store { ty: Ty::I64, ptr: heap_p, off: 0, val: v2 },
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sl)]);
            assert!(run_with_attrs(&mut f, Some(&attrs)));
            f.verify().expect("valid SSA");
            assert_eq!(f.blocks[b0.index()].insts.iter().filter(|i| matches!(i, Inst::Store { .. })).count(), 1, "first Store(heap_p, 0, v1) must be eliminated by DSE across disjoint uncaptured SlotLoad");
        }
    }

    #[test]
    fn wave90_domtree_multiblock_readonly_path_and_loop_load_cse_with_soundness_guards() {
        let unknown_write = FnAttrs::default();
        let attrs = vec![unknown_write];
        for write_tcx_24 in [true, false] {
            let mut f = SsaFn::new(0, format!("_w90_3hop_tcx_{write_tcx_24}"));
            let [b0, b1, b2, b3, b4, bm, ba] = new_blocks(&mut f);
            let s0 = f.new_slot(16, 8, 0);
            let tcx = f.new_val(Ty::Ptr);
            let [c1, c2] = new_vals(&mut f, Ty::I64);
            let heap_p = f.new_val(Ty::Ptr);
            let [c7, x1, h1, s1, x2, h2, s2, t1, t2] = new_vals(&mut f, Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, tcx), (AbiReg::Gpr(1), Ty::I64, c1), (AbiReg::Gpr(2), Ty::I64, c2)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: c1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: c2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Const { dst: c7, ty: Ty::I64, val: 7 },
                Inst::Load { dst: heap_p, ty: Ty::Ptr, ptr: tcx, off: 0 },
                Inst::Load { dst: x1, ty: Ty::I64, ptr: tcx, off: 16 },
                Inst::Load { dst: h1, ty: Ty::I64, ptr: heap_p, off: 0 },
                Inst::SlotLoad { dst: s1, ty: Ty::I64, slot: s0, off: 0 },
            ];
            f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: crate::ir::ICmpOp::Ne, lhs: c1, imm: 0, then_bb: b1, else_bb: b3 };
            f.blocks[b1.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: crate::ir::ICmpOp::Ne, lhs: c2, imm: 0, then_bb: b2, else_bb: b4 };
            f.blocks[b2.index()].insts = vec![Inst::SlotStore { ty: Ty::I64, slot: s0, off: 8, val: c7 }];
            f.blocks[b2.index()].term = Terminator::Jump(bm);
            if write_tcx_24 { f.blocks[b3.index()].insts = vec![Inst::Store { ty: Ty::I64, ptr: tcx, off: 24, val: c7 }]; }
            f.blocks[b3.index()].term = Terminator::Jump(bm);
            f.blocks[b4.index()].term = Terminator::Jump(bm);
            f.blocks[bm.index()].insts = vec![
                Inst::Load { dst: x2, ty: Ty::I64, ptr: tcx, off: 16 },
                Inst::Load { dst: h2, ty: Ty::I64, ptr: heap_p, off: 0 },
                Inst::SlotLoad { dst: s2, ty: Ty::I64, slot: s0, off: 0 },
                Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: x2, rhs: h2 },
                Inst::IntBin { dst: t2, ty: Ty::I64, op: IntBinOp::Add, lhs: t1, rhs: s2 },
            ];
            f.blocks[bm.index()].term = Terminator::Jump(ba);
            f.blocks[ba.index()].insts = vec![mk_call(CallTarget::Direct(0), vec![(AbiReg::Gpr(0), Ty::Ptr, tcx)], vec![])];
            f.blocks[ba.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, t2)]);
            assert!(run_with_attrs(&mut f, Some(&attrs)));
            f.verify().expect("valid SSA");
            assert!(!f.blocks[bm.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == x2)), "write_tcx_24={write_tcx_24}: x2 = Load(Param(tcx), 16) MUST CSE across 3-hop tree!");
            assert!(!f.blocks[bm.index()].insts.iter().any(|i| matches!(*i, Inst::SlotLoad { dst, .. } if dst == s2)), "write_tcx_24={write_tcx_24}: s2 = SlotLoad(s0, 0) MUST CSE across 3-hop tree!");
            let bm_has_h2 = f.blocks[bm.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == h2));
            if write_tcx_24 {
                assert!(bm_has_h2, "h2 = Load(Ptr(heap_p), 0) MUST NOT CSE across Store(Param(tcx), 24)!");
            } else {
                assert!(!bm_has_h2, "h2 = Load(Ptr(heap_p), 0) MUST CSE across read-only/uncap-slot 3-hop tree!");
            }
        }
        {
            let mut f = SsaFn::new(1, "_w90_2hop_hidden_write".into());
            let [b0, b1, b2, bm] = new_blocks(&mut f);
            let p = f.new_val(Ty::Ptr);
            let [cond, c99, l1, l2, sum] = new_vals(&mut f, Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I64, cond)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: c99, ty: Ty::I64, val: 99 },
                Inst::Load { dst: l1, ty: Ty::I64, ptr: p, off: 0 },
            ];
            f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: crate::ir::ICmpOp::Ne, lhs: cond, imm: 0, then_bb: b1, else_bb: bm };
            f.blocks[b1.index()].insts = vec![Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: c99 }];
            f.blocks[b1.index()].term = Terminator::Jump(b2);
            f.blocks[b2.index()].term = Terminator::Jump(bm);
            f.blocks[bm.index()].insts = vec![Inst::Load { dst: l2, ty: Ty::I64, ptr: p, off: 0 }, Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: l1, rhs: l2 }];
            f.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
            run_with_attrs(&mut f, Some(&attrs));
            f.verify().expect("valid SSA");
            assert!(f.blocks[bm.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == l2)), "2-hop hidden Store(p, 0, 99) MUST kill Load(p, 0) at B_merge!");
        }
        for has_atomic in [false, true] {
            let mut f = SsaFn::new(2, format!("_w90_loop_atomic_{has_atomic}"));
            let [pre, hdr, body, exit] = new_blocks(&mut f);
            let s0 = f.new_slot(8, 8, 0);
            let [tcx, flag] = new_vals(&mut f, Ty::Ptr);
            let [n, c0, pre_ld, iv, acc, hdr_ld, fl, acc1, iv1] = new_vals(&mut f, Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, tcx), (AbiReg::Gpr(1), Ty::Ptr, flag), (AbiReg::Gpr(2), Ty::I64, n)];
            f.blocks[pre.index()].insts = vec![
                Inst::Param { dst: tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: flag, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
                Inst::Load { dst: pre_ld, ty: Ty::I64, ptr: tcx, off: 16 },
            ];
            f.blocks[pre.index()].term = Terminator::Jump(hdr);
            f.blocks[hdr.index()].phis = vec![crate::ir::Phi { dst: iv, ty: Ty::I64, args: vec![(pre, c0), (body, iv1)] }, crate::ir::Phi { dst: acc, ty: Ty::I64, args: vec![(pre, pre_ld), (body, acc1)] }];
            f.blocks[hdr.index()].insts = vec![Inst::Load { dst: hdr_ld, ty: Ty::I64, ptr: tcx, off: 16 }];
            f.blocks[hdr.index()].term = Terminator::BrICmp { ty: Ty::I64, op: crate::ir::ICmpOp::ULt, lhs: iv, rhs: n, then_bb: body, else_bb: exit };
            let mut body_insts = vec![Inst::SlotStore { ty: Ty::I64, slot: s0, off: 0, val: iv }];
            if has_atomic { body_insts.push(Inst::AtomicLoad { dst: fl, ty: Ty::I64, ptr: flag, ord: crate::ir::AtomicOrd::Acquire }); }
            body_insts.push(Inst::IntBin { dst: acc1, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: hdr_ld });
            body_insts.push(Inst::IntBinImm { dst: iv1, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 });
            f.blocks[body.index()].insts = body_insts;
            f.blocks[body.index()].term = Terminator::Jump(hdr);
            f.blocks[exit.index()].insts = vec![mk_call(CallTarget::Direct(0), vec![(AbiReg::Gpr(0), Ty::Ptr, tcx)], vec![])];
            f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            run_with_attrs(&mut f, Some(&attrs));
            f.verify().expect("valid SSA");
            let hdr_has_ld = f.blocks[hdr.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == hdr_ld));
            if has_atomic {
                assert!(hdr_has_ld, "AtomicLoad in loop body MUST prevent CSE of Load(tcx, 16) in loop header!");
            } else {
                assert!(!hdr_has_ld, "Read-only/uncap-slot loop body MUST CSE Load(tcx, 16) in loop header to preheader!");
            }
        }
    }

    #[test]
    fn wave91_copy_equivalence_forwards_post_copy_loads_and_kills_on_write() {
        let mut f = SsaFn::new(0, "_w91_copy_equiv".into());
        let b0 = f.new_block();
        let s_tmp = f.new_slot(24, 8, 0);
        let [src_ptr, dst_p] = new_vals(&mut f, Ty::Ptr);
        let [c5, x, y, z, s1, s2] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, src_ptr)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: src_ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c5, ty: Ty::I64, val: 5 },
            Inst::StackAddr { dst: dst_p, slot: s_tmp, off: 0 },
            Inst::MemCpy { dst: dst_p, src: src_ptr, len: 24 },
            Inst::SlotCopy { dst_slot: s_tmp, dst_off: 0, src_slot: s_tmp, src_off: 0, len: 16 },
            Inst::SlotLoad { dst: x, ty: Ty::I64, slot: s_tmp, off: 8 },
            Inst::Load { dst: y, ty: Ty::I64, ptr: src_ptr, off: 8 }, // MUST forward to `x`!
            Inst::SlotStore { ty: Ty::I64, slot: s_tmp, off: 8, val: c5 }, // invalidates `(src_ptr, s_tmp)`!
            Inst::Load { dst: z, ty: Ty::I64, ptr: src_ptr, off: 8 }, // MUST NOT forward to `c5`!
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: x, rhs: y },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: z },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s2)]);
        assert!(run(&mut f));
        f.verify().expect("valid SSA");
        assert!(!f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::SlotCopy { .. })), "self SlotCopy must be eliminated" );
        assert!(!f.blocks[b0.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == y)), "y = Load(src_ptr, 8) after MemCpy + SlotLoad(s_tmp, 8) must forward to x!");
        assert!(!matches!(f.blocks[b0.index()].insts.last(), Some(Inst::IntBin { rhs, .. }) if *rhs == c5), "SlotStore(s_tmp, 8, c5) MUST NOT poison Load(src_ptr, 8) with c5!");
    }

    #[test]
    fn wave92_unwind_only_lpad_unblocks_domtree_load_cse_and_catching_lpad_blocks_it() {
        for is_catching in [false, true] {
            let mut f = SsaFn::new(0, "_w92_lpad_cse".into());
            let [b0, b1, b2, bm, lpad] = new_blocks(&mut f);
            let s_local = f.new_slot(8, 8, 0);
            let p = f.new_val(Ty::Ptr);
            let [cond, x, y, sum, c1, c99] = new_vals(&mut f, Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I64, cond)];
            let mut attrs = vec![FnAttrs::default(); 2];
            attrs[1] = FnAttrs { bits: FnAttrs::READ_ONLY, ..FnAttrs::default() };
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Load { dst: x, ty: Ty::I64, ptr: p, off: 0 },
                Inst::Call(Box::new(CallInfo { target: CallTarget::Direct(1), args: vec![], rets: vec![], lpad: Some(lpad), lpad_catch: is_catching })),
            ];
            f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: crate::ir::ICmpOp::Eq, lhs: cond, imm: 0, then_bb: b1, else_bb: b2 };
            f.blocks[b1.index()].insts = vec![Inst::Const { dst: c1, ty: Ty::I64, val: 1 }, Inst::SlotStore { ty: Ty::I64, slot: s_local, off: 0, val: c1 }];
            f.blocks[b1.index()].term = Terminator::Jump(bm);
            f.blocks[b2.index()].term = Terminator::Jump(bm);
            if is_catching {
                f.blocks[lpad.index()].insts = vec![Inst::Const { dst: c99, ty: Ty::I64, val: 99 }, Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: c99 }];
                f.blocks[lpad.index()].term = Terminator::Jump(bm);
            } else {
                f.blocks[lpad.index()].term = Terminator::Unreachable;
            }
            f.blocks[bm.index()].insts = vec![Inst::Load { dst: y, ty: Ty::I64, ptr: p, off: 0 }, Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: x, rhs: y }];
            f.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
            run_with_attrs(&mut f, Some(&attrs));
            f.verify().expect("valid SSA");
            let n_loads: usize = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::Load {.. })).count();
            if is_catching {
                assert_eq!(n_loads, 2, "catching lpad MUST block DomTree Load CSE across merge!");
            } else {
                assert_eq!(n_loads, 1, "unwind-only drop-glue lpad MUST NOT block DomTree Load CSE across normal merge!");
            }
        }
        let mut f2 = SsaFn::new(0, "_w92_shared_trap_lpad".into());
        let [b0, b1, lpad, bt] = new_blocks(&mut f2);
        let p = f2.new_val(Ty::Ptr);
        let [c42, ld] = new_vals(&mut f2, Ty::I64);
        f2.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p)];
        let mut attrs = vec![FnAttrs::default(); 2];
        attrs[1] = FnAttrs { bits: FnAttrs::READ_ONLY, ..FnAttrs::default() };
        f2.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            mk_call_lp(CallTarget::Direct(1), vec![], vec![], lpad, false),
            Inst::Const { dst: c42, ty: Ty::I64, val: 42 },
            Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: c42 },
        ];
        f2.blocks[b0.index()].term = Terminator::Jump(b1);
        f2.blocks[b1.index()].term = Terminator::Jump(bt);
        f2.blocks[lpad.index()].term = Terminator::Jump(bt);
        f2.blocks[bt.index()].insts = vec![Inst::Load { dst: ld, ty: Ty::I64, ptr: p, off: 0 }, mk_call(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::I64, ld)], vec![])];
        f2.blocks[bt.index()].term = Terminator::Unreachable;
        run_with_attrs(&mut f2, Some(&attrs));
        f2.verify_step().expect("valid SSA");
        assert!(f2.blocks[bt.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == ld)), "post-call Store(p, 42) MUST NOT forward into shared non-returning trap block reachable via lpad!");
    }

    #[test]
    fn wave92_lookup_narrow_via_copy_forwards_subword_across_slotcopy() {
        let mut f = SsaFn::new(0, "_w92_narrow_copy".into());
        let b0 = f.new_block();
        let (s0, s1) = (f.new_slot(16, 8, 0), f.new_slot(16, 8, 0));
        let [val64, wide] = new_vals(&mut f, Ty::I64);
        let hi32 = f.new_val(Ty::I32);
        let [z64, out_sum] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, val64)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: val64, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::SlotCopy { dst_slot: s1, dst_off: 0, src_slot: s0, src_off: 0, len: 16 },
            Inst::SlotLoad { dst: wide, ty: Ty::I64, slot: s1, off: 0 },
            Inst::SlotLoad { dst: hi32, ty: Ty::I32, slot: s0, off: 4 },
            Inst::ZExt { dst: z64, dst_ty: Ty::I64, src_ty: Ty::I32, src: hi32 },
            Inst::IntBin { dst: out_sum, ty: Ty::I64, op: IntBinOp::Add, lhs: wide, rhs: z64 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out_sum)]);
        assert!(run(&mut f));
        f.verify().expect("valid SSA");
        let n_slot_loads: usize = f.blocks[b0.index()].insts.iter().filter(|i| matches!(i, Inst::SlotLoad { .. })).count();
        assert_eq!(n_slot_loads, 1, "narrow SlotLoad(I32, s0, 4) after SlotCopy + wide SlotLoad(I64, s1, 0) must forward via LShr+Trunc!" );
        assert!(f.blocks[b0.index()] .insts .iter() .any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::LShr, imm: 32, .. })), "expected LShr #32 + Trunc forwarding for upper I32 half");
    }

    #[test]
    fn wave93_nrvo_elide_sret_return_copy_896b_and_soundness_guards() {
        for has_sret in [true, false] {
            let mut f = SsaFn::new(0, "_w93_nrvo_896b".into());
            f.has_sret = has_sret;
            let b0 = f.new_block();
            let (s_res, s_scratch) = (f.new_slot(896, 8, 0), f.new_slot(24, 8, 896));
            let (sret, x) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64));
            let [p_res, p_scr] = new_vals(&mut f, Ty::Ptr);
            let [ld, add1] = new_vals(&mut f, Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, sret), (AbiReg::Gpr(1), Ty::I64, x)];
            let mut attrs = vec![FnAttrs::default(); 3];
            attrs[1] = FnAttrs { no_capture: 1 << 0, ..FnAttrs::default() };
            attrs[2] = FnAttrs { no_capture: 1 << 0, ..FnAttrs::default() };
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: sret, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::StackAddr { dst: p_res, slot: s_res, off: 0 },
                mk_call(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, p_res)], vec![]),
                Inst::SlotStore { ty: Ty::I64, slot: s_res, off: 16, val: x },
                Inst::SlotLoad { dst: ld, ty: Ty::I64, slot: s_res, off: 16 },
                Inst::IntBinImm { dst: add1, ty: Ty::I64, op: IntBinOp::Add, lhs: ld, imm: 1 },
                Inst::SlotStore { ty: Ty::I64, slot: s_res, off: 24, val: add1 },
                Inst::MemCpy { dst: sret, src: p_res, len: 896 },
                Inst::StackAddr { dst: p_scr, slot: s_scratch, off: 0 },
                mk_call(CallTarget::Direct(2), vec![(AbiReg::Gpr(0), Ty::Ptr, p_scr)], vec![]),
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![]);
            run_with_attrs(&mut f, Some(&attrs));
            f.verify().expect("valid SSA");
            let has_memcpy = f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::MemCpy { .. })));
            if has_sret {
                assert!(!has_memcpy, "has_sret=true MUST eliminate 896B return MemCpy via NRVO!");
                assert!(f.slots[s_res.index()].dead, "NRVO-elided 896B slot MUST be marked dead!");
            } else {
                assert!(has_memcpy, "has_sret=false (raw *mut T param) MUST NOT fire NRVO!");
                assert!(!f.slots[s_res.index()].dead, "has_sret=false slot MUST remain live!");
            }
        }
        {
            let mut f = SsaFn::new(1, "_w93_nrvo_2hop_disjoint".into());
            f.has_sret = true;
            let [b0, b_err, b_ok] = new_blocks(&mut f);
            let (s1, s2) = (f.new_slot(128, 8, 0), f.new_slot(128, 8, 128));
            let sret = f.new_val(Ty::Ptr);
            let [err_flag, v, c0] = new_vals(&mut f, Ty::I64);
            let p2 = f.new_val(Ty::Ptr);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, sret), (AbiReg::Gpr(1), Ty::I64, err_flag), (AbiReg::Gpr(2), Ty::I64, v)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: sret, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: err_flag, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: v, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            ];
            f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: crate::ir::ICmpOp::Ne, lhs: err_flag, imm: 0, then_bb: b_err, else_bb: b_ok };
            f.blocks[b_err.index()].insts = vec![Inst::Const { dst: c0, ty: Ty::I64, val: 0 }, Inst::Store { ty: Ty::I64, ptr: sret, off: 0, val: c0 }];
            f.blocks[b_err.index()].term = Terminator::Ret(vec![]);
            f.blocks[b_ok.index()].insts = vec![
                Inst::SlotStore { ty: Ty::I64, slot: s1, off: 8, val: v },
                Inst::SlotCopy { dst_slot: s2, dst_off: 0, src_slot: s1, src_off: 0, len: 128 },
                Inst::StackAddr { dst: p2, slot: s2, off: 0 },
                Inst::MemCpy { dst: sret, src: p2, len: 128 },
            ];
            f.blocks[b_ok.index()].term = Terminator::Ret(vec![]);
            assert!(elide_sret_return_copy(&mut f, None));
            f.verify().expect("valid SSA");
            assert!(!f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::MemCpy { .. } | Inst::SlotCopy { .. }))), "2-hop S1->S2->sret on disjoint branch must collapse to ZERO copies: {:?}", f.blocks);
            assert!(f.slots[s1.index()].dead && f.slots[s2.index()].dead);
        }
        {
            let mut f = SsaFn::new(2, "_w93_nrvo_post_write_block".into());
            f.has_sret = true;
            let b0 = f.new_block();
            let s = f.new_slot(64, 8, 0);
            let sret = f.new_val(Ty::Ptr);
            let [c1, c99] = new_vals(&mut f, Ty::I64);
            let ps = f.new_val(Ty::Ptr);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, sret)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: sret, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
                Inst::Const { dst: c99, ty: Ty::I64, val: 99 },
                Inst::SlotStore { ty: Ty::I64, slot: s, off: 0, val: c1 },
                Inst::StackAddr { dst: ps, slot: s, off: 0 },
                Inst::MemCpy { dst: sret, src: ps, len: 64 },
                Inst::SlotStore { ty: Ty::I64, slot: s, off: 0, val: c99 }, // post-copy mutation!
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![]);
            assert!(!elide_sret_return_copy(&mut f, None));
            assert!(!f.slots[s.index()].dead);
        }
        {
            let mut f = SsaFn::new(3, "_w93_nrvo_overlap_sret_block".into());
            f.has_sret = true;
            let [b0, b_ok, b_other] = new_blocks(&mut f);
            let (s1, s2) = (f.new_slot(64, 8, 0), f.new_slot(64, 8, 64));
            let sret = f.new_val(Ty::Ptr);
            let [cond, c1, c2] = new_vals(&mut f, Ty::I64);
            let [p1, p2] = new_vals(&mut f, Ty::Ptr);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, sret), (AbiReg::Gpr(1), Ty::I64, cond)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: sret, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
                Inst::Const { dst: c2, ty: Ty::I64, val: 2 },
                Inst::SlotStore { ty: Ty::I64, slot: s1, off: 0, val: c1 },
                Inst::SlotStore { ty: Ty::I64, slot: s2, off: 0, val: c2 },
            ];
            f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: crate::ir::ICmpOp::Eq, lhs: cond, imm: 0, then_bb: b_ok, else_bb: b_other };
            f.blocks[b_ok.index()].insts = vec![Inst::StackAddr { dst: p1, slot: s1, off: 0 }, Inst::MemCpy { dst: sret, src: p1, len: 64 }];
            f.blocks[b_ok.index()].term = Terminator::Ret(vec![]);
            f.blocks[b_other.index()].insts = vec![Inst::StackAddr { dst: p2, slot: s2, off: 0 }, Inst::MemCpy { dst: sret, src: p2, len: 64 }];
            f.blocks[b_other.index()].term = Terminator::Ret(vec![]);
            assert!(!elide_sret_return_copy(&mut f, None));
            assert!(!f.slots[s1.index()].dead && !f.slots[s2.index()].dead);
        }
    }

    #[test]
    fn wave94_inlined_arena_alloc_slotcopy_sink_896b_and_steal_mir_3x_to_1x() {
        use crate::ir::{ICmpOp, Phi};
        {
            let mut f = SsaFn::new(0, "_w94_inlined_arena_896b".into());
            let [b0, b_slow, b_lpad, b_merge] = new_blocks(&mut f);
            f.blocks[b_slow.index()].is_cold = true;
            let (s_local, s_arg) = (f.new_slot(896, 8, 0), f.new_slot(896, 8, 896));
            f.slots[s_arg.index()].escaped = true;
            let (arena_hdr, c42) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64));
            let [p_fast, p_end, p_next, p_slow, p_drop, ptr, p_arg] = new_vals(&mut f, Ty::Ptr);
            let fin_res = f.new_val(Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, arena_hdr)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: arena_hdr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: c42, ty: Ty::I64, val: 42 },
                Inst::SlotStore { ty: Ty::I64, slot: s_local, off: 0, val: c42 },
                Inst::SlotCopy { dst_slot: s_arg, dst_off: 0, src_slot: s_local, src_off: 0, len: 896 },
                Inst::Load { dst: p_fast, ty: Ty::Ptr, ptr: arena_hdr, off: 0 },
                Inst::Load { dst: p_end, ty: Ty::Ptr, ptr: arena_hdr, off: 8 },
                Inst::IntBinImm { dst: p_next, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p_fast, imm: 896 },
            ];
            f.blocks[b0.index()].term = Terminator::BrICmp { ty: Ty::Ptr, op: ICmpOp::UGt, lhs: p_next, rhs: p_end, then_bb: b_slow, else_bb: b_merge };
            f.blocks[b_slow.index()].insts = vec![mk_call_lp(CallTarget::Direct(10), vec![(AbiReg::Gpr(0), Ty::Ptr, arena_hdr)], vec![(AbiReg::Gpr(0), Ty::Ptr, p_slow)], b_lpad, false)];
            f.blocks[b_slow.index()].term = Terminator::Jump(b_merge);
            f.blocks[b_lpad.index()].insts = vec![Inst::StackAddr { dst: p_drop, slot: s_arg, off: 0 }, mk_call(CallTarget::Direct(11), vec![(AbiReg::Gpr(0), Ty::Ptr, p_drop)], vec![])];
            f.blocks[b_lpad.index()].term = Terminator::Unreachable;
            f.blocks[b_merge.index()].phis = vec![Phi { dst: ptr, ty: Ty::Ptr, args: vec![(b0, p_fast), (b_slow, p_slow)] }];
            f.blocks[b_merge.index()].insts = vec![
                Inst::StackAddr { dst: p_arg, slot: s_arg, off: 0 },
                Inst::MemCpy { dst: ptr, src: p_arg, len: 896 },
                mk_call(CallTarget::Direct(12), vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)], vec![(AbiReg::Gpr(0), Ty::I64, fin_res)]),
            ];
            f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, fin_res)]);
            assert!(elide_copies(&mut f, None));
            f.verify().expect("valid SSA after uncaptured 896B forward copy elision");
            assert!(f.slots[s_arg.index()].dead, "s_arg bounce slot must be completely elided");
            assert!(!f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::SlotCopy { .. } | Inst::MemCpy { .. })), "b0 must have ZERO 896B SlotCopy on hot path: {:?}", f.blocks[b0.index()].insts);
            assert!(
                f.blocks[b_merge.index()].insts.iter().any(|i| matches!(i, Inst::StackAddr { slot, off: 0, .. } if *slot == s_local))
                    && f.blocks[b_merge.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { dst, len: 896, .. } if *dst == ptr)),
                "b_merge must copy directly from s_local -> ptr once: {:?}",
                f.blocks[b_merge.index()].insts
            );
        }
        {
            let mut f = SsaFn::new(10, "_w94_inlined_arena_split_cont_896b".into());
            let [b0, b_slow, b_lpad, b_merge] = new_blocks(&mut f);
            f.blocks[b_slow.index()].is_cold = true;
            let s_arg = f.new_slot(896, 8, 0);
            f.slots[s_arg.index()].escaped = true;
            let [arena_hdr, param_val, p_arg_w, p_fast, p_end, p_next, p_slow, p_drop, ptr, p_arg_r] = new_vals(&mut f, Ty::Ptr);
            let fin_res = f.new_val(Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, arena_hdr), (AbiReg::Gpr(1), Ty::Ptr, param_val)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: arena_hdr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: param_val, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::StackAddr { dst: p_arg_w, slot: s_arg, off: 0 },
                Inst::MemCpy { dst: p_arg_w, src: param_val, len: 896 },
                Inst::Load { dst: p_fast, ty: Ty::Ptr, ptr: arena_hdr, off: 0 },
                Inst::Load { dst: p_end, ty: Ty::Ptr, ptr: arena_hdr, off: 8 },
                Inst::IntBinImm { dst: p_next, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p_fast, imm: 896 },
            ];
            f.blocks[b0.index()].term = Terminator::BrICmp { ty: Ty::Ptr, op: ICmpOp::UGt, lhs: p_next, rhs: p_end, then_bb: b_slow, else_bb: b_merge };
            f.blocks[b_slow.index()].insts = vec![mk_call_lp(CallTarget::Direct(10), vec![(AbiReg::Gpr(0), Ty::Ptr, arena_hdr)], vec![(AbiReg::Gpr(0), Ty::Ptr, p_slow)], b_lpad, false)];
            f.blocks[b_slow.index()].term = Terminator::Jump(b_merge);
            f.blocks[b_lpad.index()].insts = vec![Inst::StackAddr { dst: p_drop, slot: s_arg, off: 0 }, mk_call(CallTarget::Direct(11), vec![(AbiReg::Gpr(0), Ty::Ptr, p_drop)], vec![])];
            f.blocks[b_lpad.index()].term = Terminator::Unreachable;
            f.blocks[b_merge.index()].phis = vec![Phi { dst: ptr, ty: Ty::Ptr, args: vec![(b0, p_fast), (b_slow, p_slow)] }];
            f.blocks[b_merge.index()].insts = vec![
                Inst::StackAddr { dst: p_arg_r, slot: s_arg, off: 0 },
                Inst::MemCpy { dst: ptr, src: p_arg_r, len: 896 },
                mk_call(CallTarget::Direct(12), vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)], vec![(AbiReg::Gpr(0), Ty::I64, fin_res)]),
            ];
            f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, fin_res)]);
            assert!(elide_copies(&mut f, None));
            f.verify().expect("valid SSA after inlined Arena::alloc split_cont sink");
            assert!(!f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { .. })), "b0 must sink 896B MemCpy into cold b_slow: {:?}", f.blocks[b0.index()].insts);
            let fast_bb = match f.blocks[b0.index()].term { Terminator::BrICmp { else_bb,.. } => else_bb, _ => panic!("expected BrICmp in b0") };
            assert_ne!(fast_bb, b_merge, "b0 fast edge must route to fast_bb");
            assert!(f.blocks[fast_bb.index()] .insts .iter() .any(|i| matches!(i, Inst::MemCpy { dst, src, len: 896 } if *dst == p_fast && *src == param_val)), "fast_bb must copy directly from param_val -> p_fast once: {:?}", f.blocks[fast_bb.index()].insts);
            let cont_bb = match f.blocks[fast_bb.index()].term { Terminator::Jump(c) => c, _ => panic!("expected Jump(cont_bb) in fast_bb") };
            assert!(f.blocks[cont_bb.index()].phis.iter().any(|p| p.dst == ptr && p.args.len() == 2), "cont_bb must preserve live-out ptr Phi: {:?}", f.blocks[cont_bb.index()].phis);
        }
        {
            let mut f = SsaFn::new(1, "_w94_alloc_steal_mir".into());
            let [b0, b_slow, b_lpad, b_merge] = new_blocks(&mut f);
            f.blocks[b_slow.index()].is_cold = true;
            let (s_steal, s_arg) = (f.new_slot(288, 8, 0), f.new_slot(288, 8, 288));
            f.slots[s_steal.index()].escaped = true;
            f.slots[s_arg.index()].escaped = true;
            let [arena_hdr, param_mir] = new_vals(&mut f, Ty::Ptr);
            let c0 = f.new_val(Ty::I64);
            let [p_s8, p_fast, p_end, p_slow, p_drop, ptr, p_arg] = new_vals(&mut f, Ty::Ptr);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, arena_hdr), (AbiReg::Gpr(1), Ty::Ptr, param_mir)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: arena_hdr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: param_mir, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
                Inst::SlotStore { ty: Ty::I64, slot: s_steal, off: 0, val: c0 },
                Inst::StackAddr { dst: p_s8, slot: s_steal, off: 8 },
                Inst::MemCpy { dst: p_s8, src: param_mir, len: 280 },
                Inst::SlotCopy { dst_slot: s_arg, dst_off: 0, src_slot: s_steal, src_off: 0, len: 288 },
                Inst::Load { dst: p_fast, ty: Ty::Ptr, ptr: arena_hdr, off: 0 },
                Inst::Load { dst: p_end, ty: Ty::Ptr, ptr: arena_hdr, off: 8 },
            ];
            f.blocks[b0.index()].term = Terminator::BrICmp { ty: Ty::Ptr, op: ICmpOp::Eq, lhs: p_fast, rhs: p_end, then_bb: b_slow, else_bb: b_merge };
            f.blocks[b_slow.index()].insts = vec![mk_call_lp(CallTarget::Direct(20), vec![(AbiReg::Gpr(0), Ty::Ptr, arena_hdr)], vec![(AbiReg::Gpr(0), Ty::Ptr, p_slow)], b_lpad, false)];
            f.blocks[b_slow.index()].term = Terminator::Jump(b_merge);
            f.blocks[b_lpad.index()].insts = vec![Inst::StackAddr { dst: p_drop, slot: s_arg, off: 0 }, mk_call(CallTarget::Direct(21), vec![(AbiReg::Gpr(0), Ty::Ptr, p_drop)], vec![])];
            f.blocks[b_lpad.index()].term = Terminator::Unreachable;
            f.blocks[b_merge.index()].phis = vec![Phi { dst: ptr, ty: Ty::Ptr, args: vec![(b0, p_fast), (b_slow, p_slow)] }];
            f.blocks[b_merge.index()].insts = vec![Inst::StackAddr { dst: p_arg, slot: s_arg, off: 0 }, Inst::MemCpy { dst: ptr, src: p_arg, len: 288 }];
            f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)]);
            assert!(elide_copies(&mut f, None));
            f.verify().expect("valid SSA after Steal::new split + cold sink");
            assert!(f.slots[s_steal.index()].dead, "s_steal bounce slot must be completely dead");
            assert!(!f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { .. } | Inst::SlotCopy { .. } | Inst::SlotStore { .. })), "b0 hot path must have ZERO stack copies/header stores: {:?}", f.blocks[b0.index()].insts);
            let fast_bb = match f.blocks[b0.index()].term { Terminator::BrICmp { else_bb,.. } => else_bb, _ => panic!("expected BrICmp in b0") };
            let fast_copies: Vec<_> = f.blocks[fast_bb.index()].insts.iter().filter(|i| matches!(i, Inst::MemCpy { .. })).collect();
            assert_eq!(fast_copies.len(), 1, "hot path must perform EXACTLY ONE 280B MemCpy: {:?}", fast_copies);
            assert!(matches!(fast_copies[0], Inst::MemCpy { src, len: 280, .. } if *src == param_mir), "hot path MemCpy must copy directly from param_mir (280B): {:?}", fast_copies[0]);
            assert!(
                f.blocks[fast_bb.index()]
                    .insts
                    .iter()
                    .any(|i| matches!(i, Inst::Store { ty: Ty::I64, ptr, off: 0, val } if *ptr == p_fast && *val == c0)),
                "hot path must write 8B Steal header directly at p_fast+0: {:?}",
                f.blocks[fast_bb.index()].insts
            );
        }
        {
            let mut f = SsaFn::new(2, "_w94_overlap_hdr_negative".into());
            let b0 = f.new_block();
            let s = f.new_slot(288, 8, 0);
            f.slots[s.index()].escaped = true;
            let [src_p, dst_p] = new_vals(&mut f, Ty::Ptr);
            let c99 = f.new_val(Ty::I64);
            let [p_s8, p_s0] = new_vals(&mut f, Ty::Ptr);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, dst_p), (AbiReg::Gpr(1), Ty::Ptr, src_p)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: dst_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: src_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: c99, ty: Ty::I64, val: 99 },
                Inst::StackAddr { dst: p_s8, slot: s, off: 8 },
                Inst::MemCpy { dst: p_s8, src: src_p, len: 280 },
                Inst::SlotStore { ty: Ty::I64, slot: s, off: 16, val: c99 }, // OVERLAPS [8..288)!
                Inst::StackAddr { dst: p_s0, slot: s, off: 0 },
                Inst::MemCpy { dst: dst_p, src: p_s0, len: 288 },
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![]);
            assert!(!split_header_and_bulk_copy(&mut f, None));
            assert!(!f.slots[s.index()].dead);
        }
        {
            let mut f = SsaFn::new(3, "_w94_multihop_chain_split_live_jit".into());
            let b0 = f.new_block();
            let (s0, s1, s2) = (f.new_slot(64, 8, 0), f.new_slot(72, 8, 64), f.new_slot(80, 8, 136));
            let (s3, s4) = (f.new_slot(88, 8, 216), f.new_slot(96, 8, 304));
            f.slots[s0.index()].escaped = true;
            f.slots[s4.index()].escaped = true;
            let [dst_p, src_p, p_s0, p_s4] = new_vals(&mut f, Ty::Ptr);
            let [t1, t2, t3, t4, ok_v] = new_vals(&mut f, Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, dst_p), (AbiReg::Gpr(1), Ty::Ptr, src_p)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: dst_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: src_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: t1, ty: Ty::I64, val: 0x1111_1111_1111_1111 },
                Inst::Const { dst: t2, ty: Ty::I64, val: 0x2222_2222_2222_2222 },
                Inst::Const { dst: t3, ty: Ty::I64, val: 0x3333_3333_3333_3333 },
                Inst::Const { dst: t4, ty: Ty::I64, val: 0x4444_4444_4444_4444 },
                Inst::StackAddr { dst: p_s0, slot: s0, off: 0 },
                Inst::MemCpy { dst: p_s0, src: src_p, len: 64 },
                Inst::SlotStore { ty: Ty::I64, slot: s1, off: 0, val: t1 },
                Inst::SlotCopy { dst_slot: s1, dst_off: 8, src_slot: s0, src_off: 0, len: 64 },
                Inst::SlotStore { ty: Ty::I64, slot: s2, off: 0, val: t2 },
                Inst::SlotCopy { dst_slot: s2, dst_off: 8, src_slot: s1, src_off: 0, len: 72 },
                Inst::SlotStore { ty: Ty::I64, slot: s3, off: 0, val: t3 },
                Inst::SlotCopy { dst_slot: s3, dst_off: 8, src_slot: s2, src_off: 0, len: 80 },
                Inst::SlotStore { ty: Ty::I64, slot: s4, off: 0, val: t4 },
                Inst::SlotCopy { dst_slot: s4, dst_off: 8, src_slot: s3, src_off: 0, len: 88 },
                Inst::StackAddr { dst: p_s4, slot: s4, off: 0 },
                Inst::MemCpy { dst: dst_p, src: p_s4, len: 96 },
                Inst::Const { dst: ok_v, ty: Ty::I64, val: 1 },
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ok_v)]);
            assert!(elide_copies(&mut f, None));
            f.verify().expect("valid SSA after 4-hop Chain header+bulk split");
            #[cfg(target_arch = "aarch64")]
            {
                use concorde_codegen::builder::FuncBuilder;
                use concorde_codegen::ir::{Caps, ModuleBuf};
                use concorde_codegen::jit::{JitConfig, JitImage};
                use concorde_codegen::opcodes::*;
                use concorde_codegen::patch::sym_hash;
                use concorde_gpu::MetalContext;
                let nf = crate::emit_a64::compile_fn(&f).expect("compile 4-hop chain");
                let ctx = MetalContext::host_only();
                let mut m = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 1, blocks: 8 }).unwrap();
                let fid = m.declare_func();
                let mut fb = FuncBuilder::new(&mut m, fid, 0);
                fb.op(OP_RET, TY_I64, 0, 0, 0, 0);
                fb.finish();
                m.names = vec!["_w94_multihop_chain_split_live_jit".into()];
                m.native_fns = vec![Some(nf)];
                let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
                let src: [u64; 8] = [0xAAAA_0001, 0xAAAA_0002, 0xAAAA_0003, 0xAAAA_0004, 0xAAAA_0005, 0xAAAA_0006, 0xAAAA_0007, 0xAAAA_0008];
                let mut dst: [u64; 12] = [0xDEAD_BEEF_DEAD_BEEF; 12];
                let r = jit.call_i64(sym_hash("_w94_multihop_chain_split_live_jit"), dst.as_mut_ptr() as i64, src.as_ptr() as i64,).unwrap();
                assert_eq!(r, 1);
                assert_eq!(
                    dst,
                    [
                        0x4444_4444_4444_4444,
                        0x3333_3333_3333_3333,
                        0x2222_2222_2222_2222,
                        0x1111_1111_1111_1111,
                        0xAAAA_0001,
                        0xAAAA_0002,
                        0xAAAA_0003,
                        0xAAAA_0004,
                        0xAAAA_0005,
                        0xAAAA_0006,
                        0xAAAA_0007,
                        0xAAAA_0008,
                    ],
                    "4-hop Chain header+bulk split corrupted intermediate tags or payload!"
                );
            }
        }
    }

    #[test]
    fn wave95_unwinding_grow_split_slow_chain_and_lpad_only_uncaptured_live_jit() {
        use crate::ir::{ICmpOp, Phi};
        {
            let mut f = SsaFn::new(0, "_w95_alloc_steal_mir_unwinding_grow".into());
            let [b0, b_slow, b_slow_post, b_lpad, b_merge] = new_blocks(&mut f);
            f.blocks[b_slow.index()].is_cold = true;
            f.blocks[b_slow_post.index()].is_cold = true;
            let s_arg = f.new_slot(288, 8, 0);
            f.slots[s_arg.index()].escaped = true;
            let [tcx, param_mir] = new_vals(&mut f, Ty::Ptr);
            let c0 = f.new_val(Ty::I64);
            let [p_s8, arena, p_fast, p_end, p_slow, p_drop, ptr, next_p, p_arg] = new_vals(&mut f, Ty::Ptr);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, tcx), (AbiReg::Gpr(1), Ty::Ptr, param_mir)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: param_mir, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
                Inst::SlotStore { ty: Ty::I64, slot: s_arg, off: 0, val: c0 },
                Inst::StackAddr { dst: p_s8, slot: s_arg, off: 8 },
                Inst::MemCpy { dst: p_s8, src: param_mir, len: 280 },
                Inst::Load { dst: arena, ty: Ty::Ptr, ptr: tcx, off: 0 },
                Inst::Load { dst: p_fast, ty: Ty::Ptr, ptr: arena, off: 0 },
                Inst::Load { dst: p_end, ty: Ty::Ptr, ptr: arena, off: 8 },
            ];
            f.blocks[b0.index()].term = Terminator::BrICmp { ty: Ty::Ptr, op: ICmpOp::Eq, lhs: p_fast, rhs: p_end, then_bb: b_slow, else_bb: b_merge };
            f.blocks[b_slow.index()].insts = vec![mk_call_lp(CallTarget::Direct(30), vec![(AbiReg::Gpr(0), Ty::Ptr, arena)], vec![], b_lpad, false)];
            f.blocks[b_slow.index()].term = Terminator::Jump(b_slow_post);
            f.blocks[b_slow_post.index()].insts = vec![Inst::Load { dst: p_slow, ty: Ty::Ptr, ptr: arena, off: 0 }];
            f.blocks[b_slow_post.index()].term = Terminator::Jump(b_merge);
            f.blocks[b_lpad.index()].insts = vec![Inst::StackAddr { dst: p_drop, slot: s_arg, off: 0 }, mk_call(CallTarget::Direct(31), vec![(AbiReg::Gpr(0), Ty::Ptr, p_drop)], vec![])];
            f.blocks[b_lpad.index()].term = Terminator::Unreachable;
            f.blocks[b_merge.index()].phis = vec![Phi { dst: ptr, ty: Ty::Ptr, args: vec![(b0, p_fast), (b_slow_post, p_slow)] }];
            f.blocks[b_merge.index()].insts = vec![
                Inst::IntBinImm { dst: next_p, ty: Ty::Ptr, op: IntBinOp::Add, lhs: ptr, imm: 288 },
                Inst::Store { ty: Ty::Ptr, ptr: arena, off: 0, val: next_p },
                Inst::StackAddr { dst: p_arg, slot: s_arg, off: 0 },
                Inst::MemCpy { dst: ptr, src: p_arg, len: 288 },
            ];
            f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)]);
            assert!(elide_copies(&mut f, None));
            f.verify().expect("valid SSA after unwinding grow slow-chain cold sink");
            assert!(!f.blocks[b0.index()] .insts .iter() .any(|i| matches!(i, Inst::MemCpy { .. } | Inst::SlotStore { .. })), "b0 must sink header + 280B copy into b_slow: {:?}", f.blocks[b0.index()].insts);
            let call_pos = f.blocks[b_slow.index()].insts.iter().position(|i| matches!(i, Inst::Call(_))).expect("grow call in b_slow");
            let copy_pos = f.blocks[b_slow.index()].insts.iter().position(|i| matches!(i, Inst::MemCpy { len: 280, .. })).expect("sunk 280B MemCpy in b_slow");
            let hdr_pos = f.blocks[b_slow.index()].insts.iter().position(|i| matches!(i, Inst::SlotStore { off: 0, .. })).expect("sunk header SlotStore in b_slow");
            assert!(hdr_pos < call_pos && copy_pos < call_pos, "sunk init must precede unwinding grow()");
            let fast_bb = match f.blocks[b0.index()].term { Terminator::BrICmp { else_bb,.. } => else_bb, _ => panic!("expected BrICmp in b0") };
            assert_ne!(fast_bb, b_merge);
            assert!(f.blocks[fast_bb.index()] .insts .iter() .any(|i| matches!(i, Inst::MemCpy { src, len: 280, .. } if *src == param_mir)), "fast_bb must copy 280B directly from param_mir: {:?}", f.blocks[fast_bb.index()].insts);
            #[cfg(target_arch = "aarch64")]
            {
                use concorde_codegen::builder::FuncBuilder;
                use concorde_codegen::ir::{Caps, ModuleBuf};
                use concorde_codegen::jit::{JitConfig, JitImage};
                use concorde_codegen::opcodes::*;
                use concorde_codegen::patch::sym_hash;
                use concorde_gpu::MetalContext;
                let nf = crate::emit_a64::compile_fn(&f).expect("compile unwinding-grow sunk arena alloc");
                let ctx = MetalContext::host_only();
                let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 32, blocks: 32 }).unwrap();
                for _ in 0..32 {
                    let fid = m.declare_func();
                    let mut fb = FuncBuilder::new(&mut m, fid, 0);
                    fb.op(OP_RET, TY_I64, 0, 0, 0, 0);
                    fb.finish();
                }
                m.names = (0..32).map(|i| format!("_w95_dummy_{i}").into_boxed_str()).collect();
                m.names[0] = "_w95_alloc_steal_mir_unwinding_grow".into();
                m.native_fns = vec![None; 32];
                m.native_fns[0] = Some(nf);
                let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
                let mut arena_buf = [0xAAu8; 576];
                let mut arena_hdr: [usize; 2] = [arena_buf.as_mut_ptr() as usize, arena_buf.as_mut_ptr() as usize + 576];
                let mut tcx_box: [usize; 1] = [arena_hdr.as_mut_ptr() as usize];
                let mut mir_src = [0u8; 280];
                for (i, b) in mir_src.iter_mut().enumerate() { *b = ((i * 7 + 3) & 0xFF) as u8; }
                let got_ptr = jit.call_i64(sym_hash("_w95_alloc_steal_mir_unwinding_grow"), tcx_box.as_mut_ptr() as i64, mir_src.as_ptr() as i64,).unwrap() as usize;
                assert_eq!(got_ptr, arena_buf.as_ptr() as usize);
                assert_eq!(arena_hdr[0], arena_buf.as_ptr() as usize + 288);
                assert_eq!(&arena_buf[0..8], &[0u8; 8], "Steal 8B header must be zero");
                assert_eq!(&arena_buf[8..288], &mir_src[..], "280B Body payload must copy bit-exact");
            }
        }
        {
            let mut f = SsaFn::new(1, "_w95_lpad_only_uncaptured_rle".into());
            let [b0, b_post, b_lpad] = new_blocks(&mut f);
            let s_guard = f.new_slot(16, 8, 0);
            f.slots[s_guard.index()].escaped = true;
            let other_p = f.new_val(Ty::Ptr);
            let [c0, c9] = new_vals(&mut f, Ty::I64);
            let p_g = f.new_val(Ty::Ptr);
            let [v1, v2, sum] = new_vals(&mut f, Ty::I64);
            let p_drop = f.new_val(Ty::Ptr);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, other_p)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: other_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
                Inst::Const { dst: c9, ty: Ty::I64, val: 9 },
                Inst::SlotStore { ty: Ty::I64, slot: s_guard, off: 0, val: c0 },
                mk_call_lp(CallTarget::Direct(40), vec![(AbiReg::Gpr(0), Ty::Ptr, other_p)], vec![], b_lpad, false),
            ];
            f.blocks[b0.index()].term = Terminator::Jump(b_post);
            f.blocks[b_post.index()].insts = vec![
                Inst::StackAddr { dst: p_g, slot: s_guard, off: 0 },
                Inst::Load { dst: v1, ty: Ty::I64, ptr: p_g, off: 0 },
                Inst::Store { ty: Ty::I64, ptr: other_p, off: 0, val: c9 },
                Inst::Load { dst: v2, ty: Ty::I64, ptr: p_g, off: 0 },
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: v1, rhs: v2 },
            ];
            f.blocks[b_post.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
            f.blocks[b_lpad.index()].insts = vec![Inst::StackAddr { dst: p_drop, slot: s_guard, off: 0 }, mk_call(CallTarget::Direct(41), vec![(AbiReg::Gpr(0), Ty::Ptr, p_drop)], vec![])];
            f.blocks[b_lpad.index()].term = Terminator::Unreachable;
            assert!(run_with_attrs(&mut f, None));
            f.verify().expect("valid SSA after lpad-only uncaptured forwarding");
            assert!(!f.blocks[b_post.index()].insts.iter().any(|i| matches!(i, Inst::Load { .. })), "normal-path loads of lpad-only guard must forward to 0 across call/store: {:?}", f.blocks[b_post.index()].insts);
            assert!(f.blocks[b0.index()] .insts .iter() .any(|i| matches!(i, Inst::SlotStore { slot, off: 0, .. } if *slot == s_guard)), "DSE must keep SlotStore live for unwind lpad drop_in_place!");
        }
    }

    #[test]
    fn wave96_alloc_steal_mir_2x_to_1x_and_resolve_type_vars_split_branch_896b_live_jit() {
        let mut f_steal = SsaFn::new(0, "_w96_alloc_steal_mir_1x".into());
        {
            let [b_pre, b_w, b_slow, b_slow_post, b_merge, b_lpad_mir, b_lpad_steal] = new_blocks(&mut f_steal);
            f_steal.blocks[b_slow.index()].is_cold = true;
            f_steal.blocks[b_slow_post.index()].is_cold = true;
            f_steal.blocks[b_lpad_mir.index()].is_cold = true;
            f_steal.blocks[b_lpad_steal.index()].is_cold = true;
            let (s_body, s_steal) = (f_steal.new_slot(272, 8, 0), f_steal.new_slot(280, 8, 272));
            f_steal.slots[s_body.index()].escaped = true;
            f_steal.slots[s_steal.index()].escaped = true;
            let [arena_p, mir_p] = new_vals(&mut f_steal, Ty::Ptr);
            let c0 = f_steal.new_val(Ty::I64);
            let [p_body_w, p_body_r, p_steal_8, p_steal_0, p_steal_lp, ptr0, end0, ptr1, dst, next_p] = new_vals(&mut f_steal, Ty::Ptr);
            f_steal.params = vec![(AbiReg::Gpr(0), Ty::Ptr, arena_p), (AbiReg::Gpr(1), Ty::Ptr, mir_p)];
            f_steal.blocks[b_pre.index()].insts = vec![
                Inst::Param { dst: arena_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: mir_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
                Inst::Load { dst: ptr0, ty: Ty::Ptr, ptr: arena_p, off: 0 },
                Inst::Load { dst: end0, ty: Ty::Ptr, ptr: arena_p, off: 8 },
            ];
            f_steal.blocks[b_pre.index()].term = Terminator::Jump(b_w);
            f_steal.blocks[b_w.index()].insts = vec![
                Inst::StackAddr { dst: p_body_w, slot: s_body, off: 0 },
                Inst::MemCpy { dst: p_body_w, src: mir_p, len: 272 },
                Inst::SlotStore { ty: Ty::I64, slot: s_steal, off: 0, val: c0 },
                Inst::StackAddr { dst: p_steal_8, slot: s_steal, off: 8 },
                Inst::StackAddr { dst: p_body_r, slot: s_body, off: 0 },
                Inst::MemCpy { dst: p_steal_8, src: p_body_r, len: 272 },
            ];
            f_steal.blocks[b_w.index()].term = Terminator::BrICmp { ty: Ty::Ptr, op: crate::ir::ICmpOp::Eq, lhs: ptr0, rhs: end0, then_bb: b_slow, else_bb: b_merge };
            f_steal.blocks[b_slow.index()].insts = vec![mk_call_lp(CallTarget::Direct(80), vec![(AbiReg::Gpr(0), Ty::Ptr, arena_p)], vec![], b_lpad_steal, false)];
            f_steal.blocks[b_slow.index()].term = Terminator::Jump(b_slow_post);
            f_steal.blocks[b_slow_post.index()].insts = vec![Inst::Load { dst: ptr1, ty: Ty::Ptr, ptr: arena_p, off: 0 }];
            f_steal.blocks[b_slow_post.index()].term = Terminator::Jump(b_merge);
            f_steal.blocks[b_merge.index()].phis = vec![Phi { dst, ty: Ty::Ptr, args: vec![(b_w, ptr0), (b_slow_post, ptr1)] }];
            f_steal.blocks[b_merge.index()].insts = vec![
                Inst::IntBinImm { dst: next_p, ty: Ty::Ptr, op: IntBinOp::Add, lhs: dst, imm: 280 },
                Inst::Store { ty: Ty::Ptr, ptr: arena_p, off: 0, val: next_p },
                Inst::StackAddr { dst: p_steal_0, slot: s_steal, off: 0 },
                Inst::MemCpy { dst, src: p_steal_0, len: 280 },
            ];
            f_steal.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, dst)]);
            f_steal.blocks[b_lpad_mir.index()].insts = vec![mk_call(CallTarget::Direct(81), vec![(AbiReg::Gpr(0), Ty::Ptr, mir_p)], vec![])];
            f_steal.blocks[b_lpad_mir.index()].term = Terminator::Unreachable;
            f_steal.blocks[b_lpad_steal.index()].insts = vec![Inst::StackAddr { dst: p_steal_lp, slot: s_steal, off: 0 }, mk_call(CallTarget::Direct(82), vec![(AbiReg::Gpr(0), Ty::Ptr, p_steal_lp)], vec![])];
            f_steal.blocks[b_lpad_steal.index()].term = Terminator::Unreachable;
            assert!(run_with_attrs(&mut f_steal, None));
            f_steal.verify().expect("valid SSA after alloc_steal_mir 2x->1x elision");
            assert!(f_steal.slots[s_body.index()].dead, "s_body temporary 272B slot must be dead!");
            assert!(!f_steal.blocks[b_w.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { len: 272, .. })), "w_bb must have zero 272B copies left: {:?}", f_steal.blocks[b_w.index()].insts);
            let hot_bb = match f_steal.blocks[b_w.index()].term { Terminator::BrICmp { else_bb,.. } => else_bb, _ => panic!("expected BrICmp") };
            let hot_copies: Vec<_> = f_steal.blocks[hot_bb.index()].insts.iter().filter_map(|i| match *i { Inst::MemCpy { src, len, .. } => Some((src, len)), _ => None, }).collect();
            assert_eq!(hot_copies, vec![(mir_p, 272)], "hot path must copy 272B ONCE directly from mir_p: {:?}", f_steal.blocks[hot_bb.index()].insts);
        }
        let build_resolve_896 = |extra_use_after_w: bool| -> (SsaFn, BlockId, BlockId, BlockId, SlotId) {
            let mut f = SsaFn::new(1, "_w96_resolve_896b".into());
            let [b_init, b_w, b_fast, b_slow, b_slow_post, b_lpad_arg, b_lpad_loc] = new_blocks(&mut f);
            f.blocks[b_slow.index()].is_cold = true;
            f.blocks[b_slow_post.index()].is_cold = true;
            f.blocks[b_lpad_arg.index()].is_cold = true;
            f.blocks[b_lpad_loc.index()].is_cold = true;
            let (s_local, s_arg) = (f.new_slot(896, 8, 0), f.new_slot(896, 8, 896));
            f.slots[s_local.index()].escaped = true;
            f.slots[s_arg.index()].escaped = true;
            let [tcx_p, seed_p, arena_obj, p_loc_0, p_loc_w, p_arg_w, ptr0, end0, next0, p_arg_f, ptr1, next1, p_arg_s, p_arg_lp, p_loc_lp] = new_vals(&mut f, Ty::Ptr);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, tcx_p), (AbiReg::Gpr(1), Ty::Ptr, seed_p)];
            f.blocks[b_init.index()].insts = vec![
                Inst::Param { dst: tcx_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: seed_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::StackAddr { dst: p_loc_0, slot: s_local, off: 0 },
                Inst::MemCpy { dst: p_loc_0, src: seed_p, len: 896 },
                Inst::Store { ty: Ty::Ptr, ptr: tcx_p, off: 0, val: p_loc_0 },
                Inst::Load { dst: arena_obj, ty: Ty::Ptr, ptr: tcx_p, off: 8 },
            ];
            f.blocks[b_init.index()].term = Terminator::Jump(b_w);
            f.blocks[b_w.index()].insts = vec![
                Inst::StackAddr { dst: p_arg_w, slot: s_arg, off: 0 },
                Inst::StackAddr { dst: p_loc_w, slot: s_local, off: 0 },
                Inst::MemCpy { dst: p_arg_w, src: p_loc_w, len: 896 },
                Inst::Load { dst: ptr0, ty: Ty::Ptr, ptr: arena_obj, off: 0x20 },
                Inst::Load { dst: end0, ty: Ty::Ptr, ptr: arena_obj, off: 0x28 },
            ];
            f.blocks[b_w.index()].term = Terminator::BrICmp { ty: Ty::Ptr, op: crate::ir::ICmpOp::Eq, lhs: ptr0, rhs: end0, then_bb: b_slow, else_bb: b_fast };
            f.blocks[b_fast.index()].insts = vec![
                Inst::IntBinImm { dst: next0, ty: Ty::Ptr, op: IntBinOp::Add, lhs: ptr0, imm: 896 },
                Inst::Store { ty: Ty::Ptr, ptr: arena_obj, off: 0x20, val: next0 },
                Inst::StackAddr { dst: p_arg_f, slot: s_arg, off: 0 },
                Inst::MemCpy { dst: ptr0, src: p_arg_f, len: 896 },
            ];
            if extra_use_after_w {
                let leak = f.new_val(Ty::I64);
                f.blocks[b_fast.index()].insts.push(Inst::SlotLoad { dst: leak, ty: Ty::I64, slot: s_local, off: 0 });
                f.blocks[b_fast.index()].insts.push(Inst::Store { ty: Ty::I64, ptr: tcx_p, off: 0, val: leak });
            }
            f.blocks[b_fast.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ptr0)]);
            f.blocks[b_slow.index()].insts = vec![mk_call_lp(CallTarget::Direct(83), vec![(AbiReg::Gpr(0), Ty::Ptr, arena_obj)], vec![], b_lpad_arg, false)];
            f.blocks[b_slow.index()].term = Terminator::Jump(b_slow_post);
            f.blocks[b_slow_post.index()].insts = vec![
                Inst::Load { dst: ptr1, ty: Ty::Ptr, ptr: arena_obj, off: 0x20 },
                Inst::IntBinImm { dst: next1, ty: Ty::Ptr, op: IntBinOp::Add, lhs: ptr1, imm: 896 },
                Inst::Store { ty: Ty::Ptr, ptr: arena_obj, off: 0x20, val: next1 },
                Inst::StackAddr { dst: p_arg_s, slot: s_arg, off: 0 },
                Inst::MemCpy { dst: ptr1, src: p_arg_s, len: 896 },
            ];
            f.blocks[b_slow_post.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ptr1)]);
            f.blocks[b_lpad_arg.index()].insts = vec![Inst::StackAddr { dst: p_arg_lp, slot: s_arg, off: 0 }, mk_call(CallTarget::Direct(84), vec![(AbiReg::Gpr(0), Ty::Ptr, p_arg_lp)], vec![])];
            f.blocks[b_lpad_arg.index()].term = Terminator::Unreachable;
            f.blocks[b_lpad_loc.index()].insts = vec![Inst::StackAddr { dst: p_loc_lp, slot: s_local, off: 0 }, mk_call(CallTarget::Direct(85), vec![(AbiReg::Gpr(0), Ty::Ptr, p_loc_lp)], vec![])];
            f.blocks[b_lpad_loc.index()].term = Terminator::Unreachable;
            (f, b_w, b_fast, b_slow, s_local)
        };
        let (mut f_res, b_w, b_fast, b_slow, _s_local) = build_resolve_896(false);
        assert!(sink_hot_copy_to_cold_branch(&mut f_res, None));
        f_res.verify().expect("valid SSA after SplitBranch 896B sinking");
        assert!(!f_res.blocks[b_w.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { len: 896, .. })), "w_bb must have zero 896B MemCpy after SplitBranch sinking!");
        let slow_copy_pos = f_res.blocks[b_slow.index()].insts.iter().position(|i| matches!(i, Inst::MemCpy { len: 896, .. })).expect("896B MemCpy must be sunk into slow_bb");
        let slow_call_pos = f_res.blocks[b_slow.index()].insts.iter().position(|i| matches!(i, Inst::Call(_))).expect("grow Call in slow_bb");
        assert!(slow_copy_pos < slow_call_pos, "sunk 896B copy must run BEFORE unwinding grow()!");
        assert_eq!(f_res.blocks[b_fast.index()] .insts .iter() .filter(|i| matches!(i, Inst::MemCpy { len: 896, .. })) .count(), 1, "fast_bb must perform exactly one direct 896B copy!");
        let (mut f_neg, b_w_neg, _, _, _) = build_resolve_896(true);
        assert!(!sink_hot_copy_to_cold_branch(&mut f_neg, None), "must NOT treat s_local as moved-out when it is still read on a normal path after w_idx!");
        assert!(f_neg.blocks[b_w_neg.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { len: 896, .. })));
        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::opcodes::*;
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;
            let nf_steal = crate::emit_a64::compile_fn(&f_steal).expect("compile alloc_steal_mir_1x");
            let nf_res = crate::emit_a64::compile_fn(&f_res).expect("compile resolve_896b");
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 90, blocks: 128 }).unwrap();
            for i in 0..86 {
                let fid = m.declare_func();
                let mut fb = FuncBuilder::new(&mut m, fid, 0);
                fb.op(OP_RET, TY_I64, 0, 0, 0, 0);
                fb.finish();
                let nm = match i { 0 => "_w96_alloc_steal_mir_1x".to_string(), 1 => "_w96_resolve_896b".to_string(), _ => format!("_w96_stub_{i}") };
                m.names.push(nm.into());
            }
            m.native_fns = vec![None; 86];
            m.native_fns[0] = Some(nf_steal);
            m.native_fns[1] = Some(nf_res);
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let mut arena_buf1 = [0xAAu8; 512];
            let mut mir_src = [0u8; 272];
            for (i, b) in mir_src.iter_mut().enumerate() { *b = ((i * 19 + 5) & 0xFF) as u8; }
            let mut arena1: [usize; 2] = [arena_buf1.as_mut_ptr() as usize, arena_buf1.as_mut_ptr() as usize + 512];
            let got1 = jit.call_i64(sym_hash("_w96_alloc_steal_mir_1x"), arena1.as_mut_ptr() as i64, mir_src.as_ptr() as i64,).unwrap() as usize;
            assert_eq!(got1, arena_buf1.as_ptr() as usize);
            assert_eq!(arena1[0], arena_buf1.as_ptr() as usize + 280);
            assert_eq!(&arena_buf1[0..8], &[0u8; 8]);
            assert_eq!(&arena_buf1[8..280], &mir_src[..]);
            let mut arena_buf2 = [0x55u8; 1024];
            let mut seed_src = [0u8; 896];
            for (i, b) in seed_src.iter_mut().enumerate() { *b = ((i * 31 + 11) & 0xFF) as u8; }
            let mut arena2: [usize; 8] = [0; 8];
            arena2[4] = arena_buf2.as_mut_ptr() as usize; // off 0x20
            arena2[5] = arena_buf2.as_mut_ptr() as usize + 1024; // off 0x28
            let mut tcx_box: [usize; 2] = [0, arena2.as_mut_ptr() as usize];
            let got2 = jit.call_i64(sym_hash("_w96_resolve_896b"), tcx_box.as_mut_ptr() as i64, seed_src.as_ptr() as i64,).unwrap() as usize;
            assert_eq!(got2, arena_buf2.as_ptr() as usize);
            assert_eq!(arena2[4], arena_buf2.as_ptr() as usize + 896);
            assert_eq!(&arena_buf2[0..896], &seed_src[..]);
        }
    }

    #[test]
    fn wave97_c1_elide_forward_copies_preserves_copy_before_box_drop_free() {
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = concorde_codegen::ir::ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 16, funcs: 2, blocks: 8 }).unwrap();
        m.imports = vec!["_free".into()];
        let mut f_drop = SsaFn::new(0, "box_drop".into());
        let db0 = f_drop.new_block();
        let [dp, dhp] = new_vals(&mut f_drop, Ty::Ptr);
        f_drop.params = vec![(AbiReg::Gpr(0), Ty::Ptr, dp)];
        f_drop.blocks[db0.index()].insts = vec![
            Inst::Param { dst: dp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: dhp, ty: Ty::Ptr, ptr: dp, off: 0 },
            mk_call(CallTarget::Ext(0), vec![(AbiReg::Gpr(0), Ty::Ptr, dhp)], vec![]),
        ];
        f_drop.blocks[db0.index()].term = Terminator::Ret(vec![]);
        let mut f = SsaFn::new(1, "unbox_pat".into());
        let b0 = f.new_block();
        let s_box = f.new_slot(8, 8, 0);
        f.slots[s_box.index()].escaped = true;
        let s_tmp = f.new_slot(72, 8, 8);
        f.slots[s_tmp.index()].escaped = true;
        let [heap_ptr, out_dst, p_box, p_tmp] = new_vals(&mut f, Ty::Ptr);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, heap_ptr), (AbiReg::Gpr(1), Ty::Ptr, out_dst)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: heap_ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: out_dst, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::StackAddr { dst: p_box, slot: s_box, off: 0 },
            Inst::StackAddr { dst: p_tmp, slot: s_tmp, off: 0 },
            Inst::Store { ty: Ty::Ptr, ptr: p_box, off: 0, val: heap_ptr },
            Inst::MemCpy { dst: p_tmp, src: heap_ptr, len: 72 },
            mk_call(CallTarget::Direct(0), vec![(AbiReg::Gpr(0), Ty::Ptr, p_box)], vec![]),
            Inst::MemCpy { dst: out_dst, src: p_tmp, len: 72 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![]);
        f.verify().unwrap();
        let attrs = crate::attrs::analyze(&[Some(f_drop), Some(f.clone())], &m);
        assert!(!attrs[0].writes_g0_g8_only(), "Box::drop must NOT have WRITES_G0_G8_ONLY");
        run_with_attrs(&mut f, Some(&attrs));
        f.verify().unwrap();
        let call_pos = f.blocks[b0.index()].insts.iter().position(|i| matches!(i, Inst::Call(ci) if matches!(ci.target, CallTarget::Direct(0)))).expect("Box::drop call must stay");
        let after_call_reads_heap = f.blocks[b0.index()].insts[call_pos + 1..].iter().any(|i| matches!(i, Inst::MemCpy { src, .. } if *src == heap_ptr));
        assert!(!after_call_reads_heap, "USE-AFTER-FREE: MemCpy from heap_ptr moved past Box::drop! {:?}", f.blocks[b0.index()].insts );
    }

    #[test]
    fn wave98_param_readonly_and_noalias_forward_dse_and_jit() {
        let mut f_ro = SsaFn::new(0, "_w98_ro_fwd".into());
        let b0 = f_ro.new_block();
        let [ro, dst] = new_vals(&mut f_ro, Ty::Ptr);
        let [a, b, sum] = new_vals(&mut f_ro, Ty::I64);
        f_ro.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ro), (AbiReg::Gpr(1), Ty::Ptr, dst)];
        f_ro.param_readonly.insert(ro);
        f_ro.param_noalias.insert(ro);
        f_ro.param_noalias.insert(dst);
        f_ro.blocks[b0.index()].insts = vec![
            Inst::Param { dst: ro, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: dst, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: a, ty: Ty::I64, ptr: ro, off: 0 },
            Inst::Store { ty: Ty::I64, ptr: dst, off: 0, val: a },
            mk_call(CallTarget::Ext(0), vec![(AbiReg::Gpr(0), Ty::Ptr, dst)], vec![]),
            Inst::Load { dst: b, ty: Ty::I64, ptr: ro, off: 0 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: a, rhs: b },
        ];
        f_ro.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        f_ro.verify().unwrap();
        assert!(run(&mut f_ro), "PARAM_READONLY load must forward across Store + Call");
        f_ro.verify().unwrap();
        let n_loads_ro = f_ro.blocks[b0.index()].insts.iter().filter(|i| matches!(i, Inst::Load { .. })).count();
        assert_eq!(n_loads_ro, 1, "expected second PARAM_READONLY Load eliminated, got {:?}", f_ro.blocks[b0.index()].insts);
        let mut f_na = SsaFn::new(0, "_w98_na_dse".into());
        let nb0 = f_na.new_block();
        let [pa, pb] = new_vals(&mut f_na, Ty::Ptr);
        let [c11, c22, c33] = new_vals(&mut f_na, Ty::I64);
        let (q, x) = (f_na.new_val(Ty::Ptr), f_na.new_val(Ty::I64));
        f_na.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pa), (AbiReg::Gpr(1), Ty::Ptr, pb)];
        f_na.param_noalias.insert(pa);
        f_na.param_noalias.insert(pb);
        f_na.blocks[nb0.index()].insts = vec![
            Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c11, ty: Ty::I64, val: 11 },
            Inst::Const { dst: c22, ty: Ty::I64, val: 22 },
            Inst::Const { dst: c33, ty: Ty::I64, val: 33 },
            Inst::Store { ty: Ty::I64, ptr: pa, off: 0, val: c11 },
            Inst::Load { dst: q, ty: Ty::Ptr, ptr: pb, off: 0 },
            Inst::Store { ty: Ty::I64, ptr: q, off: 0, val: c22 },
            Inst::Load { dst: x, ty: Ty::I64, ptr: pa, off: 0 },
            Inst::Store { ty: Ty::I64, ptr: pa, off: 0, val: c33 },
        ];
        f_na.blocks[nb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, x)]);
        f_na.verify().unwrap();
        assert!(run(&mut f_na), "PARAM_NOALIAS forwarding + DSE must fire");
        f_na.verify().unwrap();
        let a_loads = f_na.blocks[nb0.index()].insts.iter().filter(|i| matches!(i, Inst::Load { ptr, .. } if *ptr == pa)).count();
        let a_stores = f_na.blocks[nb0.index()].insts.iter().filter(|i| matches!(i, Inst::Store { ptr, .. } if *ptr == pa)).count();
        assert_eq!(a_loads, 0, "Load(a) must forward to c11 across disjoint Store(q): {:?}", f_na.blocks[nb0.index()].insts);
        assert_eq!(a_stores, 1, "dead Store(a, 11) must be eliminated by DSE: {:?}", f_na.blocks[nb0.index()].insts);
        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::opcodes::{OP_RET, TY_I8};
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;
            let nf = crate::emit_a64::compile_fn(&f_na).expect("compile _w98_na_dse");
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 1, blocks: 4 }).unwrap();
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
            m.names = vec!["_w98_na_dse".into()];
            m.native_fns = vec![Some(nf)];
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let mut va: u64 = 0;
            let mut vc: u64 = 0;
            let mut vb_ptr: *mut u64 = &mut vc as *mut u64;
            let ret = jit.call_i64(sym_hash("_w98_na_dse"), (&mut va as *mut u64) as i64, (&mut vb_ptr as *mut *mut u64) as i64).unwrap();
            assert_eq!(ret, 11, "forwarded return value mismatch");
            assert_eq!(va, 33, "final Store(a, 33) mismatch");
            assert_eq!(vc, 22, "Store(q, 22) mismatch");
        }
    }

    #[test]
    fn wave98_soundness_cell_double_deref_and_self_ref_not_miscompiled() {
        let mut f_cell = SsaFn::new(0, "_w98_cell_neg".into());
        let b0 = f_cell.new_block();
        let [p0, p1] = new_vals(&mut f_cell, Ty::Ptr);
        let [c99, a, b, sum] = new_vals(&mut f_cell, Ty::I64);
        f_cell.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p0), (AbiReg::Gpr(1), Ty::Ptr, p1)];
        f_cell.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p1, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c99, ty: Ty::I64, val: 99 },
            Inst::Load { dst: a, ty: Ty::I64, ptr: p0, off: 0 },
            Inst::Store { ty: Ty::I64, ptr: p1, off: 0, val: c99 },
            Inst::Load { dst: b, ty: Ty::I64, ptr: p0, off: 0 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: a, rhs: b },
        ];
        f_cell.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        run(&mut f_cell);
        let n_loads_cell = f_cell.blocks[b0.index()].insts.iter().filter(|i| matches!(i, Inst::Load { .. })).count();
        assert_eq!(n_loads_cell, 2, "Cell/raw-ptr Load MUST NOT forward across potentially aliasing Store!");
        let mut f_dd = SsaFn::new(0, "_w98_dd_neg".into());
        let db0 = f_dd.new_block();
        let [pro, other, q] = new_vals(&mut f_dd, Ty::Ptr);
        let [c55, l1, l2, res] = new_vals(&mut f_dd, Ty::I64);
        f_dd.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pro), (AbiReg::Gpr(1), Ty::Ptr, other)];
        f_dd.param_readonly.insert(pro);
        f_dd.param_noalias.insert(pro);
        f_dd.blocks[db0.index()].insts = vec![
            Inst::Param { dst: pro, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: other, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c55, ty: Ty::I64, val: 55 },
            Inst::Load { dst: q, ty: Ty::Ptr, ptr: pro, off: 0 },
            Inst::Load { dst: l1, ty: Ty::I64, ptr: q, off: 0 },
            Inst::Store { ty: Ty::I64, ptr: other, off: 0, val: c55 },
            Inst::Load { dst: l2, ty: Ty::I64, ptr: q, off: 0 },
            Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Add, lhs: l1, rhs: l2 },
        ];
        f_dd.blocks[db0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        run(&mut f_dd);
        let n_loads_dd = f_dd.blocks[db0.index()].insts.iter().filter(|i| matches!(i, Inst::Load { .. })).count();
        assert_eq!(n_loads_dd, 3, "double-deref Load(Load(p_ro)) MUST NOT forward across Store(other)!");
        let mut f_sr = SsaFn::new(0, "_w98_selfref_neg".into());
        let sb0 = f_sr.new_block();
        let pna = f_sr.new_val(Ty::Ptr);
        let [c77, v1] = new_vals(&mut f_sr, Ty::I64);
        let self_ptr = f_sr.new_val(Ty::Ptr);
        let [v2, out] = new_vals(&mut f_sr, Ty::I64);
        f_sr.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pna)];
        f_sr.param_noalias.insert(pna);
        f_sr.blocks[sb0.index()].insts = vec![
            Inst::Param { dst: pna, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c77, ty: Ty::I64, val: 77 },
            Inst::Load { dst: v1, ty: Ty::I64, ptr: pna, off: 0 },
            Inst::Load { dst: self_ptr, ty: Ty::Ptr, ptr: pna, off: 8 },
            Inst::Store { ty: Ty::I64, ptr: self_ptr, off: 0, val: c77 },
            Inst::Load { dst: v2, ty: Ty::I64, ptr: pna, off: 0 },
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: v1, rhs: v2 },
        ];
        f_sr.blocks[sb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        run(&mut f_sr);
        let n_loads_sr = f_sr.blocks[sb0.index()].insts.iter().filter(|i| matches!(i, Inst::Load { .. })).count();
        assert_eq!(n_loads_sr, 3, "self-referential Store(Load(p_na, 8)) MUST clobber Load(p_na, 0)!");
        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::opcodes::{OP_RET, TY_I8};
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;
            let nf_dd = crate::emit_a64::compile_fn(&f_dd).expect("compile _w98_dd_neg");
            let nf_sr = crate::emit_a64::compile_fn(&f_sr).expect("compile _w98_selfref_neg");
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 2, blocks: 8 }).unwrap();
            for _ in 0..2 {
                let fid = m.declare_func();
                let mut fb = FuncBuilder::new(&mut m, fid, 0);
                fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
                fb.finish();
            }
            m.names = vec!["_w98_dd_neg".into(), "_w98_selfref_neg".into()];
            m.native_fns = vec![Some(nf_dd), Some(nf_sr)];
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let mut target: u64 = 10;
            let p_target: *mut u64 = &mut target as *mut u64;
            let got_dd = jit.call_i64(sym_hash("_w98_dd_neg"), (&p_target as *const *mut u64) as i64, p_target as i64).unwrap();
            assert_eq!(got_dd, 10 + 55, "double-deref live ARM64 execution MUST observe Store(other, 55)!");
            #[repr(C)]
            struct SelfRef {
                x: u64,
                ptr: *mut u64,
            }
            let mut sr = SelfRef { x: 20, ptr: std::ptr::null_mut() };
            sr.ptr = &mut sr.x as *mut u64;
            let got_sr = jit.call_i64(sym_hash("_w98_selfref_neg"), (&mut sr as *mut SelfRef) as i64, 0).unwrap();
            assert_eq!(got_sr, 20 + 77, "self-referential struct live ARM64 execution MUST observe Store(self.ptr, 77)!");
        }
    }

    #[test]
    fn wave98_optfuzz_dse_and_forward_preserve_volatile_atomic_loadidx_vecload_on_unescaped_slot() {
        let mut f = SsaFn::new(0, "_w98_dse_atomic_local".into());
        let b0 = f.new_block();
        let (s_atom, s_idx, s_vec) = (f.new_slot(8, 8, 0), f.new_slot(16, 8, 8), f.new_slot(16, 16, 24));
        let [c1, c2, c0] = new_vals(&mut f, Ty::I64);
        let [p_atom, p_idx, p_vec] = new_vals(&mut f, Ty::Ptr);
        let [v_atom, v_after_wvol, v_idx] = new_vals(&mut f, Ty::I64);
        let v_vec = f.new_val(Ty::V128);
        let [v_lane, s1, s2, s3] = new_vals(&mut f, Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::Const { dst: c1, ty: Ty::I64, val: 111 },
            Inst::Const { dst: c2, ty: Ty::I64, val: 222 },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::SlotStore { ty: Ty::I64, slot: s_atom, off: 0, val: c1 },
            Inst::StackAddr { dst: p_atom, slot: s_atom, off: 0 },
            Inst::AtomicLoad { dst: v_atom, ty: Ty::I64, ord: crate::ir::AtomicOrd::Acquire, ptr: p_atom },
            Inst::AtomicStore { ty: Ty::I64, ord: crate::ir::AtomicOrd::Release, ptr: p_atom, val: c2 },
            Inst::SlotLoad { dst: v_after_wvol, ty: Ty::I64, slot: s_atom, off: 0 },
            Inst::SlotStore { ty: Ty::I64, slot: s_atom, off: 0, val: c0 },
            Inst::SlotStore { ty: Ty::I64, slot: s_idx, off: 0, val: c1 },
            Inst::StackAddr { dst: p_idx, slot: s_idx, off: 0 },
            Inst::LoadIdx { dst: v_idx, ty: Ty::I64, base: p_idx, idx: c0, scale: 3 },
            Inst::SlotStore { ty: Ty::I64, slot: s_idx, off: 0, val: c2 },
            Inst::SlotStore { ty: Ty::I64, slot: s_vec, off: 0, val: c1 },
            Inst::SlotStore { ty: Ty::I64, slot: s_vec, off: 8, val: c2 },
            Inst::StackAddr { dst: p_vec, slot: s_vec, off: 0 },
            Inst::VecLoad { dst: v_vec, ptr: p_vec, off: 0 },
            Inst::VecExtract { dst: v_lane, dst_ty: Ty::I64, elem: VecElem::I64, vec: v_vec, lane: 0 },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: v_atom, rhs: v_after_wvol },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: v_idx },
            Inst::IntBin { dst: s3, ty: Ty::I64, op: IntBinOp::Add, lhs: s2, rhs: v_lane },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s3)]);
        f.verify().unwrap();
        run(&mut f);
        f.verify().unwrap();
        assert!(f.blocks[b0.index()] .insts .iter() .any(|i| matches!(*i, Inst::SlotStore { slot, off: 0, val, .. } if slot == s_atom && val == c1)), "DSE must NOT delete SlotStore(s_atom, 111) before AtomicLoad: {:?}", f.blocks[b0.index()].insts);
        assert!(f.blocks[b0.index()] .insts .iter() .any(|i| matches!(*i, Inst::SlotStore { slot, off: 0, val, .. } if slot == s_idx && val == c1)), "DSE must NOT delete SlotStore(s_idx, 111) before LoadIdx: {:?}", f.blocks[b0.index()].insts);
        assert!(f.blocks[b0.index()] .insts .iter() .any(|i| matches!(*i, Inst::SlotStore { slot, off: 0, val, .. } if slot == s_vec && val == c1)), "DSE must NOT delete SlotStore(s_vec, 111) before VecLoad: {:?}", f.blocks[b0.index()].insts);
        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::opcodes::{OP_RET, TY_I8};
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;
            let nf = crate::emit_a64::compile_fn(&f).expect("compile _w98_dse_atomic_local");
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 1, blocks: 4 }).unwrap();
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
            m.names = vec!["_w98_dse_atomic_local".into()];
            m.native_fns = vec![Some(nf)];
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let got = jit.call_i64(sym_hash("_w98_dse_atomic_local"), 0, 0).unwrap();
            assert_eq!(got, 111 + 222 + 111 + 111, "live ARM64 execution of volatile/LoadIdx/VecLoad on unescaped slots mismatch!");
        }
    }

    #[test]
    fn wave99_param_word_freeze_forwards_frozen_words_and_clobbers_refcell_words() {
        let mut f = SsaFn::new(0, "_w99_word_freeze".into());
        let b0 = f.new_block();
        let ctx = f.new_val(Ty::Ptr);
        let [s1, l1, a1, s2, l2, a2, t1, t2, t3, t4, t5] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ctx)];
        f.param_word_freeze.push((ctx, 0b101));
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: ctx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: s1, ty: Ty::I64, ptr: ctx, off: 0 },
            Inst::Load { dst: l1, ty: Ty::I64, ptr: ctx, off: 8 },
            Inst::Load { dst: a1, ty: Ty::I64, ptr: ctx, off: 16 },
            mk_call(CallTarget::Ext(0), vec![(AbiReg::Gpr(0), Ty::Ptr, ctx)], vec![]),
            Inst::Load { dst: s2, ty: Ty::I64, ptr: ctx, off: 0 },
            Inst::Load { dst: l2, ty: Ty::I64, ptr: ctx, off: 8 },
            Inst::Load { dst: a2, ty: Ty::I64, ptr: ctx, off: 16 },
            Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: s2 },
            Inst::IntBin { dst: t2, ty: Ty::I64, op: IntBinOp::Add, lhs: l1, rhs: l2 },
            Inst::IntBin { dst: t3, ty: Ty::I64, op: IntBinOp::Add, lhs: a1, rhs: a2 },
            Inst::IntBin { dst: t4, ty: Ty::I64, op: IntBinOp::Add, lhs: t1, rhs: t2 },
            Inst::IntBin { dst: t5, ty: Ty::I64, op: IntBinOp::Add, lhs: t4, rhs: t3 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, t5)]);
        f.verify().unwrap();
        assert!(run(&mut f));
        f.verify().unwrap();
        let loads_at = |off_want: i32| -> usize { f.blocks[b0.index()] .insts .iter() .filter(|i| matches!(i, Inst::Load { off, .. } if *off == off_want)) .count() };
        assert_eq!(loads_at(0), 1, "frozen word 0 (sess) must forward across opaque Call!");
        assert_eq!(loads_at(8), 2, "RefCell word 1 (lock) MUST reload after opaque Call!");
        assert_eq!(loads_at(16), 1, "frozen word 2 (arenas) must forward across opaque Call!");
    }

    #[test]
    fn wave99_inter_call_sret_bounce_elision_and_coalesce_const_stores_live_jit() {
        let mut f = SsaFn::new(0, "_w99_sret_bounce_mut".into());
        let b0 = f.new_block();
        let tmp_s = f.new_slot(64, 8, 0);
        f.slots[tmp_s.index()].escaped = true;
        let (out_mut, x, p_tmp) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::Ptr));
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, out_mut), (AbiReg::Gpr(1), Ty::I64, x)];
        f.param_noalias.insert(out_mut);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: out_mut, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::StackAddr { dst: p_tmp, slot: tmp_s, off: 0 },
            mk_call(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, p_tmp), (AbiReg::Gpr(1), Ty::I64, x)], vec![]),
            Inst::MemCpy { dst: out_mut, src: p_tmp, len: 64 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![]);
        f.verify().unwrap();
        assert!(run(&mut f), "inter-call sret bounce into &mut T must elide");
        f.verify().unwrap();
        assert!(f.slots[tmp_s.index()].dead, "tmp_s must be marked dead");
        assert!(!f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { .. })), "64B MemCpy bounce must vanish: {:?}", f.blocks[b0.index()].insts);
        assert!(f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::Call(ci) if ci.args.first().is_some_and(|&(_, _, v)| v == out_mut))), "Call's sret arg must be rewritten directly to out_mut: {:?}", f.blocks[b0.index()].insts);
        let mut f_sret = SsaFn::new(0, "_w99_sret_bounce_caller".into());
        f_sret.has_sret = true;
        let [sb, scont, slp] = new_blocks(&mut f_sret);
        let stmp = f_sret.new_slot(64, 8, 0);
        f_sret.slots[stmp.index()].escaped = true;
        let (sret, sx, sp_tmp) = (f_sret.new_val(Ty::Ptr), f_sret.new_val(Ty::I64), f_sret.new_val(Ty::Ptr));
        f_sret.params = vec![(AbiReg::Gpr(0), Ty::Ptr, sret), (AbiReg::Gpr(1), Ty::I64, sx)];
        f_sret.blocks[sb.index()].insts = vec![
            Inst::Param { dst: sret, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: sx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::StackAddr { dst: sp_tmp, slot: stmp, off: 0 },
            mk_call_lp(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, sp_tmp), (AbiReg::Gpr(1), Ty::I64, sx)], vec![], slp, false),
        ];
        f_sret.blocks[sb.index()].term = Terminator::Jump(scont);
        f_sret.blocks[scont.index()].insts = vec![Inst::MemCpy { dst: sret, src: sp_tmp, len: 64 }];
        f_sret.blocks[scont.index()].term = Terminator::Ret(vec![]);
        f_sret.blocks[slp.index()].term = Terminator::Ret(vec![]);
        f_sret.verify().unwrap();
        assert!(elide_call_sret_bounce(&mut f_sret, None), "caller sret bounce across unwind Jump must elide");
        f_sret.verify().unwrap();
        assert!(f_sret.slots[stmp.index()].dead, "stmp must be marked dead");
        assert!(f_sret.blocks[scont.index()].insts.is_empty(), "MemCpy in scont must vanish");
        assert!(f_sret.blocks[sb.index()].insts.iter().any(|i| matches!(i, Inst::Call(ci) if ci.args.first().is_some_and(|&(_, _, v)| v == sret))), "Call's sret arg must be rewritten directly to caller's sret!");
        let mut f_unw = SsaFn::new(0, "_w99_sret_unw_neg".into());
        let [ub0, ub_cont, ulp] = new_blocks(&mut f_unw);
        let u_tmp = f_unw.new_slot(64, 8, 0);
        f_unw.slots[u_tmp.index()].escaped = true;
        let [out_mut, up_tmp] = new_vals(&mut f_unw, Ty::Ptr);
        f_unw.params = vec![(AbiReg::Gpr(0), Ty::Ptr, out_mut)];
        f_unw.param_noalias.insert(out_mut);
        f_unw.blocks[ub0.index()].insts = vec![
            Inst::Param { dst: out_mut, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::StackAddr { dst: up_tmp, slot: u_tmp, off: 0 },
            mk_call_lp(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, up_tmp)], vec![], ulp, true),
        ];
        f_unw.blocks[ub0.index()].term = Terminator::Jump(ub_cont);
        f_unw.blocks[ub_cont.index()].insts = vec![Inst::MemCpy { dst: out_mut, src: up_tmp, len: 64 }];
        f_unw.blocks[ub_cont.index()].term = Terminator::Ret(vec![]);
        f_unw.blocks[ulp.index()].term = Terminator::Ret(vec![]);
        f_unw.verify().unwrap();
        run(&mut f_unw);
        f_unw.verify().unwrap();
        assert!(f_unw.blocks[ub_cont.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { .. })), "unwinding Call to non-sret &mut T MUST keep MemCpy!");
        let mut f_st = SsaFn::new(0, "_w99_coalesce_st".into());
        let sb0 = f_st.new_block();
        let p = f_st.new_val(Ty::Ptr);
        let [c1, c2] = new_vals(&mut f_st, Ty::I8);
        let (c34, c5678) = (f_st.new_val(Ty::I16), f_st.new_val(Ty::I32));
        let [g0, g2] = new_vals(&mut f_st, Ty::I8);
        let zero = f_st.new_val(Ty::I64);
        f_st.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p)];
        f_st.blocks[sb0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c1, ty: Ty::I8, val: 0x11 },
            Inst::Const { dst: c2, ty: Ty::I8, val: 0x22 },
            Inst::Const { dst: c34, ty: Ty::I16, val: 0x4433 },
            Inst::Const { dst: c5678, ty: Ty::I32, val: 0x8877_6655 },
            Inst::Store { ty: Ty::I8, ptr: p, off: 0, val: c1 },
            Inst::Store { ty: Ty::I8, ptr: p, off: 1, val: c2 },
            Inst::Store { ty: Ty::I16, ptr: p, off: 2, val: c34 },
            Inst::Store { ty: Ty::I32, ptr: p, off: 4, val: c5678 },
            Inst::Const { dst: g0, ty: Ty::I8, val: 0xAA },
            Inst::Const { dst: g2, ty: Ty::I8, val: 0xBB },
            Inst::Store { ty: Ty::I8, ptr: p, off: 8, val: g0 },
            Inst::Store { ty: Ty::I8, ptr: p, off: 10, val: g2 },
            Inst::Const { dst: zero, ty: Ty::I64, val: 0 },
        ];
        f_st.blocks[sb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, zero)]);
        f_st.verify().unwrap();
        assert!(run(&mut f_st), "adjacent narrow const stores must coalesce");
        f_st.verify().unwrap();
        let n_stores = f_st.blocks[sb0.index()].insts.iter().filter(|i| matches!(i, Inst::Store { .. })).count();
        assert_eq!(n_stores, 3, "expected 1 merged I64 store [0..8) + 2 gapped I8 stores [8],[10]: {:?}", f_st.blocks[sb0.index()].insts);
        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::opcodes::{OP_RET, TY_I8};
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;
            let nf = crate::emit_a64::compile_fn(&f_st).expect("compile _w99_coalesce_st");
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 1, blocks: 4 }).unwrap();
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
            m.names = vec!["_w99_coalesce_st".into()];
            m.native_fns = vec![Some(nf)];
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let mut buf = [0x5Au8; 16];
            jit.call_i64(sym_hash("_w99_coalesce_st"), buf.as_mut_ptr() as i64, 0).unwrap();
            assert_eq!(&buf[0..8], &[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]);
            assert_eq!(buf[8], 0xAA);
            assert_eq!(buf[9], 0x5A, "unwritten gap byte 9 MUST remain untouched!");
            assert_eq!(buf[10], 0xBB);
        }
    }

    #[test]
    fn wave99_sret_bounce_rejects_partial_48b_to_32b_slotcopy() {
        let mut f = SsaFn::new(0, "_w99_sret_partial_48_32".into());
        let b0 = f.new_block();
        let tmp_48 = f.new_slot(48, 8, 0);
        f.slots[tmp_48.index()].escaped = true;
        let dst_32 = f.new_slot(32, 8, 48);
        let p_tmp = f.new_val(Ty::Ptr);
        let [suffix, prefix, sum] = new_vals(&mut f, Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::StackAddr { dst: p_tmp, slot: tmp_48, off: 0 },
            mk_call(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, p_tmp)], vec![]),
            Inst::SlotCopy { dst_slot: dst_32, dst_off: 0, src_slot: tmp_48, src_off: 0, len: 32 },
            Inst::SlotLoad { dst: prefix, ty: Ty::I64, slot: dst_32, off: 0 },
            Inst::SlotLoad { dst: suffix, ty: Ty::I64, slot: tmp_48, off: 32 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: prefix, rhs: suffix },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        f.verify().unwrap();
        assert!(!elide_call_sret_bounce(&mut f, None), "partial 32B copy from 48B sret slot MUST NOT elide!" );
        f.verify().unwrap();
        assert!(f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::Call(ci) if ci.args.first().is_some_and(|&(_, _, v)| v == p_tmp))), "Call must still target tmp_48: {:?}", f.blocks[b0.index()].insts);
    }

    #[test]
    fn wave99_sret_bounce_rejects_slotstore_escaped_ptr_to_closure_env() {
        let mut f = SsaFn::new(0, "_w99_sret_closure_env_escape".into());
        let b0 = f.new_block();
        let tmp_48 = f.new_slot(48, 8, 0);
        f.slots[tmp_48.index()].escaped = true;
        let env_48 = f.new_slot(48, 8, 48);
        f.slots[env_48.index()].escaped = true;
        let dst_48 = f.new_slot(48, 8, 96);
        f.slots[dst_48.index()].escaped = true;
        let [p_tmp1, p_tmp2, p_env, p_dst, p_tmp3] = new_vals(&mut f, Ty::Ptr);
        let out = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::StackAddr { dst: p_tmp1, slot: tmp_48, off: 0 },
            mk_call(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, p_tmp1)], vec![]),
            Inst::StackAddr { dst: p_tmp2, slot: tmp_48, off: 0 },
            Inst::SlotStore { ty: Ty::Ptr, slot: env_48, off: 40, val: p_tmp2 },
            Inst::StackAddr { dst: p_env, slot: env_48, off: 0 },
            mk_call(CallTarget::Direct(2), vec![(AbiReg::Gpr(0), Ty::Ptr, p_env)], vec![]),
            Inst::StackAddr { dst: p_dst, slot: dst_48, off: 0 },
            Inst::StackAddr { dst: p_tmp3, slot: tmp_48, off: 0 },
            Inst::MemCpy { dst: p_dst, src: p_tmp3, len: 48 },
            Inst::SlotLoad { dst: out, ty: Ty::I64, slot: dst_48, off: 0 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        f.verify().unwrap();
        assert!(!elide_call_sret_bounce(&mut f, None), "SlotStore capturing &tmp into closure env_slot MUST block sret bounce elision!" );
        f.verify().unwrap();
        assert!(f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { len: 48, .. })), "48B MemCpy from closure-populated tmp_48 MUST remain!");
    }

    #[test]
    fn wave100_sret_bounce_elides_into_later_escaped_slot_across_unwind() {
        let mut f = SsaFn::new(0, "_w100_sret_later_esc".into());
        let [b0, b_cont, b_lp1, b_lp2, b_done] = new_blocks(&mut f);
        let (s4, s5) = (f.new_slot(104, 8, 0), f.new_slot(104, 8, 104));
        f.slots[s4.index()].escaped = true;
        f.slots[s5.index()].escaped = true;
        let [p4, p5, p5_lp] = new_vals(&mut f, Ty::Ptr);
        f.blocks[b0.index()].insts = vec![Inst::StackAddr { dst: p4, slot: s4, off: 0 }, mk_call_lp(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, p4)], vec![], b_lp1, false)];
        f.blocks[b0.index()].term = Terminator::Jump(b_cont);
        f.blocks[b_cont.index()].insts = vec![
            Inst::SlotCopy { dst_slot: s5, dst_off: 0, src_slot: s4, src_off: 0, len: 104 },
            Inst::StackAddr { dst: p5, slot: s5, off: 0 },
            mk_call_lp(CallTarget::Direct(2), vec![(AbiReg::Gpr(0), Ty::Ptr, p5)], vec![], b_lp2, false),
        ];
        f.blocks[b_cont.index()].term = Terminator::Jump(b_done);
        f.blocks[b_done.index()].term = Terminator::Ret(vec![]);
        f.blocks[b_lp1.index()].term = Terminator::Trap;
        f.blocks[b_lp2.index()].insts = vec![Inst::StackAddr { dst: p5_lp, slot: s5, off: 0 }, mk_call(CallTarget::Direct(3), vec![(AbiReg::Gpr(0), Ty::Ptr, p5_lp)], vec![])];
        f.blocks[b_lp2.index()].term = Terminator::Trap;
        f.verify().unwrap();
        assert!(elide_call_sret_bounce(&mut f, None), "sret bounce into later-escaped s5 must elide!");
        f.verify().unwrap();
        assert!(f.slots[s4.index()].dead, "s4 must be marked dead!");
        assert!(!f.blocks[b_cont.index()].insts.iter().any(|i| matches!(i, Inst::SlotCopy { .. })), "104B SlotCopy must vanish!" );
        let mut f_loop = SsaFn::new(0, "_w100_sret_loop_neg".into());
        let [lb0, lb_hdr, lb_exit] = new_blocks(&mut f_loop);
        let cond = f_loop.new_val(Ty::I8);
        let (ls4, ls5) = (f_loop.new_slot(64, 8, 0), f_loop.new_slot(64, 8, 64));
        f_loop.slots[ls4.index()].escaped = true;
        f_loop.slots[ls5.index()].escaped = true;
        let [lp4, lp5] = new_vals(&mut f_loop, Ty::Ptr);
        f_loop.params = vec![(AbiReg::Gpr(0), Ty::I8, cond)];
        f_loop.blocks[lb0.index()].insts = vec![Inst::Param { dst: cond, ty: Ty::I8, reg: AbiReg::Gpr(0) }];
        f_loop.blocks[lb0.index()].term = Terminator::Jump(lb_hdr);
        f_loop.blocks[lb_hdr.index()].insts = vec![
            Inst::StackAddr { dst: lp4, slot: ls4, off: 0 },
            mk_call(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, lp4)], vec![]),
            Inst::SlotCopy { dst_slot: ls5, dst_off: 0, src_slot: ls4, src_off: 0, len: 64 },
            Inst::StackAddr { dst: lp5, slot: ls5, off: 0 },
            mk_call(CallTarget::Direct(2), vec![(AbiReg::Gpr(0), Ty::Ptr, lp5)], vec![]),
        ];
        f_loop.blocks[lb_hdr.index()].term = Terminator::BrIf { cond, then_bb: lb_hdr, else_bb: lb_exit };
        f_loop.blocks[lb_exit.index()].term = Terminator::Ret(vec![]);
        f_loop.verify().unwrap();
        assert!(!elide_call_sret_bounce(&mut f_loop, None), "escaped dst slot inside a loop MUST NOT elide!" );
    }

    #[test]
    fn wave101_straddle_composed_load_and_ro_derived_ptr_licm_vs_dse_soundness() {
        let mut f = SsaFn::new(0, "_w101_straddle_ok".into());
        let b0 = f.new_block();
        let s0 = f.new_slot(24, 8, 0);
        let [x0, x1, out] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, x0), (AbiReg::Gpr(1), Ty::I64, x1)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 0, val: x0 },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 8, val: x1 },
            Inst::SlotLoad { dst: out, ty: Ty::I64, slot: s0, off: 1 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        f.verify().unwrap();
        assert!(forward_and_rle(&mut f, None));
        f.verify().unwrap();
        assert!(!f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::SlotLoad { .. })), "straddling 8B SlotLoad must be composed into (x0>>8)|(x1<<56): {}", crate::dump::text(&f));
        assert!(f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::LShr, imm: 8, .. } )));
        assert!(f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::Shl, imm: 56, .. } )));
        let mut f_neg = SsaFn::new(0, "_w101_straddle_partial_kill".into());
        let nb0 = f_neg.new_block();
        let ns0 = f_neg.new_slot(24, 8, 0);
        let [nx0, nx1] = new_vals(&mut f_neg, Ty::I64);
        let (nb_val, nout) = (f_neg.new_val(Ty::I8), f_neg.new_val(Ty::I64));
        f_neg.params = vec![(AbiReg::Gpr(0), Ty::I64, nx0), (AbiReg::Gpr(1), Ty::I64, nx1)];
        f_neg.blocks[nb0.index()].insts = vec![
            Inst::Param { dst: nx0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: nx1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::SlotStore { ty: Ty::I64, slot: ns0, off: 0, val: nx0 },
            Inst::SlotStore { ty: Ty::I64, slot: ns0, off: 8, val: nx1 },
            Inst::Const { dst: nb_val, ty: Ty::I8, val: 0x55 },
            Inst::SlotStore { ty: Ty::I8, slot: ns0, off: 3, val: nb_val },
            Inst::SlotLoad { dst: nout, ty: Ty::I64, slot: ns0, off: 1 },
        ];
        f_neg.blocks[nb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, nout)]);
        f_neg.verify().unwrap();
        forward_and_rle(&mut f_neg, None);
        f_neg.verify().unwrap();
        assert!(f_neg.blocks[nb0.index()].insts.iter().any(|i| matches!(i, Inst::SlotLoad { .. })), "intervening partial store at off 3 MUST block straddle composition!");
        let mut f_ro = SsaFn::new(0, "_w101_ro_derived_ptr".into());
        let [rb0, rb_loop, rb_exit] = new_blocks(&mut f_ro);
        let rs = f_ro.new_slot(64, 8, 0);
        f_ro.slots[rs.index()].escaped = true;
        let is_inl = f_ro.new_val(Ty::I8);
        let [heap_p, end_p, sp0, sel_p, cur_p, nxt_p] = new_vals(&mut f_ro, Ty::Ptr);
        let [ld_v, acc, acc2, z] = new_vals(&mut f_ro, Ty::I64);
        f_ro.params = vec![(AbiReg::Gpr(0), Ty::I8, is_inl), (AbiReg::Gpr(1), Ty::Ptr, heap_p), (AbiReg::Gpr(2), Ty::Ptr, end_p)];
        f_ro.blocks[rb0.index()].insts = vec![
            Inst::Param { dst: is_inl, ty: Ty::I8, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: heap_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: end_p, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            Inst::StackAddr { dst: sp0, slot: rs, off: 0 },
            Inst::Select { dst: sel_p, ty: Ty::Ptr, cond: is_inl, tval: sp0, fval: heap_p },
        ];
        f_ro.blocks[rb0.index()].term = Terminator::Jump(rb_loop);
        f_ro.blocks[rb_loop.index()].phis = vec![Phi { dst: cur_p, ty: Ty::Ptr, args: vec![(rb0, sel_p), (rb_loop, nxt_p)] }, Phi { dst: acc, ty: Ty::I64, args: vec![(rb0, z), (rb_loop, acc2)] }];
        f_ro.blocks[rb_loop.index()].insts = vec![
            Inst::Load { dst: ld_v, ty: Ty::I64, ptr: cur_p, off: 0 },
            Inst::IntBin { dst: acc2, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: ld_v },
            Inst::IntBinImm { dst: nxt_p, ty: Ty::Ptr, op: IntBinOp::Add, lhs: cur_p, imm: 8 },
        ];
        f_ro.blocks[rb_loop.index()].term = Terminator::BrICmp { ty: Ty::Ptr, op: crate::ir::ICmpOp::Ne, lhs: nxt_p, rhs: end_p, then_bb: rb_loop, else_bb: rb_exit };
        f_ro.blocks[rb_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc2)]);
        f_ro.verify().unwrap();
        let ptrs_ro = PtrTable::build(&f_ro);
        let min_cap_ro = compute_slot_min_cap_off(&f_ro, &ptrs_ro, None);
        assert_eq!(min_cap_ro[rs.index()], u32::MAX, "read-only Select/Phi ptr must NOT poison write-aliasing min_cap!");
        let uncap_dse = compute_uncaptured_slots(&f_ro, &ptrs_ro, None);
        assert!(!uncap_dse[rs.index()], "DSE MUST still treat Select/Phi-read slot as captured!");
        f_ro.blocks[rb_loop.index()].insts.push(Inst::Store { ty: Ty::I64, ptr: cur_p, off: 0, val: acc2 });
        f_ro.verify().unwrap();
        let ptrs_rw = PtrTable::build(&f_ro);
        let min_cap_rw = compute_slot_min_cap_off(&f_ro, &ptrs_rw, None);
        assert_eq!(min_cap_rw[rs.index()], 0, "Store through Select/Phi derived ptr MUST poison min_cap to 0!");
    }

    #[test]
    fn wave104_noalias_unescaped_slot_i8_and_writes_g0_g8_only_param_forwarding() {
        let mut f = SsaFn::new(1, "_w104_noalias_unescaped_slot".into());
        let b0 = f.new_block();
        let s_loc = f.new_slot(8, 8, 0);
        let [p_self, p_out] = new_vals(&mut f, Ty::Ptr);
        let flag = f.new_val(Ty::I8);
        let [tcx1, tcx2, span, res] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_self), (AbiReg::Gpr(1), Ty::Ptr, p_out)];
        f.param_noalias.insert(p_self);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_self, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_out, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: flag, ty: Ty::I8, ptr: p_self, off: 4 },
            Inst::Store { ty: Ty::I8, ptr: p_out, off: 0, val: flag },
            Inst::Load { dst: tcx1, ty: Ty::I64, ptr: p_self, off: 208 },
            Inst::SlotStore { ty: Ty::I64, slot: s_loc, off: 0, val: tcx1 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0), // opaque Span::with_parent(0)
                args: vec![],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, span)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Load { dst: tcx2, ty: Ty::I64, ptr: p_self, off: 208 },
            Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Add, lhs: tcx2, rhs: span },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        f.verify().unwrap();
        assert!(run(&mut f));
        f.verify().unwrap();
        let n_tcx_loads = f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Load { off: 208, .. })).count();
        assert_eq!(n_tcx_loads, 1, "Load(self, 208) must forward across opaque call: {:?}", f.blocks[0].insts);
        let mut wr_a = FnAttrs::from_bits(FnAttrs::WRITES_G0_G8_ONLY | FnAttrs::NO_UNWIND);
        wr_a.no_capture = FnAttrs::ALL_NC_MASK;
        wr_a.arg_write_bounds = 2; // code 2 -> (2-1)*8 = 8B write bound on Gpr(0)
        let attrs = vec![wr_a];
        let mut f2 = SsaFn::new(1, "_w104_g0_param_forward".into());
        let d0 = f2.new_block();
        let [s, o, hp] = new_vals(&mut f2, Ty::Ptr);
        let [a1, a2, b1, b2, h1, h2, t1, t2] = new_vals(&mut f2, Ty::I64);
        f2.params = vec![(AbiReg::Gpr(0), Ty::Ptr, s), (AbiReg::Gpr(1), Ty::Ptr, o)];
        f2.param_noalias.insert(s);
        f2.param_noalias.insert(o);
        f2.blocks[d0.index()].insts = vec![
            Inst::Param { dst: s, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: o, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: hp, ty: Ty::Ptr, ptr: o, off: 0 },
            Inst::Load { dst: a1, ty: Ty::I64, ptr: s, off: 208 },
            Inst::Load { dst: b1, ty: Ty::I64, ptr: s, off: 0 },
            Inst::Load { dst: h1, ty: Ty::I64, ptr: hp, off: 0 },
            mk_call(CallTarget::Direct(0), vec![(AbiReg::Gpr(0), Ty::Ptr, s)], vec![]),
            Inst::Load { dst: a2, ty: Ty::I64, ptr: s, off: 208 },
            Inst::Load { dst: b2, ty: Ty::I64, ptr: s, off: 0 },
            Inst::Load { dst: h2, ty: Ty::I64, ptr: hp, off: 0 },
            Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: a2, rhs: b2 },
            Inst::IntBin { dst: t2, ty: Ty::I64, op: IntBinOp::Add, lhs: t1, rhs: h2 },
        ];
        f2.blocks[d0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, t2)]);
        f2.verify().unwrap();
        assert!(run_with_attrs(&mut f2, Some(&attrs)));
        f2.verify().unwrap();
        let n_208 = f2.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Load { off: 208, .. })).count();
        let n_0s = f2.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Load { off: 0, ptr, .. } if *ptr == s)).count();
        let n_hp = f2.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Load { ptr, .. } if *ptr == hp)).count();
        assert_eq!(n_208, 1, "disjoint Load(s, 208) must CSE across WRITES_G0_G8_ONLY: {:?}", f2.blocks[0].insts);
        assert_eq!(n_hp, 1, "disjoint Load(hp, 0) must CSE across WRITES_G0_G8_ONLY: {:?}", f2.blocks[0].insts);
        assert_eq!(n_0s, 2, "overlapping Load(s, 0) MUST NOT CSE across WRITES_G0_G8_ONLY: {:?}", f2.blocks[0].insts);
    }

    #[test]
    fn wave112_vecload_vecstore_forwarding_cse_redundant_store_and_partial_clobber_soundness() {
        let mut f = SsaFn::new(0, "_w112_vec_fwd".into());
        let b0 = f.new_block();
        let [p, q] = new_vals(&mut f, Ty::Ptr);
        let [v0, v1, v2, v3] = new_vals(&mut f, Ty::V128);
        let c7 = f.new_val(Ty::I64);
        let [xr, xr2] = new_vals(&mut f, Ty::V128);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::Ptr, q)];
        f.param_noalias.insert(p);
        f.param_noalias.insert(q);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: q, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::VecLoad { dst: v0, ptr: q, off: 0 },
            Inst::VecStore { ptr: p, off: 0, val: v0 },
            Inst::VecLoad { dst: v1, ptr: p, off: 0 }, // must forward `v0`!
            Inst::VecStore { ptr: p, off: 0, val: v1 }, // redundant store of `v0` -> must delete!
            Inst::Const { dst: c7, ty: Ty::I64, val: 7 },
            Inst::Store { ty: Ty::I64, ptr: p, off: 8, val: c7 }, // overlaps `[p, 0..16)` -> kills `v0`!
            Inst::VecLoad { dst: v2, ptr: p, off: 0 }, // MUST stay live!
            Inst::VecLoad { dst: v3, ptr: p, off: 0 }, // must CSE with `v2`!
            Inst::VecBin { dst: xr, elem: VecElem::I64, op: crate::ir::VecBinOp::Xor, lhs: v1, rhs: v2 },
            Inst::VecBin { dst: xr2, elem: VecElem::I64, op: crate::ir::VecBinOp::Xor, lhs: xr, rhs: v3 },
            Inst::VecStore { ptr: q, off: 0, val: xr2 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![]);
        f.verify().unwrap();
        assert!(run(&mut f));
        f.verify().unwrap();
        let n_vload_p = f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::VecLoad { ptr, .. } if *ptr == p)).count();
        let n_vstore_p = f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::VecStore { ptr, .. } if *ptr == p)).count();
        assert_eq!(n_vload_p, 1, "only the post-scalar-clobber VecLoad(p, 0) may remain:\n{}", crate::dump::text(&f));
        assert_eq!(n_vstore_p, 1, "redundant VecStore(p, 0, v0) must be deleted:\n{}", crate::dump::text(&f));
    }

    #[test]
    fn wave116_fresh_alloc_noalias_readonly_call_and_unescaped_slot_idx_preserve() {
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = concorde_codegen::ir::ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 16, funcs: 5, blocks: 8 }).unwrap();
        m.n_funcs = 5;
        m.imports = vec![
            "_concorde_slab_alloc".into(), // Ext(0): pure fresh alloc
            "_realloc".into(),             // Ext(1): NOT RET_FRESH (may return old_ptr!)
            "_opaque_side_effect".into(),  // Ext(2): opaque call
        ];
        let mut f_alloc = SsaFn::new(0, "w116_alloc".into());
        let a0 = f_alloc.new_block();
        let (asz, ap) = (f_alloc.new_val(Ty::I64), f_alloc.new_val(Ty::Ptr));
        f_alloc.params = vec![(AbiReg::Gpr(0), Ty::I64, asz)];
        f_alloc.blocks[a0.index()].insts = vec![
            Inst::Param { dst: asz, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            mk_call(CallTarget::Ext(0), vec![(AbiReg::Gpr(0), Ty::I64, asz)], vec![(AbiReg::Gpr(0), Ty::Ptr, ap)]),
        ];
        f_alloc.blocks[a0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ap)]);
        let mut f_realloc = SsaFn::new(1, "w116_realloc".into());
        let r0 = f_realloc.new_block();
        let (rp0, rsz, rp1) = (f_realloc.new_val(Ty::Ptr), f_realloc.new_val(Ty::I64), f_realloc.new_val(Ty::Ptr));
        f_realloc.params = vec![(AbiReg::Gpr(0), Ty::Ptr, rp0), (AbiReg::Gpr(1), Ty::I64, rsz)];
        f_realloc.blocks[r0.index()].insts = vec![
            Inst::Param { dst: rp0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: rsz, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            mk_call(CallTarget::Ext(1), vec![(AbiReg::Gpr(0), Ty::Ptr, rp0), (AbiReg::Gpr(1), Ty::I64, rsz)], vec![(AbiReg::Gpr(0), Ty::Ptr, rp1)]),
        ];
        f_realloc.blocks[r0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, rp1)]);
        let mut f_esc = SsaFn::new(2, "w116_alloc_esc".into());
        let e0 = f_esc.new_block();
        let esz = f_esc.new_val(Ty::I64);
        let [ep, eg] = new_vals(&mut f_esc, Ty::Ptr);
        f_esc.params = vec![(AbiReg::Gpr(0), Ty::I64, esz)];
        f_esc.blocks[e0.index()].insts = vec![
            Inst::Param { dst: esz, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            mk_call(CallTarget::Ext(0), vec![(AbiReg::Gpr(0), Ty::I64, esz)], vec![(AbiReg::Gpr(0), Ty::Ptr, ep)]),
            Inst::GlobalAddr { dst: eg, kind: GlobalKind::Data(0) },
            Inst::Store { ty: Ty::Ptr, ptr: eg, off: 0, val: ep },
        ];
        f_esc.blocks[e0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ep)]);
        let mut f_op = SsaFn::new(3, "w116_opaque".into());
        let o0 = f_op.new_block();
        let op0 = f_op.new_val(Ty::Ptr);
        f_op.params = vec![(AbiReg::Gpr(0), Ty::Ptr, op0)];
        f_op.blocks[o0.index()].insts = vec![Inst::Param { dst: op0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) }, mk_call(CallTarget::Ext(2), vec![(AbiReg::Gpr(0), Ty::Ptr, op0)], vec![])];
        f_op.blocks[o0.index()].term = Terminator::Ret(vec![]);
        let mut f_use = SsaFn::new(4, "w116_caller".into());
        let u0 = f_use.new_block();
        let arr_slot = f_use.new_slot(32, 8, 0);
        let param = f_use.new_val(Ty::Ptr);
        let [idx, c16, c42, c77, c99] = new_vals(&mut f_use, Ty::I64);
        let [fp, sp] = new_vals(&mut f_use, Ty::Ptr);
        let [ld_p, ld_s1, ld_s2, s1, s2] = new_vals(&mut f_use, Ty::I64);
        f_use.params = vec![(AbiReg::Gpr(0), Ty::Ptr, param), (AbiReg::Gpr(1), Ty::I64, idx)];
        f_use.blocks[u0.index()].insts = vec![
            Inst::Param { dst: param, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c16, ty: Ty::I64, val: 16 },
            Inst::Const { dst: c42, ty: Ty::I64, val: 42 },
            Inst::Const { dst: c77, ty: Ty::I64, val: 77 },
            Inst::Const { dst: c99, ty: Ty::I64, val: 99 },
            mk_call(CallTarget::Direct(0), vec![(AbiReg::Gpr(0), Ty::I64, c16)], vec![(AbiReg::Gpr(0), Ty::Ptr, fp)]),
            Inst::StackAddr { dst: sp, slot: arr_slot, off: 0 },
            Inst::SlotStore { ty: Ty::I64, slot: arr_slot, off: 0, val: c99 },
            Inst::LoadIdx { dst: ld_s1, ty: Ty::I64, base: sp, idx, scale: 3 },
            Inst::Store { ty: Ty::I64, ptr: fp, off: 0, val: c42 },
            Inst::Store { ty: Ty::I64, ptr: param, off: 0, val: c99 },
            mk_call(CallTarget::Direct(3), vec![(AbiReg::Gpr(0), Ty::Ptr, param)], vec![]),
            Inst::Load { dst: ld_p, ty: Ty::I64, ptr: fp, off: 0 },
            Inst::Store { ty: Ty::I64, ptr: fp, off: 0, val: c77 },
            Inst::LoadIdx { dst: ld_s2, ty: Ty::I64, base: sp, idx, scale: 3 },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: ld_p, rhs: ld_s1 },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: ld_s2 },
        ];
        f_use.blocks[u0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s2)]);
        f_use.verify().unwrap();
        let mut fns = vec![Some(f_alloc), Some(f_realloc), Some(f_esc), Some(f_op), Some(f_use)];
        let attrs = crate::attrs::analyze(&fns, &m);
        assert!(attrs[0].returns_fresh_alloc(), "pure slab_alloc wrapper must get RET_FRESH");
        assert!(!attrs[1].returns_fresh_alloc(), "realloc wrapper must NEVER get RET_FRESH");
        assert!(!attrs[2].returns_fresh_alloc(), "escaping alloc wrapper must NEVER get RET_FRESH");
        let caller = fns[4].as_mut().unwrap();
        assert!(run_with_attrs(caller, Some(&attrs)));
        caller.verify().unwrap();
        assert!(!caller.blocks[0].insts.iter().any(|i| matches!(i, Inst::Load { ptr, .. } if *ptr == fp)), "Load(fresh_alloc, 0) must forward 42 across unrelated param store & opaque call:\n{}", crate::dump::text(caller));
        let n_fp_stores = caller.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Store { ptr, .. } if *ptr == fp)).count();
        assert_eq!(n_fp_stores, 1, "dead pre-call Store(fresh_alloc, 0, 42) must be eliminated by DSE across opaque call:\n{}", crate::dump::text(caller));
        let n_s_loadidx = caller.blocks[0].insts.iter().filter(|i| matches!(i, Inst::LoadIdx { base, .. } if *base == sp)).count();
        assert_eq!(n_s_loadidx, 1, "second LoadIdx on unescaped stack slot must CSE across opaque call:\n{}", crate::dump::text(caller) );
    }

    /// Wave 119 (#B): Transitive multi-hop `MemCpy` + `SlotCopy` store-to-load forwarding (surviving
    /// intermediate-slot overwrite!) AND composed (`2×I32 -> I64`) forwarding across `SlotCopy`,
    /// verified live on Apple Silicon `MAP_JIT`!
    #[test]
    fn wave119_transitive_memcpy_slotcopy_store_to_load_forwarding_live_jit() {
        let mut f = SsaFn::new(0, "_w119_copy_fwd".into());
        let bb = f.new_block();
        let src_p = f.new_val(Ty::Ptr);
        let [lo, hi] = new_vals(&mut f, Ty::I32);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, src_p), (AbiReg::Gpr(1), Ty::I32, lo), (AbiReg::Gpr(2), Ty::I32, hi)];
        let (s0, s1, s2) = (f.new_slot(16, 8, 0), f.new_slot(16, 8, 16), f.new_slot(8, 8, 32));
        let s3 = f.new_slot(8, 8, 40);
        let p_s0 = f.new_val(Ty::Ptr);
        let [k999, v_src8, v_s1_8, v_s3_0, sum1, sum2] = new_vals(&mut f, Ty::I64);
        f.blocks[bb.index()].insts = vec![
            Inst::Param { dst: src_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: lo, ty: Ty::I32, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: hi, ty: Ty::I32, reg: AbiReg::Gpr(2) },
            Inst::StackAddr { dst: p_s0, slot: s0, off: 0 },
            Inst::MemCpy { dst: p_s0, src: src_p, len: 16 },
            Inst::SlotCopy { dst_slot: s1, dst_off: 0, src_slot: s0, src_off: 0, len: 16 },
            Inst::Const { dst: k999, ty: Ty::I64, val: 999 },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 0, val: k999 },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 8, val: k999 },
            Inst::Load { dst: v_src8, ty: Ty::I64, ptr: src_p, off: 8 },
            Inst::SlotLoad { dst: v_s1_8, ty: Ty::I64, slot: s1, off: 8 },
            Inst::SlotStore { ty: Ty::I32, slot: s2, off: 0, val: lo },
            Inst::SlotStore { ty: Ty::I32, slot: s2, off: 4, val: hi },
            Inst::SlotCopy { dst_slot: s3, dst_off: 0, src_slot: s2, src_off: 0, len: 8 },
            Inst::SlotLoad { dst: v_s3_0, ty: Ty::I64, slot: s3, off: 0 },
            Inst::IntBin { dst: sum1, ty: Ty::I64, op: IntBinOp::Add, lhs: v_src8, rhs: v_s1_8 },
            Inst::IntBin { dst: sum2, ty: Ty::I64, op: IntBinOp::Add, lhs: sum1, rhs: v_s3_0 },
        ];
        f.blocks[bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum2)]);
        f.verify().unwrap();
        assert!(run(&mut f));
        f.verify().unwrap();
        let has_slot_loads = f.blocks[0].insts.iter().any(|i| matches!(i, Inst::SlotLoad { .. }));
        assert!(!has_slot_loads, "both SlotLoad(s1, 8) and composed SlotLoad(s3, 0) must forward across MemCpy/SlotCopy:\n{}", crate::dump::text(&f));
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let jit = jit_load_natives(vec![("_w119_copy_fwd", crate::emit_a64::compile_fn(&f).expect("compile _w119_copy_fwd"))]);
            let f_jit: extern "C" fn(*const [u64; 2], u32, u32) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w119_copy_fwd")).unwrap() as usize) };
            let src = [0x1234_5678u64, 0x0000_0010_0000_0020u64];
            let expected = src[1].wrapping_mul(2).wrapping_add((0xCAFE_BABEu64 << 32) | 0xDEAD_BEEFu64);
            assert_eq!(f_jit(&src, 0xDEAD_BEEF, 0xCAFE_BABE), expected);
        }
    }

    /// Wave 121 (`#2907` §2): Verifies redundant load elimination across:
    /// 1) writing direct calls whose parameter slot is proven `arg_readonly` (`foo(out, &p_noalias)`),
    /// 2) `StoreIdx` to a disjoint `noalias` slice preserving unescaped `RET_FRESH` loads & copy pairs,
    /// 3) `AtomicLoad` preserving thread-private unescaped `RET_FRESH` allocations (`kill_sync_non_uncap`),
    /// PLUS negative soundness guard when the call mutates `p_noalias` (not `arg_readonly`).
    #[test]
    fn wave121_non_aliasing_storeidx_arg_readonly_call_and_fresh_alloc_sync() {
        use crate::ir::AtomicOrd;
        let mut f_ro_call = SsaFn::new(0, "write_out_read_in".into());
        let b0 = f_ro_call.new_block();
        let [o0, i0] = new_vals(&mut f_ro_call, Ty::Ptr);
        let ld0 = f_ro_call.new_val(Ty::I64);
        f_ro_call.params = vec![(AbiReg::Gpr(0), Ty::Ptr, o0), (AbiReg::Gpr(1), Ty::Ptr, i0)];
        f_ro_call.blocks[b0.index()].insts = vec![
            Inst::Param { dst: o0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: i0, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: ld0, ty: Ty::I64, ptr: i0, off: 0 },
            Inst::Store { ty: Ty::I64, ptr: o0, off: 0, val: ld0 },
        ];
        f_ro_call.blocks[b0.index()].term = Terminator::Ret(vec![]);
        let mut f_alloc = SsaFn::new(1, "my_alloc".into());
        let b1 = f_alloc.new_block();
        let (sz, ptr) = (f_alloc.new_val(Ty::I64), f_alloc.new_val(Ty::Ptr));
        f_alloc.params = vec![(AbiReg::Gpr(0), Ty::I64, sz)];
        f_alloc.blocks[b1.index()].insts = vec![
            Inst::Param { dst: sz, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            mk_call(CallTarget::Ext(0), vec![(AbiReg::Gpr(0), Ty::I64, sz)], vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)]),
        ];
        f_alloc.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)]);
        let mut f_mut = SsaFn::new(2, "mutate_both".into());
        let b2 = f_mut.new_block();
        let [m0, m1] = new_vals(&mut f_mut, Ty::Ptr);
        let k1 = f_mut.new_val(Ty::I64);
        f_mut.params = vec![(AbiReg::Gpr(0), Ty::Ptr, m0), (AbiReg::Gpr(1), Ty::Ptr, m1)];
        f_mut.blocks[b2.index()].insts = vec![
            Inst::Param { dst: m0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: m1, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: k1, ty: Ty::I64, val: 1 },
            Inst::Store { ty: Ty::I64, ptr: m0, off: 0, val: k1 },
            Inst::Store { ty: Ty::I64, ptr: m1, off: 0, val: k1 },
        ];
        f_mut.blocks[b2.index()].term = Terminator::Ret(vec![]);
        let mut f = SsaFn::new(3, "caller_w121".into());
        let bb = f.new_block();
        let [p_in, p_out] = new_vals(&mut f, Ty::Ptr);
        let (idx, atom_p) = (f.new_val(Ty::I64), f.new_val(Ty::Ptr));
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_in), (AbiReg::Gpr(1), Ty::Ptr, p_out), (AbiReg::Gpr(2), Ty::I64, idx), (AbiReg::Gpr(3), Ty::Ptr, atom_p)];
        f.param_noalias.insert(p_in);
        f.param_noalias.insert(p_out);
        let [k16, k77] = new_vals(&mut f, Ty::I64);
        let fp = f.new_val(Ty::Ptr);
        let [v_in1, v_in2, v_fp1, v_at, v_fp2, v_in3, sum1, sum2, sum3, sum4] = new_vals(&mut f, Ty::I64);
        f.blocks[bb.index()].insts = vec![
            Inst::Param { dst: p_in, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_out, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: atom_p, ty: Ty::Ptr, reg: AbiReg::Gpr(3) },
            Inst::Const { dst: k16, ty: Ty::I64, val: 16 },
            Inst::Const { dst: k77, ty: Ty::I64, val: 77 },
            mk_call(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::I64, k16)], vec![(AbiReg::Gpr(0), Ty::Ptr, fp)]),
            Inst::Store { ty: Ty::I64, ptr: fp, off: 0, val: k77 },
            Inst::Load { dst: v_in1, ty: Ty::I64, ptr: p_in, off: 0 },
            mk_call(CallTarget::Direct(0), vec![(AbiReg::Gpr(0), Ty::Ptr, p_out), (AbiReg::Gpr(1), Ty::Ptr, p_in)], vec![]),
            Inst::Load { dst: v_in2, ty: Ty::I64, ptr: p_in, off: 0 },
            Inst::StoreIdx { ty: Ty::I64, base: p_out, idx, scale: 3, val: v_in2 },
            Inst::Load { dst: v_fp1, ty: Ty::I64, ptr: fp, off: 0 },
            Inst::AtomicLoad { dst: v_at, ty: Ty::I64, ptr: atom_p, ord: AtomicOrd::Acquire },
            Inst::Load { dst: v_fp2, ty: Ty::I64, ptr: fp, off: 0 },
            mk_call(CallTarget::Direct(2), vec![(AbiReg::Gpr(0), Ty::Ptr, p_out), (AbiReg::Gpr(1), Ty::Ptr, p_in)], vec![]),
            Inst::Load { dst: v_in3, ty: Ty::I64, ptr: p_in, off: 0 },
            Inst::IntBin { dst: sum1, ty: Ty::I64, op: IntBinOp::Add, lhs: v_in2, rhs: v_fp1 },
            Inst::IntBin { dst: sum2, ty: Ty::I64, op: IntBinOp::Add, lhs: sum1, rhs: v_at },
            Inst::IntBin { dst: sum3, ty: Ty::I64, op: IntBinOp::Add, lhs: sum2, rhs: v_fp2 },
            Inst::IntBin { dst: sum4, ty: Ty::I64, op: IntBinOp::Add, lhs: sum3, rhs: v_in3 },
        ];
        f.blocks[bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum4)]);
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = concorde_codegen::ir::ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 8, funcs: 4, blocks: 8 }).unwrap();
        m.n_funcs = 4;
        m.imports = vec!["_malloc".into()];
        let mut fns = vec![Some(f_ro_call), Some(f_alloc), Some(f_mut), Some(f)];
        let (attrs, _, _) = crate::attrs::analyze_and_prune_tracking_opts(&mut fns, &m, true);
        assert!(attrs[0].arg_readonly(1), "write_out_read_in Gpr(1) must be arg_readonly");
        assert!(attrs[1].returns_fresh_alloc(), "my_alloc must be RET_FRESH");
        assert!(!attrs[2].arg_readonly(1), "mutate_both Gpr(1) must NOT be arg_readonly");
        let caller = fns[3].as_mut().unwrap();
        assert!(run_with_attrs(caller, Some(&attrs)));
        caller.verify().unwrap();
        let fp_loads = caller.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Load { ptr, .. } if *ptr == fp)).count();
        assert_eq!(fp_loads, 0, "both Load(fp, 0) after StoreIdx(p_out) and AtomicLoad must forward to k77:\n{}", crate::dump::text(caller) );
        let p_in_loads = caller.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Load { ptr, .. } if *ptr == p_in)).count();
        assert_eq!(p_in_loads, 2, "v_in2 after arg_readonly call must fold to v_in1, while v_in3 after mutate_both must stay (2 loads total):\n{}", crate::dump::text(caller));
    }

    /// Wave 124 (`#3036` §1): `PtrTable::noalias_param_root` Load-CSE across `arg_readonly` & `READ_ONLY` calls
    /// on dynamic-index `PtrIdx(p_noalias, idx, scale)` element pointers (`let elem = &slice[i]`), PLUS negative
    /// soundness guard when a subsequent call mutates `elem`!
    #[test]
    fn wave124_ptridx_noalias_root_load_cse_across_arg_readonly_and_readonly_calls() {
        let mut f_arg_ro = SsaFn::new(0, "log_and_write".into());
        {
            let b0 = f_arg_ro.new_block();
            let [p_out, p_el, g_p] = new_vals(&mut f_arg_ro, Ty::Ptr);
            let v = f_arg_ro.new_val(Ty::I64);
            f_arg_ro.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_out), (AbiReg::Gpr(1), Ty::Ptr, p_el)];
            f_arg_ro.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p_out, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: p_el, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Load { dst: v, ty: Ty::I64, ptr: p_el, off: 0 },
                Inst::Store { ty: Ty::I64, ptr: p_out, off: 0, val: v },
                Inst::GlobalAddr { dst: g_p, kind: GlobalKind::Data(0) },
                Inst::Store { ty: Ty::I64, ptr: g_p, off: 0, val: v },
            ];
            f_arg_ro.blocks[b0.index()].term = Terminator::Ret(vec![]);
        }
        let mut f_mut = SsaFn::new(1, "mutate_elem".into());
        {
            let b0 = f_mut.new_block();
            let (p_el, k1) = (f_mut.new_val(Ty::Ptr), f_mut.new_val(Ty::I64));
            f_mut.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_el)];
            f_mut.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p_el, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: k1, ty: Ty::I64, val: 1 },
                Inst::Store { ty: Ty::I64, ptr: p_el, off: 0, val: k1 },
            ];
            f_mut.blocks[b0.index()].term = Terminator::Ret(vec![]);
        }
        let mut f = SsaFn::new(2, "caller_ptridx_cse".into());
        let b0 = f.new_block();
        let (p_slice, idx) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64));
        let [p_out, elem] = new_vals(&mut f, Ty::Ptr);
        let [v1, v2, v3, s1, s2] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_slice), (AbiReg::Gpr(1), Ty::I64, idx), (AbiReg::Gpr(2), Ty::Ptr, p_out)];
        f.param_noalias.insert(p_slice);
        f.param_noalias.insert(p_out);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_slice, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p_out, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::PtrIdx { dst: elem, base: p_slice, idx, scale: 3 },
            Inst::Load { dst: v1, ty: Ty::I64, ptr: elem, off: 0 },
            mk_call(CallTarget::Direct(0), vec![(AbiReg::Gpr(0), Ty::Ptr, p_out), (AbiReg::Gpr(1), Ty::Ptr, elem)], vec![]),
            Inst::Load { dst: v2, ty: Ty::I64, ptr: elem, off: 0 },
            mk_call(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, elem)], vec![]),
            Inst::Load { dst: v3, ty: Ty::I64, ptr: elem, off: 0 },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: v1, rhs: v2 },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: v3 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s2)]);
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = concorde_codegen::ir::ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 8, funcs: 3, blocks: 8 }).unwrap();
        m.n_funcs = 3;
        let mut fns = vec![Some(f_arg_ro), Some(f_mut), Some(f)];
        let (attrs, _, _) = crate::attrs::analyze_and_prune_tracking_opts(&mut fns, &m, true);
        assert!(attrs[0].arg_readonly(1), "log_and_write Gpr(1) must be arg_readonly");
        assert!(!attrs[0].writes_g0_g8_only(), "log_and_write writes global so exercises general kill_on_call");
        assert!(!attrs[1].arg_readonly(0), "mutate_elem Gpr(0) must NOT be arg_readonly");
        let caller = fns[2].as_mut().unwrap();
        assert!(run_with_attrs(caller, Some(&attrs)));
        caller.verify().unwrap();
        let elem_loads = caller.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Load { ptr, .. } if *ptr == elem)).count();
        assert_eq!(elem_loads, 2, "v2 after arg_readonly call must CSE to v1, while v3 after mutate_elem must stay (2 loads total):\n{}", crate::dump::text(caller));
    }

    /// Wave 126 (`#3083` §8): Same-size `Ptr <-> I64` bitcast forwarding (preserving `f.nonnull`),
    /// `VecConst`/`VecSplat(const)` `VecStore` -> scalar `Inst::Const` forwarding, `VecLoad -> VecStore`
    /// 16B copy-pair scalar forwarding, and redundant copy-peer `SlotCopy` elision + live ARM64 `MAP_JIT`!
    #[test]
    fn wave126_bitcast_vecconst_vecload_copy_and_redundant_memcpy_elision_live_jit() {
        let mut f = SsaFn::new(0, "_w126_mem_fwd".into());
        let [b0, b_ok, b_trap] = new_blocks(&mut f);
        let (p_in, x_in) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64));
        f.params.extend([(AbiReg::Gpr(0), Ty::Ptr, p_in), (AbiReg::Gpr(1), Ty::I64, x_in)]);
        f.nonnull.insert(p_in);
        let (s_a, s_b, s_c) = (f.new_slot(32, 16, 0), f.new_slot(32, 16, 32), f.new_slot(16, 16, 64));
        let [sa, sb, sc] = new_vals(&mut f, Ty::Ptr);
        let (p_as_i64, v_lo, v_splat_b, v_splat) = (f.new_val(Ty::I64), f.new_val(Ty::V128), f.new_val(Ty::I8), f.new_val(Ty::V128));
        let (c_hi32, c_hi32_64, c_splat16, c_splat16_64) = (f.new_val(Ty::I32), f.new_val(Ty::I64), f.new_val(Ty::I16), f.new_val(Ty::I64));
        let v_ld = f.new_val(Ty::V128);
        let [b_x, sum1, sum2, sum3] = new_vals(&mut f, Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_in, reg: AbiReg::Gpr(0), ty: Ty::Ptr },
            Inst::Param { dst: x_in, reg: AbiReg::Gpr(1), ty: Ty::I64 },
            Inst::StackAddr { dst: sa, slot: s_a, off: 0 },
            Inst::StackAddr { dst: sb, slot: s_b, off: 0 },
            Inst::StackAddr { dst: sc, slot: s_c, off: 0 },
            Inst::Store { ty: Ty::Ptr, ptr: sa, off: 0, val: p_in },
            Inst::Store { ty: Ty::I64, ptr: sa, off: 8, val: x_in },
            Inst::Load { dst: p_as_i64, ty: Ty::I64, ptr: sa, off: 0 },
            Inst::VecLoad { dst: v_ld, ptr: sa, off: 0 },
            Inst::VecStore { ptr: sb, off: 0, val: v_ld },
            Inst::Load { dst: b_x, ty: Ty::I64, ptr: sb, off: 8 },
            Inst::SlotCopy { dst_slot: s_a, dst_off: 0, src_slot: s_b, src_off: 0, len: 16 },
            Inst::VecConst { dst: v_lo, lo: 0x0102_0304_0506_0708, hi: 0x1122_3344_5566_7788 },
            Inst::VecStore { ptr: sa, off: 16, val: v_lo },
            Inst::Load { dst: c_hi32, ty: Ty::I32, ptr: sa, off: 28 },
            Inst::Const { dst: v_splat_b, ty: Ty::I8, val: 0xAB },
            Inst::VecSplat { dst: v_splat, elem: VecElem::I8, src: v_splat_b },
            Inst::VecStore { ptr: sc, off: 0, val: v_splat },
            Inst::SlotLoad { dst: c_splat16, ty: Ty::I16, slot: s_c, off: 6 },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmpImm { op: crate::ir::ICmpOp::Eq, ty: Ty::I64, lhs: p_as_i64, imm: 0, then_bb: b_trap, else_bb: b_ok };
        f.blocks[b_ok.index()].insts = vec![
            Inst::ZExt { dst: c_hi32_64, dst_ty: Ty::I64, src_ty: Ty::I32, src: c_hi32 },
            Inst::ZExt { dst: c_splat16_64, dst_ty: Ty::I64, src_ty: Ty::I16, src: c_splat16 },
            Inst::IntBin { dst: sum1, ty: Ty::I64, op: IntBinOp::Add, lhs: b_x, rhs: c_hi32_64 },
            Inst::IntBin { dst: sum2, ty: Ty::I64, op: IntBinOp::Add, lhs: sum1, rhs: c_splat16_64 },
            Inst::IntBin { dst: sum3, ty: Ty::I64, op: IntBinOp::Add, lhs: sum2, rhs: p_as_i64 },
        ];
        f.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum3)]);
        f.blocks[b_trap.index()].term = Terminator::Trap;
        f.verify().unwrap();
        assert!(run(&mut f));
        crate::sccp::run(&mut f);
        crate::gvn::run(&mut f, 3);
        run(&mut f);
        crate::gvn::dce(&mut f);
        f.verify().unwrap();
        assert!(!f.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)), "nonnull propagated across Ptr->I64 Bitcast must eliminate null check Trap:\n{}", crate::dump::text(&f));
        let mem_ops = f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| { matches!(i, Inst::Load { .. } | Inst::SlotLoad { .. } | Inst::SlotCopy { .. } | Inst::MemCpy { .. }) })
            .count();
        assert_eq!(mem_ops, 0, "all scalar loads & redundant SlotCopy must vanish after Wave 126 forwarding:\n{}", crate::dump::text(&f) );
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let jit = jit_load_natives(vec![("_w126_mem_fwd", crate::emit_a64::compile_fn(&f).expect("compile _w126_mem_fwd"))]);
            let f_jit: extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w126_mem_fwd")).unwrap() as usize) };
            assert_eq!(f_jit(0x1000, 42), 42u64 + 0x1122_3344 + 0xABAB + 0x1000);
        }
    }

    /// Wave 127 (`#3145`): Interprocedural `FnAttrs::RET_ZEROED` inference + `MemState::zeroed_ptrs`
    /// load forwarding across partial writes (`[0..8)` written, `[8..16)` still zero -> folds to `0`!).
    #[test]
    fn wave127_ret_zeroed_alloc_forwarding_across_partial_writes_and_calls() {
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = concorde_codegen::ir::ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 8, funcs: 3, blocks: 8 }).unwrap();
        m.n_funcs = 3;
        let imp_calloc = m.import("_calloc").0;
        let imp_opaque = m.import("_w127_unrelated_side_effect").0;
        let mut f0 = SsaFn::new(0, "_w127_alloc_zeroed".into());
        {
            let b0 = f0.new_block();
            let [sz, one] = new_vals(&mut f0, Ty::I64);
            let p = f0.new_val(Ty::Ptr);
            f0.params = vec![(AbiReg::Gpr(0), Ty::I64, sz)];
            f0.blocks[b0.index()].insts = vec![
                Inst::Param { dst: sz, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: one, ty: Ty::I64, val: 1 },
                mk_call(CallTarget::Ext(imp_calloc), vec![(AbiReg::Gpr(0), Ty::I64, one), (AbiReg::Gpr(1), Ty::I64, sz)], vec![(AbiReg::Gpr(0), Ty::Ptr, p)]),
            ];
            f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, p)]);
        }
        let mut f1 = SsaFn::new(1, "_w127_alloc_dirty".into());
        {
            let b0 = f1.new_block();
            let (sz, p, c7) = (f1.new_val(Ty::I64), f1.new_val(Ty::Ptr), f1.new_val(Ty::I64));
            f1.params = vec![(AbiReg::Gpr(0), Ty::I64, sz)];
            f1.blocks[b0.index()].insts = vec![
                Inst::Param { dst: sz, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                mk_call(CallTarget::Direct(0), vec![(AbiReg::Gpr(0), Ty::I64, sz)], vec![(AbiReg::Gpr(0), Ty::Ptr, p)]),
                Inst::Const { dst: c7, ty: Ty::I64, val: 7 },
                Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: c7 },
            ];
            f1.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, p)]);
        }
        let mut f2 = SsaFn::new(2, "_w127_caller".into());
        {
            let b0 = f2.new_block();
            let [x, c32] = new_vals(&mut f2, Ty::I64);
            let p = f2.new_val(Ty::Ptr);
            let [v0, v8, sum] = new_vals(&mut f2, Ty::I64);
            f2.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
            f2.blocks[b0.index()].insts = vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: c32, ty: Ty::I64, val: 32 },
                mk_call(CallTarget::Direct(0), vec![(AbiReg::Gpr(0), Ty::I64, c32)], vec![(AbiReg::Gpr(0), Ty::Ptr, p)]),
                Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: x },
                mk_call(CallTarget::Ext(imp_opaque), vec![], vec![]),
                Inst::Load { dst: v0, ty: Ty::I64, ptr: p, off: 0 },
                Inst::Load { dst: v8, ty: Ty::I64, ptr: p, off: 8 },
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: v0, rhs: v8 },
            ];
            f2.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        }
        let mut fns = vec![Some(f0), Some(f1), Some(f2)];
        let (attrs, _, _) = crate::attrs::analyze_and_prune_tracking_opts(&mut fns, &m, true);
        assert!(attrs[0].returns_fresh_alloc() && attrs[0].returns_zeroed_alloc(), "f0 must infer RET_ZEROED");
        assert!(!attrs[1].returns_zeroed_alloc(), "f1 writes to *p so must NOT infer RET_ZEROED");
        let caller = fns[2].as_mut().unwrap();
        assert!(run_with_attrs(caller, Some(&attrs)));
        crate::sccp::run(caller);
        crate::gvn::run_with_attrs(caller, 3, Some(&attrs));
        caller.verify().unwrap();
        let loads = caller.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Load { .. })).count();
        assert_eq!(loads, 0, "both [p+0] (-> x) and untouched [p+8] (-> 0) on RET_ZEROED fresh alloc must vanish:\n{}", crate::dump::text(caller));
    }

    /// Wave 128: Pre-call by-value indirect-arg `SlotCopy(tmp_s, 0, src_s, 0, 88) -> Call(&tmp_s)` (e.g.
    /// `Resolver::resolve_ident_in_scope_set_inner` -> `visit_scopes`) must elide the 88B copy when `src_s` is
    /// unescaped and dead after the copy, and MUST preserve the copy when `src_s` is read after the call!
    #[test]
    fn wave128_pre_call_indirect_arg_slotcopy_elides_closure_env_bounce_and_guards_reuse() {
        {
            let mut f = SsaFn::new(0, "w128_precall_elide".into());
            f.out_args = 8;
            let b0 = f.new_block();
            let (src_s, tmp_s) = (f.new_slot(88, 8, u32::MAX), f.new_slot(88, 8, u32::MAX));
            f.slots[tmp_s.index()].escaped = true;
            let a = f.new_val(Ty::I64);
            f.params.push((AbiReg::Gpr(0), Ty::I64, a));
            let p_tmp = f.new_val(Ty::Ptr);
            let [p_tmp_i64, rv] = new_vals(&mut f, Ty::I64);
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::SlotStore { ty: Ty::I64, slot: src_s, off: 0, val: a },
                Inst::SlotStore { ty: Ty::I64, slot: src_s, off: 80, val: a },
                Inst::SlotCopy { dst_slot: tmp_s, dst_off: 0, src_slot: src_s, src_off: 0, len: 88 },
                Inst::StackAddr { dst: p_tmp, slot: tmp_s, off: 0 },
                Inst::Bitcast { dst: p_tmp_i64, dst_ty: Ty::I64, src: p_tmp },
                mk_call(CallTarget::Direct(1), vec![(AbiReg::Stack { off: 0, packed: false }, Ty::I64, p_tmp_i64)], vec![(AbiReg::Gpr(0), Ty::I64, rv)]),
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);
            assert!(elide_call_sret_bounce(&mut f, None));
            f.verify().unwrap();
            assert!(!f.blocks[0].insts.iter().any(|i| matches!(i, Inst::SlotCopy { .. })), "88B pre-call SlotCopy must be elided:\n{}", crate::dump::text(&f));
            assert!(f.slots[tmp_s.index()].dead, "tmp_s must be marked dead after pre-call elision");
            assert!(f.slots[src_s.index()].escaped, "src_s must now be marked escaped");
        }
        {
            let mut f = SsaFn::new(1, "w128_precall_keep".into());
            f.out_args = 8;
            let b0 = f.new_block();
            let (src_s, tmp_s) = (f.new_slot(88, 8, u32::MAX), f.new_slot(88, 8, u32::MAX));
            f.slots[tmp_s.index()].escaped = true;
            let a = f.new_val(Ty::I64);
            f.params.push((AbiReg::Gpr(0), Ty::I64, a));
            let p_tmp = f.new_val(Ty::Ptr);
            let [p_tmp_i64, rv, after, sum] = new_vals(&mut f, Ty::I64);
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::SlotStore { ty: Ty::I64, slot: src_s, off: 0, val: a },
                Inst::SlotCopy { dst_slot: tmp_s, dst_off: 0, src_slot: src_s, src_off: 0, len: 88 },
                Inst::StackAddr { dst: p_tmp, slot: tmp_s, off: 0 },
                Inst::Bitcast { dst: p_tmp_i64, dst_ty: Ty::I64, src: p_tmp },
                mk_call(CallTarget::Direct(1), vec![(AbiReg::Stack { off: 0, packed: false }, Ty::I64, p_tmp_i64)], vec![(AbiReg::Gpr(0), Ty::I64, rv)]),
                Inst::SlotLoad { dst: after, ty: Ty::I64, slot: src_s, off: 0 },
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: rv, rhs: after },
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
            assert!(!elide_call_sret_bounce(&mut f, None));
            f.verify().unwrap();
            assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::SlotCopy {.. })), "SlotCopy MUST be preserved when src_s is read after Call");
        }
    }

    /// Wave 130: `StoreIdx`/`LoadIdx` at `(base, off > 0)` with a proven non-negative u32 index
    /// is disjoint from header fields at `[0, off)` (`miniz_oxide::compress_normal`), forwarding
    /// header reloads and eliminating dead overwritten `StoreIdx`s while staying conservative for
    /// unconstrained signed indices.
    #[test]
    fn wave130_store_idx_nonneg_offset_disjoint_forwards_header_and_dse_idx() {
        let mut f = SsaFn::new(0, "_w130_idx_hdr_fwd".into());
        let b0 = f.new_block();
        let p = f.new_val(Ty::Ptr);
        let buf = f.new_val(Ty::Ptr);
        let [pos0, pos1, pos1_ld, pos2, idx0, idx1, flag_pos, flag_idx, ret] =
            new_vals(&mut f, Ty::I64);
        let [b_a, b_b, f0, f1, f2, f0_ld] = new_vals(&mut f, Ty::I8);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p)];
        f.param_noalias.insert(p);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: buf, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p, imm: 0xb0 },
            Inst::Const { dst: b_a, ty: Ty::I8, val: 0x41 },
            Inst::Const { dst: b_b, ty: Ty::I8, val: 0x42 },
            Inst::Load { dst: pos0, ty: Ty::I64, ptr: p, off: 0xa0 },
            Inst::IntBinImm { dst: idx0, ty: Ty::I64, op: IntBinOp::And, lhs: pos0, imm: 0xffff },
            Inst::StoreIdx { ty: Ty::I8, base: buf, idx: idx0, scale: 0, val: b_a },
            Inst::IntBinImm { dst: pos1, ty: Ty::I64, op: IntBinOp::Add, lhs: pos0, imm: 1 },
            Inst::Store { ty: Ty::I64, ptr: p, off: 0xa0, val: pos1 },
            Inst::Load { dst: pos1_ld, ty: Ty::I64, ptr: p, off: 0xa0 },
            Inst::IntBinImm {
                dst: idx1,
                ty: Ty::I64,
                op: IntBinOp::And,
                lhs: pos1_ld,
                imm: 0xffff,
            },
            Inst::StoreIdx { ty: Ty::I8, base: buf, idx: idx1, scale: 0, val: b_b },
            Inst::IntBinImm { dst: pos2, ty: Ty::I64, op: IntBinOp::Add, lhs: pos1_ld, imm: 1 },
            Inst::Store { ty: Ty::I64, ptr: p, off: 0xa0, val: pos2 },
            Inst::Load { dst: flag_pos, ty: Ty::I64, ptr: p, off: 0xa8 },
            Inst::IntBinImm {
                dst: flag_idx,
                ty: Ty::I64,
                op: IntBinOp::And,
                lhs: flag_pos,
                imm: 0xffff,
            },
            Inst::LoadIdx { dst: f0, ty: Ty::I8, base: buf, idx: flag_idx, scale: 0 },
            Inst::IntBinImm { dst: f1, ty: Ty::I8, op: IntBinOp::LShr, lhs: f0, imm: 1 },
            Inst::StoreIdx { ty: Ty::I8, base: buf, idx: flag_idx, scale: 0, val: f1 },
            Inst::LoadIdx { dst: f0_ld, ty: Ty::I8, base: buf, idx: flag_idx, scale: 0 },
            Inst::IntBinImm { dst: f2, ty: Ty::I8, op: IntBinOp::Or, lhs: f0_ld, imm: 0x80 },
            Inst::StoreIdx { ty: Ty::I8, base: buf, idx: flag_idx, scale: 0, val: f2 },
            Inst::Load { dst: ret, ty: Ty::I64, ptr: p, off: 0xa0 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret)]);
        assert!(run(&mut f));
        f.verify().unwrap();
        let n_loads =
            f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Load { .. })).count();
        let n_stores =
            f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Store { .. })).count();
        let n_load_idx =
            f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::LoadIdx { .. })).count();
        let n_store_idx =
            f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::StoreIdx { .. })).count();
        assert_eq!(n_loads, 2, "pos1_ld and ret must forward");
        assert_eq!(n_stores, 1, "intermediate pos1 store must be DSE'd");
        assert_eq!(n_load_idx, 1, "flag reload after StoreIdx must forward");
        assert_eq!(n_store_idx, 3, "dead overwritten flag StoreIdx must be DSE'd");

        // Negative soundness guard: unconstrained signed `idx` may be negative and alias `[0, 0xb0)`.
        let mut f_neg = SsaFn::new(1, "_w130_idx_signed_neg".into());
        let nb0 = f_neg.new_block();
        let np = f_neg.new_val(Ty::Ptr);
        let nbuf = f_neg.new_val(Ty::Ptr);
        let [nidx, v1, v2, out] = new_vals(&mut f_neg, Ty::I64);
        let nb = f_neg.new_val(Ty::I8);
        f_neg.params = vec![(AbiReg::Gpr(0), Ty::Ptr, np), (AbiReg::Gpr(1), Ty::I64, nidx)];
        f_neg.blocks[nb0.index()].insts = vec![
            Inst::Param { dst: np, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: nidx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: nbuf, ty: Ty::Ptr, op: IntBinOp::Add, lhs: np, imm: 0xb0 },
            Inst::Const { dst: nb, ty: Ty::I8, val: 9 },
            Inst::Load { dst: v1, ty: Ty::I64, ptr: np, off: 0xa0 },
            Inst::StoreIdx { ty: Ty::I8, base: nbuf, idx: nidx, scale: 0, val: nb },
            Inst::Load { dst: v2, ty: Ty::I64, ptr: np, off: 0xa0 },
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: v1, rhs: v2 },
        ];
        f_neg.blocks[nb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        run(&mut f_neg);
        let neg_loads =
            f_neg.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Load { .. })).count();
        assert_eq!(neg_loads, 2, "unconstrained idx may be negative and must NOT forward");

        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::patch::sym_hash;
            let nf = crate::emit_a64::compile_fn(&f).expect("compile _w130_idx_hdr_fwd");
            let jit = jit_load_natives(vec![("_w130_idx_hdr_fwd", nf)]);
            let addr = jit.fn_addr(sym_hash("_w130_idx_hdr_fwd")).unwrap() as usize;
            let fun: extern "C" fn(*mut u8) -> u64 = unsafe { std::mem::transmute(addr) };
            let mut mem = [0u8; 256];
            mem[0xa0..0xa8].copy_from_slice(&2u64.to_le_bytes());
            mem[0xa8..0xb0].copy_from_slice(&0u64.to_le_bytes());
            mem[0xb0] = 0x16;
            assert_eq!(fun(mem.as_mut_ptr()), 4);
            assert_eq!(u64::from_le_bytes(mem[0xa0..0xa8].try_into().unwrap()), 4);
            assert_eq!((mem[0xb0], mem[0xb2], mem[0xb3]), (0x8b, 0x41, 0x42));
        }
    }

    #[test]
    fn wave134_combine_le_loads_and_sink_branch_only_loads_live_jit() {
        // Part 1 (`miniz_oxide::compress_normal::find_match`):
        // `lo = LoadIdx(I8, base, idx - 1); hi = LoadIdx(I8, base, idx); ZExt(lo) | (ZExt(hi) << 8)`
        // -> single `LoadIdx(I16, base, idx - 1, scale: 0)`!
        let mut f_le = SsaFn::new(0, "_w134_le_load_idx".into());
        let b0 = f_le.new_block();
        let base = f_le.new_val(Ty::Ptr);
        let [idx, idx_m1] = new_vals(&mut f_le, Ty::I64);
        let [b_lo, b_hi] = new_vals(&mut f_le, Ty::I8);
        let [z_lo, z_hi, hi_sh, out] = new_vals(&mut f_le, Ty::I32);
        f_le.params = vec![(AbiReg::Gpr(0), Ty::Ptr, base), (AbiReg::Gpr(1), Ty::I64, idx)];
        f_le.blocks[b0.index()].insts = vec![
            Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: idx_m1, ty: Ty::I64, op: IntBinOp::Sub, lhs: idx, imm: 1 },
            Inst::LoadIdx { dst: b_lo, ty: Ty::I8, base, idx: idx_m1, scale: 0 },
            Inst::LoadIdx { dst: b_hi, ty: Ty::I8, base, idx, scale: 0 },
            Inst::ZExt { dst: z_lo, dst_ty: Ty::I32, src_ty: Ty::I8, src: b_lo },
            Inst::ZExt { dst: z_hi, dst_ty: Ty::I32, src_ty: Ty::I8, src: b_hi },
            Inst::IntBinImm { dst: hi_sh, ty: Ty::I32, op: IntBinOp::Shl, lhs: z_hi, imm: 8 },
            Inst::IntBin { dst: out, ty: Ty::I32, op: IntBinOp::Or, lhs: z_lo, rhs: hi_sh },
        ];
        f_le.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, out)]);
        assert!(run(&mut f_le));
        f_le.verify().unwrap();
        let has_i16 = f_le.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, Inst::LoadIdx { ty: Ty::I16, scale: 0, .. }));
        assert!(has_i16, "adjacent LoadIdx(I8) + Or(Shl 8) must combine into LoadIdx(I16, scale=0)!");

        // Negative guard for LE load combining: intervening Store MUST block combining!
        let mut f_le_neg = SsaFn::new(1, "_w134_le_load_store_neg".into());
        let nb0 = f_le_neg.new_block();
        let nbase = f_le_neg.new_val(Ty::Ptr);
        let [nb_lo, nb_hi, nc9] = new_vals(&mut f_le_neg, Ty::I8);
        let [nz_lo, nz_hi, nsh, nout] = new_vals(&mut f_le_neg, Ty::I32);
        f_le_neg.params = vec![(AbiReg::Gpr(0), Ty::Ptr, nbase)];
        f_le_neg.blocks[nb0.index()].insts = vec![
            Inst::Param { dst: nbase, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: nc9, ty: Ty::I8, val: 9 },
            Inst::Load { dst: nb_lo, ty: Ty::I8, ptr: nbase, off: 0 },
            Inst::Store { ty: Ty::I8, ptr: nbase, off: 0, val: nc9 },
            Inst::Load { dst: nb_hi, ty: Ty::I8, ptr: nbase, off: 1 },
            Inst::ZExt { dst: nz_lo, dst_ty: Ty::I32, src_ty: Ty::I8, src: nb_lo },
            Inst::ZExt { dst: nz_hi, dst_ty: Ty::I32, src_ty: Ty::I8, src: nb_hi },
            Inst::IntBinImm { dst: nsh, ty: Ty::I32, op: IntBinOp::Shl, lhs: nz_hi, imm: 8 },
            Inst::IntBin { dst: nout, ty: Ty::I32, op: IntBinOp::Or, lhs: nz_lo, rhs: nsh },
        ];
        f_le_neg.blocks[nb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, nout)]);
        run(&mut f_le_neg);
        assert!(
            !f_le_neg.blocks[0].insts.iter().any(|i| matches!(i, Inst::Load { ty: Ty::I16, .. })),
            "intervening Store between byte loads MUST prevent combining!"
        );

        // Part 2 (`encoding_rs::fast_utf8_valid_up_to`):
        // Cold-exit-only `Load`s inside hot block MUST sink into the single-pred cold exit block!
        let mut f_sink = SsaFn::new(2, "_w134_sink_branch_loads".into());
        let [sb0, s_hot, s_cold] = new_blocks(&mut f_sink);
        let sp = f_sink.new_val(Ty::Ptr);
        let [tag, cold_v0, cold_v1, csum, cz] = new_vals(&mut f_sink, Ty::I64);
        f_sink.params = vec![(AbiReg::Gpr(0), Ty::Ptr, sp)];
        f_sink.blocks[sb0.index()].insts = vec![
            Inst::Param { dst: sp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: tag, ty: Ty::I64, ptr: sp, off: 0 },
            Inst::Load { dst: cold_v0, ty: Ty::I64, ptr: sp, off: 16 },
            Inst::Load { dst: cold_v1, ty: Ty::I64, ptr: sp, off: 24 },
        ];
        f_sink.blocks[sb0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: crate::ir::ICmpOp::Eq,
            lhs: tag,
            imm: 0,
            then_bb: s_hot,
            else_bb: s_cold,
        };
        f_sink.blocks[s_hot.index()].insts = vec![Inst::Const { dst: cz, ty: Ty::I64, val: 0 }];
        f_sink.blocks[s_hot.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cz)]);
        f_sink.blocks[s_cold.index()].insts = vec![
            Inst::IntBin { dst: csum, ty: Ty::I64, op: IntBinOp::Add, lhs: cold_v0, rhs: cold_v1 },
        ];
        f_sink.blocks[s_cold.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, csum)]);
        assert!(run(&mut f_sink));
        f_sink.verify().unwrap();
        let entry_loads = f_sink.blocks[sb0.index()]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::Load { .. }))
            .count();
        let cold_loads = f_sink.blocks[s_cold.index()]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::Load { .. }))
            .count();
        assert_eq!(entry_loads, 1, "only `tag` load should remain in branch block!");
        assert_eq!(cold_loads, 2, "both cold-only loads must sink into s_cold!");

        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::patch::sym_hash;
            let nf_le = crate::emit_a64::compile_fn(&f_le).expect("compile _w134_le_load_idx");
            let nf_sk = crate::emit_a64::compile_fn(&f_sink).expect("compile _w134_sink_branch_loads");
            let jit = jit_load_natives(vec![
                ("_w134_le_load_idx", nf_le),
                ("_w134_sink_branch_loads", nf_sk),
            ]);
            let fle: extern "C" fn(*const u8, u64) -> u32 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w134_le_load_idx")).unwrap() as usize) };
            let bytes = [0x11u8, 0x22, 0x33, 0x44, 0x55];
            assert_eq!(fle(bytes.as_ptr(), 1), 0x2211);
            assert_eq!(fle(bytes.as_ptr(), 4), 0x5544);
            let fsk: extern "C" fn(*const u64) -> u64 = unsafe {
                std::mem::transmute(jit.fn_addr(sym_hash("_w134_sink_branch_loads")).unwrap() as usize)
            };
            let hot_buf = [0u64, 0, 100, 200];
            let cold_buf = [1u64, 0, 100, 200];
            assert_eq!(fsk(hot_buf.as_ptr()), 0);
            assert_eq!(fsk(cold_buf.as_ptr()), 300);
        }
    }

    #[test]
    fn wave135_memcmp_eq_inline_vec_extract_store_and_u64_le_load_tree() {
        // Part 1: Constant-size `memcmp(a, b, 16) == 0` inlines to Load(I64)+Xor+Or (0 Calls!),
        // while `memcmp(a, b, 16) < 0` (signed ordering use!) MUST NOT be inlined!
        let ids = MemImportIds { memcmp: Some(0), bcmp: Some(1), ..MemImportIds::default() };
        let make_memcmp_fn = |fid: u32, name: &str, imp: u32, len: u64, cmp_op: ICmpOp| -> SsaFn {
            let mut f = SsaFn::new(fid, name.into());
            let b0 = f.new_block();
            let [pa, pb] = new_vals(&mut f, Ty::Ptr);
            let k = f.new_val(Ty::I64);
            let r = f.new_val(Ty::I32);
            let res = f.new_val(Ty::I8);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pa), (AbiReg::Gpr(1), Ty::Ptr, pb)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: k, ty: Ty::I64, val: len },
                mk_call(
                    CallTarget::Ext(imp),
                    vec![(AbiReg::Gpr(0), Ty::Ptr, pa), (AbiReg::Gpr(1), Ty::Ptr, pb), (AbiReg::Gpr(2), Ty::I64, k)],
                    vec![(AbiReg::Gpr(0), Ty::I32, r)],
                ),
                Inst::ICmpImm { dst: res, ty: Ty::I32, op: cmp_op, lhs: r, imm: 0 },
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, res)]);
            f
        };

        let mut f_eq16 = make_memcmp_fn(0, "_w135_memcmp_eq16", 0, 16, ICmpOp::Eq);
        assert!(lower_mem_intrinsics(&mut f_eq16, ids, 3));
        f_eq16.verify().unwrap();
        assert!(
            !f_eq16.blocks[0].insts.iter().any(|i| matches!(i, Inst::Call(_))),
            "memcmp(a, b, 16) == 0 must inline with zero external calls!"
        );

        let mut f_eq7 = make_memcmp_fn(1, "_w135_bcmp_eq7", 1, 7, ICmpOp::Ne);
        assert!(lower_mem_intrinsics(&mut f_eq7, ids, 3));
        f_eq7.verify().unwrap();
        assert!(!f_eq7.blocks[0].insts.iter().any(|i| matches!(i, Inst::Call(_))));

        // Negative guard: signed `< 0` comparison MUST NOT inline `memcmp`!
        let mut f_ord = make_memcmp_fn(2, "_w135_memcmp_slt_neg", 0, 16, ICmpOp::SLt);
        assert!(!lower_mem_intrinsics(&mut f_ord, ids, 3));
        assert!(f_ord.blocks[0].insts.iter().any(|i| matches!(i, Inst::Call(_))));

        // Part 2: `Store(I64, p, 0, VecExtract(v, 0)) + Store(I64, p, 8, VecExtract(v, 1)) -> VecStore(p, 0, v)`!
        let mut f_vs = SsaFn::new(3, "_w135_vec_extract_store".into());
        let b0 = f_vs.new_block();
        let [pin, pout] = new_vals(&mut f_vs, Ty::Ptr);
        let vec = f_vs.new_val(Ty::V128);
        let [lo, hi] = new_vals(&mut f_vs, Ty::I64);
        f_vs.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pin), (AbiReg::Gpr(1), Ty::Ptr, pout)];
        f_vs.blocks[b0.index()].insts = vec![
            Inst::Param { dst: pin, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pout, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::VecLoad { dst: vec, ptr: pin, off: 0 },
            Inst::VecExtract { dst: lo, dst_ty: Ty::I64, elem: VecElem::I64, vec, lane: 0 },
            Inst::VecExtract { dst: hi, dst_ty: Ty::I64, elem: VecElem::I64, vec, lane: 1 },
            Inst::Store { ty: Ty::I64, ptr: pout, off: 0, val: lo },
            Inst::Store { ty: Ty::I64, ptr: pout, off: 8, val: hi },
        ];
        f_vs.blocks[b0.index()].term = Terminator::Ret(vec![]);
        assert!(run(&mut f_vs));
        f_vs.verify().unwrap();
        assert!(
            f_vs.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecStore { off: 0, .. })),
            "adjacent lane 0 + lane 1 I64 stores must combine into VecStore!"
        );
        assert!(
            !f_vs.blocks[0].insts.iter().any(|i| matches!(i, Inst::Store { .. })),
            "scalar I64 lane stores must be replaced by VecStore!"
        );

        // Negative guard for `combine_vec_extract_stores`: intervening Store MUST prevent combining!
        let mut f_vs_neg = SsaFn::new(4, "_w135_vec_extract_store_neg".into());
        let nb0 = f_vs_neg.new_block();
        let [npin, npout] = new_vals(&mut f_vs_neg, Ty::Ptr);
        let nvec = f_vs_neg.new_val(Ty::V128);
        let [nlo, nhi, nc] = new_vals(&mut f_vs_neg, Ty::I64);
        f_vs_neg.params = vec![(AbiReg::Gpr(0), Ty::Ptr, npin), (AbiReg::Gpr(1), Ty::Ptr, npout)];
        f_vs_neg.blocks[nb0.index()].insts = vec![
            Inst::Param { dst: npin, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: npout, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::VecLoad { dst: nvec, ptr: npin, off: 0 },
            Inst::VecExtract { dst: nlo, dst_ty: Ty::I64, elem: VecElem::I64, vec: nvec, lane: 0 },
            Inst::VecExtract { dst: nhi, dst_ty: Ty::I64, elem: VecElem::I64, vec: nvec, lane: 1 },
            Inst::Const { dst: nc, ty: Ty::I64, val: 0 },
            Inst::Store { ty: Ty::I64, ptr: npout, off: 0, val: nlo },
            Inst::Store { ty: Ty::I64, ptr: npout, off: 4, val: nc },
            Inst::Store { ty: Ty::I64, ptr: npout, off: 8, val: nhi },
        ];
        f_vs_neg.blocks[nb0.index()].term = Terminator::Ret(vec![]);
        run(&mut f_vs_neg);
        assert!(
            !f_vs_neg.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecStore { .. })),
            "intervening overlapping Store must block VecStore combining!"
        );

        // Part 3: Mixed `I32 + I16 + I8 + I8` `u64::from_le_bytes` tree (uuid-simd `ALL`) -> single `Load(I64)`!
        let mut f_le8 = SsaFn::new(5, "_w135_le_u64_mixed".into());
        let lb0 = f_le8.new_block();
        let lp = f_le8.new_val(Ty::Ptr);
        let w0 = f_le8.new_val(Ty::I32);
        let h4 = f_le8.new_val(Ty::I16);
        let [b6, b7] = new_vals(&mut f_le8, Ty::I8);
        let [z0, z4, z6, z7, s4, s6, s7, o1, o2, o3] = new_vals(&mut f_le8, Ty::I64);
        f_le8.params = vec![(AbiReg::Gpr(0), Ty::Ptr, lp)];
        f_le8.blocks[lb0.index()].insts = vec![
            Inst::Param { dst: lp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: w0, ty: Ty::I32, ptr: lp, off: 0 },
            Inst::Load { dst: h4, ty: Ty::I16, ptr: lp, off: 4 },
            Inst::Load { dst: b6, ty: Ty::I8, ptr: lp, off: 6 },
            Inst::Load { dst: b7, ty: Ty::I8, ptr: lp, off: 7 },
            Inst::ZExt { dst: z0, dst_ty: Ty::I64, src_ty: Ty::I32, src: w0 },
            Inst::ZExt { dst: z4, dst_ty: Ty::I64, src_ty: Ty::I16, src: h4 },
            Inst::ZExt { dst: z6, dst_ty: Ty::I64, src_ty: Ty::I8, src: b6 },
            Inst::ZExt { dst: z7, dst_ty: Ty::I64, src_ty: Ty::I8, src: b7 },
            Inst::IntBinImm { dst: s4, ty: Ty::I64, op: IntBinOp::Shl, lhs: z4, imm: 32 },
            Inst::IntBinImm { dst: s6, ty: Ty::I64, op: IntBinOp::Shl, lhs: z6, imm: 48 },
            Inst::IntBinImm { dst: s7, ty: Ty::I64, op: IntBinOp::Shl, lhs: z7, imm: 56 },
            Inst::IntBin { dst: o1, ty: Ty::I64, op: IntBinOp::Or, lhs: z0, rhs: s4 },
            Inst::IntBin { dst: o2, ty: Ty::I64, op: IntBinOp::Or, lhs: o1, rhs: s6 },
            Inst::IntBin { dst: o3, ty: Ty::I64, op: IntBinOp::Or, lhs: o2, rhs: s7 },
        ];
        f_le8.blocks[lb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, o3)]);
        assert!(run(&mut f_le8));
        f_le8.verify().unwrap();
        assert!(
            f_le8.blocks[0].insts.iter().any(|i| matches!(i, Inst::Load { ty: Ty::I64, off: 0, .. })),
            "mixed I32+I16+I8+I8 LE Or-tree must collapse into a single Load(I64, off=0)!"
        );

        // Negative guard: big-endian byte order `(b0 << 8) | b1` MUST NOT combine!
        let mut f_be = SsaFn::new(6, "_w135_be_neg".into());
        let beb0 = f_be.new_block();
        let bep = f_be.new_val(Ty::Ptr);
        let [be0, be1] = new_vals(&mut f_be, Ty::I8);
        let [bz0, bz1, bsh, bout] = new_vals(&mut f_be, Ty::I32);
        f_be.params = vec![(AbiReg::Gpr(0), Ty::Ptr, bep)];
        f_be.blocks[beb0.index()].insts = vec![
            Inst::Param { dst: bep, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: be0, ty: Ty::I8, ptr: bep, off: 0 },
            Inst::Load { dst: be1, ty: Ty::I8, ptr: bep, off: 1 },
            Inst::ZExt { dst: bz0, dst_ty: Ty::I32, src_ty: Ty::I8, src: be0 },
            Inst::ZExt { dst: bz1, dst_ty: Ty::I32, src_ty: Ty::I8, src: be1 },
            Inst::IntBinImm { dst: bsh, ty: Ty::I32, op: IntBinOp::Shl, lhs: bz0, imm: 8 },
            Inst::IntBin { dst: bout, ty: Ty::I32, op: IntBinOp::Or, lhs: bsh, rhs: bz1 },
        ];
        f_be.blocks[beb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, bout)]);
        run(&mut f_be);
        assert!(
            !f_be.blocks[0].insts.iter().any(|i| matches!(i, Inst::Load { ty: Ty::I16, .. })),
            "big-endian byte order MUST NOT combine into little-endian Load(I16)!"
        );

        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::patch::sym_hash;
            let nf_eq16 = crate::emit_a64::compile_fn(&f_eq16).expect("compile _w135_memcmp_eq16");
            let nf_eq7 = crate::emit_a64::compile_fn(&f_eq7).expect("compile _w135_bcmp_eq7");
            let nf_vs = crate::emit_a64::compile_fn(&f_vs).expect("compile _w135_vec_extract_store");
            let nf_le8 = crate::emit_a64::compile_fn(&f_le8).expect("compile _w135_le_u64_mixed");
            let jit = jit_load_natives(vec![
                ("_w135_memcmp_eq16", nf_eq16),
                ("_w135_bcmp_eq7", nf_eq7),
                ("_w135_vec_extract_store", nf_vs),
                ("_w135_le_u64_mixed", nf_le8),
            ]);
            let feq16: extern "C" fn(*const u8, *const u8) -> u8 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w135_memcmp_eq16")).unwrap() as usize) };
            let a = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
            assert_eq!(feq16(a.as_ptr(), a.as_ptr()), 1);
            for i in 0..16 {
                let mut b = a;
                b[i] ^= 0x80;
                assert_eq!(feq16(a.as_ptr(), b.as_ptr()), 0, "mismatch at byte {i} must return 0");
            }
            let fne7: extern "C" fn(*const u8, *const u8) -> u8 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w135_bcmp_eq7")).unwrap() as usize) };
            assert_eq!(fne7(a.as_ptr(), a.as_ptr()), 0);
            for i in 0..7 {
                let mut b = a;
                b[i] ^= 1;
                assert_eq!(fne7(a.as_ptr(), b.as_ptr()), 1, "7-byte mismatch at {i} must return 1");
            }
            let fvs: extern "C" fn(*const u8, *mut u8) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w135_vec_extract_store")).unwrap() as usize) };
            let mut dst = [0u8; 16];
            fvs(a.as_ptr(), dst.as_mut_ptr());
            assert_eq!(dst, a);
            let fle8: extern "C" fn(*const u8) -> u64 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w135_le_u64_mixed")).unwrap() as usize) };
            let raw = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
            assert_eq!(fle8(raw.as_ptr()), u64::from_le_bytes(raw));
        }
    }

    #[test]
    fn wave135_soundness_expect_test_deferred_ptr_store_ro_phi_not_miscompiled() {
        // Wave 135 P0 (`#4124` `expect-test-1.5.1`):
        // `for pos in &mut [&mut range.start, &mut range.end] { **pos -= del; **pos += ins; }`
        // `s0` holds `range = (start, end)`. `s5` holds `[&mut s0.0, &mut s0.8]` via `SlotStore`.
        // Loop iterates `s5` with read-only `Phi(StackAddr(s5+0), p+8)` -> `q = Load(p)` -> mutates `*q`.
        // `mem_opt` MUST recognize `s0` is escaped/captured through `s5`'s read-only loop Phi and NEVER forward
        // pre-loop `SlotStore(s0, start/end)` past the loop!
        let mut f = SsaFn::new(0, "_w135_expect_test_adjust".into());
        let [b0, b_loop, b_exit] = new_blocks(&mut f);
        let s0 = f.new_slot(16, 8, 0);
        let s5 = f.new_slot(16, 8, 16);
        f.slots[s0.index()].escaped = true;
        f.slots[s5.index()].escaped = true;

        let [start_p, end_p, del_p, ins_p, cur, sub_v, add_v, out0, out1, sum] = new_vals(&mut f, Ty::I64);
        let [a0, a8, arr0, arr_end, p_phi, p_next, q_ptr] = new_vals(&mut f, Ty::Ptr);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::I64, start_p),
            (AbiReg::Gpr(1), Ty::I64, end_p),
            (AbiReg::Gpr(2), Ty::I64, del_p),
            (AbiReg::Gpr(3), Ty::I64, ins_p),
        ];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: start_p, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: end_p, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: del_p, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: ins_p, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 0, val: start_p },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 8, val: end_p },
            Inst::StackAddr { dst: a0, slot: s0, off: 0 },
            Inst::StackAddr { dst: a8, slot: s0, off: 8 },
            Inst::SlotStore { ty: Ty::Ptr, slot: s5, off: 0, val: a0 },
            Inst::SlotStore { ty: Ty::Ptr, slot: s5, off: 8, val: a8 },
            Inst::StackAddr { dst: arr0, slot: s5, off: 0 },
            Inst::StackAddr { dst: arr_end, slot: s5, off: 16 },
        ];
        f.blocks[b0.index()].term = Terminator::Jump(b_loop);

        f.blocks[b_loop.index()].phis = vec![Phi {
            dst: p_phi,
            ty: Ty::Ptr,
            args: vec![(b0, arr0), (b_loop, p_next)],
        }];
        f.blocks[b_loop.index()].insts = vec![
            Inst::Load { dst: q_ptr, ty: Ty::Ptr, ptr: p_phi, off: 0 },
            Inst::Load { dst: cur, ty: Ty::I64, ptr: q_ptr, off: 0 },
            Inst::IntBin { dst: sub_v, ty: Ty::I64, op: IntBinOp::Sub, lhs: cur, rhs: del_p },
            Inst::IntBin { dst: add_v, ty: Ty::I64, op: IntBinOp::Add, lhs: sub_v, rhs: ins_p },
            Inst::Store { ty: Ty::I64, ptr: q_ptr, off: 0, val: add_v },
            Inst::IntBinImm { dst: p_next, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p_phi, imm: 8 },
        ];
        f.blocks[b_loop.index()].term = Terminator::BrICmp {
            ty: Ty::Ptr,
            op: ICmpOp::Ne,
            lhs: p_next,
            rhs: arr_end,
            then_bb: b_loop,
            else_bb: b_exit,
        };

        f.blocks[b_exit.index()].insts = vec![
            Inst::SlotLoad { dst: out0, ty: Ty::I64, slot: s0, off: 0 },
            Inst::SlotLoad { dst: out1, ty: Ty::I64, slot: s0, off: 8 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: out0, rhs: out1 },
        ];
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);

        run(&mut f);
        f.verify().unwrap();
        let exit_loads = f.blocks[b_exit.index()]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::SlotLoad { slot, .. } if *slot == s0))
            .count();
        assert_eq!(
            exit_loads, 2,
            "SlotLoads of s0 after loop mutating via s5-stored StackAddr MUST NOT be forwarded to pre-loop values!"
        );

        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::patch::sym_hash;
            let nf = crate::emit_a64::compile_fn(&f).expect("compile _w135_expect_test_adjust");
            let jit = jit_load_natives(vec![("_w135_expect_test_adjust", nf)]);
            let fun: extern "C" fn(u64, u64, u64, u64) -> u64 = unsafe {
                std::mem::transmute(jit.fn_addr(sym_hash("_w135_expect_test_adjust")).unwrap() as usize)
            };
            // adjust(8..13, 6, 12) => 14..19, sum = 33 (NOT 8 + 13 = 21!)
            assert_eq!(fun(8, 13, 6, 12), 33);
        }
    }

    #[test]
    fn wave136_combine_adjacent_vec_loads_and_negative_guards() {
        // Positive: `Load(I64, p, 0) + Load(I64, p, 8) -> VecSplat(lo) + VecInsert(1, hi) -> single VecLoad(p, 0)`.
        let mut f = SsaFn::new(0, "_w136_comb_vec_load".into());
        let b0 = f.new_block();
        let [pin, pout] = new_vals(&mut f, Ty::Ptr);
        let [lo, hi] = new_vals(&mut f, Ty::I64);
        let [sp, vec] = new_vals(&mut f, Ty::V128);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pin), (AbiReg::Gpr(1), Ty::Ptr, pout)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: pin, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pout, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: lo, ty: Ty::I64, ptr: pin, off: 0 },
            Inst::Load { dst: hi, ty: Ty::I64, ptr: pin, off: 8 },
            Inst::VecSplat { dst: sp, elem: VecElem::I64, src: lo },
            Inst::VecInsert { dst: vec, elem: VecElem::I64, vec: sp, lane: 1, val: hi },
            Inst::VecStore { ptr: pout, off: 0, val: vec },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![]);
        assert!(combine_adjacent_vec_loads(&mut f));
        f.verify().unwrap();
        assert_eq!(
            f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::VecLoad { off: 0, .. })).count(),
            1,
            "expected single VecLoad(p, 0): {:?}",
            f.blocks[0].insts
        );
        assert!(
            !f.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::Load { .. } | Inst::VecSplat { .. } | Inst::VecInsert { .. })),
            "2x Load + VecSplat + VecInsert must be completely replaced!"
        );

        // Negative 1: intervening Store between lo and hi MUST prevent combining!
        let mut f_st = SsaFn::new(1, "_w136_comb_vec_load_store_neg".into());
        let sb0 = f_st.new_block();
        let [spin, spout] = new_vals(&mut f_st, Ty::Ptr);
        let [slo, shi, sc] = new_vals(&mut f_st, Ty::I64);
        let [ssp, svec] = new_vals(&mut f_st, Ty::V128);
        f_st.params = vec![(AbiReg::Gpr(0), Ty::Ptr, spin), (AbiReg::Gpr(1), Ty::Ptr, spout)];
        f_st.blocks[sb0.index()].insts = vec![
            Inst::Param { dst: spin, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: spout, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: sc, ty: Ty::I64, val: 99 },
            Inst::Load { dst: slo, ty: Ty::I64, ptr: spin, off: 0 },
            Inst::Store { ty: Ty::I64, ptr: spout, off: 0, val: sc },
            Inst::Load { dst: shi, ty: Ty::I64, ptr: spin, off: 8 },
            Inst::VecSplat { dst: ssp, elem: VecElem::I64, src: slo },
            Inst::VecInsert { dst: svec, elem: VecElem::I64, vec: ssp, lane: 1, val: shi },
            Inst::VecStore { ptr: spout, off: 0, val: svec },
        ];
        f_st.blocks[sb0.index()].term = Terminator::Ret(vec![]);
        assert!(!combine_adjacent_vec_loads(&mut f_st), "intervening store must block VecLoad combining!");

        // Negative 2: swapped lane order (`hi` in lane 0, `lo` in lane 1) MUST NOT combine!
        let mut f_sw = SsaFn::new(2, "_w136_comb_vec_load_swap_neg".into());
        let wb0 = f_sw.new_block();
        let [wpin, wpout] = new_vals(&mut f_sw, Ty::Ptr);
        let [wlo, whi] = new_vals(&mut f_sw, Ty::I64);
        let [wsp, wvec] = new_vals(&mut f_sw, Ty::V128);
        f_sw.params = vec![(AbiReg::Gpr(0), Ty::Ptr, wpin), (AbiReg::Gpr(1), Ty::Ptr, wpout)];
        f_sw.blocks[wb0.index()].insts = vec![
            Inst::Param { dst: wpin, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: wpout, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: wlo, ty: Ty::I64, ptr: wpin, off: 0 },
            Inst::Load { dst: whi, ty: Ty::I64, ptr: wpin, off: 8 },
            Inst::VecSplat { dst: wsp, elem: VecElem::I64, src: whi },
            Inst::VecInsert { dst: wvec, elem: VecElem::I64, vec: wsp, lane: 1, val: wlo },
            Inst::VecStore { ptr: wpout, off: 0, val: wvec },
        ];
        f_sw.blocks[wb0.index()].term = Terminator::Ret(vec![]);
        assert!(!combine_adjacent_vec_loads(&mut f_sw), "swapped lanes must NOT combine into VecLoad!");

        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::patch::sym_hash;
            let nf = crate::emit_a64::compile_fn(&f).expect("compile _w136_comb_vec_load");
            let jit = jit_load_natives(vec![("_w136_comb_vec_load", nf)]);
            let fun: extern "C" fn(*const u8, *mut u8) = unsafe {
                std::mem::transmute(jit.fn_addr(sym_hash("_w136_comb_vec_load")).unwrap() as usize)
            };
            let inp: [u8; 16] = std::array::from_fn(|i| (i as u8) * 11 + 3);
            let mut out = [0u8; 16];
            fun(inp.as_ptr(), out.as_mut_ptr());
            assert_eq!(out, inp);
        }
    }

    #[test]
    fn wave136_collapse_zero_init_stack_bounce_and_live_slot_coalesce() {
        let ids = MemImportIds { memcpy: Some(0), memset: Some(1), ..MemImportIds::default() };

        // 1. Stack-bounce zero-init (`Box::new([[0u16; 288]; 3])` pattern):
        //    `SlotStore(0, 0)` + `memset(s+2, 0, 574)` + `2x MemCpy(576)` + `MemCpy(heap, s, 1728)`
        //    MUST collapse to ONE `Call(memset, heap, 0, 1728)` with `s.dead == true` and ZERO `MemCpy`!
        let make_bounce = |with_nonzero: bool| -> SsaFn {
            let mut f = SsaFn::new(0, "_w136_zero_bounce".into());
            let b0 = f.new_block();
            let s = f.new_slot(1728, 16, 0);
            let [heap, sp0, sp2, sp576, sp1152] = new_vals(&mut f, Ty::Ptr);
            let z16 = f.new_val(Ty::I16);
            let z32 = f.new_val(Ty::I32);
            let [k574, nz64] = new_vals(&mut f, Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, heap)];
            let mut insts = vec![
                Inst::Param { dst: heap, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: z16, ty: Ty::I16, val: 0 },
                Inst::Const { dst: z32, ty: Ty::I32, val: 0 },
                Inst::Const { dst: k574, ty: Ty::I64, val: 574 },
                Inst::StackAddr { dst: sp0, slot: s, off: 0 },
                Inst::StackAddr { dst: sp2, slot: s, off: 2 },
                Inst::StackAddr { dst: sp576, slot: s, off: 576 },
                Inst::StackAddr { dst: sp1152, slot: s, off: 1152 },
                Inst::SlotStore { ty: Ty::I16, slot: s, off: 0, val: z16 },
                mk_call(
                    CallTarget::Ext(1),
                    vec![
                        (AbiReg::Gpr(0), Ty::Ptr, sp2),
                        (AbiReg::Gpr(1), Ty::I32, z32),
                        (AbiReg::Gpr(2), Ty::I64, k574),
                    ],
                    vec![],
                ),
                Inst::MemCpy { dst: sp576, src: sp0, len: 576 },
                Inst::MemCpy { dst: sp1152, src: sp0, len: 576 },
            ];
            if with_nonzero {
                insts.push(Inst::Const { dst: nz64, ty: Ty::I64, val: 0xDEAD_BEEF });
                insts.push(Inst::SlotStore { ty: Ty::I64, slot: s, off: 100, val: nz64 });
            }
            insts.push(Inst::MemCpy { dst: heap, src: sp0, len: 1728 });
            f.blocks[b0.index()].insts = insts;
            f.blocks[b0.index()].term = Terminator::Ret(vec![]);
            f
        };

        let mut f_ok = make_bounce(false);
        assert!(lower_mem_intrinsics(&mut f_ok, ids, 3));
        f_ok.verify().unwrap();
        assert!(f_ok.slots[0].dead, "dead zero-init bounce slot MUST be marked dead!");
        assert!(
            !f_ok.blocks[0].insts.iter().any(|i| matches!(i, Inst::MemCpy { .. } | Inst::SlotStore { .. })),
            "all intermediate MemCpys & stack stores must vanish: {:?}",
            f_ok.blocks[0].insts
        );
        let calls: Vec<_> = f_ok.blocks[0]
            .insts
            .iter()
            .filter_map(|i| match i {
                Inst::Call(ci) => Some(ci),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1, "expected 1 final memset(heap, 0, 1728), got {}", calls.len());
        assert_eq!(calls[0].target, CallTarget::Ext(1));
        assert_eq!(calls[0].args[0].2, f_ok.params[0].2);

        // 2. Hostile negative: non-zero store at offset 100 MUST preserve `MemCpy(heap, sp0, 1728)` & keep `s` live!
        let mut f_nz = make_bounce(true);
        lower_mem_intrinsics(&mut f_nz, ids, 3);
        f_nz.verify().unwrap();
        assert!(!f_nz.slots[0].dead, "slot with non-zero byte at +100 MUST stay live!");
        assert!(
            f_nz.blocks[0].insts.iter().any(|i| matches!(i, Inst::MemCpy { len: 1728, .. })),
            "final MemCpy(1728) MUST be preserved when slot has a non-zero store!"
        );

        // 3. Live local slot coalescing: `strh 0 + memset(2, 574) + 2x MemCpy(576)` followed by a read of `s`
        //    MUST coalesce into ONE single `Call(memset, &s, 0, 1728)`!
        let mut f_live = SsaFn::new(2, "_w136_live_zero_coalesce".into());
        let lb0 = f_live.new_block();
        let ls = f_live.new_slot(1728, 16, 0);
        let [lsp0, lsp2, lsp576, lsp1152] = new_vals(&mut f_live, Ty::Ptr);
        let lz16 = f_live.new_val(Ty::I16);
        let lz32 = f_live.new_val(Ty::I32);
        let [lk574, lrd] = new_vals(&mut f_live, Ty::I64);
        f_live.blocks[lb0.index()].insts = vec![
            Inst::Const { dst: lz16, ty: Ty::I16, val: 0 },
            Inst::Const { dst: lz32, ty: Ty::I32, val: 0 },
            Inst::Const { dst: lk574, ty: Ty::I64, val: 574 },
            Inst::StackAddr { dst: lsp0, slot: ls, off: 0 },
            Inst::StackAddr { dst: lsp2, slot: ls, off: 2 },
            Inst::StackAddr { dst: lsp576, slot: ls, off: 576 },
            Inst::StackAddr { dst: lsp1152, slot: ls, off: 1152 },
            Inst::SlotStore { ty: Ty::I16, slot: ls, off: 0, val: lz16 },
            mk_call(
                CallTarget::Ext(1),
                vec![
                    (AbiReg::Gpr(0), Ty::Ptr, lsp2),
                    (AbiReg::Gpr(1), Ty::I32, lz32),
                    (AbiReg::Gpr(2), Ty::I64, lk574),
                ],
                vec![],
            ),
            Inst::MemCpy { dst: lsp576, src: lsp0, len: 576 },
            Inst::MemCpy { dst: lsp1152, src: lsp0, len: 576 },
            Inst::SlotLoad { dst: lrd, ty: Ty::I64, slot: ls, off: 1600 },
        ];
        f_live.blocks[lb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, lrd)]);
        assert!(lower_mem_intrinsics(&mut f_live, ids, 3));
        f_live.verify().unwrap();
        assert!(!f_live.slots[0].dead);
        let live_calls = f_live.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Call(_))).count();
        assert_eq!(live_calls, 1, "live slot zero-init run must coalesce into 1 memset(0, 1728)!");
        assert!(
            !f_live.blocks[0].insts.iter().any(|i| matches!(i, Inst::MemCpy { .. } | Inst::SlotStore { .. })),
            "strh + 2x MemCpy must all coalesce into the single memset!"
        );

        // 4. Inline `<= 256 B` stack-bounce zero-init with live ARM64 MAP_JIT verification!
        let mut f_jit = SsaFn::new(3, "_w136_zero_bounce_128_jit".into());
        let jb0 = f_jit.new_block();
        let js = f_jit.new_slot(128, 16, 0);
        let [jheap, jsp0, jsp64] = new_vals(&mut f_jit, Ty::Ptr);
        let jz = f_jit.new_val(Ty::V128);
        f_jit.params = vec![(AbiReg::Gpr(0), Ty::Ptr, jheap)];
        f_jit.blocks[jb0.index()].insts = vec![
            Inst::Param { dst: jheap, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::StackAddr { dst: jsp0, slot: js, off: 0 },
            Inst::StackAddr { dst: jsp64, slot: js, off: 64 },
            Inst::VecConst { dst: jz, lo: 0, hi: 0 },
            Inst::VecStore { ptr: jsp0, off: 0, val: jz },
            Inst::VecStore { ptr: jsp0, off: 16, val: jz },
            Inst::VecStore { ptr: jsp0, off: 32, val: jz },
            Inst::VecStore { ptr: jsp0, off: 48, val: jz },
            Inst::MemCpy { dst: jsp64, src: jsp0, len: 64 },
            Inst::MemCpy { dst: jheap, src: jsp0, len: 128 },
        ];
        f_jit.blocks[jb0.index()].term = Terminator::Ret(vec![]);
        assert!(lower_mem_intrinsics(&mut f_jit, ids, 3));
        f_jit.verify().unwrap();
        assert!(f_jit.slots[0].dead, "128B zero bounce slot must be eliminated!");
        assert!(!f_jit.blocks[0].insts.iter().any(|i| matches!(i, Inst::MemCpy { .. })));

        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::patch::sym_hash;
            let nf = crate::emit_a64::compile_fn(&f_jit).expect("compile _w136_zero_bounce_128_jit");
            let jit = jit_load_natives(vec![("_w136_zero_bounce_128_jit", nf)]);
            let fun: extern "C" fn(*mut u8) = unsafe {
                std::mem::transmute(jit.fn_addr(sym_hash("_w136_zero_bounce_128_jit")).unwrap() as usize)
            };
            let mut buf = [0xAAu8; 128];
            fun(buf.as_mut_ptr());
            assert_eq!(buf, [0u8; 128]);
        }
    }
}
