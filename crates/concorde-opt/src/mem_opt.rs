//! Alias-aware store-to-load forwarding, redundant load elimination (RLE), and dead store elimination (DSE).

use crate::attrs::{FnAttrs, SretOp};
use crate::ir::{AbiReg, BlockId, CallInfo, CallTarget, DomTree, GlobalKind, Inst, IntBinOp, Phi, SlotId, SsaFn, Terminator, Ty, Val, VecElem};
use crate::sccp::apply_val_replacements;
use concorde_codegen::ir::ModuleBuf;
use concorde_cpu::{FxMap, FxSet};

const MAX_MEM_OPT_INSTS: usize = 131_072;

/// Pre-resolved `ModuleBuf::imports` indices for C/Rust bulk memory intrinsics (`memcpy`, `memmove`, `memset`, `bzero`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemImportIds {
    pub memcpy: Option<u32>,
    pub memmove: Option<u32>,
    pub memset: Option<u32>,
    pub bzero: Option<u32>,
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
                _ => {}
            }
        }
        ids
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.memcpy.is_none() && self.memmove.is_none() && self.memset.is_none() && self.bzero.is_none()
    }

    #[inline]
    fn matches_any(self, imp: u32) -> bool {
        self.memcpy == Some(imp)
            || self.memmove == Some(imp)
            || self.memset == Some(imp)
            || self.bzero == Some(imp)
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
    if !has_cand {
        return false;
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

    let arg_gpr = |args: &[(AbiReg, Ty, Val)], r: u8| -> Option<Val> {
        args.iter()
            .find(|&&(reg, _, _)| reg == AbiReg::Gpr(r) || reg == AbiReg::GprSext(r))
            .map(|&(_, _, v)| v)
    };
    let ret_ok = |rets: &[(AbiReg, Ty, Val)]| -> bool {
        rets.is_empty()
            || (rets.len() == 1 && rets[0].0 == AbiReg::Gpr(0) && matches!(rets[0].1, Ty::Ptr | Ty::I64))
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
            if ci.lpad.is_some() || !ids.matches_any(imp) || !ret_ok(&ci.rets) {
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

    changed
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
                    }
                    _ => {}
                }
            }
        }
        Self { info, slot_min_origin, ro_ptr, ro_globals, noalias_root }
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
            for &b in rpo {
                let blk = &f.blocks[b.index()];
                for phi in &blk.phis {
                    if !may_carry_ptr(phi.ty) {
                        continue;
                    }
                    let mut m = 0u16;
                    for &(_, a) in &phi.args {
                        if a.is_valid() {
                            m |= may_depend_on[a.index()];
                        }
                    }
                    let old = may_depend_on[phi.dst.index()];
                    let nw = old | m;
                    if nw != old {
                        may_depend_on[phi.dst.index()] = nw;
                        changed = true;
                        dirty_bits |= nw ^ old;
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
                        | Inst::VecConst { .. }
                        | Inst::ICmp { .. }
                        | Inst::ICmpImm { .. }
                        | Inst::FCmp { .. }
                        | Inst::Fence { .. } => {}
                        Inst::Select { dst, ty, tval, fval, .. } => {
                            if !may_carry_ptr(ty) {
                                continue;
                            }
                            let m = (if tval.is_valid() { may_depend_on[tval.index()] } else { 0 })
                                | (if fval.is_valid() { may_depend_on[fval.index()] } else { 0 });
                            let old = may_depend_on[dst.index()];
                            if (old | m) != old {
                                may_depend_on[dst.index()] = old | m;
                                changed = true;
                                dirty_bits |= (old | m) ^ old;
                            }
                        }
                        Inst::IntOvf { dst_val, ty, lhs, rhs, .. } => {
                            if !may_carry_ptr(ty) {
                                continue;
                            }
                            let m = (if lhs.is_valid() { may_depend_on[lhs.index()] } else { 0 })
                                | (if rhs.is_valid() { may_depend_on[rhs.index()] } else { 0 });
                            let old = may_depend_on[dst_val.index()];
                            if (old | m) != old {
                                may_depend_on[dst_val.index()] = old | m;
                                changed = true;
                                dirty_bits |= (old | m) ^ old;
                            }
                        }
                        Inst::Load { dst, ty, ptr, .. }
                        | Inst::LoadIdx { dst, ty, base: ptr, .. }
                        | Inst::AtomicLoad { dst, ty, ptr, .. } => {
                            if !may_carry_ptr(ty) {
                                continue;
                            }
                            let m = if ptr.is_valid() { may_depend_on[ptr.index()] } else { 0 };
                            let old = may_depend_on[dst.index()];
                            if (old | m) != old {
                                may_depend_on[dst.index()] = old | m;
                                changed = true;
                                dirty_bits |= (old | m) ^ old;
                            }
                        }
                        Inst::VecLoad { dst, ptr, .. } => {
                            let m = if ptr.is_valid() { may_depend_on[ptr.index()] } else { 0 };
                            let old = may_depend_on[dst.index()];
                            if (old | m) != old {
                                may_depend_on[dst.index()] = old | m;
                                changed = true;
                                dirty_bits |= (old | m) ^ old;
                            }
                        }
                        Inst::SlotLoad { dst, ty, slot, .. } => {
                            if !may_carry_ptr(ty) {
                                continue;
                            }
                            let m = slot_dep[slot.index()];
                            if m != 0 {
                                let old = may_depend_on[dst.index()];
                                if (old | m) != old {
                                    may_depend_on[dst.index()] = old | m;
                                    changed = true;
                                    dirty_bits |= (old | m) ^ old;
                                }
                            }
                        }
                        Inst::SlotStore { ty, slot, val, .. } => {
                            if !val.is_valid() || !may_carry_ptr(ty) {
                                continue;
                            }
                            let m = may_depend_on[val.index()];
                            if m != 0 {
                                if !f.slots[slot.index()].escaped {
                                    // Unescaped local stack slot: track dependence locally without poisoning `escaped_mask`!
                                    let old = slot_dep[slot.index()];
                                    if (old | m) != old {
                                        slot_dep[slot.index()] = old | m;
                                        changed = true;
                                        dirty_bits |= (old | m) ^ old;
                                    }
                                } else {
                                    escaped_mask |= m;
                                }
                            }
                        }
                        Inst::SlotCopy { dst_slot, src_slot, .. } => {
                            let m = slot_dep[src_slot.index()];
                            if m != 0 {
                                if !f.slots[dst_slot.index()].escaped {
                                    let old = slot_dep[dst_slot.index()];
                                    if (old | m) != old {
                                        slot_dep[dst_slot.index()] = old | m;
                                        changed = true;
                                        dirty_bits |= (old | m) ^ old;
                                    }
                                } else {
                                    escaped_mask |= m;
                                }
                            }
                        }
                        Inst::Store { ty, val, .. }
                        | Inst::StoreIdx { ty, val, .. }
                        | Inst::AtomicStore { ty, val, .. } => {
                            if val.is_valid() && may_carry_ptr(ty) {
                                escaped_mask |= may_depend_on[val.index()];
                            }
                        }
                        Inst::VecStore { val, .. } => {
                            if val.is_valid() {
                                escaped_mask |= may_depend_on[val.index()];
                            }
                        }
                        Inst::MemCpy { src, .. } => {
                            if src.is_valid() {
                                escaped_mask |= may_depend_on[src.index()];
                            }
                        }
                        Inst::AtomicRmw { dst, ty, ptr, val, .. } => {
                            if val.is_valid() && may_carry_ptr(ty) {
                                escaped_mask |= may_depend_on[val.index()];
                            }
                            if may_carry_ptr(ty) {
                                let m = (if ptr.is_valid() { may_depend_on[ptr.index()] } else { 0 })
                                    | (if val.is_valid() { may_depend_on[val.index()] } else { 0 });
                                let old = may_depend_on[dst.index()];
                                if (old | m) != old {
                                    may_depend_on[dst.index()] = old | m;
                                    changed = true;
                                    dirty_bits |= (old | m) ^ old;
                                }
                            }
                        }
                        Inst::AtomicCas { dst_old, ty, ptr, expected, desired, .. } => {
                            if desired.is_valid() && may_carry_ptr(ty) {
                                escaped_mask |= may_depend_on[desired.index()];
                            }
                            if may_carry_ptr(ty) {
                                let m = (if ptr.is_valid() { may_depend_on[ptr.index()] } else { 0 })
                                    | (if expected.is_valid() { may_depend_on[expected.index()] } else { 0 })
                                    | (if desired.is_valid() { may_depend_on[desired.index()] } else { 0 });
                                let old = may_depend_on[dst_old.index()];
                                if (old | m) != old {
                                    may_depend_on[dst_old.index()] = old | m;
                                    changed = true;
                                    dirty_bits |= (old | m) ^ old;
                                }
                            }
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
                                let nc = matches!((callee_a, reg), (Some(ca), AbiReg::Gpr(r)) if ca.arg_no_capture(r));
                                if !nc {
                                    escaped_mask |= am;
                                }
                            }
                            if arg_mask != 0 {
                                for &(_, rty, d) in &ci.rets {
                                    if !may_carry_ptr(rty) {
                                        continue;
                                    }
                                    let old = may_depend_on[d.index()];
                                    if (old | arg_mask) != old {
                                        may_depend_on[d.index()] = old | arg_mask;
                                        changed = true;
                                        dirty_bits |= (old | arg_mask) ^ old;
                                    }
                                }
                            }
                        }
                        _ => {
                            let mut m = 0u16;
                            inst.for_each_use(|u| {
                                if u.is_valid() {
                                    m |= may_depend_on[u.index()];
                                }
                            });
                            if m != 0 {
                                inst.for_each_def(|d| {
                                    if !may_carry_ptr(f.val_ty[d.index()]) {
                                        return;
                                    }
                                    let old = may_depend_on[d.index()];
                                    if (old | m) != old {
                                        may_depend_on[d.index()] = old | m;
                                        changed = true;
                                        dirty_bits |= (old | m) ^ old;
                                    }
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
#[allow(dead_code)]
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
#[allow(dead_code)]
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

        // Returns true iff the ENTIRE slot `tmp_s` has ZERO uses anywhere in `f` outside `(call_bi, call_ii)`
        // at `arg_idx` and `(copy_bi, copy_ii)` as copy `src` (when `!copy_is_dst`) or `dst` (when `copy_is_dst`).
        let tmp_slot_exclusive = |tmp_s: SlotId, call_bi: usize, call_ii: usize, arg_idx: usize, copy_bi: usize, copy_ii: usize, copy_is_dst: bool| -> bool {
            let is_addr_chain = |inst: &Inst| -> bool {
                match *inst {
                    Inst::StackAddr { .. }
                    | Inst::Copy { .. }
                    | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, .. } => true,
                    Inst::Bitcast { dst_ty, src, .. } => {
                        matches!(dst_ty, Ty::Ptr | Ty::I64)
                            && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64)
                    }
                    _ => false,
                }
            };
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
            let is_addr_chain = |inst: &Inst| -> bool {
                match *inst {
                    Inst::StackAddr { .. }
                    | Inst::Copy { .. }
                    | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, .. } => true,
                    Inst::Bitcast { dst_ty, src, .. } => {
                        matches!(dst_ty, Ty::Ptr | Ty::I64)
                            && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64)
                    }
                    _ => false,
                }
            };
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
#[allow(dead_code)]
fn coalesce_adjacent_const_stores(f: &mut SsaFn) -> bool {
    coalesce_adjacent_const_stores_with_rpo(f, None)
}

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
#[allow(dead_code)]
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
#[allow(dead_code)]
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
        let nv = f.val_ty.len();
        let ns = f.slots.len();
        let nb = f.blocks.len();

        // 1. Trace `StackAddr`-rooted pointer chains in RPO order, tracking both `(slot, cur_off)` and
        //    `slot_ptr_base[v]` (minimum offset along the pointer derivation chain) so field-pointer arithmetic
        //    never raises the minimum reachable offset above the original `StackAddr`.
        let mut slot_ptr: Vec<Option<(SlotId, i64)>> = vec![None; nv];
        let mut slot_ptr_base: Vec<i64> = vec![0; nv];
        for &bb in &dom.rpo {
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
                        if matches!(dst_ty, Ty::Ptr | Ty::I64)
                            && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                    {
                        slot_ptr[dst.index()] = slot_ptr[src.index()];
                        slot_ptr_base[dst.index()] = slot_ptr_base[src.index()];
                    }
                    Inst::IntBinImm { dst, op: IntBinOp::Add, lhs, imm, .. } => {
                        if let Some((s, o)) = slot_ptr[lhs.index()] {
                            let no = o.wrapping_add(imm as i64);
                            slot_ptr[dst.index()] = Some((s, no));
                            slot_ptr_base[dst.index()] = slot_ptr_base[lhs.index()].min(no);
                        }
                    }
                    Inst::IntBinImm { dst, op: IntBinOp::Sub, lhs, imm, .. } => {
                        if let Some((s, o)) = slot_ptr[lhs.index()] {
                            let no = o.wrapping_sub(imm as i64);
                            slot_ptr[dst.index()] = Some((s, no));
                            slot_ptr_base[dst.index()] = slot_ptr_base[lhs.index()].min(no);
                        }
                    }
                    _ => {}
                }
            }
        }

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
#[allow(dead_code)]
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
        let nv = f.val_ty.len();

        let mut slot_ptr: Vec<Option<(SlotId, i64)>> = vec![None; nv];
        for &bb in &dom.rpo {
            for inst in &f.blocks[bb.index()].insts {
                match *inst {
                    Inst::StackAddr { dst, slot, off } => slot_ptr[dst.index()] = Some((slot, off as i64)),
                    Inst::Copy { dst, src, .. } => slot_ptr[dst.index()] = slot_ptr[src.index()],
                    Inst::Bitcast { dst, dst_ty, src }
                        if matches!(dst_ty, Ty::Ptr | Ty::I64)
                            && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                    {
                        slot_ptr[dst.index()] = slot_ptr[src.index()];
                    }
                    Inst::IntBinImm { dst, op: IntBinOp::Add, lhs, imm, .. } => {
                        slot_ptr[dst.index()] = slot_ptr[lhs.index()].map(|(s, o)| (s, o.wrapping_add(imm as i64)));
                    }
                    Inst::IntBinImm { dst, op: IntBinOp::Sub, lhs, imm, .. } => {
                        slot_ptr[dst.index()] = slot_ptr[lhs.index()].map(|(s, o)| (s, o.wrapping_sub(imm as i64)));
                    }
                    _ => {}
                }
            }
        }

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
#[allow(dead_code)]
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
    let nv = f.val_ty.len();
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

    // 1. Trace `StackAddr`-rooted pointer chains.
    let mut slot_ptr: Vec<Option<(SlotId, i64)>> = vec![None; nv];
    for &bb in &dom.rpo {
        for inst in &f.blocks[bb.index()].insts {
            match *inst {
                Inst::StackAddr { dst, slot, off } => slot_ptr[dst.index()] = Some((slot, off as i64)),
                Inst::Copy { dst, src, .. } => slot_ptr[dst.index()] = slot_ptr[src.index()],
                Inst::Bitcast { dst, dst_ty, src }
                    if matches!(dst_ty, Ty::Ptr | Ty::I64)
                        && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                {
                    slot_ptr[dst.index()] = slot_ptr[src.index()];
                }
                Inst::IntBinImm { dst, op: IntBinOp::Add, lhs, imm, .. } => {
                    slot_ptr[dst.index()] = slot_ptr[lhs.index()].map(|(s, o)| (s, o.wrapping_add(imm as i64)));
                }
                Inst::IntBinImm { dst, op: IntBinOp::Sub, lhs, imm, .. } => {
                    slot_ptr[dst.index()] = slot_ptr[lhs.index()].map(|(s, o)| (s, o.wrapping_sub(imm as i64)));
                }
                _ => {}
            }
        }
    }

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
                        if preds[mid_bb.index()].len() == 1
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
                        if preds[mid_bb.index()].len() == 1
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
                        if preds[sc.index()].len() == 1 {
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
                            if chain.contains(&next) || preds[next.index()].len() != 1 || preds[next.index()][0] != cur {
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
#[allow(dead_code)]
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

#[allow(dead_code)]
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
                    if ptrs.is_readonly_ptr(key.base) {
                        return true;
                    }
                    let kb = ptrs.info.get(key.base.index()).map_or(MemBase::Ptr(key.base), |x| x.0);
                    match (kb, wloc.base) {
                        (MemBase::Slot(s), wb) if !f.slots[s.index()].escaped && wb != MemBase::Slot(s) => true,
                        (MemBase::Slot(_), MemBase::Global(_)) | (MemBase::Global(_), MemBase::Slot(_)) => true,
                        (MemBase::Param(p1), MemBase::Param(p2)) => {
                            p1 != p2 && (f.param_noalias.contains(p1) || f.param_noalias.contains(p2))
                        }
                        (MemBase::Param(p), MemBase::Global(_)) | (MemBase::Global(_), MemBase::Param(p)) => {
                            f.param_noalias.contains(p)
                        }
                        (MemBase::Param(p), MemBase::Ptr(v)) | (MemBase::Ptr(v), MemBase::Param(p)) => {
                            na_info.is_disjoint_from_ptr(p, v) || na_info.is_unescaped_fresh_alloc(v)
                        }
                        (MemBase::Slot(_) | MemBase::Global(_), MemBase::Ptr(r))
                        | (MemBase::Ptr(r), MemBase::Slot(_) | MemBase::Global(_))
                            if na_info.is_unescaped_fresh_alloc(r) =>
                        {
                            true
                        }
                        (MemBase::Ptr(r), MemBase::Ptr(v)) | (MemBase::Ptr(v), MemBase::Ptr(r))
                            if na_info.is_fresh_alloc(r) && na_info.is_disjoint_from_ptr(r, v) =>
                        {
                            true
                        }
                        (MemBase::Param(_), MemBase::Slot(_)) | (MemBase::Slot(_), MemBase::Param(_)) => true,
                        _ => false,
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
                    if ptrs.is_readonly_ptr(key.base) {
                        return true;
                    }
                    let kb = ptrs.info.get(key.base.index()).map_or(MemBase::Ptr(key.base), |x| x.0);
                    wlocs[..nw].iter().all(|&(wbase, _, _)| match (kb, wbase) {
                        (_, MemBase::Slot(ws)) => kb != MemBase::Slot(ws),
                        (MemBase::Slot(_), MemBase::Param(_)) => true,
                        (MemBase::Param(p1), MemBase::Param(p2)) => {
                            p1 != p2 && (f.param_noalias.contains(p1) || f.param_noalias.contains(p2))
                        }
                        (MemBase::Global(_), MemBase::Param(wp)) => f.param_noalias.contains(wp),
                        (MemBase::Ptr(v), MemBase::Param(wp)) => {
                            na_info.is_disjoint_from_ptr(wp, v) || na_info.is_unescaped_fresh_alloc(v)
                        }
                        (MemBase::Slot(_) | MemBase::Global(_) | MemBase::Param(_), MemBase::Ptr(wr))
                            if na_info.is_unescaped_fresh_alloc(wr) =>
                        {
                            true
                        }
                        (MemBase::Ptr(v), MemBase::Ptr(wr))
                            if na_info.is_fresh_alloc(wr) && na_info.is_disjoint_from_ptr(wr, v) =>
                        {
                            true
                        }
                        _ => false,
                    })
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
                if let Some(loc) = loc_opt
                    && ((loc.is_unescaped_slot(f) && loc_base != wbase)
                        || (matches!(loc_base, MemBase::Slot(_))
                            && loc_base != wbase
                            && is_loc_uncaptured(f, loc, slot_min_cap)))
                {
                    return true;
                }
                if w_whole_uncap_slot.is_some_and(|ws| loc_base != MemBase::Slot(ws)) {
                    return true;
                }
                match (loc_base, wbase) {
                    (MemBase::Slot(s), wb) if !f.slots[s.index()].escaped && wb != MemBase::Slot(s) => true,
                    (MemBase::Slot(s1), MemBase::Slot(s2)) => s1 != s2,
                    (MemBase::Slot(_), MemBase::Param(_)) | (MemBase::Param(_), MemBase::Slot(_)) => true,
                    (MemBase::Param(p1), MemBase::Param(p2)) => {
                        p1 != p2 && (f.param_noalias.contains(p1) || f.param_noalias.contains(p2))
                    }
                    (MemBase::Param(p), MemBase::Global(_)) | (MemBase::Global(_), MemBase::Param(p)) => {
                        f.param_noalias.contains(p)
                    }
                    (MemBase::Param(p), MemBase::Ptr(v)) | (MemBase::Ptr(v), MemBase::Param(p)) => {
                        na_info.is_disjoint_from_ptr(p, v) || na_info.is_unescaped_fresh_alloc(v)
                    }
                    (MemBase::Slot(_) | MemBase::Global(_), MemBase::Ptr(r))
                    | (MemBase::Ptr(r), MemBase::Slot(_) | MemBase::Global(_))
                        if na_info.is_unescaped_fresh_alloc(r) =>
                    {
                        true
                    }
                    (MemBase::Ptr(r), MemBase::Ptr(v)) | (MemBase::Ptr(v), MemBase::Ptr(r))
                        if na_info.is_fresh_alloc(r) && na_info.is_disjoint_from_ptr(r, v) =>
                    {
                        true
                    }
                    (MemBase::Global(g1), MemBase::Global(g2)) => !matches!(
                        (g1, g2),
                        (GlobalKind::Data(_), GlobalKind::Data(_))
                            | (GlobalKind::Rodata(_), GlobalKind::Rodata(_))
                            | (GlobalKind::Tls(_), GlobalKind::Tls(_))
                            | (GlobalKind::ExtDataGot(_), GlobalKind::ExtDataGot(_))
                    ),
                    (MemBase::Slot(_), MemBase::Global(_)) | (MemBase::Global(_), MemBase::Slot(_)) => true,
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
                Inst::StoreIdx { base, .. } => {
                    self.kill_store_idx(f, base, ptrs, na_info, slot_min_cap);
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
                    state.kill_store_idx(f, base, ptrs, na_info, slot_min_cap);
                    state.idx_known.insert(IdxKey { base, idx, scale, ty }, val);
                }
                Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                    let sloc = ptrs.loc_of_slot(src_slot, src_off, len);
                    let wloc = ptrs.loc_of_slot(dst_slot, dst_off, len);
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
                Inst::MemCpy { dst, src, len } => {
                    let sloc = ptrs.loc_of_ptr(src, 0, len);
                    let wloc = ptrs.loc_of_ptr(dst, 0, len);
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
#[allow(dead_code)]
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
                Inst::Store { .. } | Inst::SlotStore { .. } | Inst::VecStore { .. } | Inst::SlotCopy { .. } | Inst::MemCpy { .. }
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
            let mut live_unescaped_slots: FxSet<u32> = FxSet::default();
            for ii in (0..n).rev() {
                match f.blocks[bi].insts[ii] {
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
                        // An unwinding `Call` is a control-flow exit to `ci.lpad`, which may read ANY live
                        // stack slot (including unescaped drop flags) before post-call stores or block exit!
                        overwritten.clear();
                        exit_kills_unescaped = false;
                        if n_track > 0 && lp.index() < nb {
                            let lbase = lp.index() * n_words;
                            for w in 0..n_words {
                                cur_slot_live[w] |= slot_live_in[lbase + w];
                            }
                        }
                    } else if call_may_read_mem(ci, attrs) {
                        // `NO_MEM` direct calls neither read nor write caller-visible memory; all other calls
                        // may read escaped memory, but NOT non-escaped stack slots, strictly-uncaptured slot
                        // ranges not passed to `ci`, or uncaptured `PARAM_NOALIAS` params not passed to `ci`.
                        overwritten.retain(|w| {
                            w.is_unescaped_slot(f)
                                || matches!(
                                    w.base,
                                    MemBase::Param(p)
                                        if f.param_noalias.contains(p) && !na_info.call_may_read_param(ci, p, attrs)
                                )
                                || matches!(
                                    w.base,
                                    MemBase::Ptr(r)
                                        if na_info.is_fresh_alloc(r) && !na_info.call_may_read_param(ci, r, attrs)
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
                Inst::LoadIdx { base, .. } => {
                    let rbase = ptrs.loc_of_ptr(base, 0, 1).base;
                    overwritten.retain(|w| {
                        (w.is_unescaped_slot(f) && w.base != rbase)
                            || (is_loc_uncaptured(f, *w, &slot_min_cap_strict) && w.base != rbase)
                            || match (w.base, rbase) {
                                (MemBase::Slot(s1), MemBase::Slot(s2)) => s1 != s2,
                                (MemBase::Slot(_), MemBase::Param(_))
                                | (MemBase::Param(_), MemBase::Slot(_))
                                | (MemBase::Slot(_), MemBase::Global(_))
                                | (MemBase::Global(_), MemBase::Slot(_)) => true,
                                (MemBase::Param(p1), MemBase::Param(p2)) => {
                                    p1 != p2 && (f.param_noalias.contains(p1) || f.param_noalias.contains(p2))
                                }
                                (MemBase::Param(p), MemBase::Global(_))
                                | (MemBase::Global(_), MemBase::Param(p)) => f.param_noalias.contains(p),
                                (MemBase::Param(p), MemBase::Ptr(v))
                                | (MemBase::Ptr(v), MemBase::Param(p)) => na_info.is_disjoint_from_ptr(p, v),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{AbiReg, Terminator};

    #[test]
    fn mem_opt_forwards_store_to_load_and_eliminates_dead_store() {
        let mut f = SsaFn::new(0, "mem_fwd_dse".into());
        let b0 = f.new_block();
        let p = f.new_val(Ty::Ptr);
        let a = f.new_val(Ty::I64);
        let b = f.new_val(Ty::I64);
        let ld = f.new_val(Ty::I64);
        let s = f.new_slot(8, 8, 0);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p),
            (AbiReg::Gpr(1), Ty::I64, a),
            (AbiReg::Gpr(2), Ty::I64, b),
        ];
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
        // `ld` forwarded to `a`, so first Store to `p` becomes dead (overwritten by second Store),
        // AND unescaped dead slot `s` store is eliminated!
        assert_eq!(f.blocks[0].term, Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, a)]));
        assert_eq!(
            f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Store { .. })).count(),
            1,
            "first store overwritten by second must be eliminated by DSE"
        );
        assert!(!f.blocks[0].insts.iter().any(|i| matches!(i, Inst::SlotStore { .. })));
    }

    #[test]
    fn mem_opt_preserves_rodata_and_unescaped_slots_across_calls_but_kills_escaped() {
        let mut f = SsaFn::new(0, "mem_alias_sound".into());
        let b0 = f.new_block();
        let p = f.new_val(Ty::Ptr);
        let a = f.new_val(Ty::I64);
        let ro = f.new_val(Ty::Ptr);
        let ld_ro1 = f.new_val(Ty::I64);
        let ld_ro2 = f.new_val(Ty::I64);
        let ld_u = f.new_val(Ty::I64);
        let ld_p = f.new_val(Ty::I64);
        let t1 = f.new_val(Ty::I64);
        let t2 = f.new_val(Ty::I64);
        let final_sum = f.new_val(Ty::I64);
        let s_unesc = f.new_slot(8, 8, 0);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I64, a)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::GlobalAddr { dst: ro, kind: GlobalKind::Rodata(0) },
            Inst::Load { dst: ld_ro1, ty: Ty::I64, ptr: ro, off: 0 },
            Inst::SlotStore { ty: Ty::I64, slot: s_unesc, off: 0, val: a },
            Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: a },
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: crate::ir::CallTarget::Direct(99),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            // Rodata and unescaped slot survive the call; escaped `*p` MUST be reloaded!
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
        // Only 2 `Load` instructions remain: initial `ld_ro1` and post-call `ld_p` (`ld_ro2` eliminated!).
        assert_eq!(f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Load { .. })).count(), 2);
        // `ld_u` forwarded from `SlotStore` -> `a`, AND then `s_unesc` becomes dead so `SlotStore` is also eliminated!
        assert!(!f.blocks[0].insts.iter().any(|i| matches!(i, Inst::SlotLoad { .. } | Inst::SlotStore { .. })));
        // Post-call `ld_p` MUST NOT have been forwarded across the call!
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::Load { dst, .. } if *dst == ld_p)));
    }

    #[test]
    fn mem_opt_forwards_wider_slot_store_to_narrow_load_via_trunc_and_eliminates_slot() {
        let mut f = SsaFn::new(0, "narrow_fwd".into());
        let b0 = f.new_block();
        let x = f.new_val(Ty::I64);
        let ld32 = f.new_val(Ty::I32);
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
        assert!(f.blocks[0].insts.iter().any(|i| matches!(
            i,
            Inst::Trunc { dst, dst_ty: Ty::I32, src_ty: Ty::I64, src } if *dst == ld32 && *src == x
        )));
        assert!(
            !f.blocks[0].insts.iter().any(|i| matches!(i, Inst::SlotStore { .. } | Inst::SlotLoad { .. })),
            "slot store & load must both be eliminated for 0-byte frameless leaf"
        );
    }

    #[test]
    fn mem_opt_preserves_dominating_load_and_single_write_tag_across_clean_diamond_merge() {
        // Entry loads `table.mask` and writes `Option::Some` tag `1` once to non-escaping slot `opt_slot`,
        // branches through a pure write-free diamond `(b1, b2) -> b3`, then reloads both in `b3`.
        let mut f = SsaFn::new(0, "cross_merge_rle".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b2 = f.new_block();
        let b3 = f.new_block();
        let table = f.new_val(Ty::Ptr);
        let flag = f.new_val(Ty::I8);
        let c1 = f.new_val(Ty::I8);
        let mask1 = f.new_val(Ty::I64);
        let v1 = f.new_val(Ty::I64);
        let v2 = f.new_val(Ty::I64);
        let p = f.new_val(Ty::I64);
        let mask2 = f.new_val(Ty::I64);
        let tag = f.new_val(Ty::I8);
        let tag64 = f.new_val(Ty::I64);
        let s1 = f.new_val(Ty::I64);
        let s2 = f.new_val(Ty::I64);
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
        f.blocks[b3.index()].insts.push(Inst::IntBin {
            dst: out,
            ty: Ty::I64,
            op: crate::ir::IntBinOp::Add,
            lhs: s2,
            rhs: p,
        });
        f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);

        assert!(run(&mut f));
        assert!(f.verify().is_ok());
        // `mask2` forwarded to `mask1` across the clean diamond merge, and `tag` forwarded to `c1` (eliminating `opt_slot`)!
        assert_eq!(f.blocks[b3.index()].insts.iter().filter(|i| matches!(i, Inst::Load { .. })).count(), 0);
        assert!(!f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::SlotLoad { .. } | Inst::SlotStore { .. }))));
    }

    #[test]
    fn mem_opt_dse_coalesces_adjacent_stores_splits_partial_reads_handles_slotcopy_and_exit_dead_stores() {
        // Test 1: adjacent 4-byte stores `[0, 4)` + `[4, 8)` coalesce to kill an earlier 8-byte store `[0, 8)`,
        //         AND partial read of `[0, 8)` keeps `[0, 8)` alive while STILL killing overwritten `[8, 16)`!
        let mut f = SsaFn::new(0, "dse_coalesce_partial".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b2 = f.new_block();
        let p = f.new_val(Ty::Ptr);
        let flag = f.new_val(Ty::I8);
        let a = f.new_val(Ty::I64);
        let b = f.new_val(Ty::I64);
        let lo32 = f.new_val(Ty::I32);
        let hi32 = f.new_val(Ty::I32);
        let ld0 = f.new_val(Ty::I64);
        let ld_sl = f.new_val(Ty::I64);
        let sl = f.new_slot(16, 8, 0);
        let src_sl = f.new_slot(16, 8, 0);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p),
            (AbiReg::Gpr(1), Ty::I8, flag),
            (AbiReg::Gpr(2), Ty::I64, a),
            (AbiReg::Gpr(3), Ty::I64, b),
        ];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: flag, ty: Ty::I8, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Trunc { dst: lo32, dst_ty: Ty::I32, src_ty: Ty::I64, src: a },
            Inst::Trunc { dst: hi32, dst_ty: Ty::I32, src_ty: Ty::I64, src: b },
            // 1a) Dead 8-byte store at +0 overwritten by two 4-byte stores at +0 and +4.
            Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: a },
            Inst::Store { ty: Ty::I32, ptr: p, off: 0, val: lo32 },
            Inst::Store { ty: Ty::I32, ptr: p, off: 4, val: hi32 },
            // 1b) Store `[8, 16)` (dead!) and `[16, 24)` (live!), partial read of `[16, 24)`, then overwrite both!
            Inst::Store { ty: Ty::I64, ptr: p, off: 8, val: a },
            Inst::Store { ty: Ty::I64, ptr: p, off: 16, val: b },
            Inst::Load { dst: ld0, ty: Ty::I64, ptr: p, off: 16 },
            Inst::Store { ty: Ty::I64, ptr: p, off: 8, val: b },
            Inst::Store { ty: Ty::I64, ptr: p, off: 16, val: a },
            // 1c) `SlotStore` to `sl` completely overwritten by `SlotCopy(dst=sl, src=src_sl, len=16)`!
            Inst::SlotStore { ty: Ty::I64, slot: src_sl, off: 0, val: a },
            Inst::SlotStore { ty: Ty::I64, slot: sl, off: 0, val: b },
            Inst::SlotCopy { dst_slot: sl, dst_off: 0, src_slot: src_sl, src_off: 0, len: 16 },
        ];
        f.blocks[b0.index()].term = Terminator::BrIf { cond: flag, then_bb: b1, else_bb: b2 };
        // `b1` reads `sl` (so `sl` is NOT whole-function dead!).
        f.blocks[b1.index()].insts = vec![Inst::SlotLoad { dst: ld_sl, ty: Ty::I64, slot: sl, off: 0 }];
        let sum1 = f.new_val(Ty::I64);
        f.blocks[b1.index()].insts.push(Inst::IntBin {
            dst: sum1,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: ld_sl,
            rhs: ld0,
        });
        f.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum1)]);
        // `b2` writes to unescaped `sl` right before `Ret` -> MUST be killed by exit-block DSE!
        f.blocks[b2.index()].insts = vec![Inst::SlotStore { ty: Ty::I64, slot: sl, off: 0, val: b }];
        f.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ld0)]);

        assert!(dead_store_elim(&mut f, None));
        assert!(f.verify().is_ok());

        // In `b0`:
        // - Dead `Store(I64, p, +0)` killed by coalesced `[0,4) + [4,8)`!
        // - Dead `Store(I64, p, +8, a)` killed across partial read of `[16, 24)`!
        // - Live `Store(I64, p, +16, b)` preserved for `Load(p, +16)`!
        // - Dead `SlotStore(sl, 0, b)` killed by subsequent `SlotCopy(dst=sl, len=16)`!
        assert!(
            !f.blocks[b0.index()]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::Store { ty: Ty::I64, off: 0, .. })),
            "earlier I64 store at +0 must be killed by coalesced [0,4)+[4,8) stores"
        );
        assert_eq!(
            f.blocks[b0.index()]
                .insts
                .iter()
                .filter(|i| matches!(i, Inst::Store { ty: Ty::I64, off: 8, .. }))
                .count(),
            1,
            "first I64 store at +8 must be killed despite intervening read at +16"
        );
        assert_eq!(
            f.blocks[b0.index()]
                .insts
                .iter()
                .filter(|i| matches!(i, Inst::Store { ty: Ty::I64, off: 16, .. }))
                .count(),
            2,
            "store at +16 before Load(+16) must stay live"
        );
        assert!(
            !f.blocks[b0.index()]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::SlotStore { slot, .. } if *slot == sl)),
            "SlotStore to `sl` before overwriting SlotCopy must be eliminated"
        );
        // In `b2`: exit-block dead `SlotStore` to unescaped `sl` must be eliminated!
        assert!(
            f.blocks[b2.index()].insts.is_empty(),
            "dead SlotStore to unescaped slot before Ret must be eliminated"
        );
    }

    #[test]
    fn mem_opt_forwards_through_slotcopy_suboffset_narrow_load_and_kills_unread_fields() {
        let mut f = SsaFn::new(0, "slotcopy_suboff_dse".into());
        let b0 = f.new_block();
        let packed = f.new_val(Ty::I64);
        let unused_field = f.new_val(Ty::I64);
        let hi32 = f.new_val(Ty::I32);
        let s0 = f.new_slot(16, 8, 0);
        let s1 = f.new_slot(16, 8, 16);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::I64, packed),
            (AbiReg::Gpr(1), Ty::I64, unused_field),
        ];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: packed, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: unused_field, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 0, val: packed },
            // Redundant identical store to `s0[0..8]`!
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 0, val: packed },
            // Unread second field `s0[8..16]`!
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 8, val: unused_field },
            // Copy `s0 -> s1`, then read upper 32 bits (`off = 4`) of `s1[0..8]`!
            Inst::SlotCopy { dst_slot: s1, dst_off: 0, src_slot: s0, src_off: 0, len: 16 },
            Inst::SlotLoad { dst: hi32, ty: Ty::I32, slot: s1, off: 4 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, hi32)]);

        assert!(run(&mut f));
        assert!(f.verify().is_ok());
        // `hi32` must forward straight through `SlotCopy` into `LShr(packed, 32) + Trunc(I32)`,
        // leaving ZERO `SlotLoad`/`SlotStore`/`SlotCopy` instructions!
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(
                i,
                Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::LShr, lhs, imm: 32, .. } if *lhs == packed
            )),
            "expected sub-offset LShr(32) forwarding, got {:?}",
            f.blocks[0].insts
        );
        assert!(
            !f.blocks[0].insts.iter().any(|i| matches!(
                i,
                Inst::SlotLoad { .. } | Inst::SlotStore { .. } | Inst::SlotCopy { .. }
            )),
            "all dead slot stores/copies must be eliminated: {:?}",
            f.blocks[0].insts
        );
    }

    #[test]
    fn wave69_inline_memcpy_memmove_memset_zero_calls_and_executes_bit_exact() {
        use crate::ir::CallInfo;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::Caps;
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{OP_RET, TY_I8};
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ids = MemImportIds { memcpy: Some(0), memmove: Some(1), memset: Some(2), bzero: None };

        // Helper to build a 2-ptr function calling `imp(p0, p1, n)` (or `memset(p0, byte, n)`).
        let make_copy_fn = |fid: u32, name: &str, imp: u32, len: u64| -> SsaFn {
            let mut f = SsaFn::new(fid, name.into());
            let b0 = f.new_block();
            let dst = f.new_val(Ty::Ptr);
            let src = f.new_val(Ty::Ptr);
            let k = f.new_val(Ty::I64);
            let ret = f.new_val(Ty::Ptr);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, dst), (AbiReg::Gpr(1), Ty::Ptr, src)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: src, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: k, ty: Ty::I64, val: len },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(imp),
                    args: vec![
                        (AbiReg::Gpr(0), Ty::Ptr, dst),
                        (AbiReg::Gpr(1), Ty::Ptr, src),
                        (AbiReg::Gpr(2), Ty::I64, k),
                    ],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, ret)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ret)]);
            f
        };

        let make_memset_const_fn = |fid: u32, name: &str, byte: u8, len: u64| -> SsaFn {
            let mut f = SsaFn::new(fid, name.into());
            let b0 = f.new_block();
            let dst = f.new_val(Ty::Ptr);
            let bv = f.new_val(Ty::I32);
            let k = f.new_val(Ty::I64);
            let ret = f.new_val(Ty::Ptr);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, dst)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: bv, ty: Ty::I32, val: byte as u64 },
                Inst::Const { dst: k, ty: Ty::I64, val: len },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(2),
                    args: vec![
                        (AbiReg::Gpr(0), Ty::Ptr, dst),
                        (AbiReg::Gpr(1), Ty::I32, bv),
                        (AbiReg::Gpr(2), Ty::I64, k),
                    ],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, ret)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ret)]);
            f
        };

        let make_memset_dyn_fn = |fid: u32, name: &str, len: u64| -> SsaFn {
            let mut f = SsaFn::new(fid, name.into());
            let b0 = f.new_block();
            let dst = f.new_val(Ty::Ptr);
            let bv = f.new_val(Ty::I64);
            let k = f.new_val(Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, dst), (AbiReg::Gpr(1), Ty::I64, bv)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: bv, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: k, ty: Ty::I64, val: len },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(2),
                    args: vec![
                        (AbiReg::Gpr(0), Ty::Ptr, dst),
                        (AbiReg::Gpr(1), Ty::I64, bv),
                        (AbiReg::Gpr(2), Ty::I64, k),
                    ],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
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
            let has_bl_or_blr = nf.words.iter().any(|&w| {
                (w & 0xFC00_0000) == 0x9400_0000 || (w & 0xFFFF_FC1F) == 0xD63F_0000
            });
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

        // 1. `memcpy(48)` & `memcpy(96)`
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

        // 2. Overlapping FORWARD (`dst = buf + 8, src = buf`) AND BACKWARD (`dst = buf, src = buf + 8`) `memmove(32)` & `memmove(64)`!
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

        // 3. `memset(0, 64)`, `memset(0x5A, 48)`, `memset(0, 16)`, and dynamic odd-length `memset(0xA7, 53)`!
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
        // 1. `READ_ONLY` direct call preserves dominating heap `Load`, AND escaped `SlotStore` does not alias `Param`!
        let mut f = SsaFn::new(0, "ro_and_pair".into());
        let b0 = f.new_block();
        let s0 = f.new_slot(2, 2, 0);
        let s1 = f.new_slot(2, 2, 2);
        let s_esc = f.new_slot(8, 8, 8);
        f.slots[s_esc.index()].escaped = true;
        let p = f.new_val(Ty::Ptr);
        let b_lo = f.new_val(Ty::I8);
        let b_hi = f.new_val(Ty::I8);
        let h1 = f.new_val(Ty::I64);
        let h2 = f.new_val(Ty::I64);
        let call_r = f.new_val(Ty::I64);
        let pair16 = f.new_val(Ty::I16);
        let back_lo = f.new_val(Ty::I8);
        let back_hi = f.new_val(Ty::I8);
        let z0 = f.new_val(Ty::I64);
        let z1 = f.new_val(Ty::I64);
        let s_a = f.new_val(Ty::I64);
        let s_b = f.new_val(Ty::I64);
        let out = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p),
            (AbiReg::Gpr(1), Ty::I8, b_lo),
            (AbiReg::Gpr(2), Ty::I8, b_hi),
        ];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: b_lo, ty: Ty::I8, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: b_hi, ty: Ty::I8, reg: AbiReg::Gpr(2) },
            Inst::Load { dst: h1, ty: Ty::I64, ptr: p, off: 0 },
            // Store to escaped stack slot `s_esc` MUST NOT alias `Param(p)`!
            Inst::SlotStore { ty: Ty::I64, slot: s_esc, off: 0, val: h1 },
            // Direct call to `fid=1` (`READ_ONLY`) MUST NOT kill `Load(p, 0)`!
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, call_r)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Load { dst: h2, ty: Ty::I64, ptr: p, off: 0 },
            // `ShardedLock::lock()` `AtomicCas` pattern: `2×SlotStore(I8) -> SlotLoad(I16) -> SlotStore(I16) -> 2×SlotLoad(I8)`!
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
        // Fix duplicate `z0` def cleanly using fresh `out2`.
        let out2 = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.pop();
        f.blocks[b0.index()].insts.push(Inst::IntBin { dst: out2, ty: Ty::I64, op: IntBinOp::Add, lhs: out, rhs: z1 });
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out2)]);

        let attrs = vec![FnAttrs::from_bits(0), FnAttrs::from_bits(FnAttrs::NO_UNWIND | FnAttrs::READ_ONLY)];
        assert!(run_with_attrs(&mut f, Some(&attrs)));
        assert!(crate::gvn::run_with_attrs(&mut f, 3, Some(&attrs)));
        assert!(f.verify().is_ok());

        // Redundant `Load(p, 0)` after `SlotStore(s_esc)` + `READ_ONLY` call MUST be eliminated (only 1 Load left)!
        let load_cnt = f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Load { .. })).count();
        assert_eq!(load_cnt, 1, "READ_ONLY call + Param-vs-Slot separation must eliminate redundant Load!");
        // All `s0` & `s1` stack traffic MUST collapse to 0 SlotLoad/SlotStore and 0 Or/Shl/LShr/Trunc!
        assert!(f.slots[s0.index()].dead && f.slots[s1.index()].dead, "both CAS temp slots must be dead!");
        assert!(
            !f.blocks[0].insts.iter().any(|i| matches!(i, Inst::SlotLoad { .. } | Inst::Trunc { .. })),
            "2×I8 -> I16 -> 2×I8 must completely cancel to b_lo & b_hi! insts={:?}",
            f.blocks[0].insts
        );
    }

    #[test]
    fn wave71_forward_88b_memcpy_copy_elision_zero_stack_bytes_live_jit() {
        // 1. Inlined `TypedArena::alloc` pattern: 88B local struct `s_val` -> temp `s_tmp` in `b0`, cold `grow()`
        //    call in `b_grow`, merge in `b_write` -> `MemCpy(arena_ptr, &s_tmp, 88)`.
        //    `s_tmp` MUST elide completely across the cold `grow()` branch -> 1 `MemCpy`, `s_tmp.dead == true`!
        {
            let mut f = SsaFn::new(0, "w71_arena_alloc_88b".into());
            let b0 = f.new_block();
            let b_grow = f.new_block();
            let b_fast = f.new_block();
            let b_write = f.new_block();
            let flag = f.new_val(Ty::I8);
            let fast_ptr = f.new_val(Ty::Ptr);
            let field0 = f.new_val(Ty::I64);
            let p_val = f.new_val(Ty::Ptr);
            let p_tmp0 = f.new_val(Ty::Ptr);
            let p_tmp1 = f.new_val(Ty::Ptr);
            let grow_ptr = f.new_val(Ty::Ptr);
            let dst_phi = f.new_val(Ty::Ptr);
            let s_val = f.new_slot(88, 8, 0);
            let s_tmp = f.new_slot(88, 8, 88);
            f.params = vec![
                (AbiReg::Gpr(0), Ty::I8, flag),
                (AbiReg::Gpr(1), Ty::Ptr, fast_ptr),
                (AbiReg::Gpr(2), Ty::I64, field0),
            ];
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
            f.blocks[b_grow.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(7),
                args: vec![],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, grow_ptr)],
                lpad: None,
                lpad_catch: false,
            }))];
            f.blocks[b_grow.index()].term = Terminator::Jump(b_write);
            f.blocks[b_fast.index()].term = Terminator::Jump(b_write);
            f.blocks[b_write.index()].phis = vec![crate::ir::Phi {
                dst: dst_phi,
                ty: Ty::Ptr,
                args: vec![(b_grow, grow_ptr), (b_fast, fast_ptr)],
            }];
            f.blocks[b_write.index()].insts = vec![
                Inst::StackAddr { dst: p_tmp1, slot: s_tmp, off: 0 },
                Inst::MemCpy { dst: dst_phi, src: p_tmp1, len: 88 },
            ];
            f.blocks[b_write.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, dst_phi)]);

            assert!(run(&mut f));
            f.verify().expect("valid SSA after cross-cold-branch 88B MemCpy copy elision");
            let memcpy_cnt: usize = f
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter(|i| matches!(i, Inst::MemCpy { .. }))
                .count();
            assert_eq!(memcpy_cnt, 1, "88B double-MemCpy across cold grow must collapse to 1 MemCpy!");
            assert!(f.slots[s_tmp.index()].dead, "elided 88B temp slot must be marked dead!");
            assert!(
                !f.blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .any(|i| matches!(i, Inst::StackAddr { slot, .. } if *slot == s_tmp)),
                "all StackAddr(s_tmp) must be deleted!"
            );
            assert!(
                f.blocks[b_write.index()]
                    .insts
                    .iter()
                    .any(|i| matches!(i, Inst::MemCpy { dst, src, len: 88 } if *dst == dst_phi && *src == p_val)),
                "final MemCpy must copy directly from s_val into dst_phi!"
            );
        }

        // 2. Non-aliasing intra-block 88B `Rodata -> StackAddr(s) -> dst`: collapses to 1 `MemCpy`, `s.dead == true`, 0 `StackAddr`!
        {
            let mut f = SsaFn::new(0, "w71_ro_88b".into());
            let b0 = f.new_block();
            let dst = f.new_val(Ty::Ptr);
            let ro = f.new_val(Ty::Ptr);
            let p_s = f.new_val(Ty::Ptr);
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
            assert_eq!(
                f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::MemCpy { .. })).count(),
                1,
                "must collapse to exactly 1 MemCpy"
            );
            assert!(f.slots[s.index()].dead, "temp slot s must be dead (0 stack bytes)");
            assert!(
                !f.blocks[0].insts.iter().any(|i| matches!(i, Inst::StackAddr { .. })),
                "0 StackAddr instructions must remain"
            );
        }

        // 3. Soundness negative test: intervening clobber `Store(src, 0, x)` between the 2 `MemCpy`s MUST block elision!
        {
            let mut f = SsaFn::new(0, "w71_clobber_blocks_elision".into());
            let b0 = f.new_block();
            let dst = f.new_val(Ty::Ptr);
            let src = f.new_val(Ty::Ptr);
            let v = f.new_val(Ty::I64);
            let p_s = f.new_val(Ty::Ptr);
            let s = f.new_slot(88, 8, 0);
            f.slots[s.index()].escaped = true;
            f.params = vec![
                (AbiReg::Gpr(0), Ty::Ptr, dst),
                (AbiReg::Gpr(1), Ty::Ptr, src),
                (AbiReg::Gpr(2), Ty::I64, v),
            ];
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

        // 4. End-to-end live Apple Silicon `MAP_JIT` execution of an 88B double-`MemCpy` (`src -> StackAddr(s) -> dst`):
        //    verifies 0 stack bytes (`frameless`, 0 `sub sp`) AND bit-exact copy on BOTH disjoint & overlapping buffers!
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
            assert!(
                nf.unwind.frameless && !nf.words.iter().any(|&w| (w & 0xFF00_03FF) == 0xD100_03FF),
                "88B double-MemCpy must elide temp slot to 0 stack bytes! words={:08x?}",
                nf.words
            );

            let jit = JitImage::load(&m, JitConfig::default()).expect("JIT load");
            let addr = jit.fn_addr(sym_hash("_w71_copy88_double")).expect("sym");
            let fptr: extern "C" fn(*mut u8, *const u8) = unsafe { std::mem::transmute(addr as *const ()) };

            // 4a. Disjoint 88B copy with sentinel guard bytes.
            let mut src_buf = [0u8; 96];
            for (i, b) in src_buf.iter_mut().enumerate() {
                *b = ((i as u8).wrapping_mul(37)).wrapping_add(11);
            }
            let mut dst_buf = [0xEEu8; 96];
            fptr(dst_buf.as_mut_ptr(), src_buf.as_ptr());
            assert_eq!(&dst_buf[..88], &src_buf[..88], "88B disjoint copy must be bit-exact!");
            assert_eq!(&dst_buf[88..], &[0xEEu8; 8], "bytes past 88 must stay untouched!");

            // 4b. Overlapping forward shift (`buf[8..96] <- buf[0..88]`): must ALSO be bit-exact (overlap-safe)!
            let mut ov = src_buf;
            let expected_ov = src_buf;
            fptr(unsafe { ov.as_mut_ptr().add(8) }, ov.as_ptr());
            assert_eq!(&ov[..8], &expected_ov[..8]);
            assert_eq!(&ov[8..96], &expected_ov[..88], "overlapping forward 88B copy must be 100% sound!");
        }
    }

    #[test]
    fn wave76_arena_896b_lpad_elision_and_cold_edge_copy_sinking() {
        // Simulates `middle::Arena::alloc<TypeckResults, IsNotCopy>`:
        //   entry: MemCpy(&s0, x1, 896); MemCpy(&s1, &s0, 896); if need_grow { slow } else { merge }
        //   slow (cold): ptr_slow = grow(self) [lpad: drop_in_place(&s1)]; goto merge
        //   lpad (unwind-only): drop_in_place(&s1); _Unwind_Resume(exc); trap
        //   merge: ptr = phi(entry: ptr_fast, slow: ptr_slow); MemCpy(ptr, &s1, 896); ret ptr
        let mut f = SsaFn::new(0, "_w76_arena_896b".into());
        let b_entry = f.new_block();
        let b_slow = f.new_block();
        let b_merge = f.new_block();
        let b_lpad = f.new_block();
        f.blocks[b_slow.index()].is_cold = true;
        f.blocks[b_lpad.index()].is_cold = true;

        let self_p = f.new_val(Ty::Ptr);
        let arg_p = f.new_val(Ty::Ptr);
        let ptr_fast = f.new_val(Ty::Ptr);
        let need_grow = f.new_val(Ty::I8);
        let s0 = f.new_slot(896, 8, 0);
        let s1 = f.new_slot(896, 8, 896);
        let p_s0 = f.new_val(Ty::Ptr);
        let p_s1 = f.new_val(Ty::Ptr);
        let ptr_slow = f.new_val(Ty::Ptr);
        let ptr_phi = f.new_val(Ty::Ptr);
        let exc = f.new_val(Ty::Ptr);

        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, self_p),
            (AbiReg::Gpr(1), Ty::Ptr, arg_p),
            (AbiReg::Gpr(2), Ty::Ptr, ptr_fast),
            (AbiReg::Gpr(3), Ty::I8, need_grow),
        ];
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

        f.blocks[b_slow.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: vec![(AbiReg::Gpr(0), Ty::Ptr, self_p)],
            rets: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr_slow)],
            lpad: Some(b_lpad),
            lpad_catch: false,
        }))];
        f.blocks[b_slow.index()].term = Terminator::Jump(b_merge);

        f.blocks[b_merge.index()].phis = vec![crate::ir::Phi {
            dst: ptr_phi,
            ty: Ty::Ptr,
            args: vec![(b_entry, ptr_fast), (b_slow, ptr_slow)],
        }];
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

        // 1. First bounce `s0` is completely dead (`s0 -> s1` collapsed to `arg_p -> s1`)!
        assert!(f.slots[s0.index()].dead, "896B bounce slot s0 must be dead!");
        // 2. Entry block must have ZERO `MemCpy`s (sunk into `b_slow` only)!
        assert!(
            !f.blocks[b_entry.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { .. })),
            "entry block must do ZERO stack bounce copies on hot path: {:?}",
            f.blocks[b_entry.index()].insts
        );
        // 3. Hot `fast_bb` (else target of `b_entry`) must copy directly `arg_p -> ptr_fast`!
        let fast_bb = match f.blocks[b_entry.index()].term {
            Terminator::BrIf { else_bb, .. } => else_bb,
            _ => panic!("expected BrIf"),
        };
        assert_ne!(fast_bb, b_merge);
        assert!(
            f.blocks[fast_bb.index()]
                .insts
                .iter()
                .any(|i| matches!(*i, Inst::MemCpy { dst, src, len: 896 } if dst == ptr_fast && src == arg_p)),
            "hot path must copy 896B directly from arg_p -> ptr_fast: {:?}",
            f.blocks[fast_bb.index()].insts
        );
        // 4. Cold `b_slow` must save `arg_p -> &s1` before `grow()`!
        assert!(
            matches!(f.blocks[b_slow.index()].insts.first(), Some(Inst::MemCpy { src, len: 896, .. }) if *src == arg_p),
            "cold grow block must preserve arg_p -> &s1 before grow(): {:?}",
            f.blocks[b_slow.index()].insts
        );

        // Part 2: Local initialized slot `s_init` (written via SlotStore) bounced into `s_tmp` with unwind-only
        // `drop_in_place(&s_tmp)` across `grow()`: `elide_forward_copies` must rewrite `drop_in_place(&s_tmp)` ->
        // `drop_in_place(&s_init)` and kill `s_tmp` completely!
        let mut f2 = SsaFn::new(1, "_w76_arena_lpad_rewrite".into());
        let e2 = f2.new_block();
        let sl2 = f2.new_block();
        let m2 = f2.new_block();
        let lp2 = f2.new_block();
        f2.blocks[sl2.index()].is_cold = true;
        f2.blocks[lp2.index()].is_cold = true;
        let sp2 = f2.new_val(Ty::Ptr);
        let pf2 = f2.new_val(Ty::Ptr);
        let ng2 = f2.new_val(Ty::I8);
        let v_init = f2.new_val(Ty::I64);
        let s_init = f2.new_slot(896, 8, 0);
        let s_tmp = f2.new_slot(896, 8, 896);
        let p_init = f2.new_val(Ty::Ptr);
        let p_tmp = f2.new_val(Ty::Ptr);
        let ps2 = f2.new_val(Ty::Ptr);
        let phi2 = f2.new_val(Ty::Ptr);
        let exc2 = f2.new_val(Ty::Ptr);
        f2.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, sp2),
            (AbiReg::Gpr(1), Ty::Ptr, pf2),
            (AbiReg::Gpr(2), Ty::I8, ng2),
            (AbiReg::Gpr(3), Ty::I64, v_init),
        ];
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
        f2.blocks[sl2.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: vec![(AbiReg::Gpr(0), Ty::Ptr, sp2)],
            rets: vec![(AbiReg::Gpr(0), Ty::Ptr, ps2)],
            lpad: Some(lp2),
            lpad_catch: false,
        }))];
        f2.blocks[sl2.index()].term = Terminator::Jump(m2);
        f2.blocks[m2.index()].phis = vec![crate::ir::Phi {
            dst: phi2,
            ty: Ty::Ptr,
            args: vec![(e2, pf2), (sl2, ps2)],
        }];
        f2.blocks[m2.index()].insts = vec![Inst::MemCpy { dst: phi2, src: p_tmp, len: 896 }];
        f2.blocks[m2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, phi2)]);
        f2.blocks[lp2.index()].insts = vec![
            Inst::Param { dst: exc2, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_tmp)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, exc2)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f2.blocks[lp2.index()].term = Terminator::Trap;

        assert!(elide_copies(&mut f2, None));
        f2.verify().expect("valid SSA after lpad drop_in_place rewrite");
        assert!(f2.slots[s_tmp.index()].dead, "bounce slot s_tmp must be dead after lpad rewrite!");
        assert!(
            f2.blocks[lp2.index()]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(2) && ci.args[0].2 == p_init)),
            "unwind lpad drop_in_place must be rewritten to &s_init: {:?}",
            f2.blocks[lp2.index()].insts
        );
    }

    #[test]
    fn wave77_middle_arena_896b_same_frame_slot_triple_copy_to_zero_bounce() {
        // Exact `middle::Arena::alloc<TypeckResults, IsNotCopy>` CFG observed in W76 `rustc-main`:
        // - Single shared `lift.rs` frame slot `s0` (`1792B` = `[sp+0..896)` + `[sp+896..1792)`).
        // - `entry`: `MemCpy(&s0+0, x1, 896)`, load `ptr`/`end` from `self + 0x200`/`0x208`, `b.eq slow_grow`.
        // - `slow_grow` (cold): `TypedArena::grow(self, 1)` [lpad: `drop_glue(&s0+0)`]; `Jump(merge)`.
        // - `merge`: `ptr = load [self+0x200]`; `store ptr+896 -> [self+0x200]`;
        //            `SlotCopy(s0+896, s0+0, 896)`; `MemCpy(ptr, &s0+896, 896)`; `Ret(ptr)`.
        let mut f = SsaFn::new(0, "_w77_middle_arena_896b".into());
        let b_entry = f.new_block();
        let b_slow = f.new_block();
        let b_merge = f.new_block();
        let b_lpad = f.new_block();
        f.blocks[b_slow.index()].is_cold = true;
        f.blocks[b_lpad.index()].is_cold = true;

        let self_p = f.new_val(Ty::Ptr);
        let arg_p = f.new_val(Ty::Ptr);
        let s_frame = f.new_slot(1792, 8, 0);
        let p_s0 = f.new_val(Ty::Ptr);
        let p_s1 = f.new_val(Ty::Ptr);
        let ptr_field = f.new_val(Ty::Ptr);
        let end_field = f.new_val(Ty::Ptr);
        let cur_ptr = f.new_val(Ty::Ptr);
        let cur_end = f.new_val(Ty::Ptr);
        let ptr_m = f.new_val(Ty::Ptr);
        let ptr_next = f.new_val(Ty::Ptr);
        let one = f.new_val(Ty::I64);
        let exc = f.new_val(Ty::Ptr);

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
        f.blocks[b_entry.index()].term = Terminator::BrICmp {
            ty: Ty::Ptr,
            op: crate::ir::ICmpOp::Eq,
            lhs: cur_ptr,
            rhs: cur_end,
            then_bb: b_slow,
            else_bb: b_merge,
        };

        f.blocks[b_slow.index()].insts = vec![
            Inst::Const { dst: one, ty: Ty::I64, val: 1 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, self_p), (AbiReg::Gpr(1), Ty::I64, one)],
                rets: vec![],
                lpad: Some(b_lpad),
                lpad_catch: false,
            })),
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
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_s0)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, exc)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f.blocks[b_lpad.index()].term = Terminator::Trap;

        assert!(elide_copies(&mut f, None));
        f.verify().expect("valid SSA after 896B same-frame-slot elision + cold-edge sink");

        // 1. Same-slot bounce `SlotCopy(s_frame+896, s_frame+0, 896)` must be GONE everywhere!
        assert!(
            !f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::SlotCopy { .. })),
            "896B same-frame-slot bounce SlotCopy must be completely eliminated!"
        );
        // 2. Entry block must do ZERO `MemCpy`s on the hot path!
        assert!(
            !f.blocks[b_entry.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { .. })),
            "entry block must do ZERO stack copies on hot path: {:?}",
            f.blocks[b_entry.index()].insts
        );
        // 3. Hot `fast_bb` must copy 896B directly `arg_p -> ptr_fast`!
        let fast_bb = match f.blocks[b_entry.index()].term {
            Terminator::BrICmp { else_bb, .. } => else_bb,
            _ => panic!("expected BrICmp"),
        };
        assert_ne!(fast_bb, b_merge);
        assert!(
            f.blocks[fast_bb.index()]
                .insts
                .iter()
                .any(|i| matches!(*i, Inst::MemCpy { src, len: 896, .. } if src == arg_p)),
            "hot path must copy 896B directly from arg_p -> arena ptr: {:?}",
            f.blocks[fast_bb.index()].insts
        );
    }

    #[test]
    fn wave77_hir_arena_64b_retry_loop_peels_to_zero_bounce() {
        // Exact `hir::Arena::alloc<Expr, IsCopy>` retry-loop CFG (`entry -> header -> check2 -> write`, `slow -> header`):
        let mut f = SsaFn::new(0, "_w77_hir_arena_64b".into());
        let b_entry = f.new_block();
        let b_hdr = f.new_block();
        let b_chk2 = f.new_block();
        let b_write = f.new_block();
        let b_slow = f.new_block();
        f.blocks[b_slow.index()].is_cold = true;

        let self_p = f.new_val(Ty::Ptr);
        let arg_p = f.new_val(Ty::Ptr);
        let s0 = f.new_slot(64, 8, 0);
        let p_s0 = f.new_val(Ty::Ptr);
        let end_field = f.new_val(Ty::Ptr);
        let start_v = f.new_val(Ty::I64);
        let end_v = f.new_val(Ty::I64);
        let c64 = f.new_val(Ty::I64);
        let sub_v = f.new_val(Ty::I64);
        let ovf_v = f.new_val(Ty::I8);
        let aln_v = f.new_val(Ty::I64);
        let ptr_v = f.new_val(Ty::Ptr);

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
            Inst::IntOvf {
                dst_val: sub_v,
                dst_ovf: ovf_v,
                ty: Ty::I64,
                op: crate::ir::OvfOp::SubU,
                lhs: end_v,
                rhs: c64,
            },
        ];
        f.blocks[b_hdr.index()].term = Terminator::BrIf { cond: ovf_v, then_bb: b_slow, else_bb: b_chk2 };

        f.blocks[b_chk2.index()].insts = vec![Inst::IntBinImm {
            dst: aln_v,
            ty: Ty::I64,
            op: IntBinOp::And,
            lhs: sub_v,
            imm: !7u64,
        }];
        f.blocks[b_chk2.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: crate::ir::ICmpOp::UGt,
            lhs: start_v,
            rhs: aln_v,
            then_bb: b_slow,
            else_bb: b_write,
        };

        f.blocks[b_write.index()].insts = vec![
            Inst::Bitcast { dst: ptr_v, dst_ty: Ty::Ptr, src: aln_v },
            Inst::Store { ty: Ty::Ptr, ptr: end_field, off: 0, val: ptr_v },
            Inst::MemCpy { dst: ptr_v, src: p_s0, len: 64 },
        ];
        f.blocks[b_write.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ptr_v)]);

        f.blocks[b_slow.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: vec![(AbiReg::Gpr(0), Ty::Ptr, self_p)],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        }))];
        f.blocks[b_slow.index()].term = Terminator::Jump(b_hdr);

        assert!(elide_copies(&mut f, None));
        f.verify().expect("valid SSA after hir::Arena 64B retry-loop peel + cold-edge copy sink");

        // 1. Entry block has ZERO `MemCpy`s and jumps to peeled `fast_hdr`!
        assert!(
            !f.blocks[b_entry.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { .. })),
            "entry block must have ZERO stack bounce copies!"
        );
        let fast_hdr = match f.blocks[b_entry.index()].term {
            Terminator::Jump(bb) => bb,
            _ => panic!("expected Jump(fast_hdr)"),
        };
        assert_ne!(fast_hdr, b_hdr);
        let fast_chk2 = match f.blocks[fast_hdr.index()].term {
            Terminator::BrIf { else_bb, .. } => else_bb,
            _ => panic!("expected BrIf in fast_hdr"),
        };
        let fast_write = match f.blocks[fast_chk2.index()].term {
            Terminator::BrICmp { else_bb, .. } => else_bb,
            _ => panic!("expected BrICmp in fast_chk2"),
        };
        // 2. `fast_write` must hoist all 4 `VecLoad`s from `arg_p` BEFORE `Store` and emit 4 `VecStore`s with ZERO stack reads!
        let fw = &f.blocks[fast_write.index()].insts;
        let first_store = fw.iter().position(|i| matches!(i, Inst::Store { .. })).expect("bump store");
        let n_vloads_before_store =
            fw[..first_store].iter().filter(|i| matches!(i, Inst::VecLoad { ptr, .. } if *ptr == arg_p)).count();
        let n_vstores_after_store = fw[first_store + 1..].iter().filter(|i| matches!(i, Inst::VecStore { .. })).count();
        assert_eq!(n_vloads_before_store, 4, "all 4 16B VecLoads must execute BEFORE the bump Store: {:?}", fw);
        assert_eq!(n_vstores_after_store, 4, "all 4 16B VecStores must execute AFTER the bump Store: {:?}", fw);
        assert!(
            !fw.iter().any(|i| matches!(i, Inst::MemCpy { .. })),
            "fast_write must have zero MemCpy stack reads!"
        );
    }

    #[test]
    fn wave77_mem_opt_soundness_drop_flag_merge_clean_diamond_and_lpad_dse() {
        // Part 1 (exact `bind_peeled` `sp+0xbe`/`sp+0xc0` miscompile!):
        // `B0` loads `s_flag`, `B1` performs the SOLE `SlotStore(s_flag, 0)` (`slot_write_cnt == 1`),
        // `B_merge` reloads `s_flag`: `clear_on_merge` MUST NOT retain `B0`'s pre-store `SlotLoad`!
        {
            let mut f = SsaFn::new(0, "_w77_drop_flag_merge".into());
            let b0 = f.new_block();
            let b1 = f.new_block();
            let bm = f.new_block();
            let cond = f.new_val(Ty::I8);
            let s_flag = f.new_slot(1, 1, 0);
            let v0 = f.new_val(Ty::I8);
            let z = f.new_val(Ty::I8);
            let v1 = f.new_val(Ty::I8);
            let sum = f.new_val(Ty::I8);
            f.params = vec![(AbiReg::Gpr(0), Ty::I8, cond)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: cond, ty: Ty::I8, reg: AbiReg::Gpr(0) },
                Inst::SlotLoad { dst: v0, ty: Ty::I8, slot: s_flag, off: 0 },
            ];
            f.blocks[b0.index()].term = Terminator::BrIf { cond, then_bb: b1, else_bb: bm };
            f.blocks[b1.index()].insts = vec![
                Inst::Const { dst: z, ty: Ty::I8, val: 0 },
                Inst::SlotStore { slot: s_flag, off: 0, ty: Ty::I8, val: z },
            ];
            f.blocks[b1.index()].term = Terminator::Jump(bm);
            f.blocks[bm.index()].insts = vec![
                Inst::SlotLoad { dst: v1, ty: Ty::I8, slot: s_flag, off: 0 },
                Inst::IntBin { dst: sum, ty: Ty::I8, op: IntBinOp::Add, lhs: v0, rhs: v1 },
            ];
            f.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, sum)]);

            run_with_attrs(&mut f, None);
            f.verify().expect("valid SSA");
            assert!(
                f.blocks[b1.index()].insts.iter().any(|i| matches!(i, Inst::SlotStore { slot, .. } if *slot == s_flag)),
                "B1's drop-flag SlotStore MUST NOT be eliminated!"
            );
            assert!(
                f.blocks[bm.index()].insts.iter().any(|i| matches!(i, Inst::SlotLoad { slot, .. } if *slot == s_flag)),
                "B_merge MUST reload s_flag instead of forwarding stale pre-store v0!"
            );
        }

        // Part 2 (2-hop hidden write bypassing `clean_diamond`):
        // `B0` writes `1`, branches to `B1` (`writes 2 -> B3`) or `B3` (0 writes, `idom = B0`),
        // and `B_merge` has `preds = [B0_alt, B3]` (`idom = B0`): `B_merge` MUST NOT forward `1`!
        {
            let mut f = SsaFn::new(1, "_w77_clean_diamond_2hop".into());
            let b0 = f.new_block();
            let b_left = f.new_block();
            let b1 = f.new_block();
            let b3 = f.new_block();
            let bm = f.new_block();
            let c0 = f.new_val(Ty::I8);
            let c1 = f.new_val(Ty::I8);
            let s = f.new_slot(8, 8, 0);
            let k1 = f.new_val(Ty::I64);
            let k2 = f.new_val(Ty::I64);
            let v_out = f.new_val(Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::I8, c0), (AbiReg::Gpr(1), Ty::I8, c1)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: c0, ty: Ty::I8, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: c1, ty: Ty::I8, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: k1, ty: Ty::I64, val: 1 },
                Inst::SlotStore { slot: s, off: 0, ty: Ty::I64, val: k1 },
            ];
            f.blocks[b0.index()].term = Terminator::BrIf { cond: c0, then_bb: b_left, else_bb: b3 };
            f.blocks[b_left.index()].term = Terminator::BrIf { cond: c1, then_bb: b1, else_bb: bm };
            f.blocks[b1.index()].insts = vec![
                Inst::Const { dst: k2, ty: Ty::I64, val: 2 },
                Inst::SlotStore { slot: s, off: 0, ty: Ty::I64, val: k2 },
            ];
            f.blocks[b1.index()].term = Terminator::Jump(b3);
            f.blocks[b3.index()].term = Terminator::Jump(bm);
            f.blocks[bm.index()].insts = vec![Inst::SlotLoad { dst: v_out, ty: Ty::I64, slot: s, off: 0 }];
            f.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v_out)]);

            run_with_attrs(&mut f, None);
            f.verify().expect("valid SSA");
            assert!(
                f.blocks[b1.index()].insts.iter().any(|i| matches!(i, Inst::SlotStore { slot, .. } if *slot == s)),
                "B1's SlotStore(2) MUST survive 2-hop clean_diamond check!"
            );
            assert!(
                f.blocks[bm.index()].insts.iter().any(|i| matches!(i, Inst::SlotLoad { slot, .. } if *slot == s)),
                "B_merge MUST NOT forward B0's stale 1 past B1's hidden 2-hop write!"
            );
        }

        // Part 3 (`Call [lpad: L]` post-call store leak & DSE kill):
        // `B0`: `SlotStore(s_flag, 1)`, `Call foo() [lpad: L]`, `SlotStore(s_flag, 0)`, `Ret`.
        // `L`: `v = SlotLoad(s_flag)`, `Call drop(v)`, `Trap`.
        {
            let mut f = SsaFn::new(2, "_w77_lpad_store_dse".into());
            let b0 = f.new_block();
            let b_lp = f.new_block();
            f.blocks[b_lp.index()].is_cold = true;
            let s_flag = f.new_slot(1, 1, 0);
            let one = f.new_val(Ty::I8);
            let zero = f.new_val(Ty::I8);
            let v_lp = f.new_val(Ty::I8);
            f.blocks[b0.index()].insts = vec![
                Inst::Const { dst: one, ty: Ty::I8, val: 1 },
                Inst::SlotStore { slot: s_flag, off: 0, ty: Ty::I8, val: one },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(10),
                    args: vec![],
                    rets: vec![],
                    lpad: Some(b_lp),
                    lpad_catch: false,
                })),
                Inst::Const { dst: zero, ty: Ty::I8, val: 0 },
                Inst::SlotStore { slot: s_flag, off: 0, ty: Ty::I8, val: zero },
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![]);
            f.blocks[b_lp.index()].insts = vec![
                Inst::SlotLoad { dst: v_lp, ty: Ty::I8, slot: s_flag, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(11),
                    args: vec![(AbiReg::Gpr(0), Ty::I8, v_lp)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f.blocks[b_lp.index()].term = Terminator::Trap;

            run_with_attrs(&mut f, None);
            f.verify_step().expect("valid SSA");
            // On unwind to `b_lp`, `drop`'s arg MUST be either `one` (pre-call value!) or a live `SlotLoad`, NEVER `zero`!
            let drop_arg = f.blocks[b_lp.index()]
                .insts
                .iter()
                .find_map(|i| match i {
                    Inst::Call(ci) if ci.target == CallTarget::Direct(11) => Some(ci.args[0].2),
                    _ => None,
                })
                .expect("drop call in lpad");
            assert_ne!(drop_arg, zero, "post-call SlotStore(0) MUST NEVER leak into lpad!");
            if drop_arg == v_lp {
                assert!(
                    f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::SlotStore { val, .. } if *val == one)),
                    "pre-call SlotStore(1) MUST NOT be killed by DSE when lpad still loads s_flag!"
                );
            }
        }
    }

    #[test]
    fn wave78_cross_block_unescaped_dse_kills_dead_stores_and_preserves_lpad_reads() {
        let mut f = SsaFn::new(0, "_wave78_xblk_dse".into());
        let b0 = f.new_block();
        let b_ret = f.new_block();
        let b_lp = f.new_block();
        let s_dead_after_call = f.new_slot(8, 8, 0);
        let s_lpad_read = f.new_slot(8, 8, 8);
        let one = f.new_val(Ty::I64);
        let two = f.new_val(Ty::I64);
        let v_lp = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::Const { dst: one, ty: Ty::I64, val: 1 },
            Inst::Const { dst: two, ty: Ty::I64, val: 2 },
            // Written before unwinding call AND read in `b_lp` -> MUST survive!
            Inst::SlotStore { ty: Ty::I64, slot: s_lpad_read, off: 0, val: one },
            // Written before unwinding call, NEVER read in `b_lp` or `b_ret` -> MUST be killed!
            Inst::SlotStore { ty: Ty::I64, slot: s_dead_after_call, off: 0, val: one },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(9),
                args: vec![],
                rets: vec![],
                lpad: Some(b_lp),
                lpad_catch: false,
            })),
            // Post-call write to `s_lpad_read` followed by `Jump(b_ret)` (which never reads `s_lpad_read`) -> MUST be killed!
            Inst::SlotStore { ty: Ty::I64, slot: s_lpad_read, off: 0, val: two },
        ];
        f.blocks[b0.index()].term = Terminator::Jump(b_ret);
        f.blocks[b_ret.index()].term = Terminator::Ret(vec![]);
        f.blocks[b_lp.index()].insts = vec![
            Inst::SlotLoad { dst: v_lp, ty: Ty::I64, slot: s_lpad_read, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(10),
                args: vec![(AbiReg::Gpr(0), Ty::I64, v_lp)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f.blocks[b_lp.index()].term = Terminator::Trap;

        dead_store_elim(&mut f, None);
        f.verify().expect("valid SSA");
        let stores: Vec<(SlotId, Val)> = f.blocks[b0.index()]
            .insts
            .iter()
            .filter_map(|i| match *i {
                Inst::SlotStore { slot, val, .. } => Some((slot, val)),
                _ => None,
            })
            .collect();
        assert_eq!(
            stores,
            vec![(s_lpad_read, one)],
            "only pre-call SlotStore(s_lpad_read, 1) readable by lpad must remain; post-call Jump->Ret store and unread slot store must be killed!"
        );
    }

    #[test]
    fn wave79_kills_unread_stores_below_min_esc_off_on_monolithic_slot() {
        let mut f = SsaFn::new(0, "_w79_min_esc_off_dse".into());
        let b0 = f.new_block();
        let slot = f.new_slot(128, 16, 0);
        f.slots[slot.index()].escaped = true;
        let c1 = f.new_val(Ty::I64);
        let c2 = f.new_val(Ty::I64);
        let c3 = f.new_val(Ty::I64);
        let p_esc = f.new_val(Ty::Ptr);
        let ld = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::Const { dst: c1, ty: Ty::I64, val: 11 },
            Inst::Const { dst: c2, ty: Ty::I64, val: 22 },
            Inst::Const { dst: c3, ty: Ty::I64, val: 33 },
            // Unread dead store strictly below `min_esc_off = 64` -> MUST be killed!
            Inst::SlotStore { ty: Ty::I64, slot, off: 8, val: c1 },
            // Read store below `min_esc_off = 64` -> MUST survive!
            Inst::SlotStore { ty: Ty::I64, slot, off: 16, val: c2 },
            // Store at/above `min_esc_off = 64` -> MUST survive (visible through `p_esc`)!
            Inst::SlotStore { ty: Ty::I64, slot, off: 72, val: c3 },
            Inst::StackAddr { dst: p_esc, slot, off: 64 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_esc)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::SlotLoad { dst: ld, ty: Ty::I64, slot, off: 16 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ld)]);

        assert!(dead_store_elim(&mut f, None));
        f.verify().expect("valid SSA");
        let store_offs: Vec<u32> = f.blocks[b0.index()]
            .insts
            .iter()
            .filter_map(|i| match *i {
                Inst::SlotStore { off, .. } => Some(off),
                _ => None,
            })
            .collect();
        assert_eq!(
            store_offs,
            vec![16, 72],
            "unread store at off=8 (< min_esc_off=64) must vanish while read off=16 and escaped off=72 survive!"
        );
    }

    #[test]
    fn wave81_ptridx_and_phi_derived_slot_addr_not_uncaptured_across_memcpy() {
        // Reproduces `#2080` (`SigIns::from_slice`, `FID=65846`):
        // `SlotStore(buf, 0)` -> `p = PtrIdx(StackAddr(buf), idx, 2)` -> `Call(Ext(_memcpy), [p, src, len])`
        // -> `SlotLoad(buf, 0)` MUST NOT forward `0` across `_memcpy`!
        let mut f = SsaFn::new(0, "_w81_sigins_ptridx_memcpy".into());
        let buf = f.new_slot(32, 4, 0);
        f.slots[buf.index()].escaped = true;
        let b0 = f.new_block();
        let src = f.new_val(Ty::Ptr);
        let idx = f.new_val(Ty::I64);
        let len = f.new_val(Ty::I64);
        let z = f.new_val(Ty::I32);
        let base_p = f.new_val(Ty::Ptr);
        let slice_p = f.new_val(Ty::Ptr);
        let loaded = f.new_val(Ty::I32);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, src),
            (AbiReg::Gpr(1), Ty::I64, idx),
            (AbiReg::Gpr(2), Ty::I64, len),
        ];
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
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, slice_p),
                    (AbiReg::Gpr(1), Ty::Ptr, src),
                    (AbiReg::Gpr(2), Ty::I64, len),
                ],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::SlotLoad { dst: loaded, ty: Ty::I32, slot: buf, off: 0 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, loaded)]);

        let attrs = vec![FnAttrs::default()];
        let ptrs = PtrTable::build(&f);
        assert!(
            !compute_uncaptured_slots(&f, &ptrs, Some(&attrs))[buf.index()],
            "PtrIdx(StackAddr(buf), ...) MUST mark `buf` captured!"
        );
        run_with_attrs(&mut f, Some(&attrs));
        f.verify().expect("valid SSA");
        assert!(
            f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::SlotLoad { slot, .. } if *slot == buf)),
            "SlotLoad(buf) after _memcpy(PtrIdx(StackAddr(buf))) MUST NOT forward 0: {:?}",
            f.blocks[b0.index()].insts
        );

        // 2. Phi-merged slot pointer + non-I64/Ptr Bitcast MUST also mark slot captured!
        let mut f2 = SsaFn::new(1, "_w81_phi_bitcast_cap".into());
        let s_phi = f2.new_slot(8, 8, 0);
        let s_bc = f2.new_slot(8, 8, 8);
        f2.slots[s_phi.index()].escaped = true;
        f2.slots[s_bc.index()].escaped = true;
        let e0 = f2.new_block();
        let e1 = f2.new_block();
        let cond = f2.new_val(Ty::I8);
        let p_in = f2.new_val(Ty::Ptr);
        let sp1 = f2.new_val(Ty::Ptr);
        let sp2 = f2.new_val(Ty::Ptr);
        let bc_f = f2.new_val(Ty::F64);
        let phi_p = f2.new_val(Ty::Ptr);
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
        // 1. `8× SlotStore(I8, 0)` -> `SlotLoad(I64)` (`Group::match_empty_or_deleted` `[0u8; 8]`) AND
        //    `8× SlotStore(I8, 0x80)` -> `SlotLoad(I64)` both fold to single `Const`s and DSE deletes all 16 `strb`s!
        let mut f = SsaFn::new(0, "_w84_composed_8xi8".into());
        let b0 = f.new_block();
        let s0 = f.new_slot(8, 8, 0);
        let s1 = f.new_slot(8, 8, 8);
        let z8 = f.new_val(Ty::I8);
        let h8 = f.new_val(Ty::I8);
        let ld0 = f.new_val(Ty::I64);
        let ld1 = f.new_val(Ty::I64);
        let sum = f.new_val(Ty::I64);
        let mut insts = vec![
            Inst::Const { dst: z8, ty: Ty::I8, val: 0 },
            Inst::Const { dst: h8, ty: Ty::I8, val: 0x80 },
        ];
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
        assert!(
            !f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::SlotStore { .. } | Inst::SlotLoad { .. })),
            "all 16 byte stores and both wide loads must vanish via composed forwarding + DSE: {:?}",
            f.blocks[b0.index()].insts
        );
        assert!(
            f.blocks[b0.index()]
                .insts
                .iter()
                .any(|i| matches!(*i, Inst::Const { ty: Ty::I64, val: 0x8080_8080_8080_8080, .. })),
            "8x 0x80 byte stores must fold to Const(0x8080_8080_8080_8080): {:?}",
            f.blocks[b0.index()].insts
        );

        // 2. Cross-block DSE kills a dead store to an uncaptured escaped slot after its last `no_capture` call!
        let mut f2 = SsaFn::new(1, "_w84_uncap_dse".into());
        let e0 = f2.new_block();
        let e1 = f2.new_block();
        let su = f2.new_slot(8, 8, 0);
        f2.slots[su.index()].escaped = true;
        let c1 = f2.new_val(Ty::I64);
        let c2 = f2.new_val(Ty::I64);
        let pu = f2.new_val(Ty::Ptr);
        f2.blocks[e0.index()].insts = vec![
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Const { dst: c2, ty: Ty::I64, val: 2 },
            Inst::SlotStore { ty: Ty::I64, slot: su, off: 0, val: c1 },
            Inst::StackAddr { dst: pu, slot: su, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, pu)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f2.blocks[e0.index()].term = Terminator::Jump(e1);
        f2.blocks[e1.index()].insts = vec![
            // Dead store to uncaptured escaped slot after its last call/use -> MUST be deleted!
            Inst::SlotStore { ty: Ty::I64, slot: su, off: 0, val: c2 },
        ];
        f2.blocks[e1.index()].term = Terminator::Ret(vec![]);

        let mut nc_attr = FnAttrs::default();
        nc_attr.no_capture = FnAttrs::ALL_NC_MASK;
        let attrs = vec![nc_attr];
        assert!(dead_store_elim(&mut f2, Some(&attrs)));
        f2.verify().expect("valid SSA");
        assert!(
            f2.blocks[e0.index()].insts.iter().any(|i| matches!(i, Inst::SlotStore { .. })),
            "live pre-call SlotStore must survive!"
        );
        assert!(
            f2.blocks[e1.index()].insts.is_empty(),
            "dead post-call SlotStore on uncaptured escaped slot must be eliminated: {:?}",
            f2.blocks[e1.index()].insts
        );
    }

    #[test]
    fn wave86_partially_captured_and_ro_closure_slot_sret_zero_not_forwarded_past_loop_push() {
        // Regression test for Wave 86 Bug #3 (`FID=74631` `loop_opt::run_licm`):
        // A slot `s` with `slot_min_cap[s] > 24` and `!slot_uncaptured[s]` (either because a sibling
        // object at higher offset `+24` is captured, OR because `&s` is stored into a `READ_ONLY`
        // closure struct) has ZERO direct `SlotStore`s and is mutated ONLY via `Call`s:
        //   B_init:  Vec::with_capacity(s + 0)  (`sret_zero_effect` -> `[s+16] = 0`)
        //   B_hdr:   loop header -> B_push | B_exit
        //   B_push:  Vec::push(s + 0)           (mutates `[s+16]`!) -> B_hdr
        //   B_exit:  SlotLoad(len, s, 16)       MUST NOT fold to `Const(0)`!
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
            let b_init = f.new_block();
            let b_hdr = f.new_block();
            let b_push = f.new_block();
            let b_exit = f.new_block();

            let s = f.new_slot(48, 8, 0);
            f.slots[s.index()].escaped = true;
            let s_cl = f.new_slot(8, 8, 48);
            f.slots[s_cl.index()].escaped = true;

            let cond = f.new_val(Ty::I64);
            let p_vec = f.new_val(Ty::Ptr);
            let p_hi = f.new_val(Ty::Ptr);
            let p_cl = f.new_val(Ty::Ptr);
            let cl_ret = f.new_val(Ty::I32);
            let len_out = f.new_val(Ty::I64);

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
                // Case 0: sibling object at `+24` captured by unknown callee -> `slot_min_cap[s] == 24`,
                // `slot_uncaptured[s] == false`!
                init_insts.push(Inst::StackAddr { dst: p_hi, slot: s, off: 24 });
                init_insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2), // unknown_cap
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_hi)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })));
            } else {
                // Case 1: `&s` stored into a `READ_ONLY` non-ptr-returning closure struct ->
                // `slot_min_cap[s] == u32::MAX`, `slot_uncaptured[s] == false`!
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

            f.blocks[b_hdr.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: crate::ir::ICmpOp::Ne,
                lhs: cond,
                imm: 0,
                then_bb: b_push,
                else_bb: b_exit,
            };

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

        // 1. Positive: `Load(Ptr(heap_p), 0)` & `LoadIdx(Param(slice_p), idx)` survive `SlotStore`/`Store` to the
        //    uncaptured prefix `[0..32)` of escaped `frame_slot` `s_esc`, survive `WRITES_G0_G8_ONLY` call on `[0..24)`,
        //    AND survive a 1-hop diamond whose arm writes ONLY to `[0..32)` — while redundant `Store(p, 8, x)` is dropped!
        {
            let mut f = SsaFn::new(0, "_w89_disjoint_pos".into());
            let b0 = f.new_block();
            let b1 = f.new_block();
            let b2 = f.new_block();
            let s_esc = f.new_slot(48, 8, 0);
            f.slots[s_esc.index()].escaped = true;

            let p_tcx = f.new_val(Ty::Ptr);
            let p_slice = f.new_val(Ty::Ptr);
            let idx = f.new_val(Ty::I64);
            let cond = f.new_val(Ty::I64);
            let heap_p = f.new_val(Ty::Ptr);
            let p_hi = f.new_val(Ty::Ptr);
            let p_vec = f.new_val(Ty::Ptr);
            let c7 = f.new_val(Ty::I64);
            let h1 = f.new_val(Ty::I64);
            let h2 = f.new_val(Ty::I64);
            let h3 = f.new_val(Ty::I64);
            let idx1 = f.new_val(Ty::I64);
            let idx2 = f.new_val(Ty::I64);
            let sl_v = f.new_val(Ty::I64);
            let sum1 = f.new_val(Ty::I64);
            let sum2 = f.new_val(Ty::I64);
            let sum3 = f.new_val(Ty::I64);

            f.params = vec![
                (AbiReg::Gpr(0), Ty::Ptr, p_tcx),
                (AbiReg::Gpr(1), Ty::Ptr, p_slice),
                (AbiReg::Gpr(2), Ty::I64, idx),
                (AbiReg::Gpr(3), Ty::I64, cond),
            ];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p_tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: p_slice, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(3) },
                Inst::Const { dst: c7, ty: Ty::I64, val: 7 },
                // Capture ONLY offset +32 so `slot_min_cap[s_esc] == 32`.
                Inst::StackAddr { dst: p_hi, slot: s_esc, off: 32 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_hi)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
                // Load heap pointer (`MemBase::Ptr(heap_p)`) from `p_tcx` + redundant writeback store.
                Inst::Load { dst: heap_p, ty: Ty::Ptr, ptr: p_tcx, off: 8 },
                Inst::Store { ty: Ty::Ptr, ptr: p_tcx, off: 8, val: heap_p },
                // Load `h1 = *heap_p` and `idx1 = p_slice[idx]`.
                Inst::Load { dst: h1, ty: Ty::I64, ptr: heap_p, off: 0 },
                Inst::LoadIdx { dst: idx1, ty: Ty::I64, base: p_slice, idx, scale: 3 },
                // Write into uncaptured prefix `[0..24)` of escaped `s_esc` AND call `WRITES_G0_G8_ONLY` on `[0..24)`.
                Inst::SlotStore { ty: Ty::I64, slot: s_esc, off: 0, val: c7 },
                Inst::StackAddr { dst: p_vec, slot: s_esc, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(0), // with_cap (WRITES_G0_G8_ONLY, 24B)
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_vec)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
                // Must CSE `h2 -> h1` and `idx2 -> idx1`, while `sl_v` MUST NOT forward `c7` across `with_cap`!
                Inst::Load { dst: h2, ty: Ty::I64, ptr: heap_p, off: 0 },
                Inst::LoadIdx { dst: idx2, ty: Ty::I64, base: p_slice, idx, scale: 3 },
                Inst::SlotLoad { dst: sl_v, ty: Ty::I64, slot: s_esc, off: 0 },
            ];
            f.blocks[b0.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: crate::ir::ICmpOp::Ne,
                lhs: cond,
                imm: 0,
                then_bb: b1,
                else_bb: b2,
            };
            // 1-hop diamond arm writes ONLY to uncaptured `s_esc+8`.
            f.blocks[b1.index()].insts = vec![Inst::SlotStore { ty: Ty::I64, slot: s_esc, off: 8, val: h1 }];
            f.blocks[b1.index()].term = Terminator::Jump(b2);
            f.blocks[b2.index()].insts = vec![
                // Must CSE `h3 -> h1` across the uncaptured-only diamond!
                Inst::Load { dst: h3, ty: Ty::I64, ptr: heap_p, off: 0 },
                Inst::IntBin { dst: sum1, ty: Ty::I64, op: IntBinOp::Add, lhs: h2, rhs: idx2 },
                Inst::IntBin { dst: sum2, ty: Ty::I64, op: IntBinOp::Add, lhs: sum1, rhs: h3 },
                Inst::IntBin { dst: sum3, ty: Ty::I64, op: IntBinOp::Add, lhs: sum2, rhs: sl_v },
            ];
            f.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum3)]);

            assert!(run_with_attrs(&mut f, Some(&attrs)));
            f.verify().expect("valid SSA");
            assert!(
                !f.blocks[b0.index()].insts.iter().any(|i| matches!(*i, Inst::Store { ptr, off: 8, .. } if ptr == p_tcx)),
                "redundant writeback Store(p_tcx, 8, heap_p) must be eliminated"
            );
            assert!(
                !f.blocks[b0.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == h2)),
                "h2 must be CSE'd across uncaptured SlotStore + WRITES_G0_G8_ONLY call"
            );
            assert!(
                !f.blocks[b0.index()].insts.iter().any(|i| matches!(*i, Inst::LoadIdx { dst, .. } if dst == idx2)),
                "idx2 must be CSE'd across uncaptured SlotStore + WRITES_G0_G8_ONLY call"
            );
            assert!(
                f.blocks[b0.index()].insts.iter().any(|i| matches!(*i, Inst::SlotLoad { dst, .. } if dst == sl_v)),
                "sl_v in [0..24) MUST NOT forward c7 across with_cap(&mut s_esc+0)"
            );
            assert!(
                !f.blocks[b2.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == h3)),
                "h3 must be CSE'd across uncaptured-only 1-hop diamond"
            );
        }

        // 2. Negative soundness: writing into the CAPTURED suffix `+32` of `s_esc` MUST kill `Load(Ptr(heap_p), 0)`,
        //    and a `WRITES_G0_G8_ONLY` call passing `Param` in `Gpr(0)` MUST kill `Load(Ptr(heap_p), 0)`!
        {
            let mut f = SsaFn::new(1, "_w89_disjoint_neg".into());
            let b0 = f.new_block();
            let s_esc = f.new_slot(48, 8, 0);
            f.slots[s_esc.index()].escaped = true;
            let p_tcx = f.new_val(Ty::Ptr);
            let heap_p = f.new_val(Ty::Ptr);
            let p_hi = f.new_val(Ty::Ptr);
            let c9 = f.new_val(Ty::I64);
            let h1 = f.new_val(Ty::I64);
            let h2 = f.new_val(Ty::I64);
            let h3 = f.new_val(Ty::I64);
            let s1 = f.new_val(Ty::I64);
            let s2 = f.new_val(Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_tcx)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p_tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: c9, ty: Ty::I64, val: 9 },
                Inst::StackAddr { dst: p_hi, slot: s_esc, off: 32 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_hi)],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, heap_p)],
                    lpad: None,
                    lpad_catch: false,
                })),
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
            assert!(
                f.blocks[b0.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == h2)),
                "h2 MUST survive after store to captured suffix s_esc+32"
            );
            assert!(
                f.blocks[b0.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == h3)),
                "h3 MUST survive after WRITES_G0_G8_ONLY call taking Param(p_tcx)"
            );
        }

        // 3. Backward DSE across disjoint uncaptured `SlotLoad`: `Store(heap_p, 0, v1); SlotLoad(s_esc, 0); Store(heap_p, 0, v2)`
        //    must eliminate the dead first store!
        {
            let mut f = SsaFn::new(2, "_w89_dse_disjoint".into());
            let b0 = f.new_block();
            let s_esc = f.new_slot(48, 8, 0);
            f.slots[s_esc.index()].escaped = true;
            let p_tcx = f.new_val(Ty::Ptr);
            let heap_p = f.new_val(Ty::Ptr);
            let p_hi = f.new_val(Ty::Ptr);
            let v1 = f.new_val(Ty::I64);
            let v2 = f.new_val(Ty::I64);
            let sl = f.new_val(Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_tcx)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p_tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: v1, ty: Ty::I64, val: 11 },
                Inst::Const { dst: v2, ty: Ty::I64, val: 22 },
                Inst::StackAddr { dst: p_hi, slot: s_esc, off: 32 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_hi)],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, heap_p)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Store { ty: Ty::I64, ptr: heap_p, off: 0, val: v1 },
                Inst::SlotLoad { dst: sl, ty: Ty::I64, slot: s_esc, off: 0 },
                Inst::Store { ty: Ty::I64, ptr: heap_p, off: 0, val: v2 },
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sl)]);

            assert!(run_with_attrs(&mut f, Some(&attrs)));
            f.verify().expect("valid SSA");
            assert_eq!(
                f.blocks[b0.index()].insts.iter().filter(|i| matches!(i, Inst::Store { .. })).count(),
                1,
                "first Store(heap_p, 0, v1) must be eliminated by DSE across disjoint uncaptured SlotLoad"
            );
        }
    }

    #[test]
    fn wave90_domtree_multiblock_readonly_path_and_loop_load_cse_with_soundness_guards() {
        let unknown_write = FnAttrs::default();
        let attrs = vec![unknown_write];

        // 1. 3-hop nested `if/else` tree + later opaque writing Call (`fn_readonly_heap == false`):
        //    - `B0` loads `x1 = Load(Param(tcx), 16)`, `h1 = Load(Ptr(heap_p), 0)`, `s1 = SlotLoad(s0, 0)`.
        //    - `B2` writes ONLY disjoint uncaptured `SlotStore(s0, 8, c7)`.
        //    - `B3` writes `Store(Param(tcx), 24, c7)` (disjoint offset `+24` on `tcx` -> kills `heap_p`,
        //      but MUST preserve BOTH `Load(Param(tcx), 16)` AND `SlotLoad(s0, 0)`!).
        //    - `B_merge` reloads all three, then jumps to `B_after` which calls `unknown_write`.
        for write_tcx_24 in [true, false] {
            let mut f = SsaFn::new(0, format!("_w90_3hop_tcx_{write_tcx_24}"));
            let b0 = f.new_block();
            let b1 = f.new_block();
            let b2 = f.new_block();
            let b3 = f.new_block();
            let b4 = f.new_block();
            let bm = f.new_block();
            let ba = f.new_block();
            let s0 = f.new_slot(16, 8, 0);

            let tcx = f.new_val(Ty::Ptr);
            let c1 = f.new_val(Ty::I64);
            let c2 = f.new_val(Ty::I64);
            let heap_p = f.new_val(Ty::Ptr);
            let c7 = f.new_val(Ty::I64);
            let x1 = f.new_val(Ty::I64);
            let h1 = f.new_val(Ty::I64);
            let s1 = f.new_val(Ty::I64);
            let x2 = f.new_val(Ty::I64);
            let h2 = f.new_val(Ty::I64);
            let s2 = f.new_val(Ty::I64);
            let t1 = f.new_val(Ty::I64);
            let t2 = f.new_val(Ty::I64);

            f.params = vec![
                (AbiReg::Gpr(0), Ty::Ptr, tcx),
                (AbiReg::Gpr(1), Ty::I64, c1),
                (AbiReg::Gpr(2), Ty::I64, c2),
            ];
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
            f.blocks[b0.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: crate::ir::ICmpOp::Ne,
                lhs: c1,
                imm: 0,
                then_bb: b1,
                else_bb: b3,
            };
            f.blocks[b1.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: crate::ir::ICmpOp::Ne,
                lhs: c2,
                imm: 0,
                then_bb: b2,
                else_bb: b4,
            };
            f.blocks[b2.index()].insts = vec![Inst::SlotStore { ty: Ty::I64, slot: s0, off: 8, val: c7 }];
            f.blocks[b2.index()].term = Terminator::Jump(bm);
            if write_tcx_24 {
                f.blocks[b3.index()].insts = vec![Inst::Store { ty: Ty::I64, ptr: tcx, off: 24, val: c7 }];
            }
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
            f.blocks[ba.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, tcx)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            }))];
            f.blocks[ba.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, t2)]);

            assert!(run_with_attrs(&mut f, Some(&attrs)));
            f.verify().expect("valid SSA");
            assert!(
                !f.blocks[bm.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == x2)),
                "write_tcx_24={write_tcx_24}: x2 = Load(Param(tcx), 16) MUST CSE across 3-hop tree!"
            );
            assert!(
                !f.blocks[bm.index()].insts.iter().any(|i| matches!(*i, Inst::SlotLoad { dst, .. } if dst == s2)),
                "write_tcx_24={write_tcx_24}: s2 = SlotLoad(s0, 0) MUST CSE across 3-hop tree!"
            );
            let bm_has_h2 = f.blocks[bm.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == h2));
            if write_tcx_24 {
                assert!(bm_has_h2, "h2 = Load(Ptr(heap_p), 0) MUST NOT CSE across Store(Param(tcx), 24)!");
            } else {
                assert!(!bm_has_h2, "h2 = Load(Ptr(heap_p), 0) MUST CSE across read-only/uncap-slot 3-hop tree!");
            }
        }

        // 2. Negative soundness: 2-hop hidden write `B0 -> B1 (Store(p,0,99)) -> B2 (empty) -> B_merge` MUST kill `Load(p, 0)`!
        {
            let mut f = SsaFn::new(1, "_w90_2hop_hidden_write".into());
            let b0 = f.new_block();
            let b1 = f.new_block();
            let b2 = f.new_block();
            let bm = f.new_block();
            let p = f.new_val(Ty::Ptr);
            let cond = f.new_val(Ty::I64);
            let c99 = f.new_val(Ty::I64);
            let l1 = f.new_val(Ty::I64);
            let l2 = f.new_val(Ty::I64);
            let sum = f.new_val(Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I64, cond)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: c99, ty: Ty::I64, val: 99 },
                Inst::Load { dst: l1, ty: Ty::I64, ptr: p, off: 0 },
            ];
            f.blocks[b0.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: crate::ir::ICmpOp::Ne,
                lhs: cond,
                imm: 0,
                then_bb: b1,
                else_bb: bm,
            };
            f.blocks[b1.index()].insts = vec![Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: c99 }];
            f.blocks[b1.index()].term = Terminator::Jump(b2);
            f.blocks[b2.index()].term = Terminator::Jump(bm);
            f.blocks[bm.index()].insts = vec![
                Inst::Load { dst: l2, ty: Ty::I64, ptr: p, off: 0 },
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: l1, rhs: l2 },
            ];
            f.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);

            run_with_attrs(&mut f, Some(&attrs));
            f.verify().expect("valid SSA");
            assert!(
                f.blocks[bm.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == l2)),
                "2-hop hidden Store(p, 0, 99) MUST kill Load(p, 0) at B_merge!"
            );
        }

        // 3. Loop-header Load CSE vs AtomicLoad spin-loop soundness:
        //    - Without AtomicLoad: `Load(Param(tcx), 16)` in loop header CSEs to preheader even when `B_exit` calls `unknown_write`.
        //    - With AtomicLoad in loop body: `Load(Param(tcx), 16)` in loop header MUST survive!
        for has_atomic in [false, true] {
            let mut f = SsaFn::new(2, format!("_w90_loop_atomic_{has_atomic}"));
            let pre = f.new_block();
            let hdr = f.new_block();
            let body = f.new_block();
            let exit = f.new_block();
            let s0 = f.new_slot(8, 8, 0);
            let tcx = f.new_val(Ty::Ptr);
            let flag = f.new_val(Ty::Ptr);
            let n = f.new_val(Ty::I64);
            let c0 = f.new_val(Ty::I64);
            let pre_ld = f.new_val(Ty::I64);
            let iv = f.new_val(Ty::I64);
            let acc = f.new_val(Ty::I64);
            let hdr_ld = f.new_val(Ty::I64);
            let fl = f.new_val(Ty::I64);
            let acc1 = f.new_val(Ty::I64);
            let iv1 = f.new_val(Ty::I64);
            f.params = vec![
                (AbiReg::Gpr(0), Ty::Ptr, tcx),
                (AbiReg::Gpr(1), Ty::Ptr, flag),
                (AbiReg::Gpr(2), Ty::I64, n),
            ];
            f.blocks[pre.index()].insts = vec![
                Inst::Param { dst: tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: flag, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
                Inst::Load { dst: pre_ld, ty: Ty::I64, ptr: tcx, off: 16 },
            ];
            f.blocks[pre.index()].term = Terminator::Jump(hdr);
            f.blocks[hdr.index()].phis = vec![
                crate::ir::Phi { dst: iv, ty: Ty::I64, args: vec![(pre, c0), (body, iv1)] },
                crate::ir::Phi { dst: acc, ty: Ty::I64, args: vec![(pre, pre_ld), (body, acc1)] },
            ];
            f.blocks[hdr.index()].insts = vec![Inst::Load { dst: hdr_ld, ty: Ty::I64, ptr: tcx, off: 16 }];
            f.blocks[hdr.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: crate::ir::ICmpOp::ULt,
                lhs: iv,
                rhs: n,
                then_bb: body,
                else_bb: exit,
            };
            let mut body_insts = vec![Inst::SlotStore { ty: Ty::I64, slot: s0, off: 0, val: iv }];
            if has_atomic {
                body_insts.push(Inst::AtomicLoad { dst: fl, ty: Ty::I64, ptr: flag, ord: crate::ir::AtomicOrd::Acquire });
            }
            body_insts.push(Inst::IntBin { dst: acc1, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: hdr_ld });
            body_insts.push(Inst::IntBinImm { dst: iv1, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 });
            f.blocks[body.index()].insts = body_insts;
            f.blocks[body.index()].term = Terminator::Jump(hdr);
            f.blocks[exit.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, tcx)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            }))];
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
        // 1. Positive: `MemCpy(s_tmp, src_ptr, 24)` followed by `x = SlotLoad(s_tmp, 8)` and `y = Load(src_ptr, 8)`
        //    must forward `y -> x` via `MemState::copies`, and self-copy `SlotCopy(s_tmp, 0, s_tmp, 0, 16)` is dropped!
        // 2. Negative: modifying `s_tmp+8` invalidates the copy pair so subsequent `Load(src_ptr, 8)` is NOT forwarded!
        let mut f = SsaFn::new(0, "_w91_copy_equiv".into());
        let b0 = f.new_block();
        let s_tmp = f.new_slot(24, 8, 0);
        let src_ptr = f.new_val(Ty::Ptr);
        let dst_p = f.new_val(Ty::Ptr);
        let c5 = f.new_val(Ty::I64);
        let x = f.new_val(Ty::I64);
        let y = f.new_val(Ty::I64);
        let z = f.new_val(Ty::I64);
        let s1 = f.new_val(Ty::I64);
        let s2 = f.new_val(Ty::I64);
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
        assert!(
            !f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::SlotCopy { .. })),
            "self SlotCopy must be eliminated"
        );
        assert!(
            !f.blocks[b0.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == y)),
            "y = Load(src_ptr, 8) after MemCpy + SlotLoad(s_tmp, 8) must forward to x!"
        );
        // `z` must still read `src_ptr+8` (either kept as Load or forwarded to `x` if `y` wasn't recorded? Wait:
        // `y` forwarded to `x` so `src_ptr+8` wasn't clobbered by unescaped `SlotStore(s_tmp, 8, c5)`, hence `z`
        // MUST NOT be `c5`!).
        assert!(
            !matches!(f.blocks[b0.index()].insts.last(), Some(Inst::IntBin { rhs, .. }) if *rhs == c5),
            "SlotStore(s_tmp, 8, c5) MUST NOT poison Load(src_ptr, 8) with c5!"
        );
    }

    #[test]
    fn wave92_unwind_only_lpad_unblocks_domtree_load_cse_and_catching_lpad_blocks_it() {
        // 1. Positive (`is_catching = false`) vs Negative (`is_catching = true`):
        //    `ENTRY`: `x = Load(p, 0)`, `Call(RO, lpad = L_pad)`, `BrIf(cond, b1, b2)`
        //    `b1` / `b2` merge at `m` (`reaches_ret[m] == true`), which loads `y = Load(p, 0)` and returns `x + y`.
        //    - When `L_pad` is unwind-only (`!is_catching`, `Unreachable`), NO unwind path can ever reach `m`, so
        //      DomTree multi-block Load CSE MUST eliminate `y -> x` (leaving 1 `Load`)!
        //    - When `L_pad` is a catching pad (`is_catching`, writes `Store(p, 0, 99)` and jumps to `m`), `mem_opt`
        //      MUST NOT CSE `y -> x` (2 `Load`s remain)!
        for is_catching in [false, true] {
            let mut f = SsaFn::new(0, "_w92_lpad_cse".into());
            let b0 = f.new_block();
            let b1 = f.new_block();
            let b2 = f.new_block();
            let bm = f.new_block();
            let lpad = f.new_block();
            let s_local = f.new_slot(8, 8, 0);
            let p = f.new_val(Ty::Ptr);
            let cond = f.new_val(Ty::I64);
            let x = f.new_val(Ty::I64);
            let y = f.new_val(Ty::I64);
            let sum = f.new_val(Ty::I64);
            let c1 = f.new_val(Ty::I64);
            let c99 = f.new_val(Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I64, cond)];
            let mut attrs = vec![FnAttrs::default(); 2];
            attrs[1] = FnAttrs { bits: FnAttrs::READ_ONLY, ..FnAttrs::default() };

            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Load { dst: x, ty: Ty::I64, ptr: p, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![],
                    rets: vec![],
                    lpad: Some(lpad),
                    lpad_catch: is_catching,
                })),
            ];
            f.blocks[b0.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: crate::ir::ICmpOp::Eq,
                lhs: cond,
                imm: 0,
                then_bb: b1,
                else_bb: b2,
            };
            f.blocks[b1.index()].insts = vec![
                Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
                Inst::SlotStore { ty: Ty::I64, slot: s_local, off: 0, val: c1 },
            ];
            f.blocks[b1.index()].term = Terminator::Jump(bm);
            f.blocks[b2.index()].term = Terminator::Jump(bm);
            if is_catching {
                f.blocks[lpad.index()].insts = vec![
                    Inst::Const { dst: c99, ty: Ty::I64, val: 99 },
                    Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: c99 },
                ];
                f.blocks[lpad.index()].term = Terminator::Jump(bm);
            } else {
                f.blocks[lpad.index()].term = Terminator::Unreachable;
            }
            f.blocks[bm.index()].insts = vec![
                Inst::Load { dst: y, ty: Ty::I64, ptr: p, off: 0 },
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: x, rhs: y },
            ];
            f.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);

            run_with_attrs(&mut f, Some(&attrs));
            f.verify().expect("valid SSA");
            let n_loads: usize =
                f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::Load { .. })).count();
            if is_catching {
                assert_eq!(n_loads, 2, "catching lpad MUST block DomTree Load CSE across merge!");
            } else {
                assert_eq!(n_loads, 1, "unwind-only drop-glue lpad MUST NOT block DomTree Load CSE across normal merge!");
            }
        }

        // 2. Negative soundness: shared non-returning trap block `bt` (`reaches_ret[bt] == false`) reachable from
        //    BOTH normal post-call store `Store(p, 0, 42)` AND unwind-only `lpad` MUST NOT forward `42` into `bt`!
        let mut f2 = SsaFn::new(0, "_w92_shared_trap_lpad".into());
        let b0 = f2.new_block();
        let b1 = f2.new_block();
        let lpad = f2.new_block();
        let bt = f2.new_block();
        let p = f2.new_val(Ty::Ptr);
        let c42 = f2.new_val(Ty::I64);
        let ld = f2.new_val(Ty::I64);
        f2.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p)];
        let mut attrs = vec![FnAttrs::default(); 2];
        attrs[1] = FnAttrs { bits: FnAttrs::READ_ONLY, ..FnAttrs::default() };
        f2.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![],
                rets: vec![],
                lpad: Some(lpad),
                lpad_catch: false,
            })),
            Inst::Const { dst: c42, ty: Ty::I64, val: 42 },
            Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: c42 },
        ];
        f2.blocks[b0.index()].term = Terminator::Jump(b1);
        f2.blocks[b1.index()].term = Terminator::Jump(bt);
        f2.blocks[lpad.index()].term = Terminator::Jump(bt);
        f2.blocks[bt.index()].insts = vec![
            Inst::Load { dst: ld, ty: Ty::I64, ptr: p, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, ld)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f2.blocks[bt.index()].term = Terminator::Unreachable;

        run_with_attrs(&mut f2, Some(&attrs));
        f2.verify_step().expect("valid SSA");
        assert!(
            f2.blocks[bt.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == ld)),
            "post-call Store(p, 42) MUST NOT forward into shared non-returning trap block reachable via lpad!"
        );
    }

    #[test]
    fn wave92_lookup_narrow_via_copy_forwards_subword_across_slotcopy() {
        let mut f = SsaFn::new(0, "_w92_narrow_copy".into());
        let b0 = f.new_block();
        let s0 = f.new_slot(16, 8, 0);
        let s1 = f.new_slot(16, 8, 0);
        let val64 = f.new_val(Ty::I64);
        let wide = f.new_val(Ty::I64);
        let hi32 = f.new_val(Ty::I32);
        let z64 = f.new_val(Ty::I64);
        let out_sum = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, val64)];
        // Load `s1` as `I64` first, then narrow `SlotLoad(I32, s0, 4)` MUST forward via `lookup_narrow_via_copy`!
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
        let n_slot_loads: usize = f.blocks[b0.index()]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::SlotLoad { .. }))
            .count();
        assert_eq!(
            n_slot_loads, 1,
            "narrow SlotLoad(I32, s0, 4) after SlotCopy + wide SlotLoad(I64, s1, 0) must forward via LShr+Trunc!"
        );
        assert!(
            f.blocks[b0.index()]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::LShr, imm: 32, .. })),
            "expected LShr #32 + Trunc forwarding for upper I32 half"
        );
    }

    #[test]
    fn wave93_nrvo_elide_sret_return_copy_896b_and_soundness_guards() {
        // 1. Positive (has_sret = true) vs Negative 1 (has_sret = false, raw `*mut [u8; 896]` param):
        //    896-byte `TypeckResults`-style local `S` initialized via `no_capture` ctor + `SlotStore` + `SlotLoad`,
        //    copied via `MemCpy(sret, &S, 896)`, followed by `drop_in_place(&mut scratch_vec)` before `Ret`!
        for has_sret in [true, false] {
            let mut f = SsaFn::new(0, "_w93_nrvo_896b".into());
            f.has_sret = has_sret;
            let b0 = f.new_block();
            let s_res = f.new_slot(896, 8, 0);
            let s_scratch = f.new_slot(24, 8, 896);
            let sret = f.new_val(Ty::Ptr);
            let x = f.new_val(Ty::I64);
            let p_res = f.new_val(Ty::Ptr);
            let p_scr = f.new_val(Ty::Ptr);
            let ld = f.new_val(Ty::I64);
            let add1 = f.new_val(Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, sret), (AbiReg::Gpr(1), Ty::I64, x)];
            let mut attrs = vec![FnAttrs::default(); 3];
            // Callee 1: `TypeckResults::new(&mut s_res)` (`no_capture` on Gpr(0)).
            attrs[1] = FnAttrs { no_capture: 1 << 0, ..FnAttrs::default() };
            // Callee 2: `drop_in_place(&mut s_scratch)` (`no_capture` on Gpr(0)).
            attrs[2] = FnAttrs { no_capture: 1 << 0, ..FnAttrs::default() };
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: sret, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::StackAddr { dst: p_res, slot: s_res, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_res)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::SlotStore { ty: Ty::I64, slot: s_res, off: 16, val: x },
                Inst::SlotLoad { dst: ld, ty: Ty::I64, slot: s_res, off: 16 },
                Inst::IntBinImm { dst: add1, ty: Ty::I64, op: IntBinOp::Add, lhs: ld, imm: 1 },
                Inst::SlotStore { ty: Ty::I64, slot: s_res, off: 24, val: add1 },
                Inst::MemCpy { dst: sret, src: p_res, len: 896 },
                Inst::StackAddr { dst: p_scr, slot: s_scratch, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_scr)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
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

        // 2. Positive: 2-hop `S1 -> S2 -> sret` NRVO + disjoint early-return branch (`if err { store sret; ret } else { ... }`).
        {
            let mut f = SsaFn::new(1, "_w93_nrvo_2hop_disjoint".into());
            f.has_sret = true;
            let b0 = f.new_block();
            let b_err = f.new_block();
            let b_ok = f.new_block();
            let s1 = f.new_slot(128, 8, 0);
            let s2 = f.new_slot(128, 8, 128);
            let sret = f.new_val(Ty::Ptr);
            let err_flag = f.new_val(Ty::I64);
            let v = f.new_val(Ty::I64);
            let c0 = f.new_val(Ty::I64);
            let p2 = f.new_val(Ty::Ptr);
            f.params = vec![
                (AbiReg::Gpr(0), Ty::Ptr, sret),
                (AbiReg::Gpr(1), Ty::I64, err_flag),
                (AbiReg::Gpr(2), Ty::I64, v),
            ];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: sret, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: err_flag, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: v, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            ];
            f.blocks[b0.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: crate::ir::ICmpOp::Ne,
                lhs: err_flag,
                imm: 0,
                then_bb: b_err,
                else_bb: b_ok,
            };
            f.blocks[b_err.index()].insts = vec![
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
                Inst::Store { ty: Ty::I64, ptr: sret, off: 0, val: c0 },
            ];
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
            assert!(
                !f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::MemCpy { .. } | Inst::SlotCopy { .. }))),
                "2-hop S1->S2->sret on disjoint branch must collapse to ZERO copies: {:?}",
                f.blocks
            );
            assert!(f.slots[s1.index()].dead && f.slots[s2.index()].dead);
        }

        // 3. Negative 2: post-copy write to `S` before `Ret` MUST block NRVO!
        {
            let mut f = SsaFn::new(2, "_w93_nrvo_post_write_block".into());
            f.has_sret = true;
            let b0 = f.new_block();
            let s = f.new_slot(64, 8, 0);
            let sret = f.new_val(Ty::Ptr);
            let c1 = f.new_val(Ty::I64);
            let c99 = f.new_val(Ty::I64);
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

        // 4. Negative 3: `S` initialized in entry, then branches to either `MemCpy(sret, &S)` or `MemCpy(sret, &S2)`
        //    -> `S` accesses can reach `other_sret_use` (`b_other`) -> MUST block NRVO!
        {
            let mut f = SsaFn::new(3, "_w93_nrvo_overlap_sret_block".into());
            f.has_sret = true;
            let b0 = f.new_block();
            let b_ok = f.new_block();
            let b_other = f.new_block();
            let s1 = f.new_slot(64, 8, 0);
            let s2 = f.new_slot(64, 8, 64);
            let sret = f.new_val(Ty::Ptr);
            let cond = f.new_val(Ty::I64);
            let c1 = f.new_val(Ty::I64);
            let c2 = f.new_val(Ty::I64);
            let p1 = f.new_val(Ty::Ptr);
            let p2 = f.new_val(Ty::Ptr);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, sret), (AbiReg::Gpr(1), Ty::I64, cond)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: sret, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
                Inst::Const { dst: c2, ty: Ty::I64, val: 2 },
                Inst::SlotStore { ty: Ty::I64, slot: s1, off: 0, val: c1 },
                Inst::SlotStore { ty: Ty::I64, slot: s2, off: 0, val: c2 },
            ];
            f.blocks[b0.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: crate::ir::ICmpOp::Eq,
                lhs: cond,
                imm: 0,
                then_bb: b_ok,
                else_bb: b_other,
            };
            f.blocks[b_ok.index()].insts = vec![
                Inst::StackAddr { dst: p1, slot: s1, off: 0 },
                Inst::MemCpy { dst: sret, src: p1, len: 64 },
            ];
            f.blocks[b_ok.index()].term = Terminator::Ret(vec![]);
            f.blocks[b_other.index()].insts = vec![
                Inst::StackAddr { dst: p2, slot: s2, off: 0 },
                Inst::MemCpy { dst: sret, src: p2, len: 64 },
            ];
            f.blocks[b_other.index()].term = Terminator::Ret(vec![]);
            assert!(!elide_sret_return_copy(&mut f, None));
            assert!(!f.slots[s1.index()].dead && !f.slots[s2.index()].dead);
        }
    }

    #[test]
    fn wave94_inlined_arena_alloc_slotcopy_sink_896b_and_steal_mir_3x_to_1x() {
        use crate::ir::{ICmpOp, Phi};

        // 1. Inlined `resolve_type_vars_in_body` 896B `Arena::alloc` pattern:
        //    `SlotCopy(s_arg, s_local, 896)` -> diamond -> non-`Ret` `b_merge` (`MemCpy(ptr, &s_arg, 896); Call(finish, ptr); Ret`).
        //    Must sink `SlotCopy` into cold `b_slow`, split `b_merge` into `b_merge -> cont_bb`, and copy `s_local -> p_fast` ONCE on hot path!
        {
            let mut f = SsaFn::new(0, "_w94_inlined_arena_896b".into());
            let b0 = f.new_block();
            let b_slow = f.new_block();
            let b_lpad = f.new_block();
            let b_merge = f.new_block();
            f.blocks[b_slow.index()].is_cold = true;

            let s_local = f.new_slot(896, 8, 0);
            let s_arg = f.new_slot(896, 8, 896);
            f.slots[s_arg.index()].escaped = true;

            let arena_hdr = f.new_val(Ty::Ptr);
            let c42 = f.new_val(Ty::I64);
            let p_fast = f.new_val(Ty::Ptr);
            let p_end = f.new_val(Ty::Ptr);
            let p_next = f.new_val(Ty::Ptr);
            let p_slow = f.new_val(Ty::Ptr);
            let p_drop = f.new_val(Ty::Ptr);
            let ptr = f.new_val(Ty::Ptr);
            let p_arg = f.new_val(Ty::Ptr);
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
            f.blocks[b0.index()].term = Terminator::BrICmp {
                ty: Ty::Ptr,
                op: ICmpOp::UGt,
                lhs: p_next,
                rhs: p_end,
                then_bb: b_slow,
                else_bb: b_merge,
            };
            f.blocks[b_slow.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(10),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, arena_hdr)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p_slow)],
                lpad: Some(b_lpad),
                lpad_catch: false,
            }))];
            f.blocks[b_slow.index()].term = Terminator::Jump(b_merge);
            f.blocks[b_lpad.index()].insts = vec![
                Inst::StackAddr { dst: p_drop, slot: s_arg, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(11),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_drop)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f.blocks[b_lpad.index()].term = Terminator::Unreachable;
            f.blocks[b_merge.index()].phis = vec![Phi {
                dst: ptr,
                ty: Ty::Ptr,
                args: vec![(b0, p_fast), (b_slow, p_slow)],
            }];
            f.blocks[b_merge.index()].insts = vec![
                Inst::StackAddr { dst: p_arg, slot: s_arg, off: 0 },
                Inst::MemCpy { dst: ptr, src: p_arg, len: 896 },
                // Post-copy continuation inside same function (non-`Ret` inlined `Arena::alloc`!).
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(12),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, fin_res)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, fin_res)]);

            assert!(elide_copies(&mut f, None));
            f.verify().expect("valid SSA after uncaptured 896B forward copy elision");
            // Upgraded `elide_forward_copies` (`slot_min_cap` + `lpad` rewrite) completely deletes `s_arg`!
            assert!(f.slots[s_arg.index()].dead, "s_arg bounce slot must be completely elided");
            assert!(
                !f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::SlotCopy { .. } | Inst::MemCpy { .. })),
                "b0 must have ZERO 896B SlotCopy on hot path: {:?}",
                f.blocks[b0.index()].insts
            );
            assert!(
                f.blocks[b_merge.index()].insts.iter().any(|i| matches!(i, Inst::StackAddr { slot, off: 0, .. } if *slot == s_local))
                    && f.blocks[b_merge.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { dst, len: 896, .. } if *dst == ptr)),
                "b_merge must copy directly from s_local -> ptr once: {:?}",
                f.blocks[b_merge.index()].insts
            );
        }

        // 1b. Inlined non-`Ret` `Arena::alloc` where `src` is an indirect `Param` pointer (so `grow` in `b_slow`
        //     blocks `elide_forward_copies`, forcing `sink_hot_copy_to_cold_branch` `split_cont: true`!).
        {
            let mut f = SsaFn::new(10, "_w94_inlined_arena_split_cont_896b".into());
            let b0 = f.new_block();
            let b_slow = f.new_block();
            let b_lpad = f.new_block();
            let b_merge = f.new_block();
            f.blocks[b_slow.index()].is_cold = true;

            let s_arg = f.new_slot(896, 8, 0);
            f.slots[s_arg.index()].escaped = true;

            let arena_hdr = f.new_val(Ty::Ptr);
            let param_val = f.new_val(Ty::Ptr);
            let p_arg_w = f.new_val(Ty::Ptr);
            let p_fast = f.new_val(Ty::Ptr);
            let p_end = f.new_val(Ty::Ptr);
            let p_next = f.new_val(Ty::Ptr);
            let p_slow = f.new_val(Ty::Ptr);
            let p_drop = f.new_val(Ty::Ptr);
            let ptr = f.new_val(Ty::Ptr);
            let p_arg_r = f.new_val(Ty::Ptr);
            let fin_res = f.new_val(Ty::I64);

            f.params = vec![
                (AbiReg::Gpr(0), Ty::Ptr, arena_hdr),
                (AbiReg::Gpr(1), Ty::Ptr, param_val),
            ];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: arena_hdr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: param_val, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::StackAddr { dst: p_arg_w, slot: s_arg, off: 0 },
                Inst::MemCpy { dst: p_arg_w, src: param_val, len: 896 },
                Inst::Load { dst: p_fast, ty: Ty::Ptr, ptr: arena_hdr, off: 0 },
                Inst::Load { dst: p_end, ty: Ty::Ptr, ptr: arena_hdr, off: 8 },
                Inst::IntBinImm { dst: p_next, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p_fast, imm: 896 },
            ];
            f.blocks[b0.index()].term = Terminator::BrICmp {
                ty: Ty::Ptr,
                op: ICmpOp::UGt,
                lhs: p_next,
                rhs: p_end,
                then_bb: b_slow,
                else_bb: b_merge,
            };
            f.blocks[b_slow.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(10),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, arena_hdr)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p_slow)],
                lpad: Some(b_lpad),
                lpad_catch: false,
            }))];
            f.blocks[b_slow.index()].term = Terminator::Jump(b_merge);
            f.blocks[b_lpad.index()].insts = vec![
                Inst::StackAddr { dst: p_drop, slot: s_arg, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(11),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_drop)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f.blocks[b_lpad.index()].term = Terminator::Unreachable;
            f.blocks[b_merge.index()].phis = vec![Phi {
                dst: ptr,
                ty: Ty::Ptr,
                args: vec![(b0, p_fast), (b_slow, p_slow)],
            }];
            f.blocks[b_merge.index()].insts = vec![
                Inst::StackAddr { dst: p_arg_r, slot: s_arg, off: 0 },
                Inst::MemCpy { dst: ptr, src: p_arg_r, len: 896 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(12),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, fin_res)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, fin_res)]);

            assert!(elide_copies(&mut f, None));
            f.verify().expect("valid SSA after inlined Arena::alloc split_cont sink");
            assert!(
                !f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { .. })),
                "b0 must sink 896B MemCpy into cold b_slow: {:?}",
                f.blocks[b0.index()].insts
            );
            let fast_bb = match f.blocks[b0.index()].term {
                Terminator::BrICmp { else_bb, .. } => else_bb,
                _ => panic!("expected BrICmp in b0"),
            };
            assert_ne!(fast_bb, b_merge, "b0 fast edge must route to fast_bb");
            assert!(
                f.blocks[fast_bb.index()]
                    .insts
                    .iter()
                    .any(|i| matches!(i, Inst::MemCpy { dst, src, len: 896 } if *dst == p_fast && *src == param_val)),
                "fast_bb must copy directly from param_val -> p_fast once: {:?}",
                f.blocks[fast_bb.index()].insts
            );
            let cont_bb = match f.blocks[fast_bb.index()].term {
                Terminator::Jump(c) => c,
                _ => panic!("expected Jump(cont_bb) in fast_bb"),
            };
            assert!(
                f.blocks[cont_bb.index()].phis.iter().any(|p| p.dst == ptr && p.args.len() == 2),
                "cont_bb must preserve live-out ptr Phi: {:?}",
                f.blocks[cont_bb.index()].phis
            );
        }

        // 2. `alloc_steal_mir` 3x 280B -> 1x 280B pattern:
        //    `Steal::new(mir)`: `SlotStore(s_steal, 0, 0)` + `MemCpy(&s_steal+8, param_mir, 280)` ->
        //    `SlotCopy(s_arg, s_steal, 288)` -> diamond (`grow` cold) -> `MemCpy(ptr, &s_arg, 288); Ret(ptr)`.
        {
            let mut f = SsaFn::new(1, "_w94_alloc_steal_mir".into());
            let b0 = f.new_block();
            let b_slow = f.new_block();
            let b_lpad = f.new_block();
            let b_merge = f.new_block();
            f.blocks[b_slow.index()].is_cold = true;

            let s_steal = f.new_slot(288, 8, 0);
            let s_arg = f.new_slot(288, 8, 288);
            f.slots[s_steal.index()].escaped = true;
            f.slots[s_arg.index()].escaped = true;

            let arena_hdr = f.new_val(Ty::Ptr);
            let param_mir = f.new_val(Ty::Ptr);
            let c0 = f.new_val(Ty::I64);
            let p_s8 = f.new_val(Ty::Ptr);
            let p_fast = f.new_val(Ty::Ptr);
            let p_end = f.new_val(Ty::Ptr);
            let p_slow = f.new_val(Ty::Ptr);
            let p_drop = f.new_val(Ty::Ptr);
            let ptr = f.new_val(Ty::Ptr);
            let p_arg = f.new_val(Ty::Ptr);

            f.params = vec![
                (AbiReg::Gpr(0), Ty::Ptr, arena_hdr),
                (AbiReg::Gpr(1), Ty::Ptr, param_mir),
            ];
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
            f.blocks[b0.index()].term = Terminator::BrICmp {
                ty: Ty::Ptr,
                op: ICmpOp::Eq,
                lhs: p_fast,
                rhs: p_end,
                then_bb: b_slow,
                else_bb: b_merge,
            };
            f.blocks[b_slow.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(20),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, arena_hdr)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p_slow)],
                lpad: Some(b_lpad),
                lpad_catch: false,
            }))];
            f.blocks[b_slow.index()].term = Terminator::Jump(b_merge);
            f.blocks[b_lpad.index()].insts = vec![
                Inst::StackAddr { dst: p_drop, slot: s_arg, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(21),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_drop)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f.blocks[b_lpad.index()].term = Terminator::Unreachable;
            f.blocks[b_merge.index()].phis = vec![Phi {
                dst: ptr,
                ty: Ty::Ptr,
                args: vec![(b0, p_fast), (b_slow, p_slow)],
            }];
            f.blocks[b_merge.index()].insts = vec![
                Inst::StackAddr { dst: p_arg, slot: s_arg, off: 0 },
                Inst::MemCpy { dst: ptr, src: p_arg, len: 288 },
            ];
            f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)]);

            assert!(elide_copies(&mut f, None));
            f.verify().expect("valid SSA after Steal::new split + cold sink");
            assert!(f.slots[s_steal.index()].dead, "s_steal bounce slot must be completely dead");
            assert!(
                !f.blocks[b0.index()].insts.iter().any(|i| matches!(
                    i,
                    Inst::MemCpy { .. } | Inst::SlotCopy { .. } | Inst::SlotStore { .. }
                )),
                "b0 hot path must have ZERO stack copies/header stores: {:?}",
                f.blocks[b0.index()].insts
            );
            let fast_bb = match f.blocks[b0.index()].term {
                Terminator::BrICmp { else_bb, .. } => else_bb,
                _ => panic!("expected BrICmp in b0"),
            };
            let fast_copies: Vec<_> = f.blocks[fast_bb.index()]
                .insts
                .iter()
                .filter(|i| matches!(i, Inst::MemCpy { .. }))
                .collect();
            assert_eq!(fast_copies.len(), 1, "hot path must perform EXACTLY ONE 280B MemCpy: {:?}", fast_copies);
            assert!(
                matches!(fast_copies[0], Inst::MemCpy { src, len: 280, .. } if *src == param_mir),
                "hot path MemCpy must copy directly from param_mir (280B): {:?}",
                fast_copies[0]
            );
            assert!(
                f.blocks[fast_bb.index()]
                    .insts
                    .iter()
                    .any(|i| matches!(i, Inst::Store { ty: Ty::I64, ptr, off: 0, val } if *ptr == p_fast && *val == c0)),
                "hot path must write 8B Steal header directly at p_fast+0: {:?}",
                f.blocks[fast_bb.index()].insts
            );
        }

        // 3. Negative soundness test: a `SlotStore` overlapping the bulk `[8..288)` range MUST NOT be split/sunk!
        {
            let mut f = SsaFn::new(2, "_w94_overlap_hdr_negative".into());
            let b0 = f.new_block();
            let s = f.new_slot(288, 8, 0);
            f.slots[s.index()].escaped = true;
            let src_p = f.new_val(Ty::Ptr);
            let dst_p = f.new_val(Ty::Ptr);
            let c99 = f.new_val(Ty::I64);
            let p_s8 = f.new_val(Ty::Ptr);
            let p_s0 = f.new_val(Ty::Ptr);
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

        // 4. Regression test for `#2242` (`all_rust_features` multi-hop `Chain` layers `S0 -> S1 -> S2 -> S3 -> dst`):
        //    Each hop copies `>= 64 B` from the previous slot AND writes an 8B discriminant/header!
        //    Verify `split_header_and_bulk_copy` NEVER drops an intermediate hop and executes bit-exact on live ARM64 JIT!
        {
            let mut f = SsaFn::new(3, "_w94_multihop_chain_split_live_jit".into());
            let b0 = f.new_block();
            // S0: 64 B (initialized from `src_p`)
            // S1: 72 B = [0..8): tag1 (0x1111...) + [8..72): S0
            // S2: 80 B = [0..8): tag2 (0x2222...) + [8..80): S1
            // S3: 88 B = [0..8): tag3 (0x3333...) + [8..88): S2
            // S4: 96 B = [0..8): tag4 (0x4444...) + [8..96): S3
            // Final: MemCpy(dst_p, &S4, 96)
            let s0 = f.new_slot(64, 8, 0);
            let s1 = f.new_slot(72, 8, 64);
            let s2 = f.new_slot(80, 8, 136);
            let s3 = f.new_slot(88, 8, 216);
            let s4 = f.new_slot(96, 8, 304);
            f.slots[s0.index()].escaped = true;
            f.slots[s4.index()].escaped = true;

            let dst_p = f.new_val(Ty::Ptr);
            let src_p = f.new_val(Ty::Ptr);
            let p_s0 = f.new_val(Ty::Ptr);
            let p_s4 = f.new_val(Ty::Ptr);
            let t1 = f.new_val(Ty::I64);
            let t2 = f.new_val(Ty::I64);
            let t3 = f.new_val(Ty::I64);
            let t4 = f.new_val(Ty::I64);
            let ok_v = f.new_val(Ty::I64);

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

                let src: [u64; 8] = [
                    0xAAAA_0001, 0xAAAA_0002, 0xAAAA_0003, 0xAAAA_0004,
                    0xAAAA_0005, 0xAAAA_0006, 0xAAAA_0007, 0xAAAA_0008,
                ];
                let mut dst: [u64; 12] = [0xDEAD_BEEF_DEAD_BEEF; 12];
                let r = jit
                    .call_i64(
                        sym_hash("_w94_multihop_chain_split_live_jit"),
                        dst.as_mut_ptr() as i64,
                        src.as_ptr() as i64,
                    )
                    .unwrap();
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

        // 1. Exact `#5 alloc_steal_mir` / `#2 resolve_type_vars_in_body` pattern:
        //    `lift.rs`-split unwinding `TypedArena::grow` (`b_slow (Call, lpad) -> b_slow_post -> b_merge`)
        //    AND `arena = Load(tcx, 0)` (`MemBase::Ptr`) bump store in `b_merge`!
        {
            let mut f = SsaFn::new(0, "_w95_alloc_steal_mir_unwinding_grow".into());
            let b0 = f.new_block();
            let b_slow = f.new_block();
            let b_slow_post = f.new_block();
            let b_lpad = f.new_block();
            let b_merge = f.new_block();
            f.blocks[b_slow.index()].is_cold = true;
            f.blocks[b_slow_post.index()].is_cold = true;

            let s_arg = f.new_slot(288, 8, 0);
            f.slots[s_arg.index()].escaped = true;

            let tcx = f.new_val(Ty::Ptr);
            let param_mir = f.new_val(Ty::Ptr);
            let c0 = f.new_val(Ty::I64);
            let p_s8 = f.new_val(Ty::Ptr);
            let arena = f.new_val(Ty::Ptr);
            let p_fast = f.new_val(Ty::Ptr);
            let p_end = f.new_val(Ty::Ptr);
            let p_slow = f.new_val(Ty::Ptr);
            let p_drop = f.new_val(Ty::Ptr);
            let ptr = f.new_val(Ty::Ptr);
            let next_p = f.new_val(Ty::Ptr);
            let p_arg = f.new_val(Ty::Ptr);

            f.params = vec![
                (AbiReg::Gpr(0), Ty::Ptr, tcx),
                (AbiReg::Gpr(1), Ty::Ptr, param_mir),
            ];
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
            f.blocks[b0.index()].term = Terminator::BrICmp {
                ty: Ty::Ptr,
                op: ICmpOp::Eq,
                lhs: p_fast,
                rhs: p_end,
                then_bb: b_slow,
                else_bb: b_merge,
            };
            // `lift.rs`-split unwinding `Call(grow, lpad: Some(b_lpad))` -> `b_slow_post` -> `b_merge`!
            f.blocks[b_slow.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(30),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, arena)],
                rets: vec![],
                lpad: Some(b_lpad),
                lpad_catch: false,
            }))];
            f.blocks[b_slow.index()].term = Terminator::Jump(b_slow_post);
            f.blocks[b_slow_post.index()].insts = vec![Inst::Load { dst: p_slow, ty: Ty::Ptr, ptr: arena, off: 0 }];
            f.blocks[b_slow_post.index()].term = Terminator::Jump(b_merge);
            f.blocks[b_lpad.index()].insts = vec![
                Inst::StackAddr { dst: p_drop, slot: s_arg, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(31),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_drop)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f.blocks[b_lpad.index()].term = Terminator::Unreachable;
            f.blocks[b_merge.index()].phis = vec![Phi {
                dst: ptr,
                ty: Ty::Ptr,
                args: vec![(b0, p_fast), (b_slow_post, p_slow)],
            }];
            f.blocks[b_merge.index()].insts = vec![
                Inst::IntBinImm { dst: next_p, ty: Ty::Ptr, op: IntBinOp::Add, lhs: ptr, imm: 288 },
                Inst::Store { ty: Ty::Ptr, ptr: arena, off: 0, val: next_p },
                Inst::StackAddr { dst: p_arg, slot: s_arg, off: 0 },
                Inst::MemCpy { dst: ptr, src: p_arg, len: 288 },
            ];
            f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)]);

            assert!(elide_copies(&mut f, None));
            f.verify().expect("valid SSA after unwinding grow slow-chain cold sink");
            // Hot entry `b0` must have ZERO copies/stores into `s_arg`!
            assert!(
                !f.blocks[b0.index()]
                    .insts
                    .iter()
                    .any(|i| matches!(i, Inst::MemCpy { .. } | Inst::SlotStore { .. })),
                "b0 must sink header + 280B copy into b_slow: {:?}",
                f.blocks[b0.index()].insts
            );
            // Cold `b_slow` must initialize `s_arg` BEFORE unwinding `Call(grow)` so `b_lpad` drop_glue is sound!
            let call_pos = f.blocks[b_slow.index()]
                .insts
                .iter()
                .position(|i| matches!(i, Inst::Call(_)))
                .expect("grow call in b_slow");
            let copy_pos = f.blocks[b_slow.index()]
                .insts
                .iter()
                .position(|i| matches!(i, Inst::MemCpy { len: 280, .. }))
                .expect("sunk 280B MemCpy in b_slow");
            let hdr_pos = f.blocks[b_slow.index()]
                .insts
                .iter()
                .position(|i| matches!(i, Inst::SlotStore { off: 0, .. }))
                .expect("sunk header SlotStore in b_slow");
            assert!(hdr_pos < call_pos && copy_pos < call_pos, "sunk init must precede unwinding grow()");

            let fast_bb = match f.blocks[b0.index()].term {
                Terminator::BrICmp { else_bb, .. } => else_bb,
                _ => panic!("expected BrICmp in b0"),
            };
            assert_ne!(fast_bb, b_merge);
            assert!(
                f.blocks[fast_bb.index()]
                    .insts
                    .iter()
                    .any(|i| matches!(i, Inst::MemCpy { src, len: 280, .. } if *src == param_mir)),
                "fast_bb must copy 280B directly from param_mir: {:?}",
                f.blocks[fast_bb.index()].insts
            );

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
                for (i, b) in mir_src.iter_mut().enumerate() {
                    *b = ((i * 7 + 3) & 0xFF) as u8;
                }
                let got_ptr = jit
                    .call_i64(
                        sym_hash("_w95_alloc_steal_mir_unwinding_grow"),
                        tcx_box.as_mut_ptr() as i64,
                        mir_src.as_ptr() as i64,
                    )
                    .unwrap() as usize;
                assert_eq!(got_ptr, arena_buf.as_ptr() as usize);
                assert_eq!(arena_hdr[0], arena_buf.as_ptr() as usize + 288);
                assert_eq!(&arena_buf[0..8], &[0u8; 8], "Steal 8B header must be zero");
                assert_eq!(&arena_buf[8..288], &mir_src[..], "280B Body payload must copy bit-exact");
            }
        }

        // 2. `#2246` §A.2: slot escaping ONLY to an `unwind_only` `lpad` (`drop_in_place(&mut guard)`) must be
        //    uncaptured on the normal path (`forward_and_rle` forwards `0` across calls/stores!) while DSE STILL
        //    preserves the store needed by `lpad`!
        {
            let mut f = SsaFn::new(1, "_w95_lpad_only_uncaptured_rle".into());
            let b0 = f.new_block();
            let b_post = f.new_block();
            let b_lpad = f.new_block();
            let s_guard = f.new_slot(16, 8, 0);
            f.slots[s_guard.index()].escaped = true;

            let other_p = f.new_val(Ty::Ptr);
            let c0 = f.new_val(Ty::I64);
            let c9 = f.new_val(Ty::I64);
            let p_g = f.new_val(Ty::Ptr);
            let v1 = f.new_val(Ty::I64);
            let v2 = f.new_val(Ty::I64);
            let sum = f.new_val(Ty::I64);
            let p_drop = f.new_val(Ty::Ptr);

            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, other_p)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: other_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
                Inst::Const { dst: c9, ty: Ty::I64, val: 9 },
                Inst::SlotStore { ty: Ty::I64, slot: s_guard, off: 0, val: c0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(40),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, other_p)],
                    rets: vec![],
                    lpad: Some(b_lpad),
                    lpad_catch: false,
                })),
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
            f.blocks[b_lpad.index()].insts = vec![
                Inst::StackAddr { dst: p_drop, slot: s_guard, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(41),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_drop)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f.blocks[b_lpad.index()].term = Terminator::Unreachable;

            assert!(run_with_attrs(&mut f, None));
            f.verify().expect("valid SSA after lpad-only uncaptured forwarding");
            assert!(
                !f.blocks[b_post.index()].insts.iter().any(|i| matches!(i, Inst::Load { .. })),
                "normal-path loads of lpad-only guard must forward to 0 across call/store: {:?}",
                f.blocks[b_post.index()].insts
            );
            assert!(
                f.blocks[b0.index()]
                    .insts
                    .iter()
                    .any(|i| matches!(i, Inst::SlotStore { slot, off: 0, .. } if *slot == s_guard)),
                "DSE must keep SlotStore live for unwind lpad drop_in_place!"
            );
        }
    }

    #[test]
    fn wave96_alloc_steal_mir_2x_to_1x_and_resolve_type_vars_split_branch_896b_live_jit() {
        // 1. Exact `alloc_steal_mir` (`2× 272B -> 1× 272B`, `-272B` stack slot):
        //    `mir_param` (owned by-value `Abi::Ind`, dropped in unwind `lpad`) -> `s_body` (`272B`) ->
        //    `s_steal` (`280B` = `8B` header `0` + `272B` body) -> diamond (`fast` vs `slow` `grow` with `lpad`).
        //    `sink_hot_copy_to_cold_branch` sinks `s_steal`, then `elide_forward_copies` (`owned_indirect_param`)
        //    deletes `s_body` completely so the hot path performs ONE `272B` `MemCpy(dst + 8, mir_param, 272)`!
        let mut f_steal = SsaFn::new(0, "_w96_alloc_steal_mir_1x".into());
        {
            let b_pre = f_steal.new_block();
            let b_w = f_steal.new_block();
            let b_slow = f_steal.new_block();
            let b_slow_post = f_steal.new_block();
            let b_merge = f_steal.new_block();
            let b_lpad_mir = f_steal.new_block();
            let b_lpad_steal = f_steal.new_block();
            f_steal.blocks[b_slow.index()].is_cold = true;
            f_steal.blocks[b_slow_post.index()].is_cold = true;
            f_steal.blocks[b_lpad_mir.index()].is_cold = true;
            f_steal.blocks[b_lpad_steal.index()].is_cold = true;

            let s_body = f_steal.new_slot(272, 8, 0);
            let s_steal = f_steal.new_slot(280, 8, 272);
            f_steal.slots[s_body.index()].escaped = true;
            f_steal.slots[s_steal.index()].escaped = true;

            let arena_p = f_steal.new_val(Ty::Ptr);
            let mir_p = f_steal.new_val(Ty::Ptr);
            let c0 = f_steal.new_val(Ty::I64);
            let p_body_w = f_steal.new_val(Ty::Ptr);
            let p_body_r = f_steal.new_val(Ty::Ptr);
            let p_steal_8 = f_steal.new_val(Ty::Ptr);
            let p_steal_0 = f_steal.new_val(Ty::Ptr);
            let p_steal_lp = f_steal.new_val(Ty::Ptr);
            let ptr0 = f_steal.new_val(Ty::Ptr);
            let end0 = f_steal.new_val(Ty::Ptr);
            let ptr1 = f_steal.new_val(Ty::Ptr);
            let dst = f_steal.new_val(Ty::Ptr);
            let next_p = f_steal.new_val(Ty::Ptr);

            f_steal.params = vec![
                (AbiReg::Gpr(0), Ty::Ptr, arena_p),
                (AbiReg::Gpr(1), Ty::Ptr, mir_p),
            ];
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
            f_steal.blocks[b_w.index()].term = Terminator::BrICmp {
                ty: Ty::Ptr,
                op: crate::ir::ICmpOp::Eq,
                lhs: ptr0,
                rhs: end0,
                then_bb: b_slow,
                else_bb: b_merge,
            };
            f_steal.blocks[b_slow.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(80),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, arena_p)],
                rets: vec![],
                lpad: Some(b_lpad_steal),
                lpad_catch: false,
            }))];
            f_steal.blocks[b_slow.index()].term = Terminator::Jump(b_slow_post);
            f_steal.blocks[b_slow_post.index()].insts =
                vec![Inst::Load { dst: ptr1, ty: Ty::Ptr, ptr: arena_p, off: 0 }];
            f_steal.blocks[b_slow_post.index()].term = Terminator::Jump(b_merge);
            f_steal.blocks[b_merge.index()].phis = vec![Phi {
                dst,
                ty: Ty::Ptr,
                args: vec![(b_w, ptr0), (b_slow_post, ptr1)],
            }];
            f_steal.blocks[b_merge.index()].insts = vec![
                Inst::IntBinImm { dst: next_p, ty: Ty::Ptr, op: IntBinOp::Add, lhs: dst, imm: 280 },
                Inst::Store { ty: Ty::Ptr, ptr: arena_p, off: 0, val: next_p },
                Inst::StackAddr { dst: p_steal_0, slot: s_steal, off: 0 },
                Inst::MemCpy { dst, src: p_steal_0, len: 280 },
            ];
            f_steal.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, dst)]);
            // Earlier unwind pad dropping `mir_p` directly (proves `mir_p` is an owned by-value `Abi::Ind` arg!).
            f_steal.blocks[b_lpad_mir.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(81),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, mir_p)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            }))];
            f_steal.blocks[b_lpad_mir.index()].term = Terminator::Unreachable;
            f_steal.blocks[b_lpad_steal.index()].insts = vec![
                Inst::StackAddr { dst: p_steal_lp, slot: s_steal, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(82),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_steal_lp)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f_steal.blocks[b_lpad_steal.index()].term = Terminator::Unreachable;

            assert!(run_with_attrs(&mut f_steal, None));
            f_steal.verify().expect("valid SSA after alloc_steal_mir 2x->1x elision");
            assert!(f_steal.slots[s_body.index()].dead, "s_body temporary 272B slot must be dead!");
            assert!(
                !f_steal.blocks[b_w.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { len: 272, .. })),
                "w_bb must have zero 272B copies left: {:?}",
                f_steal.blocks[b_w.index()].insts
            );
            let hot_bb = match f_steal.blocks[b_w.index()].term {
                Terminator::BrICmp { else_bb, .. } => else_bb,
                _ => panic!("expected BrICmp"),
            };
            let hot_copies: Vec<_> = f_steal.blocks[hot_bb.index()]
                .insts
                .iter()
                .filter_map(|i| match *i {
                    Inst::MemCpy { src, len, .. } => Some((src, len)),
                    _ => None,
                })
                .collect();
            assert_eq!(
                hot_copies,
                vec![(mir_p, 272)],
                "hot path must copy 272B ONCE directly from mir_p: {:?}",
                f_steal.blocks[hot_bb.index()].insts
            );
        }

        // 2. Exact `resolve_type_vars_in_body` (`2× 896B -> 1× 896B`, `SinkPlan::SplitBranch` + `owned_moved_local`):
        //    `s_local` (`896B`) escaped externally (so `slot_min_cap == 0`), `arena_obj` is a loaded `MemBase::Ptr`
        //    (so `may_alias_with_cap(Slot(s_local), Ptr(arena_obj)) == true`!), `s_local` is dead after `w_idx`
        //    (except an `unwind_only` lpad), and `s_arg` (`896B`) has TWO split reads (`fast_bb` and `slow_post_bb`).
        let build_resolve_896 = |extra_use_after_w: bool| -> (SsaFn, BlockId, BlockId, BlockId, SlotId) {
            let mut f = SsaFn::new(1, "_w96_resolve_896b".into());
            let b_init = f.new_block();
            let b_w = f.new_block();
            let b_fast = f.new_block();
            let b_slow = f.new_block();
            let b_slow_post = f.new_block();
            let b_lpad_arg = f.new_block();
            let b_lpad_loc = f.new_block();
            f.blocks[b_slow.index()].is_cold = true;
            f.blocks[b_slow_post.index()].is_cold = true;
            f.blocks[b_lpad_arg.index()].is_cold = true;
            f.blocks[b_lpad_loc.index()].is_cold = true;

            let s_local = f.new_slot(896, 8, 0);
            let s_arg = f.new_slot(896, 8, 896);
            f.slots[s_local.index()].escaped = true;
            f.slots[s_arg.index()].escaped = true;

            let tcx_p = f.new_val(Ty::Ptr);
            let seed_p = f.new_val(Ty::Ptr);
            let arena_obj = f.new_val(Ty::Ptr);
            let p_loc_0 = f.new_val(Ty::Ptr);
            let p_loc_w = f.new_val(Ty::Ptr);
            let p_arg_w = f.new_val(Ty::Ptr);
            let ptr0 = f.new_val(Ty::Ptr);
            let end0 = f.new_val(Ty::Ptr);
            let next0 = f.new_val(Ty::Ptr);
            let p_arg_f = f.new_val(Ty::Ptr);
            let ptr1 = f.new_val(Ty::Ptr);
            let next1 = f.new_val(Ty::Ptr);
            let p_arg_s = f.new_val(Ty::Ptr);
            let p_arg_lp = f.new_val(Ty::Ptr);
            let p_loc_lp = f.new_val(Ty::Ptr);

            f.params = vec![
                (AbiReg::Gpr(0), Ty::Ptr, tcx_p),
                (AbiReg::Gpr(1), Ty::Ptr, seed_p),
            ];
            f.blocks[b_init.index()].insts = vec![
                Inst::Param { dst: tcx_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: seed_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::StackAddr { dst: p_loc_0, slot: s_local, off: 0 },
                Inst::MemCpy { dst: p_loc_0, src: seed_p, len: 896 },
                // External escape of `&s_local` forces `slot_min_cap[s_local] == 0`!
                Inst::Store { ty: Ty::Ptr, ptr: tcx_p, off: 0, val: p_loc_0 },
                // Loaded arena pointer (`MemBase::Ptr`) aliases escaped `s_local` unless `owned_moved_local` holds!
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
            f.blocks[b_w.index()].term = Terminator::BrICmp {
                ty: Ty::Ptr,
                op: crate::ir::ICmpOp::Eq,
                lhs: ptr0,
                rhs: end0,
                then_bb: b_slow,
                else_bb: b_fast,
            };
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
            f.blocks[b_slow.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(83),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, arena_obj)],
                rets: vec![],
                lpad: Some(b_lpad_arg),
                lpad_catch: false,
            }))];
            f.blocks[b_slow.index()].term = Terminator::Jump(b_slow_post);
            f.blocks[b_slow_post.index()].insts = vec![
                Inst::Load { dst: ptr1, ty: Ty::Ptr, ptr: arena_obj, off: 0x20 },
                Inst::IntBinImm { dst: next1, ty: Ty::Ptr, op: IntBinOp::Add, lhs: ptr1, imm: 896 },
                Inst::Store { ty: Ty::Ptr, ptr: arena_obj, off: 0x20, val: next1 },
                Inst::StackAddr { dst: p_arg_s, slot: s_arg, off: 0 },
                Inst::MemCpy { dst: ptr1, src: p_arg_s, len: 896 },
            ];
            f.blocks[b_slow_post.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ptr1)]);
            f.blocks[b_lpad_arg.index()].insts = vec![
                Inst::StackAddr { dst: p_arg_lp, slot: s_arg, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(84),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_arg_lp)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f.blocks[b_lpad_arg.index()].term = Terminator::Unreachable;
            f.blocks[b_lpad_loc.index()].insts = vec![
                Inst::StackAddr { dst: p_loc_lp, slot: s_local, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(85),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_loc_lp)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f.blocks[b_lpad_loc.index()].term = Terminator::Unreachable;
            (f, b_w, b_fast, b_slow, s_local)
        };

        let (mut f_res, b_w, b_fast, b_slow, _s_local) = build_resolve_896(false);
        assert!(sink_hot_copy_to_cold_branch(&mut f_res, None));
        f_res.verify().expect("valid SSA after SplitBranch 896B sinking");
        assert!(
            !f_res.blocks[b_w.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { len: 896, .. })),
            "w_bb must have zero 896B MemCpy after SplitBranch sinking!"
        );
        let slow_copy_pos = f_res.blocks[b_slow.index()]
            .insts
            .iter()
            .position(|i| matches!(i, Inst::MemCpy { len: 896, .. }))
            .expect("896B MemCpy must be sunk into slow_bb");
        let slow_call_pos = f_res.blocks[b_slow.index()]
            .insts
            .iter()
            .position(|i| matches!(i, Inst::Call(_)))
            .expect("grow Call in slow_bb");
        assert!(slow_copy_pos < slow_call_pos, "sunk 896B copy must run BEFORE unwinding grow()!");
        assert_eq!(
            f_res.blocks[b_fast.index()]
                .insts
                .iter()
                .filter(|i| matches!(i, Inst::MemCpy { len: 896, .. }))
                .count(),
            1,
            "fast_bb must perform exactly one direct 896B copy!"
        );

        // 3. Negative soundness test: if `s_local` IS still accessed on a normal path after `w_idx`,
        //    `owned_moved_local` MUST be `false` so `sink_hot_copy_to_cold_branch` does NOT sink across the store!
        let (mut f_neg, b_w_neg, _, _, _) = build_resolve_896(true);
        assert!(
            !sink_hot_copy_to_cold_branch(&mut f_neg, None),
            "must NOT treat s_local as moved-out when it is still read on a normal path after w_idx!"
        );
        assert!(f_neg.blocks[b_w_neg.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { len: 896, .. })));

        // 4. Live Apple Silicon `MAP_JIT` execution of BOTH optimized functions on real buffers!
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
                let nm = match i {
                    0 => "_w96_alloc_steal_mir_1x".to_string(),
                    1 => "_w96_resolve_896b".to_string(),
                    _ => format!("_w96_stub_{i}"),
                };
                m.names.push(nm.into());
            }
            m.native_fns = vec![None; 86];
            m.native_fns[0] = Some(nf_steal);
            m.native_fns[1] = Some(nf_res);
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();

            // Run `alloc_steal_mir_1x` fast path.
            let mut arena_buf1 = [0xAAu8; 512];
            let mut mir_src = [0u8; 272];
            for (i, b) in mir_src.iter_mut().enumerate() {
                *b = ((i * 19 + 5) & 0xFF) as u8;
            }
            let mut arena1: [usize; 2] = [arena_buf1.as_mut_ptr() as usize, arena_buf1.as_mut_ptr() as usize + 512];
            let got1 = jit
                .call_i64(
                    sym_hash("_w96_alloc_steal_mir_1x"),
                    arena1.as_mut_ptr() as i64,
                    mir_src.as_ptr() as i64,
                )
                .unwrap() as usize;
            assert_eq!(got1, arena_buf1.as_ptr() as usize);
            assert_eq!(arena1[0], arena_buf1.as_ptr() as usize + 280);
            assert_eq!(&arena_buf1[0..8], &[0u8; 8]);
            assert_eq!(&arena_buf1[8..280], &mir_src[..]);

            // Run `resolve_896b` fast path.
            let mut arena_buf2 = [0x55u8; 1024];
            let mut seed_src = [0u8; 896];
            for (i, b) in seed_src.iter_mut().enumerate() {
                *b = ((i * 31 + 11) & 0xFF) as u8;
            }
            let mut arena2: [usize; 8] = [0; 8];
            arena2[4] = arena_buf2.as_mut_ptr() as usize; // off 0x20
            arena2[5] = arena_buf2.as_mut_ptr() as usize + 1024; // off 0x28
            let mut tcx_box: [usize; 2] = [0, arena2.as_mut_ptr() as usize];
            let got2 = jit
                .call_i64(
                    sym_hash("_w96_resolve_896b"),
                    tcx_box.as_mut_ptr() as i64,
                    seed_src.as_ptr() as i64,
                )
                .unwrap() as usize;
            assert_eq!(got2, arena_buf2.as_ptr() as usize);
            assert_eq!(arena2[4], arena_buf2.as_ptr() as usize + 896);
            assert_eq!(&arena_buf2[0..896], &seed_src[..]);
        }
    }

    #[test]
    fn wave97_c1_elide_forward_copies_preserves_copy_before_box_drop_free() {
        // Exact `valtree_to_pat` UAF repro:
        //   slot_box = heap_ptr;
        //   memcpy(slot_tmp, heap_ptr, 72);   // copy *box_pat BEFORE Box::drop frees heap_ptr!
        //   Box::drop(&mut slot_box);         // calls _free(*slot_box)
        //   memcpy(out_dst, slot_tmp, 72);    // copy from stack temp to Vec
        // `elide_forward_copies` MUST NOT elide `slot_tmp` and read `heap_ptr` after `Box::drop`!
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = concorde_codegen::ir::ModuleBuf::new(
            &ctx,
            concorde_codegen::ir::Caps { ops: 16, funcs: 2, blocks: 8 },
        )
        .unwrap();
        m.imports = vec!["_free".into()];

        // fn 0: `Box::drop(&mut ptr)` -> `free(*ptr)`
        let mut f_drop = SsaFn::new(0, "box_drop".into());
        let db0 = f_drop.new_block();
        let dp = f_drop.new_val(Ty::Ptr);
        let dhp = f_drop.new_val(Ty::Ptr);
        f_drop.params = vec![(AbiReg::Gpr(0), Ty::Ptr, dp)];
        f_drop.blocks[db0.index()].insts = vec![
            Inst::Param { dst: dp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: dhp, ty: Ty::Ptr, ptr: dp, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, dhp)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_drop.blocks[db0.index()].term = Terminator::Ret(vec![]);

        // fn 1: caller unboxing 72B `Box<Pat>`
        let mut f = SsaFn::new(1, "unbox_pat".into());
        let b0 = f.new_block();
        let s_box = f.new_slot(8, 8, 0);
        f.slots[s_box.index()].escaped = true;
        let s_tmp = f.new_slot(72, 8, 8);
        f.slots[s_tmp.index()].escaped = true;
        let heap_ptr = f.new_val(Ty::Ptr);
        let out_dst = f.new_val(Ty::Ptr);
        let p_box = f.new_val(Ty::Ptr);
        let p_tmp = f.new_val(Ty::Ptr);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, heap_ptr), (AbiReg::Gpr(1), Ty::Ptr, out_dst)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: heap_ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: out_dst, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::StackAddr { dst: p_box, slot: s_box, off: 0 },
            Inst::StackAddr { dst: p_tmp, slot: s_tmp, off: 0 },
            Inst::Store { ty: Ty::Ptr, ptr: p_box, off: 0, val: heap_ptr },
            Inst::MemCpy { dst: p_tmp, src: heap_ptr, len: 72 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_box)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::MemCpy { dst: out_dst, src: p_tmp, len: 72 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![]);
        f.verify().unwrap();

        let attrs = crate::attrs::analyze(&[Some(f_drop), Some(f.clone())], &m);
        assert!(!attrs[0].writes_g0_g8_only(), "Box::drop must NOT have WRITES_G0_G8_ONLY");
        run_with_attrs(&mut f, Some(&attrs));
        f.verify().unwrap();

        // The 72B read from `heap_ptr` MUST still occur BEFORE the `Call(Direct(0))` (`Box::drop`),
        // never moved after `Box::drop` as a use-after-free!
        let call_pos = f.blocks[b0.index()]
            .insts
            .iter()
            .position(|i| matches!(i, Inst::Call(ci) if matches!(ci.target, CallTarget::Direct(0))))
            .expect("Box::drop call must stay");
        let after_call_reads_heap = f.blocks[b0.index()].insts[call_pos + 1..]
            .iter()
            .any(|i| matches!(i, Inst::MemCpy { src, .. } if *src == heap_ptr));
        assert!(
            !after_call_reads_heap,
            "USE-AFTER-FREE: MemCpy from heap_ptr moved past Box::drop! {:?}",
            f.blocks[b0.index()].insts
        );
    }

    #[test]
    fn wave98_param_readonly_and_noalias_forward_dse_and_jit() {
        // 1. Positive `PARAM_READONLY` forwarding across an intervening `Store` AND opaque `Call`:
        //    `fn(ro: &u64 [PARAM_READONLY], dst: &mut u64 [PARAM_NOALIAS]) -> u64`:
        //      a = Load(ro, 0); Store(dst, 0, a); Call(ext_noop); b = Load(ro, 0); ret a + b
        //    `b` MUST forward to `a` (only 1 Load remains)!
        let mut f_ro = SsaFn::new(0, "_w98_ro_fwd".into());
        let b0 = f_ro.new_block();
        let ro = f_ro.new_val(Ty::Ptr);
        let dst = f_ro.new_val(Ty::Ptr);
        let a = f_ro.new_val(Ty::I64);
        let b = f_ro.new_val(Ty::I64);
        let sum = f_ro.new_val(Ty::I64);
        f_ro.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ro), (AbiReg::Gpr(1), Ty::Ptr, dst)];
        f_ro.param_readonly.insert(ro);
        f_ro.param_noalias.insert(ro);
        f_ro.param_noalias.insert(dst);
        f_ro.blocks[b0.index()].insts = vec![
            Inst::Param { dst: ro, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: dst, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: a, ty: Ty::I64, ptr: ro, off: 0 },
            Inst::Store { ty: Ty::I64, ptr: dst, off: 0, val: a },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, dst)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Load { dst: b, ty: Ty::I64, ptr: ro, off: 0 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: a, rhs: b },
        ];
        f_ro.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        f_ro.verify().unwrap();
        assert!(run(&mut f_ro), "PARAM_READONLY load must forward across Store + Call");
        f_ro.verify().unwrap();
        let n_loads_ro = f_ro.blocks[b0.index()]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::Load { .. }))
            .count();
        assert_eq!(n_loads_ro, 1, "expected second PARAM_READONLY Load eliminated, got {:?}", f_ro.blocks[b0.index()].insts);

        // 2. Positive `PARAM_NOALIAS` disjoint load forwarding + DSE across a distinct `PARAM_NOALIAS` + disjoint loaded `Ptr`:
        //    `fn(a: &mut u64 [NOALIAS], b: &mut *mut u64 [NOALIAS]) -> u64`:
        //      Store(a, 0, 11);
        //      q = Load(b, 0);          // Ptr(q) loaded from `b`, disjoint from uncaptured `a`!
        //      Store(q, 0, 22);         // must NOT clobber `a`!
        //      x = Load(a, 0);          // forwards to 11!
        //      Store(a, 0, 33);         // overwrites dead `Store(a, 0, 11)` -> DSE deletes `Store(a, 0, 11)`!
        //      ret x
        let mut f_na = SsaFn::new(0, "_w98_na_dse".into());
        let nb0 = f_na.new_block();
        let pa = f_na.new_val(Ty::Ptr);
        let pb = f_na.new_val(Ty::Ptr);
        let c11 = f_na.new_val(Ty::I64);
        let c22 = f_na.new_val(Ty::I64);
        let c33 = f_na.new_val(Ty::I64);
        let q = f_na.new_val(Ty::Ptr);
        let x = f_na.new_val(Ty::I64);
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
        let a_loads = f_na.blocks[nb0.index()]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::Load { ptr, .. } if *ptr == pa))
            .count();
        let a_stores = f_na.blocks[nb0.index()]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::Store { ptr, .. } if *ptr == pa))
            .count();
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
            let ret = jit
                .call_i64(sym_hash("_w98_na_dse"), (&mut va as *mut u64) as i64, (&mut vb_ptr as *mut *mut u64) as i64)
                .unwrap();
            assert_eq!(ret, 11, "forwarded return value mismatch");
            assert_eq!(va, 33, "final Store(a, 33) mismatch");
            assert_eq!(vc, 22, "Store(q, 22) mismatch");
        }
    }

    #[test]
    fn wave98_soundness_cell_double_deref_and_self_ref_not_miscompiled() {
        // (a) Non-`PARAM_READONLY` (`&Cell<u64>` / raw ptr) MUST NOT forward across aliasing Store!
        let mut f_cell = SsaFn::new(0, "_w98_cell_neg".into());
        let b0 = f_cell.new_block();
        let p0 = f_cell.new_val(Ty::Ptr);
        let p1 = f_cell.new_val(Ty::Ptr);
        let c99 = f_cell.new_val(Ty::I64);
        let a = f_cell.new_val(Ty::I64);
        let b = f_cell.new_val(Ty::I64);
        let sum = f_cell.new_val(Ty::I64);
        f_cell.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p0), (AbiReg::Gpr(1), Ty::Ptr, p1)];
        // Intentionally NOT in `param_readonly` or `param_noalias` (`&Cell<u64>`).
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

        // (b) Double-deref through `PARAM_READONLY` (`p_ro: &*mut u64`): `q = Load(p_ro, 0)` is NOT readonly!
        let mut f_dd = SsaFn::new(0, "_w98_dd_neg".into());
        let db0 = f_dd.new_block();
        let pro = f_dd.new_val(Ty::Ptr);
        let other = f_dd.new_val(Ty::Ptr);
        let q = f_dd.new_val(Ty::Ptr);
        let c55 = f_dd.new_val(Ty::I64);
        let l1 = f_dd.new_val(Ty::I64);
        let l2 = f_dd.new_val(Ty::I64);
        let res = f_dd.new_val(Ty::I64);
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

        // (c) Self-referential `&mut SelfRef` (`p_na` is `PARAM_NOALIAS`, `q = Load(p_na, 8)` points back to `p_na+0`):
        let mut f_sr = SsaFn::new(0, "_w98_selfref_neg".into());
        let sb0 = f_sr.new_block();
        let pna = f_sr.new_val(Ty::Ptr);
        let c77 = f_sr.new_val(Ty::I64);
        let v1 = f_sr.new_val(Ty::I64);
        let self_ptr = f_sr.new_val(Ty::Ptr);
        let v2 = f_sr.new_val(Ty::I64);
        let out = f_sr.new_val(Ty::I64);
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
            let got_dd = jit
                .call_i64(sym_hash("_w98_dd_neg"), (&p_target as *const *mut u64) as i64, p_target as i64)
                .unwrap();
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
        // Exact `#2309` optfuzz seed 32 regression (`mem_opt.dse` deleting live init `SlotStore` before
        // `read_volatile(&local)` = `AtomicLoad(StackAddr(s))` followed by a second `SlotStore(s)`, plus
        // `LoadIdx`/`VecLoad` on unescaped slots and `AtomicStore` = `write_volatile(&mut local)` in forward_and_rle).
        let mut f = SsaFn::new(0, "_w98_dse_atomic_local".into());
        let b0 = f.new_block();
        let s_atom = f.new_slot(8, 8, 0);
        let s_idx = f.new_slot(16, 8, 8);
        let s_vec = f.new_slot(16, 16, 24);
        // Intentionally unescaped (`escaped == false`, as left after `sroa` or direct volatile local ops).
        let c1 = f.new_val(Ty::I64);
        let c2 = f.new_val(Ty::I64);
        let c0 = f.new_val(Ty::I64);
        let p_atom = f.new_val(Ty::Ptr);
        let p_idx = f.new_val(Ty::Ptr);
        let p_vec = f.new_val(Ty::Ptr);
        let v_atom = f.new_val(Ty::I64);
        let v_after_wvol = f.new_val(Ty::I64);
        let v_idx = f.new_val(Ty::I64);
        let v_vec = f.new_val(Ty::V128);
        let v_lane = f.new_val(Ty::I64);
        let s1 = f.new_val(Ty::I64);
        let s2 = f.new_val(Ty::I64);
        let s3 = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::Const { dst: c1, ty: Ty::I64, val: 111 },
            Inst::Const { dst: c2, ty: Ty::I64, val: 222 },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            // 1. `SlotStore(s_atom, 111) -> AtomicLoad(p_atom) -> AtomicStore(p_atom, 222) -> SlotLoad(s_atom) -> SlotStore(s_atom, 0)`
            Inst::SlotStore { ty: Ty::I64, slot: s_atom, off: 0, val: c1 },
            Inst::StackAddr { dst: p_atom, slot: s_atom, off: 0 },
            Inst::AtomicLoad { dst: v_atom, ty: Ty::I64, ord: crate::ir::AtomicOrd::Acquire, ptr: p_atom },
            Inst::AtomicStore { ty: Ty::I64, ord: crate::ir::AtomicOrd::Release, ptr: p_atom, val: c2 },
            Inst::SlotLoad { dst: v_after_wvol, ty: Ty::I64, slot: s_atom, off: 0 },
            Inst::SlotStore { ty: Ty::I64, slot: s_atom, off: 0, val: c0 },
            // 2. `SlotStore(s_idx, 111) -> LoadIdx(p_idx, 0) -> SlotStore(s_idx, 222)`
            Inst::SlotStore { ty: Ty::I64, slot: s_idx, off: 0, val: c1 },
            Inst::StackAddr { dst: p_idx, slot: s_idx, off: 0 },
            Inst::LoadIdx { dst: v_idx, ty: Ty::I64, base: p_idx, idx: c0, scale: 3 },
            Inst::SlotStore { ty: Ty::I64, slot: s_idx, off: 0, val: c2 },
            // 3. `SlotStore(s_vec, 111) -> VecLoad(p_vec)` at exit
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

        // Pre-`AtomicLoad`, pre-`LoadIdx`, and pre-`VecLoad` stores MUST survive DSE!
        assert!(
            f.blocks[b0.index()]
                .insts
                .iter()
                .any(|i| matches!(*i, Inst::SlotStore { slot, off: 0, val, .. } if slot == s_atom && val == c1)),
            "DSE must NOT delete SlotStore(s_atom, 111) before AtomicLoad: {:?}",
            f.blocks[b0.index()].insts
        );
        assert!(
            f.blocks[b0.index()]
                .insts
                .iter()
                .any(|i| matches!(*i, Inst::SlotStore { slot, off: 0, val, .. } if slot == s_idx && val == c1)),
            "DSE must NOT delete SlotStore(s_idx, 111) before LoadIdx: {:?}",
            f.blocks[b0.index()].insts
        );
        assert!(
            f.blocks[b0.index()]
                .insts
                .iter()
                .any(|i| matches!(*i, Inst::SlotStore { slot, off: 0, val, .. } if slot == s_vec && val == c1)),
            "DSE must NOT delete SlotStore(s_vec, 111) before VecLoad: {:?}",
            f.blocks[b0.index()].insts
        );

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
        // `struct Ctx { sess: u64 [0..8], lock: RefCell<u64> [8..16], arenas: u64 [16..24] }`
        // `param_word_freeze = 0b101` (words 0 & 2 frozen; word 1 mutable!).
        let mut f = SsaFn::new(0, "_w99_word_freeze".into());
        let b0 = f.new_block();
        let ctx = f.new_val(Ty::Ptr);
        let s1 = f.new_val(Ty::I64);
        let l1 = f.new_val(Ty::I64);
        let a1 = f.new_val(Ty::I64);
        let s2 = f.new_val(Ty::I64);
        let l2 = f.new_val(Ty::I64);
        let a2 = f.new_val(Ty::I64);
        let t1 = f.new_val(Ty::I64);
        let t2 = f.new_val(Ty::I64);
        let t3 = f.new_val(Ty::I64);
        let t4 = f.new_val(Ty::I64);
        let t5 = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ctx)];
        f.param_word_freeze.push((ctx, 0b101));
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: ctx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: s1, ty: Ty::I64, ptr: ctx, off: 0 },
            Inst::Load { dst: l1, ty: Ty::I64, ptr: ctx, off: 8 },
            Inst::Load { dst: a1, ty: Ty::I64, ptr: ctx, off: 16 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, ctx)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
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
        let loads_at = |off_want: i32| -> usize {
            f.blocks[b0.index()]
                .insts
                .iter()
                .filter(|i| matches!(i, Inst::Load { off, .. } if *off == off_want))
                .count()
        };
        assert_eq!(loads_at(0), 1, "frozen word 0 (sess) must forward across opaque Call!");
        assert_eq!(loads_at(8), 2, "RefCell word 1 (lock) MUST reload after opaque Call!");
        assert_eq!(loads_at(16), 1, "frozen word 2 (arenas) must forward across opaque Call!");
    }

    #[test]
    fn wave99_inter_call_sret_bounce_elision_and_coalesce_const_stores_live_jit() {
        // 1A. Positive inter-call `sret` bounce elision into `PARAM_NOALIAS` `&mut T` (via full `run`):
        //     `wrapper(out_mut, x)` allocates 64B `tmp`, calls `callee(&tmp, x)`, then `MemCpy(out_mut, &tmp, 64)`.
        //     Must rewrite `callee`'s `Gpr(0)` directly to `out_mut`, delete the 64B `MemCpy`, mark `tmp.dead = true`!
        let mut f = SsaFn::new(0, "_w99_sret_bounce_mut".into());
        let b0 = f.new_block();
        let tmp_s = f.new_slot(64, 8, 0);
        f.slots[tmp_s.index()].escaped = true;
        let out_mut = f.new_val(Ty::Ptr);
        let x = f.new_val(Ty::I64);
        let p_tmp = f.new_val(Ty::Ptr);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, out_mut), (AbiReg::Gpr(1), Ty::I64, x)];
        f.param_noalias.insert(out_mut);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: out_mut, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::StackAddr { dst: p_tmp, slot: tmp_s, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_tmp), (AbiReg::Gpr(1), Ty::I64, x)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::MemCpy { dst: out_mut, src: p_tmp, len: 64 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![]);
        f.verify().unwrap();

        assert!(run(&mut f), "inter-call sret bounce into &mut T must elide");
        f.verify().unwrap();
        assert!(f.slots[tmp_s.index()].dead, "tmp_s must be marked dead");
        assert!(
            !f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { .. })),
            "64B MemCpy bounce must vanish: {:?}",
            f.blocks[b0.index()].insts
        );
        assert!(
            f.blocks[b0.index()].insts.iter().any(|i| matches!(
                i,
                Inst::Call(ci) if ci.args.first().is_some_and(|&(_, _, v)| v == out_mut)
            )),
            "Call's sret arg must be rewritten directly to out_mut: {:?}",
            f.blocks[b0.index()].insts
        );

        // 1B. Positive inter-call `sret` bounce elision into caller's `sret` across an unwinding `Call(lpad: Some)` -> `Jump(scont)`:
        let mut f_sret = SsaFn::new(0, "_w99_sret_bounce_caller".into());
        f_sret.has_sret = true;
        let sb = f_sret.new_block();
        let scont = f_sret.new_block();
        let slp = f_sret.new_block();
        let stmp = f_sret.new_slot(64, 8, 0);
        f_sret.slots[stmp.index()].escaped = true;
        let sret = f_sret.new_val(Ty::Ptr);
        let sx = f_sret.new_val(Ty::I64);
        let sp_tmp = f_sret.new_val(Ty::Ptr);
        f_sret.params = vec![(AbiReg::Gpr(0), Ty::Ptr, sret), (AbiReg::Gpr(1), Ty::I64, sx)];
        f_sret.blocks[sb.index()].insts = vec![
            Inst::Param { dst: sret, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: sx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::StackAddr { dst: sp_tmp, slot: stmp, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, sp_tmp), (AbiReg::Gpr(1), Ty::I64, sx)],
                rets: vec![],
                lpad: Some(slp),
                lpad_catch: false,
            })),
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
        assert!(
            f_sret.blocks[sb.index()].insts.iter().any(|i| matches!(
                i,
                Inst::Call(ci) if ci.args.first().is_some_and(|&(_, _, v)| v == sret)
            )),
            "Call's sret arg must be rewritten directly to caller's sret!"
        );

        // 2. Negative unwind check: `&mut T` (`PARAM_NOALIAS`, NOT `caller_sret_v`) across an unwinding Call
        //    (`lpad: Some(lp)`) -> `Jump(ub_cont)` MUST NOT elide (partial write would be visible on catch_unwind!).
        let mut f_unw = SsaFn::new(0, "_w99_sret_unw_neg".into());
        let ub0 = f_unw.new_block();
        let ub_cont = f_unw.new_block();
        let ulp = f_unw.new_block();
        let u_tmp = f_unw.new_slot(64, 8, 0);
        f_unw.slots[u_tmp.index()].escaped = true;
        let out_mut = f_unw.new_val(Ty::Ptr);
        let up_tmp = f_unw.new_val(Ty::Ptr);
        f_unw.params = vec![(AbiReg::Gpr(0), Ty::Ptr, out_mut)];
        f_unw.param_noalias.insert(out_mut);
        f_unw.blocks[ub0.index()].insts = vec![
            Inst::Param { dst: out_mut, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::StackAddr { dst: up_tmp, slot: u_tmp, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, up_tmp)],
                rets: vec![],
                lpad: Some(ulp),
                lpad_catch: true,
            })),
        ];
        f_unw.blocks[ub0.index()].term = Terminator::Jump(ub_cont);
        f_unw.blocks[ub_cont.index()].insts = vec![Inst::MemCpy { dst: out_mut, src: up_tmp, len: 64 }];
        f_unw.blocks[ub_cont.index()].term = Terminator::Ret(vec![]);
        f_unw.blocks[ulp.index()].term = Terminator::Ret(vec![]);
        f_unw.verify().unwrap();
        run(&mut f_unw);
        f_unw.verify().unwrap();
        assert!(
            f_unw.blocks[ub_cont.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { .. })),
            "unwinding Call to non-sret &mut T MUST keep MemCpy!"
        );

        // 3. Adjacent constant/zero store coalescing (`strb + strb + strh + strw` -> 1 `Store(I64)`),
        //    plus gap soundness (`strb[0] + strb[2]` must NOT touch byte 1!) + live ARM64 execution!
        let mut f_st = SsaFn::new(0, "_w99_coalesce_st".into());
        let sb0 = f_st.new_block();
        let p = f_st.new_val(Ty::Ptr);
        let c1 = f_st.new_val(Ty::I8);
        let c2 = f_st.new_val(Ty::I8);
        let c34 = f_st.new_val(Ty::I16);
        let c5678 = f_st.new_val(Ty::I32);
        let g0 = f_st.new_val(Ty::I8);
        let g2 = f_st.new_val(Ty::I8);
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
            // Gap at byte 9 (must NOT overwrite byte 9!):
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
        // Exact `#2351` (`memrchr_aligned` / `align_to`) regression:
        // `Call(align_to, sret=&tmp_48B)` writes 48 bytes into `tmp_48B`, then `SlotCopy(dst_32B, 0, tmp_48B, 0, 32)`
        // copies only the first 32B and `SlotLoad` reads `suffix` at `tmp_48B[32..40]`.
        // `elide_call_sret_bounce` MUST NOT rewrite `Call`'s sret to `&dst_32B` (would overflow `dst_32B` and drop `suffix`!).
        let mut f = SsaFn::new(0, "_w99_sret_partial_48_32".into());
        let b0 = f.new_block();
        let tmp_48 = f.new_slot(48, 8, 0);
        f.slots[tmp_48.index()].escaped = true;
        let dst_32 = f.new_slot(32, 8, 48);
        let p_tmp = f.new_val(Ty::Ptr);
        let suffix = f.new_val(Ty::I64);
        let prefix = f.new_val(Ty::I64);
        let sum = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::StackAddr { dst: p_tmp, slot: tmp_48, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_tmp)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::SlotCopy { dst_slot: dst_32, dst_off: 0, src_slot: tmp_48, src_off: 0, len: 32 },
            Inst::SlotLoad { dst: prefix, ty: Ty::I64, slot: dst_32, off: 0 },
            Inst::SlotLoad { dst: suffix, ty: Ty::I64, slot: tmp_48, off: 32 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: prefix, rhs: suffix },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        f.verify().unwrap();

        assert!(
            !elide_call_sret_bounce(&mut f, None),
            "partial 32B copy from 48B sret slot MUST NOT elide!"
        );
        f.verify().unwrap();
        assert!(
            f.blocks[b0.index()].insts.iter().any(|i| matches!(
                i,
                Inst::Call(ci) if ci.args.first().is_some_and(|&(_, _, v)| v == p_tmp)
            )),
            "Call must still target tmp_48: {:?}",
            f.blocks[b0.index()].insts
        );
    }

    #[test]
    fn wave99_sret_bounce_rejects_slotstore_escaped_ptr_to_closure_env() {
        // Exact `#2360` (`Resolver::resolve_import`) regression:
        // `call(init, &tmp)` -> `SlotStore(env_slot, 40, &tmp)` -> `call(mutate_closure, &env_slot)` -> `MemCpy(dst, &tmp, 48)`.
        // Storing `&tmp` into a DIFFERENT slot `env_slot` via `SlotStore` escapes `&tmp` so `elide_call_sret_bounce`
        // MUST NOT redirect `init` directly to `dst` and delete `MemCpy`!
        let mut f = SsaFn::new(0, "_w99_sret_closure_env_escape".into());
        let b0 = f.new_block();
        let tmp_48 = f.new_slot(48, 8, 0);
        f.slots[tmp_48.index()].escaped = true;
        let env_48 = f.new_slot(48, 8, 48);
        f.slots[env_48.index()].escaped = true;
        let dst_48 = f.new_slot(48, 8, 96);
        f.slots[dst_48.index()].escaped = true;
        let p_tmp1 = f.new_val(Ty::Ptr);
        let p_tmp2 = f.new_val(Ty::Ptr);
        let p_env = f.new_val(Ty::Ptr);
        let p_dst = f.new_val(Ty::Ptr);
        let p_tmp3 = f.new_val(Ty::Ptr);
        let out = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::StackAddr { dst: p_tmp1, slot: tmp_48, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_tmp1)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::StackAddr { dst: p_tmp2, slot: tmp_48, off: 0 },
            Inst::SlotStore { ty: Ty::Ptr, slot: env_48, off: 40, val: p_tmp2 },
            Inst::StackAddr { dst: p_env, slot: env_48, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_env)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::StackAddr { dst: p_dst, slot: dst_48, off: 0 },
            Inst::StackAddr { dst: p_tmp3, slot: tmp_48, off: 0 },
            Inst::MemCpy { dst: p_dst, src: p_tmp3, len: 48 },
            Inst::SlotLoad { dst: out, ty: Ty::I64, slot: dst_48, off: 0 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        f.verify().unwrap();

        assert!(
            !elide_call_sret_bounce(&mut f, None),
            "SlotStore capturing &tmp into closure env_slot MUST block sret bounce elision!"
        );
        f.verify().unwrap();
        assert!(
            f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::MemCpy { len: 48, .. })),
            "48B MemCpy from closure-populated tmp_48 MUST remain!"
        );
    }

    #[test]
    fn wave100_sret_bounce_elides_into_later_escaped_slot_across_unwind() {
        // Exact `make_canonicalized_query_response` (`s4 -> s5`) pattern:
        // `Call(canonicalize, sret=&s4[104B], lpad=Some(lp1))` -> `Jump(cont)` -> `SlotCopy(s5, s4, 104)`
        // -> later `Call(tracing, &s5)` + `lp2: drop_glue(&s5)`. Because `s5` has ZERO uses before `SlotCopy`,
        // `elide_call_sret_bounce` MUST forward `canonicalize`'s sret directly to `&s5` and delete `s4`!
        let mut f = SsaFn::new(0, "_w100_sret_later_esc".into());
        let b0 = f.new_block();
        let b_cont = f.new_block();
        let b_lp1 = f.new_block();
        let b_lp2 = f.new_block();
        let b_done = f.new_block();
        let s4 = f.new_slot(104, 8, 0);
        let s5 = f.new_slot(104, 8, 104);
        f.slots[s4.index()].escaped = true;
        f.slots[s5.index()].escaped = true;
        let p4 = f.new_val(Ty::Ptr);
        let p5 = f.new_val(Ty::Ptr);
        let p5_lp = f.new_val(Ty::Ptr);
        f.blocks[b0.index()].insts = vec![
            Inst::StackAddr { dst: p4, slot: s4, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p4)],
                rets: vec![],
                lpad: Some(b_lp1),
                lpad_catch: false,
            })),
        ];
        f.blocks[b0.index()].term = Terminator::Jump(b_cont);
        f.blocks[b_cont.index()].insts = vec![
            Inst::SlotCopy { dst_slot: s5, dst_off: 0, src_slot: s4, src_off: 0, len: 104 },
            Inst::StackAddr { dst: p5, slot: s5, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p5)],
                rets: vec![],
                lpad: Some(b_lp2),
                lpad_catch: false,
            })),
        ];
        f.blocks[b_cont.index()].term = Terminator::Jump(b_done);
        f.blocks[b_done.index()].term = Terminator::Ret(vec![]);
        f.blocks[b_lp1.index()].term = Terminator::Trap;
        f.blocks[b_lp2.index()].insts = vec![
            Inst::StackAddr { dst: p5_lp, slot: s5, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p5_lp)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f.blocks[b_lp2.index()].term = Terminator::Trap;
        f.verify().unwrap();

        assert!(elide_call_sret_bounce(&mut f, None), "sret bounce into later-escaped s5 must elide!");
        f.verify().unwrap();
        assert!(f.slots[s4.index()].dead, "s4 must be marked dead!");
        assert!(
            !f.blocks[b_cont.index()].insts.iter().any(|i| matches!(i, Inst::SlotCopy { .. })),
            "104B SlotCopy must vanish!"
        );

        // Negative loop soundness check: if `b_cont` can loop back to `b0`, `&s5` from iter 1 could be
        // saved in a global and read by `Call(Direct(1))` in iter 2 -> MUST NOT elide!
        let mut f_loop = SsaFn::new(0, "_w100_sret_loop_neg".into());
        let lb0 = f_loop.new_block();
        let lb_hdr = f_loop.new_block();
        let lb_exit = f_loop.new_block();
        let cond = f_loop.new_val(Ty::I8);
        let ls4 = f_loop.new_slot(64, 8, 0);
        let ls5 = f_loop.new_slot(64, 8, 64);
        f_loop.slots[ls4.index()].escaped = true;
        f_loop.slots[ls5.index()].escaped = true;
        let lp4 = f_loop.new_val(Ty::Ptr);
        let lp5 = f_loop.new_val(Ty::Ptr);
        f_loop.params = vec![(AbiReg::Gpr(0), Ty::I8, cond)];
        f_loop.blocks[lb0.index()].insts = vec![Inst::Param { dst: cond, ty: Ty::I8, reg: AbiReg::Gpr(0) }];
        f_loop.blocks[lb0.index()].term = Terminator::Jump(lb_hdr);
        f_loop.blocks[lb_hdr.index()].insts = vec![
            Inst::StackAddr { dst: lp4, slot: ls4, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, lp4)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::SlotCopy { dst_slot: ls5, dst_off: 0, src_slot: ls4, src_off: 0, len: 64 },
            Inst::StackAddr { dst: lp5, slot: ls5, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, lp5)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_loop.blocks[lb_hdr.index()].term = Terminator::BrIf { cond, then_bb: lb_hdr, else_bb: lb_exit };
        f_loop.blocks[lb_exit.index()].term = Terminator::Ret(vec![]);
        f_loop.verify().unwrap();
        assert!(
            !elide_call_sret_bounce(&mut f_loop, None),
            "escaped dst slot inside a loop MUST NOT elide!"
        );
    }

    #[test]
    fn wave101_straddle_composed_load_and_ro_derived_ptr_licm_vs_dse_soundness() {
        // Part 1: Unaligned 8B `SlotLoad` at offset +1 straddling two adjacent 8B `SlotStore`s at 0 and 8
        // must compose into `(x0 >> 8) | (x1 << 56)` (eliminating `SlotLoad`!), while an intervening partial
        // store at offset 3 must kill `lo` so stale straddle forwarding NEVER fires.
        let mut f = SsaFn::new(0, "_w101_straddle_ok".into());
        let b0 = f.new_block();
        let s0 = f.new_slot(24, 8, 0);
        let x0 = f.new_val(Ty::I64);
        let x1 = f.new_val(Ty::I64);
        let out = f.new_val(Ty::I64);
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
        assert!(
            !f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::SlotLoad { .. })),
            "straddling 8B SlotLoad must be composed into (x0>>8)|(x1<<56): {}",
            crate::dump::text(&f)
        );
        assert!(f.blocks[b0.index()].insts.iter().any(|i| matches!(
            i,
            Inst::IntBinImm { op: IntBinOp::LShr, imm: 8, .. }
        )));
        assert!(f.blocks[b0.index()].insts.iter().any(|i| matches!(
            i,
            Inst::IntBinImm { op: IntBinOp::Shl, imm: 56, .. }
        )));

        // Negative straddle test: partial 1B store at offset 3 kills `lo` at offset 0.
        let mut f_neg = SsaFn::new(0, "_w101_straddle_partial_kill".into());
        let nb0 = f_neg.new_block();
        let ns0 = f_neg.new_slot(24, 8, 0);
        let nx0 = f_neg.new_val(Ty::I64);
        let nx1 = f_neg.new_val(Ty::I64);
        let nb_val = f_neg.new_val(Ty::I8);
        let nout = f_neg.new_val(Ty::I64);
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
        assert!(
            f_neg.blocks[nb0.index()].insts.iter().any(|i| matches!(i, Inst::SlotLoad { .. })),
            "intervening partial store at off 3 MUST block straddle composition!"
        );

        // Part 2: Read-only `StackAddr -> Select -> Phi -> Load` (SmallVec::IntoIter pattern):
        // write-aliasing `compute_slot_min_cap_off` leaves `min_cap[s] == u32::MAX` (unlocking LICM & forwarding),
        // while DSE `compute_uncaptured_slots` MUST keep `uncap[s] == false` so stores read via `Phi` are preserved!
        let mut f_ro = SsaFn::new(0, "_w101_ro_derived_ptr".into());
        let rb0 = f_ro.new_block();
        let rb_loop = f_ro.new_block();
        let rb_exit = f_ro.new_block();
        let rs = f_ro.new_slot(64, 8, 0);
        f_ro.slots[rs.index()].escaped = true;
        let is_inl = f_ro.new_val(Ty::I8);
        let heap_p = f_ro.new_val(Ty::Ptr);
        let end_p = f_ro.new_val(Ty::Ptr);
        let sp0 = f_ro.new_val(Ty::Ptr);
        let sel_p = f_ro.new_val(Ty::Ptr);
        let cur_p = f_ro.new_val(Ty::Ptr);
        let nxt_p = f_ro.new_val(Ty::Ptr);
        let ld_v = f_ro.new_val(Ty::I64);
        let acc = f_ro.new_val(Ty::I64);
        let acc2 = f_ro.new_val(Ty::I64);
        let z = f_ro.new_val(Ty::I64);
        f_ro.params = vec![
            (AbiReg::Gpr(0), Ty::I8, is_inl),
            (AbiReg::Gpr(1), Ty::Ptr, heap_p),
            (AbiReg::Gpr(2), Ty::Ptr, end_p),
        ];
        f_ro.blocks[rb0.index()].insts = vec![
            Inst::Param { dst: is_inl, ty: Ty::I8, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: heap_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: end_p, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            Inst::StackAddr { dst: sp0, slot: rs, off: 0 },
            Inst::Select { dst: sel_p, ty: Ty::Ptr, cond: is_inl, tval: sp0, fval: heap_p },
        ];
        f_ro.blocks[rb0.index()].term = Terminator::Jump(rb_loop);
        f_ro.blocks[rb_loop.index()].phis = vec![
            Phi { dst: cur_p, ty: Ty::Ptr, args: vec![(rb0, sel_p), (rb_loop, nxt_p)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(rb0, z), (rb_loop, acc2)] },
        ];
        f_ro.blocks[rb_loop.index()].insts = vec![
            Inst::Load { dst: ld_v, ty: Ty::I64, ptr: cur_p, off: 0 },
            Inst::IntBin { dst: acc2, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: ld_v },
            Inst::IntBinImm { dst: nxt_p, ty: Ty::Ptr, op: IntBinOp::Add, lhs: cur_p, imm: 8 },
        ];
        f_ro.blocks[rb_loop.index()].term = Terminator::BrICmp {
            ty: Ty::Ptr, op: crate::ir::ICmpOp::Ne, lhs: nxt_p, rhs: end_p, then_bb: rb_loop, else_bb: rb_exit,
        };
        f_ro.blocks[rb_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc2)]);
        f_ro.verify().unwrap();
        let ptrs_ro = PtrTable::build(&f_ro);
        let min_cap_ro = compute_slot_min_cap_off(&f_ro, &ptrs_ro, None);
        assert_eq!(min_cap_ro[rs.index()], u32::MAX, "read-only Select/Phi ptr must NOT poison write-aliasing min_cap!");
        let uncap_dse = compute_uncaptured_slots(&f_ro, &ptrs_ro, None);
        assert!(!uncap_dse[rs.index()], "DSE MUST still treat Select/Phi-read slot as captured!");

        // Part 3: Negative write-escape soundness check — adding a `Store` through `cur_p` MUST poison `min_cap[rs] = 0`!
        f_ro.blocks[rb_loop.index()].insts.push(Inst::Store { ty: Ty::I64, ptr: cur_p, off: 0, val: acc2 });
        f_ro.verify().unwrap();
        let ptrs_rw = PtrTable::build(&f_ro);
        let min_cap_rw = compute_slot_min_cap_off(&f_ro, &ptrs_rw, None);
        assert_eq!(min_cap_rw[rs.index()], 0, "Store through Select/Phi derived ptr MUST poison min_cap to 0!");
    }

    #[test]
    fn wave104_noalias_unescaped_slot_i8_and_writes_g0_g8_only_param_forwarding() {
        // 1. `NoaliasParamInfo`: loading `I8` flag from `self: &mut Ctx` (`param_noalias`) and storing it to an
        //    output pointer, AND storing `Load(self, 208)` into an UNESCAPED local stack slot, MUST NOT poison
        //    `self`'s `noalias` — so `Load(self, 208)` forwards across an opaque `Span::with_parent` call!
        let mut f = SsaFn::new(1, "_w104_noalias_unescaped_slot".into());
        let b0 = f.new_block();
        let s_loc = f.new_slot(8, 8, 0);
        let p_self = f.new_val(Ty::Ptr);
        let p_out = f.new_val(Ty::Ptr);
        let flag = f.new_val(Ty::I8);
        let tcx1 = f.new_val(Ty::I64);
        let tcx2 = f.new_val(Ty::I64);
        let span = f.new_val(Ty::I64);
        let res = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p_self),
            (AbiReg::Gpr(1), Ty::Ptr, p_out),
        ];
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

        // 2. `WRITES_G0_G8_ONLY` call (`[0..8)`) on `noalias` `self` (`Gpr(0)`) MUST forward BOTH:
        //    - disjoint `Load(self, 208)`, AND
        //    - disjoint heap `Load(heap_p, 0)` (loaded from `other`),
        //    while STILL killing overlapping `Load(self, 0)`!
        let mut wr_a = FnAttrs::from_bits(FnAttrs::WRITES_G0_G8_ONLY | FnAttrs::NO_UNWIND);
        wr_a.no_capture = FnAttrs::ALL_NC_MASK;
        wr_a.arg_write_bounds = 2; // code 2 -> (2-1)*8 = 8B write bound on Gpr(0)
        let attrs = vec![wr_a];

        let mut f2 = SsaFn::new(1, "_w104_g0_param_forward".into());
        let d0 = f2.new_block();
        let s = f2.new_val(Ty::Ptr);
        let o = f2.new_val(Ty::Ptr);
        let hp = f2.new_val(Ty::Ptr);
        let a1 = f2.new_val(Ty::I64);
        let a2 = f2.new_val(Ty::I64);
        let b1 = f2.new_val(Ty::I64);
        let b2 = f2.new_val(Ty::I64);
        let h1 = f2.new_val(Ty::I64);
        let h2 = f2.new_val(Ty::I64);
        let t1 = f2.new_val(Ty::I64);
        let t2 = f2.new_val(Ty::I64);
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
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, s)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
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
        // 1. `VecStore [p, 0, v0]` -> `VecLoad [p, 0]` (must forward `v0`!) -> redundant `VecStore [p, 0, v0]`
        //    (must delete!) -> overlapping scalar `Store [p, 8, c]` -> `VecLoad [p, 0]` (MUST NOT forward `v0`!)
        //    -> second `VecLoad [p, 0]` (must CSE with first post-store `VecLoad`!).
        let mut f = SsaFn::new(0, "_w112_vec_fwd".into());
        let b0 = f.new_block();
        let p = f.new_val(Ty::Ptr);
        let q = f.new_val(Ty::Ptr);
        let v0 = f.new_val(Ty::V128);
        let v1 = f.new_val(Ty::V128);
        let v2 = f.new_val(Ty::V128);
        let v3 = f.new_val(Ty::V128);
        let c7 = f.new_val(Ty::I64);
        let xr = f.new_val(Ty::V128);
        let xr2 = f.new_val(Ty::V128);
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
        let mut m = concorde_codegen::ir::ModuleBuf::new(
            &ctx,
            concorde_codegen::ir::Caps { ops: 16, funcs: 5, blocks: 8 },
        )
        .unwrap();
        m.n_funcs = 5;
        m.imports = vec![
            "_concorde_slab_alloc".into(), // Ext(0): pure fresh alloc
            "_realloc".into(),             // Ext(1): NOT RET_FRESH (may return old_ptr!)
            "_opaque_side_effect".into(),  // Ext(2): opaque call
        ];

        // fn 0: pure fresh allocator wrapper (`__concorde_slab_alloc`) -> MUST infer `FnAttrs::RET_FRESH`!
        let mut f_alloc = SsaFn::new(0, "w116_alloc".into());
        let a0 = f_alloc.new_block();
        let asz = f_alloc.new_val(Ty::I64);
        let ap = f_alloc.new_val(Ty::Ptr);
        f_alloc.params = vec![(AbiReg::Gpr(0), Ty::I64, asz)];
        f_alloc.blocks[a0.index()].insts = vec![
            Inst::Param { dst: asz, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, asz)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, ap)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_alloc.blocks[a0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ap)]);

        // fn 1: `realloc` wrapper -> MUST NOT infer `FnAttrs::RET_FRESH`!
        let mut f_realloc = SsaFn::new(1, "w116_realloc".into());
        let r0 = f_realloc.new_block();
        let rp0 = f_realloc.new_val(Ty::Ptr);
        let rsz = f_realloc.new_val(Ty::I64);
        let rp1 = f_realloc.new_val(Ty::Ptr);
        f_realloc.params = vec![(AbiReg::Gpr(0), Ty::Ptr, rp0), (AbiReg::Gpr(1), Ty::I64, rsz)];
        f_realloc.blocks[r0.index()].insts = vec![
            Inst::Param { dst: rp0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: rsz, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, rp0), (AbiReg::Gpr(1), Ty::I64, rsz)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, rp1)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_realloc.blocks[r0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, rp1)]);

        // fn 2: escaping allocator (stores fresh ptr into global) -> MUST NOT infer `FnAttrs::RET_FRESH`!
        let mut f_esc = SsaFn::new(2, "w116_alloc_esc".into());
        let e0 = f_esc.new_block();
        let esz = f_esc.new_val(Ty::I64);
        let ep = f_esc.new_val(Ty::Ptr);
        let eg = f_esc.new_val(Ty::Ptr);
        f_esc.params = vec![(AbiReg::Gpr(0), Ty::I64, esz)];
        f_esc.blocks[e0.index()].insts = vec![
            Inst::Param { dst: esz, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, esz)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, ep)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::GlobalAddr { dst: eg, kind: GlobalKind::Data(0) },
            Inst::Store { ty: Ty::Ptr, ptr: eg, off: 0, val: ep },
        ];
        f_esc.blocks[e0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ep)]);

        // fn 3: opaque helper calling Ext(2).
        let mut f_op = SsaFn::new(3, "w116_opaque".into());
        let o0 = f_op.new_block();
        let op0 = f_op.new_val(Ty::Ptr);
        f_op.params = vec![(AbiReg::Gpr(0), Ty::Ptr, op0)];
        f_op.blocks[o0.index()].insts = vec![
            Inst::Param { dst: op0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, op0)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_op.blocks[o0.index()].term = Terminator::Ret(vec![]);

        // fn 4: Caller allocates `p = fn0(16)`, stores `42` -> stores `99` to unrelated `param` -> calls `fn3(param)`
        // -> loads `[p+0]` (MUST forward `42`!), overwrites `[p+0] = 77` (dead pre-call store `42` MUST be killed by DSE!),
        // AND preserves `LoadIdx(unescaped_slot, idx)` across `fn3(param)`!
        let mut f_use = SsaFn::new(4, "w116_caller".into());
        let u0 = f_use.new_block();
        let arr_slot = f_use.new_slot(32, 8, 0);
        let param = f_use.new_val(Ty::Ptr);
        let idx = f_use.new_val(Ty::I64);
        let c16 = f_use.new_val(Ty::I64);
        let c42 = f_use.new_val(Ty::I64);
        let c77 = f_use.new_val(Ty::I64);
        let c99 = f_use.new_val(Ty::I64);
        let fp = f_use.new_val(Ty::Ptr);
        let sp = f_use.new_val(Ty::Ptr);
        let ld_p = f_use.new_val(Ty::I64);
        let ld_s1 = f_use.new_val(Ty::I64);
        let ld_s2 = f_use.new_val(Ty::I64);
        let s1 = f_use.new_val(Ty::I64);
        let s2 = f_use.new_val(Ty::I64);
        f_use.params = vec![(AbiReg::Gpr(0), Ty::Ptr, param), (AbiReg::Gpr(1), Ty::I64, idx)];
        f_use.blocks[u0.index()].insts = vec![
            Inst::Param { dst: param, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c16, ty: Ty::I64, val: 16 },
            Inst::Const { dst: c42, ty: Ty::I64, val: 42 },
            Inst::Const { dst: c77, ty: Ty::I64, val: 77 },
            Inst::Const { dst: c99, ty: Ty::I64, val: 99 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c16)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, fp)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::StackAddr { dst: sp, slot: arr_slot, off: 0 },
            Inst::SlotStore { ty: Ty::I64, slot: arr_slot, off: 0, val: c99 },
            Inst::LoadIdx { dst: ld_s1, ty: Ty::I64, base: sp, idx, scale: 3 },
            Inst::Store { ty: Ty::I64, ptr: fp, off: 0, val: c42 },
            Inst::Store { ty: Ty::I64, ptr: param, off: 0, val: c99 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, param)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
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
        assert!(
            !caller.blocks[0].insts.iter().any(|i| matches!(i, Inst::Load { ptr, .. } if *ptr == fp)),
            "Load(fresh_alloc, 0) must forward 42 across unrelated param store & opaque call:\n{}",
            crate::dump::text(caller)
        );
        let n_fp_stores = caller.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::Store { ptr, .. } if *ptr == fp))
            .count();
        assert_eq!(
            n_fp_stores, 1,
            "dead pre-call Store(fresh_alloc, 0, 42) must be eliminated by DSE across opaque call:\n{}",
            crate::dump::text(caller)
        );
        let n_s_loadidx = caller.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::LoadIdx { base, .. } if *base == sp))
            .count();
        assert_eq!(
            n_s_loadidx, 1,
            "second LoadIdx on unescaped stack slot must CSE across opaque call:\n{}",
            crate::dump::text(caller)
        );
    }

    /// Wave 119 (#B): Transitive multi-hop `MemCpy` + `SlotCopy` store-to-load forwarding (surviving
    /// intermediate-slot overwrite!) AND composed (`2×I32 -> I64`) forwarding across `SlotCopy`,
    /// verified live on Apple Silicon `MAP_JIT`!
    #[test]
    fn wave119_transitive_memcpy_slotcopy_store_to_load_forwarding_live_jit() {
        let mut f = SsaFn::new(0, "_w119_copy_fwd".into());
        let bb = f.new_block();
        let src_p = f.new_val(Ty::Ptr);
        let lo = f.new_val(Ty::I32);
        let hi = f.new_val(Ty::I32);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, src_p),
            (AbiReg::Gpr(1), Ty::I32, lo),
            (AbiReg::Gpr(2), Ty::I32, hi),
        ];
        let s0 = f.new_slot(16, 8, 0);
        let s1 = f.new_slot(16, 8, 16);
        let s2 = f.new_slot(8, 8, 32);
        let s3 = f.new_slot(8, 8, 40);
        let p_s0 = f.new_val(Ty::Ptr);
        let k999 = f.new_val(Ty::I64);
        let v_src8 = f.new_val(Ty::I64);
        let v_s1_8 = f.new_val(Ty::I64);
        let v_s3_0 = f.new_val(Ty::I64);
        let sum1 = f.new_val(Ty::I64);
        let sum2 = f.new_val(Ty::I64);
        f.blocks[bb.index()].insts = vec![
            Inst::Param { dst: src_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: lo, ty: Ty::I32, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: hi, ty: Ty::I32, reg: AbiReg::Gpr(2) },
            Inst::StackAddr { dst: p_s0, slot: s0, off: 0 },
            // 2-hop chain: `src_p --MemCpy--> s0 --SlotCopy--> s1`, then clobber `s0`!
            Inst::MemCpy { dst: p_s0, src: src_p, len: 16 },
            Inst::SlotCopy { dst_slot: s1, dst_off: 0, src_slot: s0, src_off: 0, len: 16 },
            Inst::Const { dst: k999, ty: Ty::I64, val: 999 },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 0, val: k999 },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 8, val: k999 },
            // Load `src_p + 8` AFTER `s0` was clobbered, then load `s1 + 8` -> MUST forward `v_src8`!
            Inst::Load { dst: v_src8, ty: Ty::I64, ptr: src_p, off: 8 },
            Inst::SlotLoad { dst: v_s1_8, ty: Ty::I64, slot: s1, off: 8 },
            // Composed 2×I32 -> I64 forwarding across `SlotCopy(s3, s2, 8)`!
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
        assert!(
            !has_slot_loads,
            "both SlotLoad(s1, 8) and composed SlotLoad(s3, 0) must forward across MemCpy/SlotCopy:\n{}",
            crate::dump::text(&f)
        );

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            let ctx = concorde_gpu::MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 1, blocks: 8 }).unwrap();
            m.n_funcs = 1;
            m.names = vec!["_w119_copy_fwd".into()];
            m.native_fns = vec![Some(crate::emit_a64::compile_fn(&f).expect("compile _w119_copy_fwd"))];
            let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let f_jit: extern "C" fn(*const [u64; 2], u32, u32) -> u64 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w119_copy_fwd")).unwrap() as usize) };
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

        // Callee 0: `fn write_out_read_in(out: *mut u64, inp: *const u64)` -> writes `Gpr(0)`, `Gpr(1)` is `arg_readonly`!
        let mut f_ro_call = SsaFn::new(0, "write_out_read_in".into());
        let b0 = f_ro_call.new_block();
        let o0 = f_ro_call.new_val(Ty::Ptr);
        let i0 = f_ro_call.new_val(Ty::Ptr);
        let ld0 = f_ro_call.new_val(Ty::I64);
        f_ro_call.params = vec![(AbiReg::Gpr(0), Ty::Ptr, o0), (AbiReg::Gpr(1), Ty::Ptr, i0)];
        f_ro_call.blocks[b0.index()].insts = vec![
            Inst::Param { dst: o0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: i0, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: ld0, ty: Ty::I64, ptr: i0, off: 0 },
            Inst::Store { ty: Ty::I64, ptr: o0, off: 0, val: ld0 },
        ];
        f_ro_call.blocks[b0.index()].term = Terminator::Ret(vec![]);

        // Callee 1: fresh allocator shim (`RET_FRESH`).
        let mut f_alloc = SsaFn::new(1, "my_alloc".into());
        let b1 = f_alloc.new_block();
        let sz = f_alloc.new_val(Ty::I64);
        let ptr = f_alloc.new_val(Ty::Ptr);
        f_alloc.params = vec![(AbiReg::Gpr(0), Ty::I64, sz)];
        f_alloc.blocks[b1.index()].insts = vec![
            Inst::Param { dst: sz, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, sz)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_alloc.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)]);

        // Callee 2: mutating call that DOES write `Gpr(1)` (negative soundness test!).
        let mut f_mut = SsaFn::new(2, "mutate_both".into());
        let b2 = f_mut.new_block();
        let m0 = f_mut.new_val(Ty::Ptr);
        let m1 = f_mut.new_val(Ty::Ptr);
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

        // Caller 3: exercises all 3 forwarding wins + 1 negative guard!
        let mut f = SsaFn::new(3, "caller_w121".into());
        let bb = f.new_block();
        let p_in = f.new_val(Ty::Ptr);
        let p_out = f.new_val(Ty::Ptr);
        let idx = f.new_val(Ty::I64);
        let atom_p = f.new_val(Ty::Ptr);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p_in),
            (AbiReg::Gpr(1), Ty::Ptr, p_out),
            (AbiReg::Gpr(2), Ty::I64, idx),
            (AbiReg::Gpr(3), Ty::Ptr, atom_p),
        ];
        f.param_noalias.insert(p_in);
        f.param_noalias.insert(p_out);
        let k16 = f.new_val(Ty::I64);
        let k77 = f.new_val(Ty::I64);
        let fp = f.new_val(Ty::Ptr);
        let v_in1 = f.new_val(Ty::I64);
        let v_in2 = f.new_val(Ty::I64);
        let v_fp1 = f.new_val(Ty::I64);
        let v_at = f.new_val(Ty::I64);
        let v_fp2 = f.new_val(Ty::I64);
        let v_in3 = f.new_val(Ty::I64);
        let sum1 = f.new_val(Ty::I64);
        let sum2 = f.new_val(Ty::I64);
        let sum3 = f.new_val(Ty::I64);
        let sum4 = f.new_val(Ty::I64);
        f.blocks[bb.index()].insts = vec![
            Inst::Param { dst: p_in, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_out, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: atom_p, ty: Ty::Ptr, reg: AbiReg::Gpr(3) },
            Inst::Const { dst: k16, ty: Ty::I64, val: 16 },
            Inst::Const { dst: k77, ty: Ty::I64, val: 77 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, k16)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, fp)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Store { ty: Ty::I64, ptr: fp, off: 0, val: k77 },
            // 1. Load from `p_in`, then call `write_out_read_in(p_out, p_in)` (`Gpr(1)` is `arg_readonly`!).
            Inst::Load { dst: v_in1, ty: Ty::I64, ptr: p_in, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_out), (AbiReg::Gpr(1), Ty::Ptr, p_in)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            // Redundant `Load(p_in, 0)` MUST forward to `v_in1`!
            Inst::Load { dst: v_in2, ty: Ty::I64, ptr: p_in, off: 0 },
            // 2. Disjoint `StoreIdx(p_out, idx, v_in2)` MUST NOT kill `fp` (`RET_FRESH`)!
            Inst::StoreIdx { ty: Ty::I64, base: p_out, idx, scale: 3, val: v_in2 },
            Inst::Load { dst: v_fp1, ty: Ty::I64, ptr: fp, off: 0 },
            // 3. `AtomicLoad(atom_p)` MUST NOT kill thread-private unescaped `fp` (`RET_FRESH`)!
            Inst::AtomicLoad { dst: v_at, ty: Ty::I64, ptr: atom_p, ord: AtomicOrd::Acquire },
            Inst::Load { dst: v_fp2, ty: Ty::I64, ptr: fp, off: 0 },
            // 4. Negative soundness guard: `mutate_both(p_out, p_in)` DOES write `p_in`, so `v_in3` MUST NOT forward!
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_out), (AbiReg::Gpr(1), Ty::Ptr, p_in)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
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

        let fp_loads = caller.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::Load { ptr, .. } if *ptr == fp))
            .count();
        assert_eq!(
            fp_loads, 0,
            "both Load(fp, 0) after StoreIdx(p_out) and AtomicLoad must forward to k77:\n{}",
            crate::dump::text(caller)
        );
        let p_in_loads = caller.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::Load { ptr, .. } if *ptr == p_in))
            .count();
        assert_eq!(
            p_in_loads, 2,
            "v_in2 after arg_readonly call must fold to v_in1, while v_in3 after mutate_both must stay (2 loads total):\n{}",
            crate::dump::text(caller)
        );
    }

    /// Wave 124 (`#3036` §1): `PtrTable::noalias_param_root` Load-CSE across `arg_readonly` & `READ_ONLY` calls
    /// on dynamic-index `PtrIdx(p_noalias, idx, scale)` element pointers (`let elem = &slice[i]`), PLUS negative
    /// soundness guard when a subsequent call mutates `elem`!
    #[test]
    fn wave124_ptridx_noalias_root_load_cse_across_arg_readonly_and_readonly_calls() {
        // Callee 0: `log_and_write(out, elem)` — writes global + `out`, ONLY reads `Gpr(1)` (`arg_readonly(1)`!)
        let mut f_arg_ro = SsaFn::new(0, "log_and_write".into());
        {
            let b0 = f_arg_ro.new_block();
            let p_out = f_arg_ro.new_val(Ty::Ptr);
            let p_el = f_arg_ro.new_val(Ty::Ptr);
            let g_p = f_arg_ro.new_val(Ty::Ptr);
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

        // Callee 1: `mutate_elem(el)` — mutates `*el` (NOT `arg_readonly(0)`!)
        let mut f_mut = SsaFn::new(1, "mutate_elem".into());
        {
            let b0 = f_mut.new_block();
            let p_el = f_mut.new_val(Ty::Ptr);
            let k1 = f_mut.new_val(Ty::I64);
            f_mut.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_el)];
            f_mut.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p_el, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: k1, ty: Ty::I64, val: 1 },
                Inst::Store { ty: Ty::I64, ptr: p_el, off: 0, val: k1 },
            ];
            f_mut.blocks[b0.index()].term = Terminator::Ret(vec![]);
        }

        // Caller 2: `elem = PtrIdx(p_slice, idx, 3)` (`p_slice` is `param_noalias`), loads `*elem`, calls
        // `log_and_write(p_out, elem)` (global-writing + `arg_readonly(1)`!), reloads `*elem` (MUST CSE!), then
        // calls `mutate_elem(elem)`, reloads `*elem` (MUST NOT CSE!).
        let mut f = SsaFn::new(2, "caller_ptridx_cse".into());
        let b0 = f.new_block();
        let p_slice = f.new_val(Ty::Ptr);
        let idx = f.new_val(Ty::I64);
        let p_out = f.new_val(Ty::Ptr);
        let elem = f.new_val(Ty::Ptr);
        let v1 = f.new_val(Ty::I64);
        let v2 = f.new_val(Ty::I64);
        let v3 = f.new_val(Ty::I64);
        let s1 = f.new_val(Ty::I64);
        let s2 = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p_slice),
            (AbiReg::Gpr(1), Ty::I64, idx),
            (AbiReg::Gpr(2), Ty::Ptr, p_out),
        ];
        f.param_noalias.insert(p_slice);
        f.param_noalias.insert(p_out);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_slice, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p_out, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::PtrIdx { dst: elem, base: p_slice, idx, scale: 3 },
            Inst::Load { dst: v1, ty: Ty::I64, ptr: elem, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_out), (AbiReg::Gpr(1), Ty::Ptr, elem)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Load { dst: v2, ty: Ty::I64, ptr: elem, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, elem)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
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

        let elem_loads = caller.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::Load { ptr, .. } if *ptr == elem))
            .count();
        assert_eq!(
            elem_loads, 2,
            "v2 after arg_readonly call must CSE to v1, while v3 after mutate_elem must stay (2 loads total):\n{}",
            crate::dump::text(caller)
        );
    }

    /// Wave 126 (`#3083` §8): Same-size `Ptr <-> I64` bitcast forwarding (preserving `f.nonnull`),
    /// `VecConst`/`VecSplat(const)` `VecStore` -> scalar `Inst::Const` forwarding, `VecLoad -> VecStore`
    /// 16B copy-pair scalar forwarding, and redundant copy-peer `SlotCopy` elision + live ARM64 `MAP_JIT`!
    #[test]
    fn wave126_bitcast_vecconst_vecload_copy_and_redundant_memcpy_elision_live_jit() {
        let mut f = SsaFn::new(0, "_w126_mem_fwd".into());
        let b0 = f.new_block();
        let b_ok = f.new_block();
        let b_trap = f.new_block();
        let p_in = f.new_val(Ty::Ptr);
        let x_in = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::Ptr, p_in));
        f.params.push((AbiReg::Gpr(1), Ty::I64, x_in));
        f.nonnull.insert(p_in);

        let s_a = f.new_slot(32, 16, 0);
        let s_b = f.new_slot(32, 16, 32);
        let s_c = f.new_slot(16, 16, 64);
        let sa = f.new_val(Ty::Ptr);
        let sb = f.new_val(Ty::Ptr);
        let sc = f.new_val(Ty::Ptr);
        let p_as_i64 = f.new_val(Ty::I64);
        let v_lo = f.new_val(Ty::V128);
        let v_splat_b = f.new_val(Ty::I8);
        let v_splat = f.new_val(Ty::V128);
        let c_hi32 = f.new_val(Ty::I32);
        let c_hi32_64 = f.new_val(Ty::I64);
        let c_splat16 = f.new_val(Ty::I16);
        let c_splat16_64 = f.new_val(Ty::I64);
        let v_ld = f.new_val(Ty::V128);
        let b_x = f.new_val(Ty::I64);
        let sum1 = f.new_val(Ty::I64);
        let sum2 = f.new_val(Ty::I64);
        let sum3 = f.new_val(Ty::I64);

        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_in, reg: AbiReg::Gpr(0), ty: Ty::Ptr },
            Inst::Param { dst: x_in, reg: AbiReg::Gpr(1), ty: Ty::I64 },
            Inst::StackAddr { dst: sa, slot: s_a, off: 0 },
            Inst::StackAddr { dst: sb, slot: s_b, off: 0 },
            Inst::StackAddr { dst: sc, slot: s_c, off: 0 },
            // 1. Store(Ptr, nonnull) -> Load(I64): forwards via Bitcast and preserves `f.nonnull`!
            Inst::Store { ty: Ty::Ptr, ptr: sa, off: 0, val: p_in },
            Inst::Store { ty: Ty::I64, ptr: sa, off: 8, val: x_in },
            Inst::Load { dst: p_as_i64, ty: Ty::I64, ptr: sa, off: 0 },
            // 2. VecLoad(sa) -> VecStore(sb) 16B copy-pair: Load(sb, 8) forwards directly to `x_in`!
            Inst::VecLoad { dst: v_ld, ptr: sa, off: 0 },
            Inst::VecStore { ptr: sb, off: 0, val: v_ld },
            Inst::Load { dst: b_x, ty: Ty::I64, ptr: sb, off: 8 },
            // 3. Redundant SlotCopy(s_a[0..16], s_b[0..16]) -> already copy peers -> deleted!
            Inst::SlotCopy { dst_slot: s_a, dst_off: 0, src_slot: s_b, src_off: 0, len: 16 },
            // 4. VecStore(VecConst) -> scalar I32 load at +12 -> Const(0x1122_3344)!
            Inst::VecConst { dst: v_lo, lo: 0x0102_0304_0506_0708, hi: 0x1122_3344_5566_7788 },
            Inst::VecStore { ptr: sa, off: 16, val: v_lo },
            Inst::Load { dst: c_hi32, ty: Ty::I32, ptr: sa, off: 28 },
            // 5. VecStore(VecSplat(0xAB)) -> scalar I16 load at +6 -> Const(0xABAB)!
            Inst::Const { dst: v_splat_b, ty: Ty::I8, val: 0xAB },
            Inst::VecSplat { dst: v_splat, elem: VecElem::I8, src: v_splat_b },
            Inst::VecStore { ptr: sc, off: 0, val: v_splat },
            Inst::SlotLoad { dst: c_splat16, ty: Ty::I16, slot: s_c, off: 6 },
        ];
        // Branch on `p_as_i64 == 0` -> must fold away `b_trap` because `f.nonnull` propagated through Bitcast!
        f.blocks[b0.index()].term = Terminator::BrICmpImm {
            op: crate::ir::ICmpOp::Eq,
            ty: Ty::I64,
            lhs: p_as_i64,
            imm: 0,
            then_bb: b_trap,
            else_bb: b_ok,
        };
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

        assert!(
            !f.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "nonnull propagated across Ptr->I64 Bitcast must eliminate null check Trap:\n{}",
            crate::dump::text(&f)
        );
        let mem_ops = f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| {
                matches!(
                    i,
                    Inst::Load { .. } | Inst::SlotLoad { .. } | Inst::SlotCopy { .. } | Inst::MemCpy { .. }
                )
            })
            .count();
        assert_eq!(
            mem_ops, 0,
            "all scalar loads & redundant SlotCopy must vanish after Wave 126 forwarding:\n{}",
            crate::dump::text(&f)
        );

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            let ctx = concorde_gpu::MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 1, blocks: 8 }).unwrap();
            m.n_funcs = 1;
            m.names = vec!["_w126_mem_fwd".into()];
            m.native_fns = vec![Some(crate::emit_a64::compile_fn(&f).expect("compile _w126_mem_fwd"))];
            let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let f_jit: extern "C" fn(u64, u64) -> u64 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w126_mem_fwd")).unwrap() as usize) };
            assert_eq!(f_jit(0x1000, 42), 42u64 + 0x1122_3344 + 0xABAB + 0x1000);
        }
    }

    /// Wave 127 (`#3145`): Interprocedural `FnAttrs::RET_ZEROED` inference + `MemState::zeroed_ptrs`
    /// load forwarding across partial writes (`[0..8)` written, `[8..16)` still zero -> folds to `0`!).
    #[test]
    fn wave127_ret_zeroed_alloc_forwarding_across_partial_writes_and_calls() {
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = concorde_codegen::ir::ModuleBuf::new(
            &ctx,
            concorde_codegen::ir::Caps { ops: 8, funcs: 3, blocks: 8 },
        )
        .unwrap();
        m.n_funcs = 3;
        let imp_calloc = m.import("_calloc").0;
        let imp_opaque = m.import("_w127_unrelated_side_effect").0;

        // f0: pure zeroed alloc wrapper around `_calloc(1, sz)` -> MUST infer `RET_FRESH | RET_ZEROED`!
        let mut f0 = SsaFn::new(0, "_w127_alloc_zeroed".into());
        {
            let b0 = f0.new_block();
            let sz = f0.new_val(Ty::I64);
            let one = f0.new_val(Ty::I64);
            let p = f0.new_val(Ty::Ptr);
            f0.params = vec![(AbiReg::Gpr(0), Ty::I64, sz)];
            f0.blocks[b0.index()].insts = vec![
                Inst::Param { dst: sz, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: one, ty: Ty::I64, val: 1 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(imp_calloc),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, one), (AbiReg::Gpr(1), Ty::I64, sz)],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, p)]);
        }

        // f1: dirty wrapper that writes 7 to `*p` before returning -> MUST NOT infer `RET_ZEROED`!
        let mut f1 = SsaFn::new(1, "_w127_alloc_dirty".into());
        {
            let b0 = f1.new_block();
            let sz = f1.new_val(Ty::I64);
            let p = f1.new_val(Ty::Ptr);
            let c7 = f1.new_val(Ty::I64);
            f1.params = vec![(AbiReg::Gpr(0), Ty::I64, sz)];
            f1.blocks[b0.index()].insts = vec![
                Inst::Param { dst: sz, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(0),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, sz)],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Const { dst: c7, ty: Ty::I64, val: 7 },
                Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: c7 },
            ];
            f1.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, p)]);
        }

        // f2: calls `f0(32)`, writes `x` to `[p+0]`, calls opaque side-effect (without passing `p`),
        // then loads `[p+8]` (untouched zeroed -> folds to `0`!) + `[p+0]` (forwards to `x`!).
        let mut f2 = SsaFn::new(2, "_w127_caller".into());
        {
            let b0 = f2.new_block();
            let x = f2.new_val(Ty::I64);
            let c32 = f2.new_val(Ty::I64);
            let p = f2.new_val(Ty::Ptr);
            let v0 = f2.new_val(Ty::I64);
            let v8 = f2.new_val(Ty::I64);
            let sum = f2.new_val(Ty::I64);
            f2.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
            f2.blocks[b0.index()].insts = vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: c32, ty: Ty::I64, val: 32 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(0),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, c32)],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: x },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(imp_opaque),
                    args: vec![],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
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
        assert_eq!(
            loads, 0,
            "both [p+0] (-> x) and untouched [p+8] (-> 0) on RET_ZEROED fresh alloc must vanish:\n{}",
            crate::dump::text(caller)
        );
    }

    /// Wave 128: Pre-call by-value indirect-arg `SlotCopy(tmp_s, 0, src_s, 0, 88) -> Call(&tmp_s)` (e.g.
    /// `Resolver::resolve_ident_in_scope_set_inner` -> `visit_scopes`) must elide the 88B copy when `src_s` is
    /// unescaped and dead after the copy, and MUST preserve the copy when `src_s` is read after the call!
    #[test]
    fn wave128_pre_call_indirect_arg_slotcopy_elides_closure_env_bounce_and_guards_reuse() {
        // Positive: `src_s` (88B) written, copied to `tmp_s` (88B), `&tmp_s` passed on `AbiReg::Stack` to `Call`.
        {
            let mut f = SsaFn::new(0, "w128_precall_elide".into());
            f.out_args = 8;
            let b0 = f.new_block();
            let src_s = f.new_slot(88, 8, u32::MAX);
            let tmp_s = f.new_slot(88, 8, u32::MAX);
            f.slots[tmp_s.index()].escaped = true;
            let a = f.new_val(Ty::I64);
            f.params.push((AbiReg::Gpr(0), Ty::I64, a));
            let p_tmp = f.new_val(Ty::Ptr);
            let p_tmp_i64 = f.new_val(Ty::I64);
            let rv = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::SlotStore { ty: Ty::I64, slot: src_s, off: 0, val: a },
                Inst::SlotStore { ty: Ty::I64, slot: src_s, off: 80, val: a },
                Inst::SlotCopy { dst_slot: tmp_s, dst_off: 0, src_slot: src_s, src_off: 0, len: 88 },
                Inst::StackAddr { dst: p_tmp, slot: tmp_s, off: 0 },
                Inst::Bitcast { dst: p_tmp_i64, dst_ty: Ty::I64, src: p_tmp },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Stack { off: 0, packed: false }, Ty::I64, p_tmp_i64)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);

            assert!(elide_call_sret_bounce(&mut f, None));
            f.verify().unwrap();
            assert!(
                !f.blocks[0].insts.iter().any(|i| matches!(i, Inst::SlotCopy { .. })),
                "88B pre-call SlotCopy must be elided:\n{}",
                crate::dump::text(&f)
            );
            assert!(f.slots[tmp_s.index()].dead, "tmp_s must be marked dead after pre-call elision");
            assert!(f.slots[src_s.index()].escaped, "src_s must now be marked escaped");
        }

        // Negative: `src_s` is read AFTER the `Call` -> MUST preserve the 88B `SlotCopy`!
        {
            let mut f = SsaFn::new(1, "w128_precall_keep".into());
            f.out_args = 8;
            let b0 = f.new_block();
            let src_s = f.new_slot(88, 8, u32::MAX);
            let tmp_s = f.new_slot(88, 8, u32::MAX);
            f.slots[tmp_s.index()].escaped = true;
            let a = f.new_val(Ty::I64);
            f.params.push((AbiReg::Gpr(0), Ty::I64, a));
            let p_tmp = f.new_val(Ty::Ptr);
            let p_tmp_i64 = f.new_val(Ty::I64);
            let rv = f.new_val(Ty::I64);
            let after = f.new_val(Ty::I64);
            let sum = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::SlotStore { ty: Ty::I64, slot: src_s, off: 0, val: a },
                Inst::SlotCopy { dst_slot: tmp_s, dst_off: 0, src_slot: src_s, src_off: 0, len: 88 },
                Inst::StackAddr { dst: p_tmp, slot: tmp_s, off: 0 },
                Inst::Bitcast { dst: p_tmp_i64, dst_ty: Ty::I64, src: p_tmp },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Stack { off: 0, packed: false }, Ty::I64, p_tmp_i64)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::SlotLoad { dst: after, ty: Ty::I64, slot: src_s, off: 0 },
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: rv, rhs: after },
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);

            assert!(!elide_call_sret_bounce(&mut f, None));
            f.verify().unwrap();
            assert!(
                f.blocks[0].insts.iter().any(|i| matches!(i, Inst::SlotCopy { .. })),
                "SlotCopy MUST be preserved when src_s is read after Call"
            );
        }
    }
}
