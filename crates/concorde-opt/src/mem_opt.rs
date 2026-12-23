//! Alias-aware store-to-load forwarding, redundant load elimination (RLE), and dead store elimination (DSE).

use crate::attrs::{FnAttrs, SretOp};
use crate::ir::{AbiReg, BlockId, CallInfo, CallTarget, DomTree, GlobalKind, Inst, IntBinOp, SlotId, SsaFn, Terminator, Ty, Val, VecElem};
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

    #[inline]
    pub fn is_unescaped_slot(&self, f: &SsaFn) -> bool {
        matches!(self.base, MemBase::Slot(s) if !f.slots[s.index()].escaped)
    }
}

/// Precomputed base-pointer resolution table (`ptr_info[v] -> (MemBase, const_byte_off)`),
/// plus `slot_min_origin[v]` recording the minimum `StackAddr` origin offset for stack-derived pointers
/// (so `StackAddr(s0, 0x40) + 40` keeps origin `0x40` and never falsely claims `[0x40..0x68)` is unaliased!).
pub(crate) struct PtrTable {
    info: Vec<(MemBase, i64)>,
    slot_min_origin: Vec<i64>,
}

impl PtrTable {
    pub fn build(f: &SsaFn) -> Self {
        let rpo = f.rpo();
        Self::build_with_rpo(f, &rpo)
    }

    pub fn build_with_rpo(f: &SsaFn, rpo: &[BlockId]) -> Self {
        let nv = f.val_ty.len();
        let mut info: Vec<(MemBase, i64)> = (0..nv as u32).map(|v| (MemBase::Ptr(Val(v)), 0)).collect();
        let mut slot_min_origin: Vec<i64> = vec![0; nv];
        for &b in rpo {
            for inst in &f.blocks[b.index()].insts {
                match *inst {
                    Inst::Param { dst, .. } => {
                        info[dst.index()] = (MemBase::Param(dst), 0);
                    }
                    Inst::StackAddr { dst, slot, off } => {
                        let o = off as i64;
                        info[dst.index()] = (MemBase::Slot(slot), o);
                        slot_min_origin[dst.index()] = o;
                    }
                    Inst::GlobalAddr { dst, kind } => {
                        info[dst.index()] = (MemBase::Global(kind), 0);
                    }
                    Inst::Copy { dst, src, .. } => {
                        info[dst.index()] = info[src.index()];
                        slot_min_origin[dst.index()] = slot_min_origin[src.index()];
                    }
                    Inst::Bitcast { dst, dst_ty, src }
                        if matches!(dst_ty, Ty::Ptr | Ty::I64)
                            && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                    {
                        info[dst.index()] = info[src.index()];
                        slot_min_origin[dst.index()] = slot_min_origin[src.index()];
                    }
                    Inst::IntBinImm { dst, op: IntBinOp::Add, lhs, imm, .. } => {
                        let (base, off) = info[lhs.index()];
                        let no = off.wrapping_add(imm as i64);
                        info[dst.index()] = (base, no);
                        slot_min_origin[dst.index()] = slot_min_origin[lhs.index()].min(no);
                    }
                    Inst::IntBinImm { dst, op: IntBinOp::Sub, lhs, imm, .. } => {
                        let (base, off) = info[lhs.index()];
                        let no = off.wrapping_sub(imm as i64);
                        info[dst.index()] = (base, no);
                        slot_min_origin[dst.index()] = slot_min_origin[lhs.index()].min(no);
                    }
                    _ => {}
                }
            }
        }
        Self { info, slot_min_origin }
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

/// Sound pairwise alias query between two memory accesses `a` and `b`.
pub(crate) fn may_alias(f: &SsaFn, a: MemLoc, b: MemLoc) -> bool {
    // Read-only data is never aliased by a write (for load-vs-store queries); two rodata loads never interfere.
    if a.is_rodata() != b.is_rodata() {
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
        _ => true,
    }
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

/// Runs store-to-load forwarding, redundant load elimination, and dead store elimination on `f`.
pub fn run(f: &mut SsaFn) -> bool {
    run_with_attrs(f, None)
}

/// Runs ONLY forward `MemCpy`/`SlotCopy` copy-elision (used right between `sroa` Phase 1 `StackAddr` deref
/// rewriting and Phase 2 scalarization so temporary `56B`/`64B` stack bounces like `middle::Arena::alloc`
/// collapse straight from `src -> dst` BEFORE scalarization can shred them into scalar spills!).
pub(crate) fn elide_copies(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> bool {
    if f.blocks.is_empty() || f.inst_count() > MAX_MEM_OPT_INSTS {
        return false;
    }
    let mut changed = elide_forward_copies(f, attrs);
    changed |= sink_hot_copy_to_cold_branch(f, attrs);
    changed
}

/// Runs store-to-load forwarding, RLE, forward `MemCpy`/`SlotCopy` copy-elision, and DSE on `f`, using whole-program
/// [`FnAttrs`] so `READ_ONLY`/`NO_MEM` direct calls never kill dominating loads or block DSE / copy-elision.
pub fn run_with_attrs(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> bool {
    if f.blocks.is_empty() || f.inst_count() > MAX_MEM_OPT_INSTS {
        return false;
    }
    let mut changed = false;
    changed |= forward_and_rle(f, attrs);
    changed |= elide_forward_copies(f, attrs);
    changed |= sink_hot_copy_to_cold_branch(f, attrs);
    changed |= dead_store_elim(f, attrs);
    changed
}

/// Identifies blocks reachable ONLY through non-catch unwind `Call::lpad` edges and NEVER reaching a normal
/// `Ret` or non-unwind `TailCall` (pure cleanup/drop-glue landing-pad chains).
fn compute_unwind_only_blocks_with_preds(f: &SsaFn, preds: &[Vec<BlockId>]) -> Vec<bool> {
    let nb = f.blocks.len();
    if nb <= 1 {
        return vec![false; nb];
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
    unwind_only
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
fn elide_forward_copies(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> bool {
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
    let (dom, preds) = DomTree::compute_with_preds(f);
    if dom.rpo.is_empty() {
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

        let ptrs = PtrTable::build(f);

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
                    Inst::Load { ptr, .. } | Inst::VecLoad { ptr, .. } => {
                        if let Some((s, _)) = slot_ptr[ptr.index()] {
                            unknown_escape[s.index()] = true;
                        }
                    }
                    Inst::Store { ptr, val, .. } | Inst::VecStore { ptr, val, .. } => {
                        if let Some((s, _)) = slot_ptr[ptr.index()] {
                            unknown_escape[s.index()] = true;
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

        let loc_is_unescaped = |loc: MemLoc| -> bool {
            matches!(loc.base, MemBase::Slot(sl) if !truly_escaped[sl.index()])
        };
        let locs_may_alias = |a: MemLoc, b: MemLoc| -> bool {
            if a.is_rodata() != b.is_rodata() {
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
            may_alias(f, a, b)
        };
        let inst_may_clobber = |inst: &Inst, src_loc: MemLoc| -> bool {
            match *inst {
                Inst::Store { ty, ptr, off, .. } => locs_may_alias(ptrs.loc_of_ptr(ptr, off, ty.bytes()), src_loc),
                Inst::VecStore { ptr, off, .. } => locs_may_alias(ptrs.loc_of_ptr(ptr, off, 16), src_loc),
                Inst::SlotStore { ty, slot, off, .. } => {
                    locs_may_alias(ptrs.loc_of_slot(slot, off, ty.bytes()), src_loc)
                }
                Inst::SlotCopy { dst_slot, dst_off, len, .. } => {
                    locs_may_alias(ptrs.loc_of_slot(dst_slot, dst_off, len), src_loc)
                }
                Inst::MemCpy { dst, len, .. } => locs_may_alias(ptrs.loc_of_ptr(dst, 0, len), src_loc),
                Inst::Call(ref ci) => {
                    if !call_may_write_mem(ci, attrs) {
                        false
                    } else {
                        !src_loc.is_rodata() && !loc_is_unescaped(src_loc)
                    }
                }
                Inst::StoreIdx { .. }
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::Fence { .. } => !src_loc.is_rodata() && !loc_is_unescaped(src_loc),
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
                        .any(|inst| inst_may_clobber(inst, src_loc));
                    let head_clobbers = f.blocks[lu.bb.index()].insts[..lu.idx]
                        .iter()
                        .any(|inst| inst_may_clobber(inst, src_loc));
                    let mid_clobbers = (0..nb).any(|bi| {
                        between[bi] && f.blocks[bi].insts.iter().any(|inst| inst_may_clobber(inst, src_loc))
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
                            .any(|inst| inst_may_clobber(inst, src_loc))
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
                            .any(|inst| inst_may_clobber(inst, src_loc));
                        let head_clobbers = f.blocks[r.bb.index()].insts[..r.idx]
                            .iter()
                            .any(|inst| inst_may_clobber(inst, src_loc));
                        let mid_clobbers = (0..nb).any(|bi| {
                            between[bi] && f.blocks[bi].insts.iter().any(|inst| inst_may_clobber(inst, src_loc))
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
fn sink_hot_copy_to_cold_branch(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> bool {
    if f.slots.is_empty() || f.blocks.len() < 3 {
        return false;
    }
    let has_memcpy = f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::MemCpy { len, .. } if *len >= 32)));
    if !has_memcpy {
        return false;
    }

    let (dom, preds) = DomTree::compute_with_preds(f);
    if dom.rpo.is_empty() {
        return false;
    }
    let unwind_only = compute_unwind_only_blocks_with_preds(f, &preds);
    let ptrs = PtrTable::build_with_rpo(f, &dom.rpo);
    let nv = f.val_ty.len();
    let ns = f.slots.len();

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

    // 2. Collect per-slot MemCpy writes/reads, scalar accesses, normal escapes, and unwind-only lpad uses.
    let mut writes: Vec<Vec<(BlockId, usize, u32, u32, Val)>> = vec![Vec::new(); ns];
    let mut reads: Vec<Vec<(BlockId, usize, u32, u32, Val)>> = vec![Vec::new(); ns];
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
                            writes[ds.index()].push((bb, idx, doff as u32, len, src));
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
                Inst::SlotLoad { ty, slot, off, .. } | Inst::SlotStore { ty, slot, off, .. } => {
                    scalar_ranges[slot.index()].push((off, off.saturating_add(ty.bytes())));
                    if let Inst::SlotStore { val, .. } = *inst
                        && let Some((s, _)) = slot_ptr[val.index()]
                    {
                        bad_slot[s.index()] = true;
                    }
                }
                Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                    scalar_ranges[dst_slot.index()].push((dst_off, dst_off.saturating_add(len)));
                    scalar_ranges[src_slot.index()].push((src_off, src_off.saturating_add(len)));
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
    let w_tail_clobbers = |w_bb: BlockId, w_idx: usize, src_loc: MemLoc| -> bool {
        f.blocks[w_bb.index()].insts[w_idx + 1..].iter().any(|inst| match *inst {
            Inst::Store { ty, ptr, off, .. } => may_alias(f, ptrs.loc_of_ptr(ptr, off, ty.bytes()), src_loc),
            Inst::VecStore { ptr, off, .. } => may_alias(f, ptrs.loc_of_ptr(ptr, off, 16), src_loc),
            Inst::SlotStore { ty, slot, off, .. } => may_alias(f, ptrs.loc_of_slot(slot, off, ty.bytes()), src_loc),
            Inst::SlotCopy { dst_slot, dst_off, len, .. } => {
                may_alias(f, ptrs.loc_of_slot(dst_slot, dst_off, len), src_loc)
            }
            Inst::MemCpy { dst, len, .. } => may_alias(f, ptrs.loc_of_ptr(dst, 0, len), src_loc),
            Inst::Call(ref ci) => ci.lpad.is_some() || call_may_write_mem(ci, attrs),
            Inst::StoreIdx { .. }
            | Inst::AtomicStore { .. }
            | Inst::AtomicRmw { .. }
            | Inst::AtomicCas { .. }
            | Inst::Fence { .. } => !src_loc.is_rodata(),
            _ => false,
        })
    };
    let check_r_bb_tail = |r_bb: BlockId,
                           r_idx: usize,
                           src_loc: MemLoc,
                           w_len: u32,
                           owned_indirect_arg: bool|
     -> Option<(bool, bool)> {
        if !matches!(f.blocks[r_bb.index()].term, Terminator::Ret(_)) || f.blocks[r_bb.index()].insts.len() > 16 {
            return None;
        }
        let mut store_cnt = 0usize;
        let mut store_may_clobber_src = false;
        for (i, inst) in f.blocks[r_bb.index()].insts.iter().enumerate() {
            if i == r_idx {
                continue;
            }
            if let Inst::Store { ty, ptr, off, .. } = *inst {
                store_cnt += 1;
                if store_cnt > 1 {
                    return None;
                }
                let sloc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                let disjoint_param = owned_indirect_arg
                    && sloc.base != src_loc.base
                    && !matches!(sloc.base, MemBase::Ptr(_));
                if !disjoint_param && may_alias(f, sloc, src_loc) {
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
        Some((store_cnt > 0, store_may_clobber_src))
    };

    enum SinkPlan {
        Diamond {
            w_bb: BlockId,
            w_idx: usize,
            slow_bb: BlockId,
            r_bb: BlockId,
            r_idx: usize,
            src_v: Val,
            len: u32,
            forward_safe: bool,
            hoist_vecloads: bool,
        },
        RetryLoop {
            w_bb: BlockId,
            w_idx: usize,
            slow_bb: BlockId,
            chain: Vec<BlockId>,
            r_idx: usize,
            src_v: Val,
            len: u32,
            forward_safe: bool,
            hoist_vecloads: bool,
        },
    }

    let mut plan: Option<SinkPlan> = None;
    for si in 0..ns {
        if f.slots[si].dead || bad_slot[si] || writes[si].len() != 1 || reads[si].len() != 1 {
            continue;
        }
        let (w_bb, w_idx, w_off, w_len, src_v) = writes[si][0];
        let (r_bb, r_idx, r_off, r_len, _dst_v) = reads[si][0];
        if w_len < 32 || w_off != r_off || w_len != r_len || w_bb == r_bb {
            continue;
        }
        let w_hi = w_off.saturating_add(w_len);
        if scalar_ranges[si].iter().any(|&(lo, hi)| lo < w_hi && w_off < hi) {
            continue;
        }
        let src_loc = ptrs.loc_of_ptr(src_v, 0, w_len);
        if w_tail_clobbers(w_bb, w_idx, src_loc) {
            continue;
        }
        let owned_indirect_arg =
            has_lpad_use[si] && w_bb == BlockId::ENTRY && matches!(src_loc.base, MemBase::Param(_));

        // Pattern A: Acyclic diamond (`w_bb -> (slow_bb, r_bb)`, `slow_bb -> r_bb`) — e.g. `middle::Arena::alloc`.
        if let Terminator::BrIf { then_bb, else_bb, .. }
        | Terminator::BrICmp { then_bb, else_bb, .. }
        | Terminator::BrICmpImm { then_bb, else_bb, .. } = f.blocks[w_bb.index()].term
            && then_bb != else_bb
        {
            let slow_bb = if then_bb == r_bb {
                Some(else_bb)
            } else if else_bb == r_bb {
                Some(then_bb)
            } else {
                None
            };
            if let Some(slow_bb) = slow_bb
                && preds[slow_bb.index()].len() == 1
                && preds[slow_bb.index()][0] == w_bb
                && f.blocks[slow_bb.index()].term == Terminator::Jump(r_bb)
                && preds[r_bb.index()].len() == 2
                && preds[r_bb.index()].contains(&w_bb)
                && preds[r_bb.index()].contains(&slow_bb)
                && (f.blocks[slow_bb.index()].is_cold
                    || f.blocks[slow_bb.index()].insts.iter().any(|i| matches!(i, Inst::Call(_))))
                && let Some((has_store, store_clobbers_src)) =
                    check_r_bb_tail(r_bb, r_idx, src_loc, w_len, owned_indirect_arg)
                && let Inst::MemCpy { dst: r_dst, .. } = f.blocks[r_bb.index()].insts[r_idx]
            {
                let fast_dst = f.blocks[r_bb.index()]
                    .phis
                    .iter()
                    .find(|p| p.dst == r_dst)
                    .and_then(|p| p.args.iter().find(|&&(pred, _)| pred == w_bb).map(|&(_, v)| v))
                    .unwrap_or(r_dst);
                let dst_loc = ptrs.loc_of_ptr(fast_dst, 0, w_len);
                let forward_safe = !store_clobbers_src && (!may_alias(f, dst_loc, src_loc) || owned_indirect_arg);
                if forward_safe || w_len <= 128 {
                    plan = Some(SinkPlan::Diamond {
                        w_bb,
                        w_idx,
                        slow_bb,
                        r_bb,
                        r_idx,
                        src_v,
                        len: w_len,
                        forward_safe,
                        hoist_vecloads: !forward_safe && has_store,
                    });
                    break;
                }
            }
        }

        // Pattern B: Retry-loop (`w_bb -> header`, `header -> ... -> r_bb`, `slow_bb -> header`) — e.g. `hir::Arena::alloc`.
        if let Terminator::Jump(header_bb) = f.blocks[w_bb.index()].term
            && header_bb != w_bb
            && header_bb != r_bb
            && preds[header_bb.index()].len() == 2
            && preds[header_bb.index()].contains(&w_bb)
            && f.blocks[header_bb.index()].phis.is_empty()
        {
            let slow_bb = if preds[header_bb.index()][0] == w_bb {
                preds[header_bb.index()][1]
            } else {
                preds[header_bb.index()][0]
            };
            if slow_bb != w_bb
                && slow_bb != header_bb
                && slow_bb != r_bb
                && f.blocks[slow_bb.index()].term == Terminator::Jump(header_bb)
                && f.blocks[slow_bb.index()].phis.is_empty()
                && (f.blocks[slow_bb.index()].is_cold
                    || f.blocks[slow_bb.index()].insts.iter().any(|i| matches!(i, Inst::Call(_))))
            {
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
                    && preds[slow_bb.index()].iter().all(|p| chain[..chain.len() - 1].contains(p))
                    && let Some((has_store, store_clobbers_src)) =
                        check_r_bb_tail(r_bb, r_idx, src_loc, w_len, owned_indirect_arg)
                    && let Inst::MemCpy { dst: r_dst, .. } = f.blocks[r_bb.index()].insts[r_idx]
                {
                    let dst_loc = ptrs.loc_of_ptr(r_dst, 0, w_len);
                    let forward_safe =
                        !store_clobbers_src && (!may_alias(f, dst_loc, src_loc) || owned_indirect_arg);
                    if forward_safe || w_len <= 128 {
                        plan = Some(SinkPlan::RetryLoop {
                            w_bb,
                            w_idx,
                            slow_bb,
                            chain,
                            r_idx,
                            src_v,
                            len: w_len,
                            forward_safe,
                            hoist_vecloads: !forward_safe && has_store,
                        });
                        break;
                    }
                }
            }
        }
    }

    let Some(plan) = plan else {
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

    let emit_fast_r_block = |f: &mut SsaFn,
                             r_bb: BlockId,
                             r_idx: usize,
                             src_v: Val,
                             len: u32,
                             forward_safe: bool,
                             hoist_vecloads: bool,
                             vmap: &mut FxMap<Val, Val>|
     -> (Vec<Inst>, Terminator) {
        let r_insts_clone = f.blocks[r_bb.index()].insts.clone();
        let mut r_term_clone = f.blocks[r_bb.index()].term.clone();
        let mut fast_insts: Vec<Inst> = Vec::with_capacity(r_insts_clone.len() + 16);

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
                    if dst_fast != src_v {
                        if forward_safe {
                            fast_insts.push(Inst::MemCpy { dst: dst_fast, src: src_v, len });
                        } else if hoist_vecloads {
                            for &(o, v) in &hoisted_chunks {
                                fast_insts.push(Inst::VecStore { ptr: dst_fast, off: o, val: v });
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
                                fast_insts.push(Inst::VecStore { ptr: dst_fast, off: o, val: v });
                            }
                        }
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
        SinkPlan::Diamond { w_bb, w_idx, slow_bb, r_bb, r_idx, src_v, len, forward_safe, hoist_vecloads } => {
            let w_inst = f.blocks[w_bb.index()].insts.remove(w_idx);
            let insert_at = f.blocks[slow_bb.index()]
                .insts
                .iter()
                .take_while(|i| matches!(i, Inst::Param { .. }))
                .count();
            f.blocks[slow_bb.index()].insts.insert(insert_at, w_inst);

            let fast_bb = f.new_block();
            f.blocks[fast_bb.index()].loop_depth = f.blocks[w_bb.index()].loop_depth;
            f.blocks[fast_bb.index()].is_cold = f.blocks[w_bb.index()].is_cold;

            let mut vmap: FxMap<Val, Val> = FxMap::default();
            for phi in &f.blocks[r_bb.index()].phis {
                if let Some(&(_, in_v)) = phi.args.iter().find(|&&(p, _)| p == w_bb) {
                    vmap.insert(phi.dst, in_v);
                }
            }
            let (fast_insts, fast_term) =
                emit_fast_r_block(f, r_bb, r_idx, src_v, len, forward_safe, hoist_vecloads, &mut vmap);
            f.blocks[fast_bb.index()].insts = fast_insts;
            f.blocks[fast_bb.index()].term = fast_term;

            match &mut f.blocks[w_bb.index()].term {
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
                phi.args.retain(|&(p, _)| p != w_bb);
            }
            if f.blocks[slow_bb.index()].is_cold {
                f.blocks[r_bb.index()].is_cold = true;
            }
        }
        SinkPlan::RetryLoop { w_bb, w_idx, slow_bb, chain, r_idx, src_v, len, forward_safe, hoist_vecloads } => {
            let w_inst = f.blocks[w_bb.index()].insts.remove(w_idx);
            let cold_spill_bb = f.new_block();
            f.blocks[cold_spill_bb.index()].is_cold = true;
            f.blocks[cold_spill_bb.index()].loop_depth = f.blocks[slow_bb.index()].loop_depth;
            f.blocks[cold_spill_bb.index()].insts = vec![w_inst];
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
            let (fast_insts, fast_term) =
                emit_fast_r_block(f, r_bb, r_idx, src_v, len, forward_safe, hoist_vecloads, &mut vmap);
            f.blocks[fast_r.index()].insts = fast_insts;
            f.blocks[fast_r.index()].term = fast_term;

            f.blocks[w_bb.index()].term = Terminator::Jump(fast_chain[0]);
            if f.blocks[slow_bb.index()].is_cold {
                for &orig_bb in &chain {
                    f.blocks[orig_bb.index()].is_cold = true;
                }
            }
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
pub(crate) fn compute_slot_min_cap_off(f: &SsaFn, ptrs: &PtrTable, attrs: Option<&[FnAttrs]>) -> Vec<u32> {
    compute_slot_min_cap_off_opts(f, ptrs, attrs, true)
}

fn compute_slot_min_cap_off_opts(
    f: &SsaFn,
    ptrs: &PtrTable,
    attrs: Option<&[FnAttrs]>,
    allow_ro_closure_stores: bool,
) -> Vec<u32> {
    let ns = f.slots.len();
    let Some(at) = attrs else {
        return vec![0u32; ns];
    };
    if ns == 0 {
        return Vec::new();
    }
    let mut min_cap = vec![u32::MAX; ns];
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
    // Defer 8-byte stores of stack pointers into local stack slots (e.g. Rust `READ_ONLY` closure structs like
    // `Option::or_else`, `Iterator::any`, `RawTable::find` capturing `&si`/`&vec` into a local temp in `frame_slot`)
    // so read-only non-ptr-returning closures never poison `min_cap[s0]` for all sibling `Vec`s in the function!
    let mut deferred_ptr_stores: Vec<(SlotId, u32, Val)> = Vec::new();
    for blk in &f.blocks {
        for phi in &blk.phis {
            for &(_, v) in &phi.args {
                mark_cap(v, true, ptrs, &mut min_cap);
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
                // `PtrTable::build_with_rpo` does NOT track `PtrIdx`: `dst` becomes an opaque `MemBase::Ptr(dst)`,
                // so `base` (e.g. `buf[..len]` passed to `_memcpy`!) MUST be marked fully captured!
                Inst::PtrIdx { base, idx, .. } => {
                    mark_cap(base, true, ptrs, &mut min_cap);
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
    compute_slot_min_cap_off_opts(f, ptrs, attrs, false).into_iter().map(|c| c == u32::MAX).collect()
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

fn forward_and_rle(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> bool {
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
    let (dom, preds) = DomTree::compute_with_preds(f);
    if dom.rpo.is_empty() {
        return false;
    }
    let ptrs = PtrTable::build_with_rpo(f, &dom.rpo);
    let nv = f.val_ty.len();
    let mut repl: Vec<Val> = (0..nv as u32).map(Val).collect();
    let mut cval: Vec<Option<u64>> = vec![None; nv];
    for &bb in &dom.rpo {
        for inst in &f.blocks[bb.index()].insts {
            match *inst {
                Inst::Const { dst, ty, val } if ty.is_scalar_gpr() => {
                    cval[dst.index()] = Some(val & ty.mask_u64());
                }
                Inst::Copy { dst, src, .. } => {
                    cval[dst.index()] = cval[src.index()];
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
    let mut blk_has_lpad = vec![false; nb];
    let mut any_lpad = false;
    let mut slot_write_cnt = vec![0u32; ns];
    let mut slot_write_blk = vec![u32::MAX; ns];
    let mut sole_write_site: Vec<Option<(u32, u32)>> = vec![None; ns];
    let slot_min_cap = compute_slot_min_cap_off(f, &ptrs, attrs);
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
                _ => inst.may_write_mem(),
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

    let unwind_only = if any_lpad {
        compute_unwind_only_blocks_with_preds(f, &preds)
    } else {
        vec![false; nb]
    };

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
    }

    impl MemState {
        fn clear_on_merge(&mut self, f: &SsaFn, slot_write_cnt: &[u32], slot_min_cap: &[u32]) {
            // Sound merge retention: ONLY preserve read-only data, never-written unescaped/uncaptured slots (`cnt == 0`),
            // or a value proven invariant by `slot_once_written` / `field_once_written` (`from_single_store == true`)!
            self.known.retain(|(loc, _, _, from_single_store)| {
                loc.is_rodata()
                    || matches!(
                        loc.base,
                        MemBase::Slot(s)
                            if is_loc_uncaptured(f, *loc, slot_min_cap)
                                && (slot_write_cnt[s.index()] == 0 || *from_single_store)
                    )
            });
            self.idx_known.clear();
        }

        fn kill_aliasing(&mut self, f: &SsaFn, wloc: MemLoc, slot_min_cap: &[u32]) {
            self.known.retain(|(loc, _, _, _)| {
                if loc.is_rodata() {
                    return true;
                }
                if let MemBase::Slot(s) = loc.base
                    && is_loc_uncaptured(f, *loc, slot_min_cap)
                {
                    if wloc.base != MemBase::Slot(s) {
                        return true;
                    }
                    let a_end = loc.off.saturating_add(loc.size as i64);
                    let b_end = wloc.off.saturating_add(wloc.size as i64);
                    return !(loc.off < b_end && wloc.off < a_end);
                }
                !may_alias(f, *loc, wloc)
            });
            if !wloc.is_unescaped_slot(f) {
                self.idx_known.clear();
            }
        }

        fn kill_on_call(
            &mut self,
            f: &SsaFn,
            ci_opt: Option<&CallInfo>,
            ptrs: &PtrTable,
            attrs: Option<&[FnAttrs]>,
            slot_min_cap: &[u32],
        ) {
            self.known.retain(|(loc, _, _, _)| {
                if loc.is_rodata() || loc.is_unescaped_slot(f) {
                    return true;
                }
                if let MemBase::Slot(s) = loc.base
                    && is_loc_uncaptured(f, *loc, slot_min_cap)
                    && let Some(ci) = ci_opt
                {
                    return !call_may_mutate_uncaptured_range(ci, s, loc.off, loc.size, ptrs, attrs);
                }
                false
            });
            self.idx_known.clear();
        }

        fn lookup(&self, loc: MemLoc, ty: Ty) -> Option<Val> {
            self.known
                .iter()
                .rev()
                .find(|&&(l, t, _, _)| l == loc && t == ty)
                .map(|&(_, _, v, _)| v)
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
            None
        }

        /// Snapshots all known entries fully contained within `[src.off, src.off + len)` on `src.base`,
        /// translated onto `dst.base` at `dst.off + (entry.off - src.off)` for forwarding across `SlotCopy`/`MemCpy`.
        fn snapshot_copy(&self, src: MemLoc, dst: MemLoc) -> Vec<(MemLoc, Ty, Val)> {
            let src_end = src.off.saturating_add(src.size as i64);
            let mut out = Vec::new();
            for &(l, t, v, _) in &self.known {
                if l.base == src.base
                    && l.off >= src.off
                    && l.off.saturating_add(l.size as i64) <= src_end
                {
                    let rel = l.off - src.off;
                    out.push((
                        MemLoc { base: dst.base, off: dst.off.saturating_add(rel), size: l.size },
                        t,
                        v,
                    ));
                }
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

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        f: &mut SsaFn,
        dom: &DomTree,
        preds: &[Vec<BlockId>],
        ptrs: &PtrTable,
        attrs: Option<&[FnAttrs]>,
        blk_writes_mem: &[bool],
        blk_has_lpad: &[bool],
        unwind_only: &[bool],
        slot_write_cnt: &[u32],
        slot_min_cap: &[u32],
        slot_once_written: &[Option<(u32, u32)>],
        field_once_written: &FxMap<(u32, u32), (u32, u32)>,
        b: BlockId,
        mut state: MemState,
        from_lpad: bool,
        repl: &mut Vec<Val>,
        cval: &mut Vec<Option<u64>>,
        changed: &mut bool,
    ) {
        let bi = b.index();
        if bi != 0 && (preds[bi].len() != 1 || preds[bi][0].0 != dom.idom[bi]) {
            // Sound 1-hop diamond/switch merge check: EVERY predecessor `p` of `bi` must be EITHER `idom[bi]`
            // directly OR have `preds[p] == [idom[bi]]` (strictly 1 hop, preventing hidden 2-hop writes like
            // `idom -> writer -> empty -> bi`!) with ZERO memory writes and no unwind lpad ambiguity!
            let id = dom.idom[bi];
            let clean_diamond = !from_lpad
                && !blk_has_lpad[id as usize]
                && !preds[bi].is_empty()
                && preds[bi].iter().all(|p| {
                    let pi = p.index();
                    p.0 == id
                        || (preds[pi].len() == 1
                            && preds[pi][0].0 == id
                            && !blk_writes_mem[pi]
                            && !blk_has_lpad[pi])
                });
            if !clean_diamond {
                state.clear_on_merge(f, slot_write_cnt, slot_min_cap);
            }
        }

        let old = std::mem::take(&mut f.blocks[bi].insts);
        let mut out = Vec::with_capacity(old.len());
        let mut lpad_states: FxMap<BlockId, MemState> = FxMap::default();
        let mut saw_lpad_call = false;
        let mut saw_catching_lpad = false;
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
                    if let Some(v) = state.lookup(loc, ty) {
                        repl[dst.index()] = v;
                        *changed = true;
                        continue;
                    }
                    let ro_inv = is_ro_after_init(loc, saw_catching_lpad);
                    if let Some((wty, wv, rel)) = state.lookup_narrow(loc, ty) {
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
                    } else if let Some(comp) = state.lookup_composed(loc, ty, cval) {
                        inst = emit_composed_load(f, &mut out, repl, cval, dst, ty, comp);
                        state.record(loc, ty, dst, ro_inv);
                        *changed = true;
                    } else {
                        state.record(loc, ty, dst, ro_inv);
                    }
                }
                Inst::SlotLoad { dst, ty, slot, off } => {
                    let loc = ptrs.loc_of_slot(slot, off, ty.bytes());
                    if let Some(v) = state.lookup(loc, ty) {
                        repl[dst.index()] = v;
                        *changed = true;
                        continue;
                    }
                    let ro_inv = is_ro_after_init(loc, saw_catching_lpad);
                    if let Some((wty, wv, rel)) = state.lookup_narrow(loc, ty) {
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
                    } else if let Some(comp) = state.lookup_composed(loc, ty, cval) {
                        inst = emit_composed_load(f, &mut out, repl, cval, dst, ty, comp);
                        state.record(loc, ty, dst, ro_inv);
                        *changed = true;
                    } else {
                        state.record(loc, ty, dst, ro_inv);
                    }
                }
                Inst::Store { ty, ptr, off, val } => {
                    let loc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                    state.kill_aliasing(f, loc, slot_min_cap);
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
                    state.kill_aliasing(f, loc, slot_min_cap);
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
                    // `idx` may be signed/arbitrary, so conservatively keep only read-only data
                    // or unescaped/uncaptured stack slots (or a provably distinct slot/global).
                    let wbase = ptrs.info.get(base.index()).map_or(MemBase::Ptr(base), |x| x.0);
                    state.known.retain(|(loc, _, _, _)| {
                        loc.is_rodata()
                            || loc.is_unescaped_slot(f)
                            || match (loc.base, wbase) {
                                (MemBase::Slot(s1), MemBase::Slot(s2)) => s1 != s2,
                                (MemBase::Slot(_), _) if is_loc_uncaptured(f, *loc, slot_min_cap) => true,
                                (MemBase::Global(g1), MemBase::Global(g2)) => g1 != g2,
                                (MemBase::Slot(_), MemBase::Global(_))
                                | (MemBase::Global(_), MemBase::Slot(_)) => true,
                                _ => false,
                            }
                    });
                    state.idx_known.clear();
                    state.idx_known.insert(IdxKey { base, idx, scale, ty }, val);
                }
                Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                    let sloc = ptrs.loc_of_slot(src_slot, src_off, len);
                    let wloc = ptrs.loc_of_slot(dst_slot, dst_off, len);
                    let forwarded = state.snapshot_copy(sloc, wloc);
                    state.kill_aliasing(f, wloc, slot_min_cap);
                    for (floc, fty, fval) in forwarded {
                        state.record(floc, fty, fval, false);
                    }
                }
                Inst::MemCpy { dst, src, len } => {
                    let sloc = ptrs.loc_of_ptr(src, 0, len);
                    let wloc = ptrs.loc_of_ptr(dst, 0, len);
                    let forwarded = state.snapshot_copy(sloc, wloc);
                    state.kill_aliasing(f, wloc, slot_min_cap);
                    for (floc, fty, fval) in forwarded {
                        state.record(floc, fty, fval, false);
                    }
                }
                Inst::VecStore { ptr, off, .. } => {
                    let wloc = ptrs.loc_of_ptr(ptr, off, 16);
                    state.kill_aliasing(f, wloc, slot_min_cap);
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
                        state.kill_on_call(f, Some(ci), ptrs, attrs, slot_min_cap);
                    }
                    // Snapshot `lpad` state BEFORE recording normal-return `sret` effects (unwinding calls do not return!).
                    if let Some(lp) = ci.lpad {
                        saw_lpad_call = true;
                        if !unwind_only[lp.index()] {
                            saw_catching_lpad = true;
                        }
                        match lpad_states.get_mut(&lp) {
                            Some(existing) => existing.clear_on_merge(f, slot_write_cnt, slot_min_cap),
                            None => {
                                lpad_states.insert(lp, state.clone());
                            }
                        }
                    }
                    // Record proven interprocedural `sret_zero` (`Vec::with_capacity_in` -> `len = 0`) and `sret_param`
                    // (`alloc::vec::from_elem(_, n)` -> `len == n`, `Vec::extend_with` on `0` -> `len == n`)!
                    if let Some(ca) = callee_a {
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
                Inst::AtomicStore { .. } | Inst::AtomicRmw { .. } | Inst::AtomicCas { .. } | Inst::Fence { .. } => {
                    state.kill_on_call(f, None, ptrs, attrs, slot_min_cap);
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

        let n_children = dom.children[bi].len();
        for ci in 0..n_children {
            let child = dom.children[bi][ci];
            let (mut child_state, child_from_lpad) = if let Some(lp_st) = lpad_states.remove(&child) {
                let mut also_norm = false;
                f.blocks[bi].term.for_each_succ(|s| {
                    if s == child {
                        also_norm = true;
                    }
                });
                let mut st = lp_st;
                if also_norm {
                    st.clear_on_merge(f, slot_write_cnt, slot_min_cap);
                }
                (st, true)
            } else {
                (state.clone(), false)
            };
            if saw_lpad_call && !child_from_lpad {
                // If `child` is not a direct normal successor of `bi` (e.g. a merge reachable via BOTH `bi`'s
                // normal exit and `bi`'s unwind `lpad`), `child` has >= 2 preds and will merge conservatively.
                let mut is_norm_succ = false;
                f.blocks[bi].term.for_each_succ(|s| {
                    if s == child {
                        is_norm_succ = true;
                    }
                });
                if !is_norm_succ {
                    child_state.clear_on_merge(f, slot_write_cnt, slot_min_cap);
                }
            }
            dfs(
                f,
                dom,
                preds,
                ptrs,
                attrs,
                blk_writes_mem,
                blk_has_lpad,
                unwind_only,
                slot_write_cnt,
                slot_min_cap,
                slot_once_written,
                field_once_written,
                child,
                child_state,
                child_from_lpad,
                repl,
                cval,
                changed,
            );
        }
    }

    dfs(
        f,
        &dom,
        &preds,
        &ptrs,
        attrs,
        &blk_writes_mem,
        &blk_has_lpad,
        &unwind_only,
        &slot_write_cnt,
        &slot_min_cap,
        &slot_once_written,
        &field_once_written,
        BlockId::ENTRY,
        MemState::default(),
        false,
        &mut repl,
        &mut cval,
        &mut changed,
    );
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
fn kill_read_overlap(f: &SsaFn, overwritten: &mut Vec<MemLoc>, rloc: MemLoc) {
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
        } else if may_alias(f, w, rloc) {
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
fn dead_store_elim(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> bool {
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

    let rpo = f.rpo();
    let ptrs = PtrTable::build_with_rpo(f, &rpo);
    let slot_uncaptured = compute_uncaptured_slots(f, &ptrs, attrs);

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
                        kill_read_overlap(f, &mut overwritten, rloc);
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
                        kill_read_overlap(f, &mut overwritten, rloc);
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
                    kill_read_overlap(f, &mut overwritten, rloc);
                    if let MemBase::Slot(s) = rloc.base {
                        mark_slot_live(s, &slot_to_track, &mut cur_slot_live);
                        if exit_kills_unescaped && !f.slots[s.index()].escaped {
                            live_unescaped_slots.insert(s.0);
                        }
                    }
                }
                Inst::SlotLoad { ty, slot, off, .. } => {
                    let rloc = ptrs.loc_of_slot(slot, off, ty.bytes());
                    kill_read_overlap(f, &mut overwritten, rloc);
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
                        // may read escaped memory, but NOT non-escaped stack slots.
                        overwritten.retain(|w| w.is_unescaped_slot(f));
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
                    overwritten.retain(|w| w.is_unescaped_slot(f));
                    if let MemBase::Slot(s) = ptrs.loc_of_ptr(base, 0, 1).base {
                        mark_slot_live(s, &slot_to_track, &mut cur_slot_live);
                    }
                }
                Inst::VecLoad { ptr, .. }
                | Inst::AtomicLoad { ptr, .. }
                | Inst::AtomicRmw { ptr, .. }
                | Inst::AtomicCas { ptr, .. } => {
                    overwritten.retain(|w| w.is_unescaped_slot(f));
                    if let MemBase::Slot(s) = ptrs.loc_of_ptr(ptr, 0, 1).base {
                        mark_slot_live(s, &slot_to_track, &mut cur_slot_live);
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
            f.verify().expect("valid SSA");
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
}
