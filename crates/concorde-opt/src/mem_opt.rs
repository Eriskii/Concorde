//! Alias-aware store-to-load forwarding, redundant load elimination (RLE), and dead store elimination (DSE).

use crate::attrs::FnAttrs;
use crate::ir::{AbiReg, BlockId, CallInfo, CallTarget, DomTree, GlobalKind, Inst, IntBinOp, SlotId, SsaFn, Terminator, Ty, Val, VecElem};
use crate::sccp::apply_val_replacements;
use concorde_codegen::ir::ModuleBuf;
use concorde_cpu::{FxMap, FxSet};

const MAX_MEM_OPT_INSTS: usize = 32_768;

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
    let max_memcpy: u32 = if size_opt { 64 } else { 128 };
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

/// Precomputed base-pointer resolution table (`ptr_info[v] -> (MemBase, const_byte_off)`).
pub(crate) struct PtrTable {
    info: Vec<(MemBase, i64)>,
}

impl PtrTable {
    pub fn build(f: &SsaFn) -> Self {
        let nv = f.val_ty.len();
        let mut info: Vec<(MemBase, i64)> = (0..nv as u32).map(|v| (MemBase::Ptr(Val(v)), 0)).collect();
        let rpo = f.rpo();
        for &b in &rpo {
            for inst in &f.blocks[b.index()].insts {
                match *inst {
                    Inst::Param { dst, .. } => {
                        info[dst.index()] = (MemBase::Param(dst), 0);
                    }
                    Inst::StackAddr { dst, slot, off } => {
                        info[dst.index()] = (MemBase::Slot(slot), off as i64);
                    }
                    Inst::GlobalAddr { dst, kind } => {
                        info[dst.index()] = (MemBase::Global(kind), 0);
                    }
                    Inst::Copy { dst, src, .. } => {
                        info[dst.index()] = info[src.index()];
                    }
                    Inst::Bitcast { dst, dst_ty, src }
                        if matches!(dst_ty, Ty::Ptr | Ty::I64)
                            && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                    {
                        info[dst.index()] = info[src.index()];
                    }
                    Inst::IntBinImm { dst, op: IntBinOp::Add, lhs, imm, .. } => {
                        let (base, off) = info[lhs.index()];
                        info[dst.index()] = (base, off.wrapping_add(imm as i64));
                    }
                    Inst::IntBinImm { dst, op: IntBinOp::Sub, lhs, imm, .. } => {
                        let (base, off) = info[lhs.index()];
                        info[dst.index()] = (base, off.wrapping_sub(imm as i64));
                    }
                    _ => {}
                }
            }
        }
        Self { info }
    }

    #[inline]
    pub fn loc_of_ptr(&self, ptr: Val, off: i32, size: u32) -> MemLoc {
        let (base, base_off) = self.info.get(ptr.index()).copied().unwrap_or((MemBase::Ptr(ptr), 0));
        MemLoc { base, off: base_off.wrapping_add(off as i64), size }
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
    elide_forward_copies(f, attrs)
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
    changed |= dead_store_elim(f, attrs);
    changed
}

/// Forward `MemCpy` / `SlotCopy` copy-elision (including per-subrange elision inside shared `lift.rs` frame slots!):
///
/// Detects a temporary byte range `(s, off_s, N)` written once via `MemCpy(&s + off_s, src, N)` (or `SlotCopy`)
/// and read via `MemCpy(dst, &s + off_s, N)` (or `SlotCopy`) — either intra-block or across dominating blocks
/// (e.g. `TypedArena::alloc` across a cold `grow` branch when `src` is an unescaped local slot!) — where no other
/// load/store/copy or unknown escape touches `(s, off_s .. off_s + N)` and `src` is never clobbered between write
/// and read:
/// - First deletes dead unread `SlotStore`s (such as dead `OP_FRAMEADDR` pointer-temp stores inside a frame slot)
///   proven unreachable by a transitive escape fixpoint!
/// - If `dst` and `src` cannot partially overlap forward (`!may_alias` or same base with `dst <= src` / disjoint),
///   rewrites directly to a single `MemCpy(dst, src, N)` (or `SlotCopy`)!
/// - If `dst` and `src` might alias and `N <= 128`, rewrites directly to overlap-safe load-all-then-store-all NEON
///   `VecLoad`/`VecStore` (<= 8 caller-saved `q` regs, 0 stack bytes, 100% sound even when `src < dst < src + N`)!
/// Then deletes the dead copy into `s`, cleans up now-unused `StackAddr(s)` chains, and marks `s.dead = true` when
/// no references to `s` remain.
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

    for _iter in 0..4 {
        let dom = DomTree::compute(f);
        if dom.rpo.is_empty() {
            break;
        }
        let preds = f.preds();
        let nv = f.val_ty.len();
        let ns = f.slots.len();
        let nb = f.blocks.len();

        // 1. Trace `StackAddr`-rooted pointer chains in RPO order.
        let mut slot_ptr: Vec<Option<(SlotId, i64)>> = vec![None; nv];
        for &bb in &dom.rpo {
            for inst in &f.blocks[bb.index()].insts {
                match *inst {
                    Inst::StackAddr { dst, slot, off } => {
                        slot_ptr[dst.index()] = Some((slot, off as i64));
                    }
                    Inst::Copy { dst, src, .. } => {
                        slot_ptr[dst.index()] = slot_ptr[src.index()];
                    }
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

        // 2a. Transitive escape fixpoint to clean up dead unread `SlotStore`s (e.g. dead `OP_FRAMEADDR` pointer-temp
        //     stores into the same `lift.rs` frame slot whose bytes are never read by any `SlotLoad`/`Copy`/escape!).
        {
            let mut unknown_esc = vec![false; ns];
            let mut read_ranges: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ns];
            let mut ptr_stores: Vec<(SlotId, u32, u32, SlotId)> = Vec::new();
            for blk in &f.blocks {
                for phi in &blk.phis {
                    for &(_, v) in &phi.args {
                        if let Some((s, _)) = slot_ptr[v.index()] {
                            unknown_esc[s.index()] = true;
                        }
                    }
                }
                blk.term.for_each_use(|v| {
                    if let Some((s, _)) = slot_ptr[v.index()] {
                        unknown_esc[s.index()] = true;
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
                                ptr_stores.push((slot, off, off.saturating_add(ty.bytes()), target_s));
                            }
                        }
                        Inst::SlotCopy { src_slot, src_off, len, .. } => {
                            read_ranges[src_slot.index()].push((src_off, src_off.saturating_add(len)));
                        }
                        Inst::MemCpy { dst, src, len } => {
                            if let Some((ds, doff)) = slot_ptr[dst.index()]
                                && (doff < 0 || (doff as u64).saturating_add(len as u64) > f.slots[ds.index()].size as u64)
                            {
                                unknown_esc[ds.index()] = true;
                            }
                            if let Some((ss, soff)) = slot_ptr[src.index()] {
                                if soff < 0 || (soff as u64).saturating_add(len as u64) > f.slots[ss.index()].size as u64 {
                                    unknown_esc[ss.index()] = true;
                                } else {
                                    let s0 = soff as u32;
                                    read_ranges[ss.index()].push((s0, s0.saturating_add(len)));
                                }
                            }
                        }
                        _ => {
                            inst.for_each_use(|v| {
                                if let Some((s, _)) = slot_ptr[v.index()] {
                                    unknown_esc[s.index()] = true;
                                }
                            });
                        }
                    }
                }
            }
            loop {
                let mut prop = false;
                for &(ds, lo, hi, target_s) in &ptr_stores {
                    if unknown_esc[target_s.index()] {
                        continue;
                    }
                    let dst_read = unknown_esc[ds.index()]
                        || read_ranges[ds.index()].iter().any(|&(rlo, rhi)| ranges_overlap(lo, hi, rlo, rhi));
                    if dst_read {
                        unknown_esc[target_s.index()] = true;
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
                blk.insts.retain(|inst| {
                    if let Inst::SlotStore { ty, slot, off, .. } = *inst {
                        let si = slot.index();
                        if !unknown_esc[si] {
                            let lo = off;
                            let hi = off.saturating_add(ty.bytes());
                            if !read_ranges[si].iter().any(|&(rlo, rhi)| ranges_overlap(lo, hi, rlo, rhi)) {
                                return false;
                            }
                        }
                    }
                    true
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

        for (bi, blk) in f.blocks.iter().enumerate() {
            let bb = BlockId(bi as u32);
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
                        if let (Some((ds, _)), Some((ss, _))) = (dsp, ssp)
                            && ds == ss
                        {
                            unknown_escape[ds.index()] = true;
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
                        if dst_slot == src_slot {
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
                elided_slots.push(SlotId(si as u32));
            }
        }

        if elided_slots.is_empty() {
            break;
        }

        // 4. Apply planned deletions and copy rewrites.
        for bi in 0..nb {
            let bb_id = bi as u32;
            let blk_touched = (0..f.blocks[bi].insts.len())
                .any(|idx| delete_sites.contains(&(bb_id, idx)) || rewrite_sites.contains_key(&(bb_id, idx)));
            if !blk_touched {
                continue;
            }
            let old = std::mem::take(&mut f.blocks[bi].insts);
            let mut out = Vec::with_capacity(old.len() + 8);
            for (idx, inst) in old.into_iter().enumerate() {
                if delete_sites.contains(&(bb_id, idx)) {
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

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct IdxKey {
    base: Val,
    idx: Val,
    scale: u8,
    ty: Ty,
}

fn forward_and_rle(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> bool {
    let dom = DomTree::compute(f);
    if dom.rpo.is_empty() {
        return false;
    }
    let preds = f.preds();
    let ptrs = PtrTable::build(f);
    let nv = f.val_ty.len();
    let mut repl: Vec<Val> = (0..nv as u32).map(Val).collect();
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
    // Precompute per-block memory write summary + per-slot write count for sound cross-block merge forwarding!
    let mut blk_writes_mem = vec![false; nb];
    let mut slot_write_cnt = vec![0u32; ns];
    for (bi, blk) in f.blocks.iter().enumerate() {
        for inst in &blk.insts {
            let writes = match inst {
                Inst::Call(ci) => call_may_write_mem(ci, attrs),
                _ => inst.may_write_mem(),
            };
            if writes {
                blk_writes_mem[bi] = true;
            }
            match *inst {
                Inst::SlotStore { slot, .. } => {
                    slot_write_cnt[slot.index()] = slot_write_cnt[slot.index()].saturating_add(1);
                }
                Inst::SlotCopy { dst_slot, .. } => {
                    slot_write_cnt[dst_slot.index()] = slot_write_cnt[dst_slot.index()].saturating_add(1);
                }
                _ => {}
            }
        }
    }

    #[derive(Clone, Default)]
    struct MemState {
        known: Vec<(MemLoc, Ty, Val)>,
        idx_known: FxMap<IdxKey, Val>,
    }

    impl MemState {
        fn clear_on_merge(&mut self, f: &SsaFn, slot_write_cnt: &[u32]) {
            // Preserve read-only data AND single-write non-escaping slots (e.g. post-inline immutable `Option`/
            // `Result`/`&[T]` tag & payload written once in a dominating block before a branch/merge!).
            self.known.retain(|(loc, _, _)| {
                loc.is_rodata()
                    || matches!(
                        loc.base,
                        MemBase::Slot(s) if !f.slots[s.index()].escaped && slot_write_cnt[s.index()] <= 1
                    )
            });
            self.idx_known.clear();
        }

        fn kill_aliasing(&mut self, f: &SsaFn, wloc: MemLoc) {
            self.known.retain(|(loc, _, _)| loc.is_rodata() || !may_alias(f, *loc, wloc));
            if !wloc.is_unescaped_slot(f) {
                self.idx_known.clear();
            }
        }

        fn kill_on_call(&mut self, f: &SsaFn) {
            self.known.retain(|(loc, _, _)| loc.is_rodata() || loc.is_unescaped_slot(f));
            self.idx_known.clear();
        }

        fn lookup(&self, loc: MemLoc, ty: Ty) -> Option<Val> {
            self.known
                .iter()
                .rev()
                .find(|&&(l, t, _)| l == loc && t == ty)
                .map(|&(_, _, v)| v)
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
                .find(|&&(l, t, _)| {
                    l.base == loc.base
                        && t.is_scalar_gpr()
                        && t.bytes() > ty.bytes()
                        && l.off <= loc.off
                        && loc_end <= l.off.saturating_add(l.size as i64)
                })
                .map(|&(l, t, v)| (t, v, (loc.off - l.off) as u32))
        }

        /// Little-endian 2-piece pair forwarding: combines adjacent half-width stores (`2×I8 -> I16`,
        /// `2×I16 -> I32`, `2×I32 -> I64`) into `ZExt(lo) | (ZExt(hi) << half_bits)` — eliminates the
        /// `strb + strb -> ldrh` stack roundtrip on every `AtomicCas` / `ShardedLock::lock()` in `rustc`!
        fn lookup_pair(&self, loc: MemLoc, ty: Ty) -> Option<(Ty, Val, Val)> {
            let half = match ty {
                Ty::I16 => Ty::I8,
                Ty::I32 => Ty::I16,
                Ty::I64 => Ty::I32,
                _ => return None,
            };
            let hbytes = half.bytes();
            let lo_loc = MemLoc { base: loc.base, off: loc.off, size: hbytes };
            let hi_loc = MemLoc { base: loc.base, off: loc.off.saturating_add(hbytes as i64), size: hbytes };
            let lo_v = self.lookup(lo_loc, half)?;
            let hi_v = self.lookup(hi_loc, half)?;
            Some((half, lo_v, hi_v))
        }

        /// Snapshots all known entries fully contained within `[src.off, src.off + len)` on `src.base`,
        /// translated onto `dst.base` at `dst.off + (entry.off - src.off)` for forwarding across `SlotCopy`/`MemCpy`.
        fn snapshot_copy(&self, src: MemLoc, dst: MemLoc) -> Vec<(MemLoc, Ty, Val)> {
            let src_end = src.off.saturating_add(src.size as i64);
            let mut out = Vec::new();
            for &(l, t, v) in &self.known {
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

        fn record(&mut self, loc: MemLoc, ty: Ty, val: Val) {
            if let Some(entry) = self.known.iter_mut().find(|(l, t, _)| *l == loc && *t == ty) {
                entry.2 = val;
            } else {
                if self.known.len() >= 128 {
                    self.known.remove(0);
                }
                self.known.push((loc, ty, val));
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
        slot_write_cnt: &[u32],
        b: BlockId,
        mut state: MemState,
        repl: &mut Vec<Val>,
        changed: &mut bool,
    ) {
        let bi = b.index();
        if bi != 0 && (preds[bi].len() != 1 || preds[bi][0].0 != dom.idom[bi]) {
            // Sound diamond/switch merge check: if EVERY predecessor `p` of `bi` is either `idom[bi]` itself or a
            // direct dominator child of `idom[bi]` with ZERO memory writes, all dominating loads & stores survive!
            let id = dom.idom[bi];
            let clean_diamond = !preds[bi].is_empty()
                && preds[bi].iter().all(|p| {
                    let pi = p.index();
                    p.0 == id || (dom.idom[pi] == id && !blk_writes_mem[pi])
                });
            if !clean_diamond {
                state.clear_on_merge(f, slot_write_cnt);
            }
        }

        let old = std::mem::take(&mut f.blocks[bi].insts);
        let mut out = Vec::with_capacity(old.len());
        for mut inst in old {
            inst.remap_uses(|v| {
                let r = resolve(*v, repl);
                if r != *v {
                    *v = r;
                    *changed = true;
                }
            });
            match inst {
                Inst::Load { dst, ty, ptr, off } => {
                    let loc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                    if let Some(v) = state.lookup(loc, ty) {
                        repl[dst.index()] = v;
                        *changed = true;
                        continue;
                    }
                    if let Some((wty, wv, rel)) = state.lookup_narrow(loc, ty) {
                        let src_val = if rel == 0 {
                            wv
                        } else {
                            let shifted = f.new_val(wty);
                            repl.push(shifted);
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
                        state.record(loc, ty, dst);
                        *changed = true;
                    } else if let Some((half, lo_v, hi_v)) = state.lookup_pair(loc, ty) {
                        let z_lo = f.new_val(ty);
                        let z_hi = f.new_val(ty);
                        let sh_hi = f.new_val(ty);
                        repl.push(z_lo);
                        repl.push(z_hi);
                        repl.push(sh_hi);
                        out.push(Inst::ZExt { dst: z_lo, dst_ty: ty, src_ty: half, src: lo_v });
                        out.push(Inst::ZExt { dst: z_hi, dst_ty: ty, src_ty: half, src: hi_v });
                        out.push(Inst::IntBinImm {
                            dst: sh_hi,
                            ty,
                            op: IntBinOp::Shl,
                            lhs: z_hi,
                            imm: half.bits() as u64,
                        });
                        inst = Inst::IntBin { dst, ty, op: IntBinOp::Or, lhs: z_lo, rhs: sh_hi };
                        state.record(loc, ty, dst);
                        *changed = true;
                    } else {
                        state.record(loc, ty, dst);
                    }
                }
                Inst::SlotLoad { dst, ty, slot, off } => {
                    let loc = ptrs.loc_of_slot(slot, off, ty.bytes());
                    if let Some(v) = state.lookup(loc, ty) {
                        repl[dst.index()] = v;
                        *changed = true;
                        continue;
                    }
                    if let Some((wty, wv, rel)) = state.lookup_narrow(loc, ty) {
                        let src_val = if rel == 0 {
                            wv
                        } else {
                            let shifted = f.new_val(wty);
                            repl.push(shifted);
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
                        state.record(loc, ty, dst);
                        *changed = true;
                    } else if let Some((half, lo_v, hi_v)) = state.lookup_pair(loc, ty) {
                        let z_lo = f.new_val(ty);
                        let z_hi = f.new_val(ty);
                        let sh_hi = f.new_val(ty);
                        repl.push(z_lo);
                        repl.push(z_hi);
                        repl.push(sh_hi);
                        out.push(Inst::ZExt { dst: z_lo, dst_ty: ty, src_ty: half, src: lo_v });
                        out.push(Inst::ZExt { dst: z_hi, dst_ty: ty, src_ty: half, src: hi_v });
                        out.push(Inst::IntBinImm {
                            dst: sh_hi,
                            ty,
                            op: IntBinOp::Shl,
                            lhs: z_hi,
                            imm: half.bits() as u64,
                        });
                        inst = Inst::IntBin { dst, ty, op: IntBinOp::Or, lhs: z_lo, rhs: sh_hi };
                        state.record(loc, ty, dst);
                        *changed = true;
                    } else {
                        state.record(loc, ty, dst);
                    }
                }
                Inst::Store { ty, ptr, off, val } => {
                    let loc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                    state.kill_aliasing(f, loc);
                    state.record(loc, ty, val);
                }
                Inst::SlotStore { ty, slot, off, val } => {
                    let loc = ptrs.loc_of_slot(slot, off, ty.bytes());
                    if state.lookup(loc, ty) == Some(val) {
                        *changed = true;
                        continue;
                    }
                    state.kill_aliasing(f, loc);
                    state.record(loc, ty, val);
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
                    // or unescaped stack slots (or a provably distinct non-escaping base slot/global).
                    let wbase = ptrs.info.get(base.index()).map_or(MemBase::Ptr(base), |x| x.0);
                    state.known.retain(|(loc, _, _)| {
                        loc.is_rodata()
                            || loc.is_unescaped_slot(f)
                            || match (loc.base, wbase) {
                                (MemBase::Slot(s1), MemBase::Slot(s2)) => s1 != s2,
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
                    state.kill_aliasing(f, wloc);
                    for (floc, fty, fval) in forwarded {
                        state.record(floc, fty, fval);
                    }
                }
                Inst::MemCpy { dst, src, len } => {
                    let sloc = ptrs.loc_of_ptr(src, 0, len);
                    let wloc = ptrs.loc_of_ptr(dst, 0, len);
                    let forwarded = state.snapshot_copy(sloc, wloc);
                    state.kill_aliasing(f, wloc);
                    for (floc, fty, fval) in forwarded {
                        state.record(floc, fty, fval);
                    }
                }
                Inst::VecStore { ptr, off, .. } => {
                    let wloc = ptrs.loc_of_ptr(ptr, off, 16);
                    state.kill_aliasing(f, wloc);
                }
                Inst::Call(ref ci) => {
                    if call_may_write_mem(ci, attrs) {
                        state.kill_on_call(f);
                    }
                }
                Inst::AtomicStore { .. } | Inst::AtomicRmw { .. } | Inst::AtomicCas { .. } | Inst::Fence { .. } => {
                    state.kill_on_call(f);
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
            let child_state = state.clone();
            dfs(f, dom, preds, ptrs, attrs, blk_writes_mem, slot_write_cnt, child, child_state, repl, changed);
        }
    }

    dfs(
        f,
        &dom,
        &preds,
        &ptrs,
        attrs,
        &blk_writes_mem,
        &slot_write_cnt,
        BlockId::ENTRY,
        MemState::default(),
        &mut repl,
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

/// Whole-function dead store & dead slot elimination on non-escaping stack slots:
/// eliminates both completely unread slots AND per-byte-range dead `SlotStore`s / `SlotCopy`s whose written bytes
/// are never read anywhere in `f` (e.g. dead struct fields/padding on temp & return slots).
fn elim_dead_unescaped_slots(f: &mut SsaFn) -> bool {
    let ns = f.slots.len();
    if ns == 0 {
        return false;
    }
    let mut changed = false;
    for _ in 0..3 {
        let mut read_ranges: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ns];
        let mut slot_touched = vec![false; ns];
        for b in &f.blocks {
            for inst in &b.insts {
                match *inst {
                    Inst::SlotLoad { ty, slot, off, .. } => {
                        let si = slot.index();
                        slot_touched[si] = true;
                        read_ranges[si].push((off, off.saturating_add(ty.bytes())));
                    }
                    Inst::StackAddr { slot, .. } => {
                        let si = slot.index();
                        slot_touched[si] = true;
                        read_ranges[si].push((0, f.slots[si].size));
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
                    if !f.slots[si].escaped && !range_is_read(si, off, off.saturating_add(ty.bytes())) {
                        return false;
                    }
                    true
                }
                Inst::SlotCopy { dst_slot, dst_off, len, .. } => {
                    let si = dst_slot.index();
                    if f.slots[si].dead {
                        return false;
                    }
                    if !f.slots[si].escaped && !range_is_read(si, dst_off, dst_off.saturating_add(len)) {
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

/// Backward intra-block DSE + whole-function dead non-escaped slot store elimination.
fn dead_store_elim(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> bool {
    let ptrs = PtrTable::build(f);
    let mut changed = false;

    // 1. Whole-function dead non-escaped stack slot elimination.
    if elim_dead_unescaped_slots(f) {
        changed = true;
    }

    // 2. Intra-block backward DSE: kill stores overwritten before any aliasing read, and kill
    //    stores to unescaped stack slots at function exit (`Ret`/`Trap`/`Unreachable`/`TailCall`).
    let nb = f.blocks.len();
    let mut killed_slot_copy = false;
    for bi in 0..nb {
        let exit_kills_unescaped = matches!(
            f.blocks[bi].term,
            Terminator::Ret(_) | Terminator::Trap | Terminator::Unreachable | Terminator::TailCall { .. }
        );
        let n = f.blocks[bi].insts.len();
        if n == 0 || (n < 2 && !exit_kills_unescaped) {
            continue;
        }
        let mut dead = vec![false; n];
        let mut overwritten: Vec<MemLoc> = Vec::new();
        let mut live_unescaped_slots: FxSet<u32> = FxSet::default();
        for ii in (0..n).rev() {
            match f.blocks[bi].insts[ii] {
                Inst::Store { ty, ptr, off, .. } => {
                    let loc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                    let dead_at_exit = exit_kills_unescaped
                        && matches!(loc.base, MemBase::Slot(s) if !f.slots[s.index()].escaped && !live_unescaped_slots.contains(&s.0));
                    if dead_at_exit || is_covered_by(&overwritten, loc) {
                        dead[ii] = true;
                        changed = true;
                    } else {
                        add_overwritten(&mut overwritten, loc);
                    }
                }
                Inst::SlotStore { ty, slot, off, .. } => {
                    let loc = ptrs.loc_of_slot(slot, off, ty.bytes());
                    let dead_at_exit = exit_kills_unescaped
                        && !f.slots[slot.index()].escaped
                        && !live_unescaped_slots.contains(&slot.0);
                    if dead_at_exit || is_covered_by(&overwritten, loc) {
                        dead[ii] = true;
                        changed = true;
                    } else {
                        add_overwritten(&mut overwritten, loc);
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
                    let dead_at_exit = exit_kills_unescaped
                        && !f.slots[dst_slot.index()].escaped
                        && !live_unescaped_slots.contains(&dst_slot.0);
                    if dead_at_exit || is_covered_by(&overwritten, wloc) {
                        dead[ii] = true;
                        killed_slot_copy = true;
                        changed = true;
                    } else {
                        // Execution order is read `src`, then write `dst`; backward order records `dst` write
                        // first, then kills anything aliasing `src` read (handles self-overlap soundly).
                        add_overwritten(&mut overwritten, wloc);
                        let rloc = ptrs.loc_of_slot(src_slot, src_off, len);
                        kill_read_overlap(f, &mut overwritten, rloc);
                        if exit_kills_unescaped && !f.slots[src_slot.index()].escaped {
                            live_unescaped_slots.insert(src_slot.0);
                        }
                    }
                }
                Inst::MemCpy { dst, src, len } => {
                    let wloc = ptrs.loc_of_ptr(dst, 0, len);
                    let dead_at_exit = exit_kills_unescaped
                        && matches!(wloc.base, MemBase::Slot(s) if !f.slots[s.index()].escaped && !live_unescaped_slots.contains(&s.0));
                    if len == 0 || dead_at_exit || is_covered_by(&overwritten, wloc) {
                        dead[ii] = true;
                        killed_slot_copy = true;
                        changed = true;
                    } else {
                        add_overwritten(&mut overwritten, wloc);
                        let rloc = ptrs.loc_of_ptr(src, 0, len);
                        kill_read_overlap(f, &mut overwritten, rloc);
                        if exit_kills_unescaped
                            && let MemBase::Slot(s) = rloc.base
                            && !f.slots[s.index()].escaped
                        {
                            live_unescaped_slots.insert(s.0);
                        }
                    }
                }
                Inst::Load { ty, ptr, off, .. } => {
                    let rloc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                    kill_read_overlap(f, &mut overwritten, rloc);
                    if exit_kills_unescaped
                        && let MemBase::Slot(s) = rloc.base
                        && !f.slots[s.index()].escaped
                    {
                        live_unescaped_slots.insert(s.0);
                    }
                }
                Inst::SlotLoad { ty, slot, off, .. } => {
                    let rloc = ptrs.loc_of_slot(slot, off, ty.bytes());
                    kill_read_overlap(f, &mut overwritten, rloc);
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
                    // `NO_MEM` direct calls neither read nor write caller-visible memory; all other calls
                    // may read escaped memory, but NOT non-escaped stack slots.
                    if call_may_read_mem(ci, attrs) {
                        overwritten.retain(|w| w.is_unescaped_slot(f));
                    }
                }
                Inst::LoadIdx { .. }
                | Inst::VecLoad { .. }
                | Inst::AtomicLoad { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::Fence { .. } => {
                    // Atomics/indexed loads may read any escaped memory, but NOT non-escaped stack slots.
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

        let attrs = vec![FnAttrs(0), FnAttrs(FnAttrs::NO_UNWIND | FnAttrs::READ_ONLY)];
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
}
