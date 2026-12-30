//! Pattern-Matching Instruction Selector (`SsaFn` -> [`X64Func`]) for x86_64 System V AMD64.
//!
//! Translates typed SSA (`SsaFn`) into x86_64 Machine IR with:
//! - SIB addressing `[base + idx*scale + disp]` and local `Slot` addressing fused into `Load`/`Store`.
//! - 3-operand `lea` for `PtrIdx`, 64-bit `Add`/`AddImm`/`SubImm`, `Add(a, Shl(b, 1..=3))`, and `Mul(x, 3|5|9)`.
//! - 3-operand `imul dst, src, imm32`, fused `Test`/`TestImm` + `Jcc`, fused `Cmp`/`CmpImm` + `CMov`.
//! - Dense O(1) PIE PC-relative `JmpTable` for `Switch` terminators.
//! - Full 128-bit SSE2/SSE4.1 `V128` SIMD, scalar `F32`/`F64` (NaN-exact `UComi` + `SetFcc`/`JmpFcc`), `I128`,
//!   atomics, `SlotCopy`/`MemCpy`, and exact System V AMD64 ABI (`rdi/rsi/rdx/rcx/r8/r9`, `xmm0..=xmm7`,
//!   `rax/rdx`, `xmm0/xmm1`, stack args, `%al` XMM arg count for external variadic calls, `TailCall`, `lpad`).
//! - Sound critical-edge splitting for SSA `Phi` destruction via `ParCopy`.

use concorde_cpu::FxMap;

use crate::ir::{
    AbiReg, BlockId, CallTarget, GlobalKind, ICmpOp, Inst, IntBinOp, IntUnOp, SsaFn, Terminator, Ty, Val, VecBinOp,
    VecUnOp,
};

use super::X64Target;
use super::mir::*;

/// Selects `SsaFn` into x86_64 [`X64Func`]. Returns `None` cleanly on any unsupported ABI/construct so the
/// driver falls back seamlessly to `concorde-codegen`'s x86_64 stencil emitter for that function.
pub fn select_fn(f: &SsaFn, target: &X64Target) -> Option<X64Func> {
    select_fn_with_context_pin(f, target, None)
}

/// [`select_fn`] with I-02 Interprocedural Context Register Pinning (`r15`/`r14`).
pub fn select_fn_with_context_pin(
    f: &SsaFn,
    target: &X64Target,
    ctx_pin: Option<&crate::prefetch::ContextPinPlan>,
) -> Option<X64Func> {
    if f.blocks.is_empty() {
        return None;
    }
    let pin_info = ctx_pin.map(|p| p.info_for(f.func_id)).unwrap_or_default();

    let n_blocks = f.blocks.len();
    let n_vals = f.val_ty.len();

    // Compute SSA use counts and defining instruction locations for single-use intra-block DAG fusion.
    let mut use_cnt = vec![0u32; n_vals];
    let mut def_loc: Vec<Option<(usize, usize)>> = vec![None; n_vals];
    for (bi, blk) in f.blocks.iter().enumerate() {
        for phi in &blk.phis {
            for &(_, v) in &phi.args {
                if v.is_valid() && v.index() < n_vals {
                    use_cnt[v.index()] += 1;
                }
            }
        }
        for (ii, inst) in blk.insts.iter().enumerate() {
            inst.for_each_def(|d| {
                if d.is_valid() && d.index() < n_vals {
                    def_loc[d.index()] = Some((bi, ii));
                }
            });
            inst.for_each_use(|u| {
                if u.is_valid() && u.index() < n_vals {
                    use_cnt[u.index()] += 1;
                }
            });
        }
        blk.term.for_each_use(|u| {
            if u.is_valid() && u.index() < n_vals {
                use_cnt[u.index()] += 1;
            }
        });
    }

    let mut pinned_entry_gpr_mask = pin_info.pinned_param.map_or(0, |(p, _, _)| 1u16 << p);
    if let Some((_, reg)) = pin_info.global_pins.pinned_global {
        pinned_entry_gpr_mask |= 1u16 << reg.phys_reg();
    }

    let mut mf = X64Func {
        func_id: f.func_id,
        blocks: Vec::with_capacity(n_blocks + 8),
        vreg_class: Vec::with_capacity(n_vals + 16),
        vreg_hint: Vec::with_capacity(n_vals + 16),
        slots: f.slots.iter().map(|s| (s.size, s.align, s.dead)).collect(),
        slot_offs: Vec::new(),
        out_args: f.out_args,
        has_calls: false,
        uses_fp: false,
        frame_bytes: 0,
        local_bytes: 0,
        saved_gpr_mask: 0,
        has_fp: false,
        frameless: false,
        pinned_entry_gpr_mask,
        features: target.features,
    };

    // Map every SSA `Val` to its `X64Reg` (or `(lo, hi)` GPR pair for `Ty::I128`).
    let mut val_vreg = vec![X64Reg::INVALID; n_vals];
    let mut val_hi = vec![X64Reg::INVALID; n_vals];
    for (vi, &ty) in f.val_ty.iter().enumerate() {
        match ty {
            Ty::I128 => {
                val_vreg[vi] = mf.new_vreg(X64RegClass::Gpr);
                val_hi[vi] = mf.new_vreg(X64RegClass::Gpr);
            }
            Ty::F32 | Ty::F64 | Ty::V128 => val_vreg[vi] = mf.new_vreg(X64RegClass::Xmm),
            _ => val_vreg[vi] = mf.new_vreg(X64RegClass::Gpr),
        }
    }
    if let Some((pin_phys, _, pin_val)) = pin_info.pinned_param
        && pin_val.is_valid()
        && pin_val.index() < n_vals
    {
        val_vreg[pin_val.index()] = X64Reg::phys(pin_phys);
    }

    for blk in &f.blocks {
        mf.blocks.push(X64Block {
            insts: Vec::with_capacity(blk.insts.len() + 4),
            succs: Vec::new(),
            loop_depth: blk.loop_depth,
            is_cold: blk.is_cold,
        });
    }

    let mut fused: Vec<Vec<bool>> = f.blocks.iter().map(|b| vec![false; b.insts.len()]).collect();

    // Entry-block SysV AMD64 parameter moves (`rdi/rsi/rdx/rcx/r8/r9`, `xmm0..=xmm7`, `[rbp + 16 + off]`).
    if !f.params.is_empty() {
        let mut entry_copies: Vec<X64CopyMove> = Vec::new();
        let mut stack_loads: Vec<X64Inst> = Vec::new();
        for &(reg, ty, val) in &f.params {
            if let Some((_, _, pin_val)) = pin_info.pinned_param
                && val == pin_val
            {
                // I-02 PinnedCallee: context pointer is already live in `r15`/`r14` (0 entry `mov`, 0 prologue `push`!).
                continue;
            }
            let v = val_vreg[val.index()];
            match reg {
                AbiReg::Gpr(k) | AbiReg::GprSext(k) => {
                    if ty == Ty::I128 {
                        if (k as usize) + 1 >= SYSV_ARG_GPRS.len() {
                            return None;
                        }
                        let r0 = SYSV_ARG_GPRS[k as usize];
                        let r1 = SYSV_ARG_GPRS[k as usize + 1];
                        let hi = val_hi[val.index()];
                        mf.set_hint(v, r0);
                        mf.set_hint(hi, r1);
                        entry_copies.push(X64CopyMove { dst: v, src: X64Reg::phys(r0), class: X64RegClass::Gpr });
                        entry_copies.push(X64CopyMove { dst: hi, src: X64Reg::phys(r1), class: X64RegClass::Gpr });
                    } else {
                        let &r = SYSV_ARG_GPRS.get(k as usize)?;
                        mf.set_hint(v, r);
                        entry_copies.push(X64CopyMove { dst: v, src: X64Reg::phys(r), class: X64RegClass::Gpr });
                    }
                }
                AbiReg::Fpr(k) => {
                    let &r = SYSV_ARG_XMMS.get(k as usize)?;
                    mf.set_hint(v, r);
                    entry_copies.push(X64CopyMove { dst: v, src: X64Reg::phys(r), class: X64RegClass::Xmm });
                }
                AbiReg::Stack { off, .. } => {
                    mf.uses_fp = true;
                    if ty == Ty::I128 {
                        stack_loads.push(X64Inst::Load {
                            dst: v,
                            size: X64MemSize::U64,
                            mem: X64Mem::StackParam { off },
                        });
                        stack_loads.push(X64Inst::Load {
                            dst: val_hi[val.index()],
                            size: X64MemSize::U64,
                            mem: X64Mem::StackParam { off: off + 8 },
                        });
                    } else {
                        stack_loads.push(X64Inst::Load {
                            dst: v,
                            size: X64MemSize::from_ty(ty),
                            mem: X64Mem::StackParam { off },
                        });
                    }
                }
            }
        }
        if !entry_copies.is_empty() {
            mf.blocks[0].insts.push(X64Inst::ParCopy(entry_copies));
        }
        mf.blocks[0].insts.extend(stack_loads);
    }

    // I-02 Phase 6: Global/TLS base-pointer pinning (`GlobalBaseRole::BoundaryRoot` entry setup).
    // Runs right after `entry_copies` so incoming ABI arg regs (`rdi`, `xmm*`) are safely in vregs
    // before any macOS `_tlv_get_addr` / Linux `.so` `TlsDesc` setup call!
    for &(gkind, preg) in &pin_info.global_pins.setup_globals_at_entry {
        let pr = X64Reg::phys(preg.phys_reg());
        match gkind {
            GlobalKind::Tls(tlv) => {
                if target.macos || target.lib {
                    mf.has_calls = true;
                    let (call_tgt, clobber_gpr) = if target.macos {
                        (X64CallTarget::Tlv(tlv), (1u16 << RAX) | (1u16 << RDI))
                    } else {
                        (X64CallTarget::TlsDesc(tlv), CALLER_SAVED_GPR_MASK)
                    };
                    mf.blocks[0].insts.push(X64Inst::Call {
                        target: call_tgt,
                        arg_gpr_mask: 0,
                        arg_xmm_mask: 0,
                        ret_gpr_mask: 1 << RAX,
                        ret_xmm_mask: 0,
                        clobber_gpr,
                        clobber_xmm: CALLER_SAVED_XMM_MASK,
                        lpad: None,
                        lpad_catch: false,
                    });
                    mf.blocks[0].insts.push(X64Inst::Mov {
                        dst: pr,
                        src: X64Reg::phys(RAX),
                        class: X64RegClass::Gpr,
                    });
                } else {
                    mf.blocks[0].insts.push(X64Inst::TlsAddr { dst: pr, tlv });
                }
            }
            other => {
                mf.blocks[0].insts.push(X64Inst::GlobalAddr { dst: pr, kind: other });
            }
        }
    }

    let entry_prefix_len = mf.blocks[0].insts.len();
    let mut rem_uses = use_cnt.clone();
    let mut vec_lo64_only = compute_vec_lo64_only(f);
    let mut paired_vec = vec![None; n_vals];
    let mut paired_hi_to_lo = vec![None; n_vals];
    let mut ctx = SelCx {
        f,
        mf: &mut mf,
        val_vreg: &val_vreg,
        val_hi: &val_hi,
        use_cnt: &use_cnt,
        rem_uses: &mut rem_uses,
        vec_lo64_only: &mut vec_lo64_only,
        paired_vec: &mut paired_vec,
        paired_hi_to_lo: &mut paired_hi_to_lo,
        def_loc: &def_loc,
        fused: &mut fused,
        blk_consts: FxMap::default(),
        entry_big_consts: FxMap::default(),
        hoisted_consts: Vec::new(),
        cur_bi: 0,
        target: *target,
        ctx_pin,
        pin_info: &pin_info,
    };

    ctx.compute_paired_lo64_vecs();
    for bi in (0..n_blocks).rev() {
        ctx.premark_fusions(bi);
    }
    for bi in 0..n_blocks {
        ctx.select_block(bi)?;
    }

    if !ctx.hoisted_consts.is_empty() {
        let hoisted = std::mem::take(&mut ctx.hoisted_consts);
        let ins_at = entry_prefix_len.min(ctx.mf.blocks[0].insts.len());
        ctx.mf.blocks[0].insts.splice(ins_at..ins_at, hoisted);
    }

    Some(mf)
}

#[inline]
fn fit_i32(val: u64, is64: bool) -> Option<i32> {
    if !is64 {
        Some(val as u32 as i32)
    } else {
        let s = val as i64;
        if s >= i32::MIN as i64 && s <= i32::MAX as i64 { Some(s as i32) } else { None }
    }
}

#[derive(Clone, Copy)]
enum PairedVec {
    /// `(v_lo, v_hi)` from adjacent 8-byte loads `[ptr + off]` / `[ptr + off + 8]` -> single 16B `Load(V128)`.
    Load16 { hi_val: Val, hi_bi: usize, hi_ii: usize, ld_lo_ii: usize, ld_hi_ii: usize, ptr: Val, off: i32 },
    /// `(v_lo, v_hi)` from matching lane-wise `VecBin`s on paired/broadcast operands -> single 16B `VecBin`.
    Bin16 { hi_val: Val, hi_bi: usize, hi_ii: usize, lhs: Val, rhs: Val },
}

#[inline]
fn vec_bin_is_lanewise(op: VecBinOp) -> bool {
    matches!(
        op,
        VecBinOp::Add
            | VecBinOp::Sub
            | VecBinOp::Mul
            | VecBinOp::AddSatS
            | VecBinOp::AddSatU
            | VecBinOp::SubSatS
            | VecBinOp::SubSatU
            | VecBinOp::AvgU
            | VecBinOp::MulHiU
            | VecBinOp::MaddUbs
            | VecBinOp::MaddWd
            | VecBinOp::And
            | VecBinOp::Or
            | VecBinOp::Xor
            | VecBinOp::MinS
            | VecBinOp::MaxS
            | VecBinOp::MinU
            | VecBinOp::MaxU
            | VecBinOp::CmEq
            | VecBinOp::CmGtS
            | VecBinOp::CmLtS
            | VecBinOp::CmGtU
            | VecBinOp::CmGeS
            | VecBinOp::CmGeU
            | VecBinOp::FAdd
            | VecBinOp::FSub
            | VecBinOp::FMul
            | VecBinOp::FDiv
            | VecBinOp::FMin
            | VecBinOp::FMax
    )
}

#[inline]
fn vec_un_is_lanewise(op: VecUnOp) -> bool {
    matches!(
        op,
        VecUnOp::Abs
            | VecUnOp::Neg
            | VecUnOp::Not
            | VecUnOp::ShlImm(_)
            | VecUnOp::SShrImm(_)
            | VecUnOp::UShrImm(_)
            | VecUnOp::Popcnt
    )
}

/// Whole-function fixpoint: `lo64[v]` is `true` iff `v` is a `V128` whose upper 64 bits (`[64..128]`) are never read.
fn compute_vec_lo64_only(f: &SsaFn) -> Vec<bool> {
    let n = f.val_ty.len();
    let mut lo64 = vec![false; n];
    for b in &f.blocks {
        for inst in &b.insts {
            if let Some(d) = inst.dst()
                && d.is_valid()
                && f.val_ty[d.index()] == Ty::V128
                && matches!(
                    inst,
                    Inst::VecSplat { .. }
                        | Inst::VecBin { .. }
                        | Inst::VecUn { .. }
                        | Inst::VecConst { .. }
                        | Inst::VecLoad { .. }
                        | Inst::Copy { .. }
                )
            {
                lo64[d.index()] = true;
            }
        }
    }
    fn clear(lo64: &mut [bool], changed: &mut bool, v: Val) {
        if v.is_valid() && v.index() < lo64.len() && lo64[v.index()] {
            lo64[v.index()] = false;
            *changed = true;
        }
    }
    // Monotone backward fixpoint (`true -> false` only; reverse block+inst order converges in 1 pass on DAGs!).
    loop {
        let mut changed = false;
        for b in f.blocks.iter().rev() {
            b.term.for_each_use(|v| clear(&mut lo64, &mut changed, v));
            for inst in b.insts.iter().rev() {
                match *inst {
                    Inst::VecExtract { elem: crate::ir::VecElem::I64, lane: 0, .. } => {}
                    Inst::VecBin { dst, op, lhs, rhs, .. } if vec_bin_is_lanewise(op) => {
                        if !lo64[dst.index()] {
                            clear(&mut lo64, &mut changed, lhs);
                            clear(&mut lo64, &mut changed, rhs);
                        }
                    }
                    Inst::VecUn { dst, op, src, .. } if vec_un_is_lanewise(op) => {
                        if !lo64[dst.index()] {
                            clear(&mut lo64, &mut changed, src);
                        }
                    }
                    Inst::Copy { dst, src, .. } => {
                        if !lo64[dst.index()] {
                            clear(&mut lo64, &mut changed, src);
                        }
                    }
                    _ => inst.for_each_use(|v| clear(&mut lo64, &mut changed, v)),
                }
            }
            for phi in &b.phis {
                for &(_, v) in &phi.args {
                    clear(&mut lo64, &mut changed, v);
                }
            }
        }
        if !changed {
            break;
        }
    }
    lo64
}

struct SelCx<'a> {
    f: &'a SsaFn,
    mf: &'a mut X64Func,
    val_vreg: &'a [X64Reg],
    val_hi: &'a [X64Reg],
    use_cnt: &'a [u32],
    rem_uses: &'a mut [u32],
    vec_lo64_only: &'a mut [bool],
    paired_vec: &'a mut [Option<PairedVec>],
    paired_hi_to_lo: &'a mut [Option<Val>],
    def_loc: &'a [Option<(usize, usize)>],
    fused: &'a mut [Vec<bool>],
    blk_consts: FxMap<(bool, u64), X64Reg>,
    entry_big_consts: FxMap<u64, X64Reg>,
    hoisted_consts: Vec<X64Inst>,
    cur_bi: usize,
    target: X64Target,
    ctx_pin: Option<&'a crate::prefetch::ContextPinPlan>,
    pin_info: &'a crate::prefetch::FnContextPinInfo,
}

impl<'a> SelCx<'a> {
    #[inline]
    fn vreg(&self, v: Val) -> X64Reg {
        self.val_vreg[v.index()]
    }

    #[inline]
    fn vhi(&self, v: Val) -> X64Reg {
        self.val_hi[v.index()]
    }

    #[inline]
    fn single_use_in_block(&self, v: Val, bi: usize) -> Option<usize> {
        if !v.is_valid() || self.use_cnt[v.index()] != 1 {
            return None;
        }
        let (db, di) = self.def_loc[v.index()]?;
        if db == bi && !self.fused[bi][di] { Some(di) } else { None }
    }

    #[inline]
    fn mark_fused(&mut self, bi: usize, idx: usize) {
        self.fused[bi][idx] = true;
    }

    /// Reference-counted pure-DAG fusion helper: marks `old_ops` as replaced by `new_ops`, recursively fusing
    /// any pure instruction across the function whose remaining live use count drops to `0`!
    fn replace_pure_operands(&mut self, _bi: usize, new_ops: &[Val], old_ops: &[Val]) {
        for &v in new_ops {
            if v.is_valid() && v.index() < self.rem_uses.len() {
                self.rem_uses[v.index()] = self.rem_uses[v.index()].saturating_add(1);
            }
        }
        for &v in old_ops {
            self.consume_pure(v);
        }
    }

    fn consume_pure(&mut self, v: Val) {
        if !v.is_valid() || v.index() >= self.rem_uses.len() {
            return;
        }
        let idx = v.index();
        if self.rem_uses[idx] == 0 {
            return;
        }
        self.rem_uses[idx] -= 1;
        if self.rem_uses[idx] != 0 {
            return;
        }
        let Some((db, di)) = self.def_loc[idx] else {
            return;
        };
        if self.fused[db][di] {
            return;
        }
        let inst = &self.f.blocks[db].insts[di];
        let is_pure = matches!(
            inst,
            Inst::Const { .. }
                | Inst::Copy { .. }
                | Inst::IntBin {
                    op: IntBinOp::Add
                        | IntBinOp::Sub
                        | IntBinOp::Mul
                        | IntBinOp::And
                        | IntBinOp::Or
                        | IntBinOp::Xor
                        | IntBinOp::Shl
                        | IntBinOp::LShr
                        | IntBinOp::AShr
                        | IntBinOp::Ror,
                    ..
                }
                | Inst::IntBinImm {
                    op: IntBinOp::Add
                        | IntBinOp::Sub
                        | IntBinOp::Mul
                        | IntBinOp::And
                        | IntBinOp::Or
                        | IntBinOp::Xor
                        | IntBinOp::Shl
                        | IntBinOp::LShr
                        | IntBinOp::AShr
                        | IntBinOp::Ror,
                    ..
                }
                | Inst::IntUn { .. }
                | Inst::ZExt { .. }
                | Inst::SExt { .. }
                | Inst::Trunc { .. }
                | Inst::Bitcast { .. }
                | Inst::VecConst { .. }
                | Inst::VecSplat { .. }
                | Inst::VecBin { .. }
                | Inst::VecUn { .. }
                | Inst::VecExtract { .. }
                | Inst::VecInsert { .. }
        );
        if !is_pure {
            return;
        }
        self.fused[db][di] = true;
        let mut ops = [Val::INVALID; 4];
        let mut n = 0usize;
        inst.for_each_use(|u| {
            if n < ops.len() {
                ops[n] = u;
                n += 1;
            }
        });
        for &u in &ops[..n] {
            self.consume_pure(u);
        }
    }

    /// Looks through up to 6 `Inst::Copy` hops to reach the defining SSA value.
    #[inline]
    fn strip_copies(&self, mut v: Val) -> Val {
        for _ in 0..6 {
            let Some((db, di)) = self.def_loc.get(v.index()).copied().flatten() else {
                break;
            };
            if let Inst::Copy { src, .. } = self.f.blocks[db].insts[di] {
                v = src;
            } else {
                break;
            }
        }
        v
    }

    /// Returns the repeated 64-bit lane value if `v` is a constant `V128` splat (`VecSplat`/`VecConst` with `lo == hi`).
    fn vec_splat_u64(&self, v: Val) -> Option<u64> {
        let v = self.strip_copies(v);
        let (db, di) = self.def_loc.get(v.index()).copied().flatten()?;
        match self.f.blocks[db].insts[di] {
            Inst::VecConst { lo, hi, .. } if lo == hi => Some(lo),
            Inst::VecSplat { elem, src, .. } => {
                let src = self.strip_copies(src);
                let (cb, ci) = self.def_loc.get(src.index()).copied().flatten()?;
                let Inst::Const { ty, val, .. } = self.f.blocks[cb].insts[ci] else {
                    return None;
                };
                let c = val & ty.mask_u64();
                match elem {
                    crate::ir::VecElem::I64 => Some(c),
                    crate::ir::VecElem::I32 => Some((c & 0xFFFF_FFFF) * 0x0000_0001_0000_0001),
                    crate::ir::VecElem::I16 => Some((c & 0xFFFF) * 0x0001_0001_0001_0001),
                    crate::ir::VecElem::I8 => Some((c & 0xFF) * 0x0101_0101_0101_0101),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Matches `IntUn(Clz, IntUn(Rbit, inner))` with matching scalar width -> returns `inner` for hardware `Tzcnt`.
    fn match_clz_rbit(&self, ty: Ty, src: Val) -> Option<Val> {
        if !matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64) {
            return None;
        }
        let src = self.strip_copies(src);
        let (db, di) = self.def_loc.get(src.index()).copied().flatten()?;
        match self.f.blocks[db].insts[di] {
            Inst::IntUn { ty: rty, op: IntUnOp::Rbit, src: inner, .. } if rty == ty => Some(inner),
            _ => None,
        }
    }

    /// Matches `(w & 0x8080_8080_8080_8080) * 0x0002_0408_1020_4081` (handling both `IntBin` and `IntBinImm`) -> `Some(w)`.
    fn match_swar_movemask_mul_u8x8(&self, prod: Val) -> Option<Val> {
        let prod = self.strip_copies(prod);
        let (pb, pi) = self.def_loc.get(prod.index()).copied().flatten()?;
        let msbs = match self.f.blocks[pb].insts[pi] {
            Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::Mul, lhs, imm, .. }
                if imm == 0x0002_0408_1020_4081 =>
            {
                lhs
            }
            Inst::IntBin { ty: Ty::I64, op: IntBinOp::Mul, lhs, rhs, .. } => {
                if self.const_gpr_val(rhs, Ty::I64) == Some(0x0002_0408_1020_4081) {
                    lhs
                } else if self.const_gpr_val(lhs, Ty::I64) == Some(0x0002_0408_1020_4081) {
                    rhs
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        let msbs = self.strip_copies(msbs);
        let (ab, ai) = self.def_loc.get(msbs.index()).copied().flatten()?;
        match self.f.blocks[ab].insts[ai] {
            Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::And, lhs, imm, .. }
                if imm == 0x8080_8080_8080_8080 =>
            {
                Some(lhs)
            }
            Inst::IntBin { ty: Ty::I64, op: IntBinOp::And, lhs, rhs, .. } => {
                if self.const_gpr_val(rhs, Ty::I64) == Some(0x8080_8080_8080_8080) {
                    Some(lhs)
                } else if self.const_gpr_val(lhs, Ty::I64) == Some(0x8080_8080_8080_8080) {
                    Some(rhs)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Matches 8-byte SWAR `simd_bitmask`: `((w & 0x8080_8080_8080_8080) * 0x0002_0408_1020_4081) >> 56` -> `Some(w)`.
    fn match_swar_movemask_u8x8(&self, v: Val) -> Option<Val> {
        let v = self.strip_copies(v);
        let (db, di) = self.def_loc.get(v.index()).copied().flatten()?;
        let prod = match self.f.blocks[db].insts[di] {
            Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::LShr, lhs, imm, .. } if (imm & 63) == 56 => lhs,
            Inst::IntBin { ty: Ty::I64, op: IntBinOp::LShr, lhs, rhs, .. }
                if self.const_gpr_val(rhs, Ty::I64).is_some_and(|c| (c & 63) == 56) =>
            {
                lhs
            }
            _ => return None,
        };
        self.match_swar_movemask_mul_u8x8(prod)
    }

    /// Strips sign-bit-preserving `VecExtract(I64, CmLtS(x, 0))` / `VecSplat(I64, gpr)` around a SWAR movemask input:
    /// returns `Ok((vec, lane))` when the 8 bytes live in `V128` lane `0`/`1`, or `Err(gpr)` when they live in a GPR.
    fn strip_sign_byte_source(&self, w: Val) -> Result<(Val, u8), Val> {
        let w = self.strip_copies(w);
        let Some((db, di)) = self.def_loc.get(w.index()).copied().flatten() else {
            return Err(w);
        };
        let Inst::VecExtract { elem: crate::ir::VecElem::I64, vec, lane, .. } = self.f.blocks[db].insts[di] else {
            return Err(w);
        };
        let mut cur = self.strip_copies(vec);
        for _ in 0..4 {
            cur = self.strip_copies(cur);
            let Some((vb, vi)) = self.def_loc.get(cur.index()).copied().flatten() else {
                break;
            };
            match self.f.blocks[vb].insts[vi] {
                Inst::VecBin { elem: crate::ir::VecElem::I8, op: VecBinOp::CmLtS, lhs, rhs, .. }
                    if self.vec_splat_u64(rhs) == Some(0) =>
                {
                    cur = lhs;
                }
                Inst::VecBin { elem: crate::ir::VecElem::I8, op: VecBinOp::CmGtS, lhs, rhs, .. }
                    if self.vec_splat_u64(lhs) == Some(0) =>
                {
                    cur = rhs;
                }
                Inst::VecSplat { elem: crate::ir::VecElem::I64, src, .. }
                    if self.use_cnt[cur.index()] == 1 =>
                {
                    return Err(self.strip_copies(src));
                }
                _ => break,
            }
        }
        Ok((cur, lane & 1))
    }

    /// Matches 16-byte SWAR `simd_bitmask`: `b_lo | (b_hi << 8)` (or `Add` or `(hi_prod >> 48) & 0xFF00`) -> `(src_lo, src_hi)`!
    fn match_swar_movemask_u8x16(&self, ty: Ty, lhs: Val, rhs: Val) -> Option<(Result<(Val, u8), Val>, Result<(Val, u8), Val>)> {
        if ty != Ty::I64 {
            return None;
        }
        for (lo_cand, hi_sh_cand) in [(lhs, rhs), (rhs, lhs)] {
            let Some(w_lo) = self.match_swar_movemask_u8x8(lo_cand) else {
                continue;
            };
            let hi_sh = self.strip_copies(hi_sh_cand);
            let Some((sb, si)) = self.def_loc.get(hi_sh.index()).copied().flatten() else {
                continue;
            };
            let w_hi = match self.f.blocks[sb].insts[si] {
                Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::Shl, lhs: x, imm, .. } if (imm & 63) == 8 => {
                    self.match_swar_movemask_u8x8(x)
                }
                Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::And, lhs: x, imm, .. } if imm == 0xFF00 => {
                    let x = self.strip_copies(x);
                    if let Some((xb, xi)) = self.def_loc.get(x.index()).copied().flatten()
                        && let Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::LShr, lhs: prod, imm: s, .. } =
                            self.f.blocks[xb].insts[xi]
                        && (s & 63) == 48
                    {
                        self.match_swar_movemask_mul_u8x8(prod)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(w_hi) = w_hi {
                return Some((self.strip_sign_byte_source(w_lo), self.strip_sign_byte_source(w_hi)));
            }
        }
        None
    }

    /// Discovers 16-byte paired `(v_lo, v_hi)` `vec_lo64_only` chains (`Load16` + `Bin16`) whose `v_hi` is ONLY ever
    /// consumed alongside `v_lo` (in paired `VecBin`s or paired `SWAR movemask` / parallel bitwise trees), widening
    /// pairs of 8-byte `movsd + pcmpeqb` ops into single 16-byte `movdqu + pcmpeqb` (`memchr` / `bstr` 55 -> 19 insns!).
    fn compute_paired_lo64_vecs(&mut self) {
        let n_vals = self.f.val_ty.len();
        // 1. Seed `Load16` pairs: two `vec_lo64_only` `VecSplat(I64, Load(I64, ptr, off / off+8))` in the same block.
        for (bi, blk) in self.f.blocks.iter().enumerate() {
            let mut splats: Vec<(usize, Val, usize, Val, i32)> = Vec::new();
            for (ii, inst) in blk.insts.iter().enumerate() {
                if let Inst::VecSplat { dst, elem: crate::ir::VecElem::I64, src } = *inst
                    && self.vec_lo64_only[dst.index()]
                    && let Some(li) = self.single_use_in_block(src, bi)
                    && self.can_fold_load_at(bi, li, ii)
                    && let Inst::Load { ty: Ty::I64, ptr, off, .. } = blk.insts[li]
                {
                    splats.push((ii, dst, li, ptr, off));
                }
            }
            for i in 0..splats.len() {
                let (ii_lo, v_lo, ld_lo, ptr_lo, off_lo) = splats[i];
                if self.paired_vec[v_lo.index()].is_some() || self.paired_hi_to_lo[v_lo.index()].is_some() {
                    continue;
                }
                let Some(want_off) = off_lo.checked_add(8) else {
                    continue;
                };
                for &(ii_hi, v_hi, ld_hi, ptr_hi, off_hi) in &splats {
                    if v_hi == v_lo
                        || ptr_hi != ptr_lo
                        || off_hi != want_off
                        || self.paired_vec[v_hi.index()].is_some()
                        || self.paired_hi_to_lo[v_hi.index()].is_some()
                    {
                        continue;
                    }
                    let lo_end = ii_lo.max(ii_hi);
                    if !self.can_fold_load_at(bi, ld_lo, lo_end) || !self.can_fold_load_at(bi, ld_hi, lo_end) {
                        continue;
                    }
                    self.paired_vec[v_lo.index()] = Some(PairedVec::Load16 {
                        hi_val: v_hi,
                        hi_bi: bi,
                        hi_ii: ii_hi,
                        ld_lo_ii: ld_lo,
                        ld_hi_ii: ld_hi,
                        ptr: ptr_lo,
                        off: off_lo,
                    });
                    self.paired_hi_to_lo[v_hi.index()] = Some(v_lo);
                    break;
                }
            }
        }

        // Helper: true if `v` is a 128-bit vector whose hi64 == lo64 (splat/const, NOT a `Load16`/`Bin16` pair).
        let is_broadcast64 = |this: &Self, v: Val| -> bool {
            if this.paired_vec[v.index()].is_some() || this.paired_hi_to_lo[v.index()].is_some() {
                return false;
            }
            let Some((db, di)) = this.def_loc.get(v.index()).copied().flatten() else {
                return false;
            };
            match this.f.blocks[db].insts[di] {
                Inst::VecSplat { .. } => true,
                Inst::VecConst { lo, hi, .. } => lo == hi,
                _ => false,
            }
        };

        // 2. Propagate `Bin16` pairs across blocks (SSA defs precede uses in RPO block order).
        for (bi, blk) in self.f.blocks.iter().enumerate() {
            let mut bins: Vec<(usize, Val, crate::ir::VecElem, VecBinOp, Val, Val)> = Vec::new();
            for (ii, inst) in blk.insts.iter().enumerate() {
                if let Inst::VecBin { dst, elem, op, lhs, rhs } = *inst
                    && self.vec_lo64_only[dst.index()]
                    && matches!(
                        op,
                        VecBinOp::CmEq
                            | VecBinOp::CmLtS
                            | VecBinOp::CmGtS
                            | VecBinOp::Add
                            | VecBinOp::Sub
                            | VecBinOp::And
                            | VecBinOp::Or
                            | VecBinOp::Xor
                            | VecBinOp::MinS
                            | VecBinOp::MaxS
                            | VecBinOp::MinU
                            | VecBinOp::MaxU
                    )
                {
                    bins.push((ii, dst, elem, op, self.strip_copies(lhs), self.strip_copies(rhs)));
                }
            }
            for i in 0..bins.len() {
                let (_, v_lo, elem_l, op_l, a_lo, b_lo) = bins[i];
                if self.paired_vec[v_lo.index()].is_some() || self.paired_hi_to_lo[v_lo.index()].is_some() {
                    continue;
                }
                let match_op = |this: &Self, x_lo: Val, x_hi: Val| -> Option<Val> {
                    if this.paired_hi_to_lo[x_hi.index()] == Some(x_lo) {
                        Some(x_lo)
                    } else if x_lo == x_hi && is_broadcast64(this, x_lo) {
                        Some(x_lo)
                    } else {
                        None
                    }
                };
                for &(ii_hi, v_hi, elem_h, op_h, a_hi, b_hi) in &bins[i + 1..] {
                    if elem_h != elem_l
                        || op_h != op_l
                        || self.paired_vec[v_hi.index()].is_some()
                        || self.paired_hi_to_lo[v_hi.index()].is_some()
                    {
                        continue;
                    }
                    let matched = match_op(self, a_lo, a_hi)
                        .and_then(|l| match_op(self, b_lo, b_hi).map(|r| (l, r)))
                        .or_else(|| {
                            if X64Inst::vec_bin_is_comm(op_l) {
                                match_op(self, a_lo, b_hi).and_then(|l| match_op(self, b_lo, a_hi).map(|r| (l, r)))
                            } else {
                                None
                            }
                        });
                    if let Some((lhs16, rhs16)) = matched {
                        self.paired_vec[v_lo.index()] =
                            Some(PairedVec::Bin16 { hi_val: v_hi, hi_bi: bi, hi_ii: ii_hi, lhs: lhs16, rhs: rhs16 });
                        self.paired_hi_to_lo[v_hi.index()] = Some(v_lo);
                        break;
                    }
                }
            }
        }

        // 3. Fixpoint prune: drop any candidate pair whose `v_hi` has ANY unpaired use!
        let mut paired_uses = vec![0u32; n_vals];
        loop {
            paired_uses.fill(0);
            // (a) Count uses inside candidate `Bin16` pairs.
            for pv in self.paired_vec.iter().flatten() {
                if let PairedVec::Bin16 { hi_bi, hi_ii, .. } = *pv
                    && let Inst::VecBin { lhs, rhs, .. } = self.f.blocks[hi_bi].insts[hi_ii]
                {
                    if self.paired_hi_to_lo[lhs.index()].is_some() {
                        paired_uses[lhs.index()] += 1;
                    }
                    if self.paired_hi_to_lo[rhs.index()].is_some() {
                        paired_uses[rhs.index()] += 1;
                    }
                }
            }
            // (b) Count uses inside `SWAR movemask` (direct paired vectors or parallel paired bitwise trees).
            for (bi, blk) in self.f.blocks.iter().enumerate() {
                for inst in &blk.insts {
                    if let Inst::IntBin { ty: Ty::I64, op: IntBinOp::Or | IntBinOp::Add, lhs, rhs, .. } = *inst
                        && let Some((s_lo, s_hi)) = self.match_swar_movemask_u8x16_single_use(Ty::I64, lhs, rhs)
                    {
                        match (s_lo, s_hi) {
                            (Ok((v_lo, 0)), Ok((v_hi, 0))) if self.paired_hi_to_lo[v_hi.index()] == Some(v_lo) => {
                                paired_uses[v_hi.index()] += 1;
                            }
                            (Err(g_lo), Err(g_hi)) => {
                                let mut leaves = Vec::new();
                                if self.match_parallel_paired_tree(bi, g_lo, g_hi, 0, &mut leaves) {
                                    for &(_, v_hi) in &leaves {
                                        if self.paired_hi_to_lo[v_hi.index()].is_some() {
                                            paired_uses[v_hi.index()] += 1;
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            let mut removed = false;
            for v_lo_idx in 0..n_vals {
                let Some(pv) = self.paired_vec[v_lo_idx] else {
                    continue;
                };
                let hi_val = match pv {
                    PairedVec::Load16 { hi_val, .. } | PairedVec::Bin16 { hi_val, .. } => hi_val,
                };
                if paired_uses[hi_val.index()] < self.use_cnt[hi_val.index()] || self.use_cnt[hi_val.index()] == 0 {
                    self.paired_vec[v_lo_idx] = None;
                    self.paired_hi_to_lo[hi_val.index()] = None;
                    removed = true;
                }
            }
            if !removed {
                break;
            }
        }

        // 4. Commit surviving pairs: mark `v_hi` (and `Load16`'s 8-byte loads) fused, and unmark broadcast operands from `vec_lo64_only`.
        for v_lo_idx in 0..n_vals {
            let Some(pv) = self.paired_vec[v_lo_idx] else {
                continue;
            };
            match pv {
                PairedVec::Load16 { hi_bi, hi_ii, ld_lo_ii, ld_hi_ii, .. } => {
                    self.fused[hi_bi][hi_ii] = true;
                    self.fused[hi_bi][ld_lo_ii] = true;
                    self.fused[hi_bi][ld_hi_ii] = true;
                }
                PairedVec::Bin16 { hi_bi, hi_ii, lhs, rhs, .. } => {
                    self.fused[hi_bi][hi_ii] = true;
                    if self.paired_vec[lhs.index()].is_none() {
                        self.vec_lo64_only[lhs.index()] = false;
                    }
                    if self.paired_vec[rhs.index()].is_none() {
                        self.vec_lo64_only[rhs.index()] = false;
                    }
                }
            }
        }
    }

    /// Variant of `match_swar_movemask_u8x16` requiring every intermediate instruction on the `hi` side to have
    /// `use_cnt == 1` (used during `compute_paired_lo64_vecs` so eliminating `v_hi` cannot leave a dangling user).
    fn match_swar_movemask_u8x16_single_use(
        &self,
        ty: Ty,
        lhs: Val,
        rhs: Val,
    ) -> Option<(Result<(Val, u8), Val>, Result<(Val, u8), Val>)> {
        let (s_lo, s_hi) = self.match_swar_movemask_u8x16(ty, lhs, rhs)?;
        // Verify that every intermediate node from `rhs`/`lhs` down to `s_hi` is single-use.
        let check_single_use = |cand: Val| -> bool {
            let mut cur = cand;
            for _ in 0..10 {
                if !cur.is_valid() || self.use_cnt[cur.index()] != 1 {
                    return false;
                }
                let Some((db, di)) = self.def_loc.get(cur.index()).copied().flatten() else {
                    return false;
                };
                match self.f.blocks[db].insts[di] {
                    Inst::IntBinImm {
                        op: IntBinOp::Shl | IntBinOp::LShr | IntBinOp::And | IntBinOp::Mul,
                        lhs: x,
                        ..
                    } => cur = x,
                    Inst::IntBin { op: IntBinOp::Mul | IntBinOp::LShr | IntBinOp::And, lhs: x, .. } => cur = x,
                    Inst::VecExtract { elem: crate::ir::VecElem::I64, vec, lane: 0, .. } => {
                        let mut v = vec;
                        for _ in 0..4 {
                            if !v.is_valid() {
                                return false;
                            }
                            if let Ok((target, 0)) = s_hi
                                && v == target
                            {
                                return true;
                            }
                            if self.use_cnt[v.index()] != 1 {
                                return false;
                            }
                            let Some((vb, vi)) = self.def_loc.get(v.index()).copied().flatten() else {
                                return false;
                            };
                            match self.f.blocks[vb].insts[vi] {
                                Inst::Copy { src, .. } => v = src,
                                Inst::VecBin { elem: crate::ir::VecElem::I8, op: VecBinOp::CmLtS, lhs: a, .. } => v = a,
                                Inst::VecBin { elem: crate::ir::VecElem::I8, op: VecBinOp::CmGtS, rhs: b, .. } => v = b,
                                Inst::VecSplat { elem: crate::ir::VecElem::I64, src, .. } => {
                                    return matches!(s_hi, Err(g) if self.strip_copies(src) == g);
                                }
                                _ => return false,
                            }
                        }
                        return false;
                    }
                    Inst::Copy { src, .. } => cur = src,
                    _ => return false,
                }
            }
            false
        };
        if check_single_use(rhs) || check_single_use(lhs) {
            Some((s_lo, s_hi))
        } else {
            None
        }
    }

    /// Matches structurally identical same-block `IntBin(Or|And|Xor)` trees `(g_lo, g_hi)` whose leaves are
    /// single-use `VecExtract(I64, 0, v_lo)` / `VecExtract(I64, 0, v_hi)` with paired 16-byte `(v_lo, v_hi)` leaves.
    fn match_parallel_paired_tree(
        &self,
        bi: usize,
        g_lo: Val,
        g_hi: Val,
        depth: u8,
        leaves: &mut Vec<(Val, Val)>,
    ) -> bool {
        if depth > 8 {
            return false;
        }
        let (g_lo, g_hi) = (self.strip_copies(g_lo), self.strip_copies(g_hi));
        if self.use_cnt[g_lo.index()] != 1 || self.use_cnt[g_hi.index()] != 1 {
            return false;
        }
        let (Some((bl, il)), Some((bh, ih))) = (
            self.def_loc.get(g_lo.index()).copied().flatten(),
            self.def_loc.get(g_hi.index()).copied().flatten(),
        ) else {
            return false;
        };
        if bl != bi || bh != bi {
            return false;
        }
        match (&self.f.blocks[bi].insts[il], &self.f.blocks[bi].insts[ih]) {
            (
                &Inst::VecExtract { elem: crate::ir::VecElem::I64, vec: v_lo, lane: 0, .. },
                &Inst::VecExtract { elem: crate::ir::VecElem::I64, vec: v_hi, lane: 0, .. },
            ) if depth > 0 => {
                let (v_lo, v_hi) = (self.strip_copies(v_lo), self.strip_copies(v_hi));
                if self.paired_hi_to_lo[v_hi.index()] == Some(v_lo) {
                    leaves.push((v_lo, v_hi));
                    true
                } else {
                    false
                }
            }
            (
                &Inst::IntBin { ty: Ty::I64, op: op_l, lhs: a_lo, rhs: b_lo, .. },
                &Inst::IntBin { ty: Ty::I64, op: op_h, lhs: a_hi, rhs: b_hi, .. },
            ) if op_l == op_h && matches!(op_l, IntBinOp::Or | IntBinOp::And | IntBinOp::Xor) => {
                let saved = leaves.len();
                if self.match_parallel_paired_tree(bi, a_lo, a_hi, depth + 1, leaves)
                    && self.match_parallel_paired_tree(bi, b_lo, b_hi, depth + 1, leaves)
                {
                    return true;
                }
                leaves.truncate(saved);
                if self.match_parallel_paired_tree(bi, a_lo, b_hi, depth + 1, leaves)
                    && self.match_parallel_paired_tree(bi, b_lo, a_hi, depth + 1, leaves)
                {
                    return true;
                }
                leaves.truncate(saved);
                false
            }
            _ => false,
        }
    }

    /// Emits a matched parallel paired bitwise tree directly on 16-byte XMMs (`por`/`pand`/`pxor`), returning root XMM.
    fn emit_parallel_paired_tree(&mut self, bi: usize, g_lo: Val, g_hi: Val, out: &mut Vec<X64Inst>) -> X64Reg {
        let (g_lo, g_hi) = (self.strip_copies(g_lo), self.strip_copies(g_hi));
        let (_, il) = self.def_loc[g_lo.index()].unwrap();
        let (_, ih) = self.def_loc[g_hi.index()].unwrap();
        match (&self.f.blocks[bi].insts[il], &self.f.blocks[bi].insts[ih]) {
            (
                &Inst::VecExtract { elem: crate::ir::VecElem::I64, vec: v_lo, lane: 0, .. },
                &Inst::VecExtract { elem: crate::ir::VecElem::I64, lane: 0, .. },
            ) => self.vreg(self.strip_copies(v_lo)),
            (
                &Inst::IntBin { op, lhs: a_lo, rhs: b_lo, .. },
                &Inst::IntBin { lhs: a_hi, rhs: b_hi, .. },
            ) => {
                let mut tmp = Vec::new();
                let direct = self.match_parallel_paired_tree(bi, a_lo, a_hi, 1, &mut tmp)
                    && self.match_parallel_paired_tree(bi, b_lo, b_hi, 1, &mut tmp);
                let (lx, rx) = if direct {
                    (
                        self.emit_parallel_paired_tree(bi, a_lo, a_hi, out),
                        self.emit_parallel_paired_tree(bi, b_lo, b_hi, out),
                    )
                } else {
                    (
                        self.emit_parallel_paired_tree(bi, a_lo, b_hi, out),
                        self.emit_parallel_paired_tree(bi, b_lo, a_hi, out),
                    )
                };
                let dst = self.mf.new_vreg(X64RegClass::Xmm);
                let vop = match op {
                    IntBinOp::Or => VecBinOp::Or,
                    IntBinOp::And => VecBinOp::And,
                    _ => VecBinOp::Xor,
                };
                out.push(X64Inst::VecBin { dst, elem: crate::ir::VecElem::I64, op: vop, lhs: lx, rhs: rx });
                dst
            }
            _ => unreachable!(),
        }
    }

    /// Matches a single-sided same-block `IntBin(Or|And|Xor)` tree whose leaves are single-use `VecExtract(I64, 0, vx)`.
    fn match_lo64_vec_tree(&self, bi: usize, g: Val, depth: u8, leaves: &mut Vec<Val>) -> bool {
        if depth > 8 {
            return false;
        }
        let g = self.strip_copies(g);
        if self.use_cnt[g.index()] != 1 {
            return false;
        }
        let Some((b, i)) = self.def_loc.get(g.index()).copied().flatten() else {
            return false;
        };
        if b != bi {
            return false;
        }
        match self.f.blocks[bi].insts[i] {
            Inst::VecExtract { elem: crate::ir::VecElem::I64, vec, lane: 0, .. } if depth > 0 => {
                leaves.push(self.strip_copies(vec));
                true
            }
            Inst::IntBin { ty: Ty::I64, op: IntBinOp::Or | IntBinOp::And | IntBinOp::Xor, lhs, rhs, .. } => {
                self.match_lo64_vec_tree(bi, lhs, depth + 1, leaves)
                    && self.match_lo64_vec_tree(bi, rhs, depth + 1, leaves)
            }
            _ => false,
        }
    }

    /// Emits a matched single-sided lo64 bitwise tree in XMM (`por`/`pand`/`pxor`), avoiding GPR round-trips.
    fn emit_lo64_vec_tree(&mut self, bi: usize, g: Val, out: &mut Vec<X64Inst>) -> X64Reg {
        let g = self.strip_copies(g);
        let (_, i) = self.def_loc[g.index()].unwrap();
        match self.f.blocks[bi].insts[i] {
            Inst::VecExtract { elem: crate::ir::VecElem::I64, vec, lane: 0, .. } => self.vreg(self.strip_copies(vec)),
            Inst::IntBin { op, lhs, rhs, .. } => {
                let lx = self.emit_lo64_vec_tree(bi, lhs, out);
                let rx = self.emit_lo64_vec_tree(bi, rhs, out);
                let dst = self.mf.new_vreg(X64RegClass::Xmm);
                let vop = match op {
                    IntBinOp::Or => VecBinOp::Or,
                    IntBinOp::And => VecBinOp::And,
                    _ => VecBinOp::Xor,
                };
                out.push(X64Inst::VecBin { dst, elem: crate::ir::VecElem::I64, op: vop, lhs: lx, rhs: rx });
                dst
            }
            _ => unreachable!(),
        }
    }

    /// Emits baseline SSE2/SSE4.1 `pmovmskb` for 16-byte SWAR `simd_bitmask` from `(src_lo, src_hi)`.
    fn emit_swar_movemask_u8x16(
        &mut self,
        bi: usize,
        out: &mut Vec<X64Inst>,
        d: X64Reg,
        src_lo: Result<(Val, u8), Val>,
        src_hi: Result<(Val, u8), Val>,
    ) {
        if let (Ok((v1, 0)), Ok((v2, 1))) = (src_lo, src_hi)
            && v1 == v2
        {
            out.push(X64Inst::VecAnyTrue { dst: d, vec: self.vreg(v1), is_mask: true });
            return;
        }
        if let (Ok((v_lo, 0)), Ok((v_hi, 0))) = (src_lo, src_hi)
            && self.paired_hi_to_lo[v_hi.index()] == Some(v_lo)
        {
            out.push(X64Inst::VecAnyTrue { dst: d, vec: self.vreg(v_lo), is_mask: true });
            return;
        }
        if let (Err(g_lo), Err(g_hi)) = (src_lo, src_hi) {
            let mut leaves = Vec::new();
            if self.match_parallel_paired_tree(bi, g_lo, g_hi, 0, &mut leaves) {
                let root = self.emit_parallel_paired_tree(bi, g_lo, g_hi, out);
                out.push(X64Inst::VecAnyTrue { dst: d, vec: root, is_mask: true });
                return;
            }
        }
        let to_lo_xmm = |this: &mut Self, out: &mut Vec<X64Inst>, s: Result<(Val, u8), Val>| -> X64Reg {
            match s {
                Ok((v, 0)) => this.vreg(v),
                Ok((v, _)) => {
                    let g = this.mf.new_vreg(X64RegClass::Gpr);
                    let x = this.mf.new_vreg(X64RegClass::Xmm);
                    out.push(X64Inst::VecExtract { dst: g, elem: crate::ir::VecElem::I64, vec: this.vreg(v), lane: 1 });
                    out.push(X64Inst::MovGprXmm { dst: x, src: g, is64: true, to_xmm: true });
                    x
                }
                Err(g) => {
                    let mut leaves = Vec::new();
                    if this.match_lo64_vec_tree(bi, g, 0, &mut leaves) {
                        this.emit_lo64_vec_tree(bi, g, out)
                    } else {
                        let x = this.mf.new_vreg(X64RegClass::Xmm);
                        out.push(X64Inst::MovGprXmm { dst: x, src: this.vreg(g), is64: true, to_xmm: true });
                        x
                    }
                }
            }
        };
        let x_lo = to_lo_xmm(self, out, src_lo);
        let packed = self.mf.new_vreg(X64RegClass::Xmm);
        if let Err(g_hi) = src_hi
            && self.target.has(super::X64Features::SSE41)
            && !self.match_lo64_vec_tree(bi, g_hi, 0, &mut Vec::new())
        {
            out.push(X64Inst::VecInsert {
                dst: packed,
                elem: crate::ir::VecElem::I64,
                vec: x_lo,
                lane: 1,
                val: self.vreg(g_hi),
            });
        } else {
            let x_hi = to_lo_xmm(self, out, src_hi);
            out.push(X64Inst::VecUnpackLo64 { dst: packed, lo: x_lo, hi: x_hi });
        }
        out.push(X64Inst::VecAnyTrue { dst: d, vec: packed, is_mask: true });
    }

    /// Matches SWAR 32-bit vector add on `I64` lanes:
    /// `((a & 0x7FFF_FFFF_7FFF_FFFF) +_i64 (b & 0x7FFF_FFFF_7FFF_FFFF)) ^ ((a ^ b) & 0x8000_0000_8000_0000)` -> `paddd(a, b)`.
    fn match_swar_vec_add_i32(&self, lhs: Val, rhs: Val) -> Option<(Val, Val)> {
        let match_and_mask = |v: Val, want: u64| -> Option<Val> {
            let v = self.strip_copies(v);
            let (db, di) = self.def_loc.get(v.index()).copied().flatten()?;
            let Inst::VecBin { op: VecBinOp::And, lhs: a, rhs: b, .. } = self.f.blocks[db].insts[di] else {
                return None;
            };
            if self.vec_splat_u64(b) == Some(want) {
                Some(self.strip_copies(a))
            } else if self.vec_splat_u64(a) == Some(want) {
                Some(self.strip_copies(b))
            } else {
                None
            }
        };
        for (sum_v, hi_v) in [(lhs, rhs), (rhs, lhs)] {
            let sum_v = self.strip_copies(sum_v);
            let Some((sb, si)) = self.def_loc.get(sum_v.index()).copied().flatten() else {
                continue;
            };
            let Inst::VecBin { elem: crate::ir::VecElem::I64, op: VecBinOp::Add, lhs: al, rhs: bl, .. } =
                self.f.blocks[sb].insts[si]
            else {
                continue;
            };
            let (Some(a), Some(b)) =
                (match_and_mask(al, 0x7FFF_FFFF_7FFF_FFFF), match_and_mask(bl, 0x7FFF_FFFF_7FFF_FFFF))
            else {
                continue;
            };
            let Some(xab) = match_and_mask(hi_v, 0x8000_0000_8000_0000) else {
                continue;
            };
            let Some((xb, xi)) = self.def_loc.get(xab.index()).copied().flatten() else {
                continue;
            };
            let Inst::VecBin { op: VecBinOp::Xor, lhs: a2, rhs: b2, .. } = self.f.blocks[xb].insts[xi] else {
                continue;
            };
            let (a2, b2) = (self.strip_copies(a2), self.strip_copies(b2));
            if (a2 == a && b2 == b) || (a2 == b && b2 == a) {
                return Some((a, b));
            }
        }
        None
    }

    /// Matches SWAR 32-bit vector shift on `I64` lanes:
    /// `(v <<_i64 k) & rep32(0xFFFF_FFFF << k)` -> `pslld $k`; `(v >>_u64 k) & rep32(0xFFFF_FFFF >> k)` -> `psrld $k`.
    fn match_swar_vec_shift_i32(&self, lhs: Val, rhs: Val) -> Option<(crate::ir::VecUnOp, Val)> {
        for (sh_v, mask_v) in [(lhs, rhs), (rhs, lhs)] {
            let Some(m) = self.vec_splat_u64(mask_v) else {
                continue;
            };
            let sh_v = self.strip_copies(sh_v);
            let Some((sb, si)) = self.def_loc.get(sh_v.index()).copied().flatten() else {
                continue;
            };
            match self.f.blocks[sb].insts[si] {
                Inst::VecUn { elem: crate::ir::VecElem::I64, op: crate::ir::VecUnOp::ShlImm(k), src, .. }
                    if (1..=31).contains(&k)
                        && m == (((0xFFFF_FFFFu64 << k) & 0xFFFF_FFFF) * 0x0000_0001_0000_0001) =>
                {
                    return Some((crate::ir::VecUnOp::ShlImm(k), self.strip_copies(src)));
                }
                Inst::VecUn { elem: crate::ir::VecElem::I64, op: crate::ir::VecUnOp::UShrImm(k), src, .. }
                    if (1..=31).contains(&k) && m == ((0xFFFF_FFFFu64 >> k) * 0x0000_0001_0000_0001) =>
                {
                    return Some((crate::ir::VecUnOp::UShrImm(k), self.strip_copies(src)));
                }
                _ => {}
            }
        }
        None
    }

    /// Matches 32-bit lane rotate-right by `k in 1..=31` (`(x << (32 - k)) | (x >>u k)` in native `I32` or SWAR `I64`)
    /// -> `VecRot32Imm { dst, src, ror_amt: k }` (`k == 16`: `pshuflw+pshufhw`; else `xmm15` scratch, 0 spills!).
    fn match_swar_vec_rot_i32(&self, lhs: Val, rhs: Val) -> Option<(Val, u8)> {
        let match_sh = |v: Val| -> Option<(bool, u8, Val)> {
            let v = self.strip_copies(v);
            let (db, di) = self.def_loc.get(v.index()).copied().flatten()?;
            match self.f.blocks[db].insts[di] {
                Inst::VecUn { elem: crate::ir::VecElem::I32, op: VecUnOp::ShlImm(k), src, .. }
                    if (1..32).contains(&k) =>
                {
                    Some((true, k, self.strip_copies(src)))
                }
                Inst::VecUn { elem: crate::ir::VecElem::I32, op: VecUnOp::UShrImm(k), src, .. }
                    if (1..32).contains(&k) =>
                {
                    Some((false, k, self.strip_copies(src)))
                }
                Inst::VecBin { op: VecBinOp::And, lhs: a, rhs: b, .. } => match self.match_swar_vec_shift_i32(a, b) {
                    Some((VecUnOp::ShlImm(k), src)) if (1..32).contains(&k) => Some((true, k, src)),
                    Some((VecUnOp::UShrImm(k), src)) if (1..32).contains(&k) => Some((false, k, src)),
                    _ => None,
                },
                _ => None,
            }
        };
        let (l_shl, l_k, l_src) = match_sh(lhs)?;
        let (r_shl, r_k, r_src) = match_sh(rhs)?;
        if l_shl != r_shl && l_src == r_src && l_k + r_k == 32 {
            Some((l_src, if l_shl { r_k } else { l_k }))
        } else {
            None
        }
    }

    /// If `idx` is `VecBin(And, inner, 0x8F8F...)` (emitted by `lift.rs` for `_mm_shuffle_epi8`), returns `Some(inner)`:
    /// hardware SSSE3 `pshufb` ALREADY ignores bits `4..6` (`0x70`) and zeroes when bit `7` is set!
    fn match_vec_tbl_strip_0x8f_mask(&self, idx: Val) -> Option<Val> {
        let idx = self.strip_copies(idx);
        let (db, di) = self.def_loc.get(idx.index()).copied().flatten()?;
        let Inst::VecBin { op: VecBinOp::And, lhs, rhs, .. } = self.f.blocks[db].insts[di] else {
            return None;
        };
        const M8F: u64 = 0x8F8F_8F8F_8F8F_8F8F;
        if self.vec_splat_u64(rhs) == Some(M8F) {
            Some(self.strip_copies(lhs))
        } else if self.vec_splat_u64(lhs) == Some(M8F) {
            Some(self.strip_copies(rhs))
        } else {
            None
        }
    }

    /// True if every byte of `idx` is provably in `0..16` OR `128..=255`, where hardware SSSE3 `pshufb` is bit-identical
    /// to ARM64 `tbl` (zero-on-OOB) with ZERO `paddusb` range clamp!
    fn vec_tbl_idx_is_pshufb_exact(&self, idx: Val) -> bool {
        let all_bytes = |lo: u64, hi: u64, pred: fn(u8) -> bool| -> bool {
            lo.to_le_bytes().into_iter().all(pred) && hi.to_le_bytes().into_iter().all(pred)
        };
        let idx = self.strip_copies(idx);
        let Some((db, di)) = self.def_loc.get(idx.index()).copied().flatten() else {
            return false;
        };
        match self.f.blocks[db].insts[di] {
            Inst::VecConst { lo, hi, .. } => all_bytes(lo, hi, |b| b < 16 || b >= 128),
            Inst::VecSplat { elem: crate::ir::VecElem::I8, src, .. } => {
                self.const_gpr_val(self.strip_copies(src), Ty::I64).is_some_and(|v| {
                    let b = (v & 0xFF) as u8;
                    b < 16 || b >= 128
                })
            }
            Inst::VecUn { elem: crate::ir::VecElem::I8, op: VecUnOp::UShrImm(amt), .. } if amt >= 4 => true,
            Inst::VecBin { op: VecBinOp::And, lhs, rhs, .. } => {
                for cand in [rhs, lhs] {
                    let c = self.strip_copies(cand);
                    let Some((sb, si)) = self.def_loc.get(c.index()).copied().flatten() else {
                        continue;
                    };
                    match self.f.blocks[sb].insts[si] {
                        Inst::VecConst { lo, hi, .. } if all_bytes(lo, hi, |b| (b & 0x70) == 0) => return true,
                        Inst::VecSplat { elem: crate::ir::VecElem::I8, src, .. }
                            if self
                                .const_gpr_val(self.strip_copies(src), Ty::I64)
                                .is_some_and(|v| ((v as u8) & 0x70) == 0) =>
                        {
                            return true;
                        }
                        _ => {}
                    }
                }
                false
            }
            _ => false,
        }
    }

    /// Matches `ZExt(I32->I64, [Bitcast(F32->I32),] VecExtract(F32|I32, vec, lane))` -> `(vec, lane)`.
    fn match_zext_vec_extract32(&self, v: Val) -> Option<(Val, u8)> {
        let (zb, zi) = self.def_loc.get(v.index()).copied().flatten()?;
        let Inst::ZExt { dst_ty: Ty::I64, src_ty: Ty::I32, src, .. } = self.f.blocks[zb].insts[zi] else {
            return None;
        };
        let (bb, bi) = self.def_loc.get(src.index()).copied().flatten()?;
        match self.f.blocks[bb].insts[bi] {
            Inst::VecExtract { elem: crate::ir::VecElem::I32, vec, lane, .. } if lane < 4 => Some((vec, lane)),
            Inst::Bitcast { dst_ty: Ty::I32, src: f, .. }
                if self.f.val_ty.get(f.index()).copied() == Some(Ty::F32) =>
            {
                let (eb, ei) = self.def_loc.get(f.index()).copied().flatten()?;
                match self.f.blocks[eb].insts[ei] {
                    Inst::VecExtract { elem: crate::ir::VecElem::F32, vec, lane, .. } if lane < 4 => Some((vec, lane)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Matches `glam`-style `Or(ZExt(extract(v, 2k)), Shl(ZExt(extract(v, 2k+1)), 32))` -> `VecExtract(I64, k, v)`.
    fn match_vec_unpack_u64(&self, ty: Ty, lhs: Val, rhs: Val) -> Option<(Val, u8)> {
        if ty != Ty::I64 {
            return None;
        }
        for (lo_cand, hi_sh_cand) in [(lhs, rhs), (rhs, lhs)] {
            let Some((v0, l0)) = self.match_zext_vec_extract32(lo_cand) else {
                continue;
            };
            if l0 != 0 && l0 != 2 {
                continue;
            }
            let Some((sb, si)) = self.def_loc.get(hi_sh_cand.index()).copied().flatten() else {
                continue;
            };
            let hi_val = match self.f.blocks[sb].insts[si] {
                Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::Shl, lhs: x, imm, .. } if (imm & 63) == 32 => x,
                _ => continue,
            };
            if let Some((v1, l1)) = self.match_zext_vec_extract32(hi_val)
                && v1 == v0
                && l1 == l0 + 1
            {
                return Some((v0, l0 / 2));
            }
        }
        None
    }

    /// Matches `[Bitcast(I32->F32),] Trunc(I64->I32, w | (w >> 32))` -> `(w, is_hi)`.
    fn match_u64_half32(&self, v: Val) -> Option<(Val, bool)> {
        let (db, di) = self.def_loc.get(v.index()).copied().flatten()?;
        let t_val = match self.f.blocks[db].insts[di] {
            Inst::Bitcast { dst_ty: Ty::F32, src, .. }
                if self.f.val_ty.get(src.index()).copied() == Some(Ty::I32) =>
            {
                src
            }
            _ => v,
        };
        let (tb, ti) = self.def_loc.get(t_val.index()).copied().flatten()?;
        let Inst::Trunc { dst_ty: Ty::I32, src_ty: Ty::I64, src: w, .. } = self.f.blocks[tb].insts[ti] else {
            return None;
        };
        if let Some((sb, si)) = self.def_loc.get(w.index()).copied().flatten()
            && let Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::LShr, lhs: base, imm, .. } =
                self.f.blocks[sb].insts[si]
            && (imm & 63) == 32
        {
            return Some((base, true));
        }
        Some((w, false))
    }

    /// Matches `glam`-style 4-lane `F32`/`I32` `VecInsert` chain packing `(lo32(w0), hi32(w0), lo32(w1), hi32(w1))`
    /// -> returns `(w0, w1)` for 2-instruction `movq + pinsrq 1` / `punpcklqdq`!
    fn match_vec_pack_from_u64_pair(&self, elem: crate::ir::VecElem, vec2: Val, lane: u8, l3: Val) -> Option<(Val, Val)> {
        if lane != 3 || !matches!(elem, crate::ir::VecElem::F32 | crate::ir::VecElem::I32) {
            return None;
        }
        let (w1_hi, is_hi3) = self.match_u64_half32(l3)?;
        if !is_hi3 {
            return None;
        }
        let (b2, i2) = self.def_loc.get(vec2.index()).copied().flatten()?;
        let Inst::VecInsert { elem: e2, vec: vec1, lane: 2, val: l2, .. } = self.f.blocks[b2].insts[i2] else {
            return None;
        };
        if e2 != elem || self.match_u64_half32(l2) != Some((w1_hi, false)) {
            return None;
        }
        let (b1, i1) = self.def_loc.get(vec1.index()).copied().flatten()?;
        let Inst::VecInsert { elem: e1, vec: vec0, lane: 1, val: l1, .. } = self.f.blocks[b1].insts[i1] else {
            return None;
        };
        if e1 != elem {
            return None;
        }
        let (w0_hi, is_hi1) = self.match_u64_half32(l1)?;
        if !is_hi1 {
            return None;
        }
        let (b0, i0) = self.def_loc.get(vec0.index()).copied().flatten()?;
        let l0 = match self.f.blocks[b0].insts[i0] {
            Inst::VecSplat { elem: e0, src, .. } if e0 == elem => src,
            Inst::VecInsert { elem: e0, lane: 0, val, .. } if e0 == elem => val,
            _ => return None,
        };
        if self.match_u64_half32(l0) == Some((w0_hi, false)) {
            Some((w0_hi, w1_hi))
        } else {
            None
        }
    }

    /// Matches 4 contiguous intra-block 32-bit loads packed into a `V128`:
    /// `VecSplat(F32|I32, Load(p, off)) -> VecInsert(1, Load(p, off+4)) -> VecInsert(2, Load(p, off+8)) -> VecInsert(3, Load(p, off+12))`
    /// -> 1 single `Load(V128, [p + off])` (`movdqu`), killing 16+ scalar loads and 60+ emergency spills in `glam`!
    #[allow(clippy::too_many_arguments)]
    fn match_vec_pack_4x32_load(
        &self,
        bi: usize,
        ii: usize,
        elem: crate::ir::VecElem,
        vec: Val,
        lane: u8,
        val3: Val,
        expect_fused: bool,
    ) -> Option<(Val, i32, [usize; 7])> {
        let want_ty = match elem {
            crate::ir::VecElem::F32 => Ty::F32,
            crate::ir::VecElem::I32 => Ty::I32,
            _ => return None,
        };
        if lane != 3 {
            return None;
        }
        let check_inst = |v: Val| -> Option<usize> {
            let (db, di) = self.def_loc.get(v.index()).copied().flatten()?;
            if db != bi || self.fused[bi][di] != expect_fused {
                return None;
            }
            if !expect_fused && self.rem_uses[v.index()] != 1 {
                return None;
            }
            Some(di)
        };
        let check_load = |v: Val| -> Option<(usize, Val, i32)> {
            let li = check_inst(v)?;
            let Inst::Load { ty, ptr, off, .. } = self.f.blocks[bi].insts[li] else {
                return None;
            };
            if ty != want_ty || !self.can_fold_load_at(bi, li, ii) {
                return None;
            }
            Some((li, ptr, off))
        };

        let (li3, ptr, o3) = check_load(val3)?;
        let i2 = check_inst(vec)?;
        let Inst::VecInsert { elem: e2, vec: v1, lane: 2, val: val2, .. } = self.f.blocks[bi].insts[i2] else {
            return None;
        };
        if e2 != elem {
            return None;
        }
        let (li2, p2, o2) = check_load(val2)?;
        let i1 = check_inst(v1)?;
        let Inst::VecInsert { elem: e1, vec: v0, lane: 1, val: val1, .. } = self.f.blocks[bi].insts[i1] else {
            return None;
        };
        if e1 != elem {
            return None;
        }
        let (li1, p1, o1) = check_load(val1)?;
        let i0 = check_inst(v0)?;
        let val0 = match self.f.blocks[bi].insts[i0] {
            Inst::VecSplat { elem: e0, src, .. } if e0 == elem => src,
            Inst::VecInsert { elem: e0, lane: 0, val, .. } if e0 == elem => val,
            _ => return None,
        };
        let (li0, p0, o0) = check_load(val0)?;
        if p0 != ptr || p1 != ptr || p2 != ptr {
            return None;
        }
        if o0.checked_add(4) != Some(o1)
            || o0.checked_add(8) != Some(o2)
            || o0.checked_add(12) != Some(o3)
        {
            return None;
        }
        Some((ptr, o0, [i2, i1, i0, li3, li2, li1, li0]))
    }

    /// Resolves the low-32-bit integer value through packed 64-bit `(lo | (hi << 32))` and
    /// `((lo | (hi << 32)) >> 32)` roundtrips (common in `glam` `Vec4` / `Mat4` scalarized packs).
    fn resolve_low32_val(&self, v: Val, depth: u8) -> Val {
        if !v.is_valid() || depth >= 6 {
            return v;
        }
        let Some((db, di)) = self.def_loc.get(v.index()).copied().flatten() else {
            return v;
        };
        match self.f.blocks[db].insts[di] {
            Inst::Copy { src, .. } => self.resolve_low32_val(src, depth + 1),
            Inst::ZExt { src_ty: Ty::I32, src, .. } => self.resolve_low32_val(src, depth + 1),
            Inst::Trunc { dst_ty: Ty::I32, src_ty: Ty::I64, src, .. } => self.resolve_low32_val(src, depth + 1),
            Inst::IntBin { ty: Ty::I64, op: IntBinOp::Or, lhs, rhs, .. } => {
                let low32_is_zero = |x: Val| -> bool {
                    let x = self.strip_copies(x);
                    let Some((xb, xi)) = self.def_loc.get(x.index()).copied().flatten() else {
                        return false;
                    };
                    match self.f.blocks[xb].insts[xi] {
                        Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::Shl, imm, .. } => (imm & 63) >= 32,
                        Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::And, imm, .. } => (imm & 0xFFFF_FFFF) == 0,
                        Inst::IntBin { ty: Ty::I64, op: IntBinOp::And, lhs: a, rhs: b, .. } => {
                            let hi_only = |c: Val| {
                                let c = self.strip_copies(c);
                                let Some((cb, ci)) = self.def_loc.get(c.index()).copied().flatten() else {
                                    return false;
                                };
                                matches!(
                                    self.f.blocks[cb].insts[ci],
                                    Inst::Const { val, .. } if (val & 0xFFFF_FFFF) == 0
                                )
                            };
                            hi_only(a) || hi_only(b)
                        }
                        _ => false,
                    }
                };
                if low32_is_zero(rhs) {
                    self.resolve_low32_val(lhs, depth + 1)
                } else if low32_is_zero(lhs) {
                    self.resolve_low32_val(rhs, depth + 1)
                } else {
                    v
                }
            }
            Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::LShr, lhs, imm, .. } if (imm & 63) == 32 => {
                let Some((pb, pi)) = self.def_loc.get(lhs.index()).copied().flatten() else {
                    return v;
                };
                let Inst::IntBin { ty: Ty::I64, op: IntBinOp::Or, lhs: a, rhs: b, .. } =
                    self.f.blocks[pb].insts[pi]
                else {
                    return v;
                };
                let shl32_src = |x: Val| -> Option<Val> {
                    let (xb, xi) = self.def_loc.get(x.index()).copied().flatten()?;
                    match self.f.blocks[xb].insts[xi] {
                        Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::Shl, lhs: s, imm: sh, .. }
                            if (sh & 63) == 32 =>
                        {
                            Some(s)
                        }
                        _ => None,
                    }
                };
                if let Some(hi) = shl32_src(b)
                    && self.is_known_zext(a, 32)
                {
                    self.resolve_low32_val(hi, depth + 1)
                } else if let Some(hi) = shl32_src(a)
                    && self.is_known_zext(b, 32)
                {
                    self.resolve_low32_val(hi, depth + 1)
                } else {
                    v
                }
            }
            _ => v,
        }
    }

    /// Bypasses `Bitcast(F32, packed_i32)` directly to an existing `F32` XMM value (`Ok(fval)`)
    /// or a simpler underlying GPR (`Err(gpr_val)`) when `src` unpacks a `u64` `(lo | hi << 32)` pair.
    fn match_bitcast_f32_bypass(&self, src: Val) -> Option<Result<Val, Val>> {
        let u = self.resolve_low32_val(src, 0);
        let is_live_val = |v: Val| -> bool {
            if !v.is_valid() {
                return false;
            }
            if let Some((db, di)) = self.def_loc.get(v.index()).copied().flatten() {
                !self.fused[db][di]
            } else {
                true
            }
        };
        if let Some((db, di)) = self.def_loc.get(u.index()).copied().flatten()
            && let Inst::Bitcast { dst_ty: Ty::I32, src: fsrc, .. } = self.f.blocks[db].insts[di]
            && is_live_val(fsrc)
            && self.f.val_ty[fsrc.index()] == Ty::F32
        {
            return Some(Ok(fsrc));
        }
        if u != src && is_live_val(u) && matches!(self.f.val_ty[u.index()], Ty::I32 | Ty::I64) {
            return Some(Err(u));
        }
        None
    }

    /// Resolves an `F32`/`I32` scalar through `Copy`, `Bitcast(F32, packed_i32)`, and `Trunc(I64->I32)` chains.
    /// Purely structural (never inspects `self.fused`), so `vec_lane_already_holds` is identical in premark & select!
    fn canonical_f32_val(&self, v: Val) -> Val {
        let v = self.strip_copies(v);
        if let Some((db, di)) = self.def_loc.get(v.index()).copied().flatten()
            && let Inst::Bitcast { dst_ty: Ty::F32, src, .. } = self.f.blocks[db].insts[di]
        {
            let u = self.resolve_low32_val(src, 0);
            if let Some((ub, ui)) = self.def_loc.get(u.index()).copied().flatten()
                && let Inst::Bitcast { dst_ty: Ty::I32, src: fsrc, .. } = self.f.blocks[ub].insts[ui]
                && self.f.val_ty.get(fsrc.index()).copied() == Some(Ty::F32)
            {
                return self.strip_copies(fsrc);
            }
            return self.strip_copies(u);
        }
        if self.f.val_ty.get(v.index()).copied() == Some(Ty::I32) {
            return self.resolve_low32_val(v, 0);
        }
        v
    }

    /// Matches single-use intra-block `VecUn(Not, a)` on either operand of `VecBin(And, lhs, rhs)` for 1-insn `pandn`.
    fn match_vec_and_not(&self, bi: usize, lhs: Val, rhs: Val) -> Option<(usize, Val, Val)> {
        for (cand, other) in [(lhs, rhs), (rhs, lhs)] {
            if let Some(ni) = self.single_use_in_block(cand, bi)
                && !self.fused[bi][ni]
                && let Inst::VecUn { op: VecUnOp::Not, src, .. } = self.f.blocks[bi].insts[ni]
            {
                return Some((ni, src, other));
            }
        }
        None
    }

    /// Resolves a previously fused `VecUn(Not, a)` operand of `VecBin(And, lhs, rhs)` -> `(not_src, other)`.
    fn resolve_fused_vec_and_not(&self, bi: usize, lhs: Val, rhs: Val) -> Option<(Val, Val)> {
        for (cand, other) in [(lhs, rhs), (rhs, lhs)] {
            if let Some((db, di)) = self.def_loc.get(cand.index()).copied().flatten()
                && db == bi
                && self.fused[bi][di]
                && let Inst::VecUn { op: VecUnOp::Not, src, .. } = self.f.blocks[bi].insts[di]
            {
                return Some((src, other));
            }
        }
        None
    }

    /// Matches `Bitcast(F32|F64, IntBinImm(And, Bitcast(I32|I64, f), sign_clear_mask))` -> pure XMM `VecUn(Abs)`.
    fn match_bitcast_flt_abs(&self, dst_ty: Ty, src: Val) -> Option<(crate::ir::VecElem, Val)> {
        let (int_ty, mask, elem) = match dst_ty {
            Ty::F32 => (Ty::I32, 0x7FFF_FFFFu64, crate::ir::VecElem::F32),
            Ty::F64 => (Ty::I64, 0x7FFF_FFFF_FFFF_FFFFu64, crate::ir::VecElem::F64),
            _ => return None,
        };
        let s = self.strip_copies(src);
        let (ab, ai) = self.def_loc.get(s.index()).copied().flatten()?;
        let Inst::IntBinImm { ty, op: IntBinOp::And, lhs, imm, .. } = self.f.blocks[ab].insts[ai] else {
            return None;
        };
        if ty != int_ty || (imm & int_ty.mask_u64()) != mask {
            return None;
        }
        let lc = self.strip_copies(lhs);
        let (bb, bi) = self.def_loc.get(lc.index()).copied().flatten()?;
        let Inst::Bitcast { dst_ty: bt, src: fsrc, .. } = self.f.blocks[bb].insts[bi] else {
            return None;
        };
        if bt == int_ty && self.f.val_ty.get(fsrc.index()).copied() == Some(dst_ty) {
            Some((elem, self.strip_copies(fsrc)))
        } else {
            None
        }
    }

    /// Matches `VecSplat(I32|F32, [Bitcast(F32),] Trunc(I64->I32, Load(I64, p, off) | LShr(Load(I64, p, off), 32)))`
    /// in the same block with no intervening stores/calls -> `(load_idx, load_dst, ptr, byte_off)`.
    fn match_splat32_from_load64(&self, bi: usize, ii: usize, src: Val) -> Option<(usize, Val, Val, i32)> {
        let mut cur = self.strip_copies(src);
        if let Some((db, di)) = self.def_loc.get(cur.index()).copied().flatten()
            && let Inst::Bitcast { dst_ty: Ty::F32, src: inner, .. } = self.f.blocks[db].insts[di]
        {
            cur = self.strip_copies(inner);
        }
        let (tb, ti) = self.def_loc.get(cur.index()).copied().flatten()?;
        let Inst::Trunc { dst_ty: Ty::I32, src_ty: Ty::I64, src: wide, .. } = self.f.blocks[tb].insts[ti] else {
            return None;
        };
        let wide = self.strip_copies(wide);
        let (wb, wi) = self.def_loc.get(wide.index()).copied().flatten()?;
        let (ld_val, delta) = match self.f.blocks[wb].insts[wi] {
            Inst::Load { dst, ty: Ty::I64, .. } if wb == bi => (dst, 0i32),
            Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::LShr, lhs, imm, .. } if (imm & 63) == 32 => {
                (self.strip_copies(lhs), 4i32)
            }
            _ => return None,
        };
        let (lb, li) = self.def_loc.get(ld_val.index()).copied().flatten()?;
        if lb != bi || !self.can_fold_load_at(bi, li, ii) {
            return None;
        }
        let Inst::Load { dst: ldst, ty: Ty::I64, ptr, off } = self.f.blocks[bi].insts[li] else {
            return None;
        };
        let eff_off = off.checked_add(delta)?;
        Some((li, ldst, ptr, eff_off))
    }

    /// Matches `VecSplat(I32|F32|I64|F64, [Bitcast,] VecExtract(same_width, vec, lane))` -> `(vec, lane)` so
    /// x64 emits 1 single XMM-domain `pshufd`/`movddup` instead of `pextrd/pextrq + movd/movq + pshufd`!
    fn match_splat_from_vec_extract(&self, elem: crate::ir::VecElem, src: Val) -> Option<(Val, u8)> {
        let is32 = matches!(elem, crate::ir::VecElem::I32 | crate::ir::VecElem::F32);
        let is64 = matches!(elem, crate::ir::VecElem::I64 | crate::ir::VecElem::F64);
        if !is32 && !is64 {
            return None;
        }
        let mut cur = self.strip_copies(src);
        if let Some((db, di)) = self.def_loc.get(cur.index()).copied().flatten()
            && let Inst::Bitcast { dst_ty, src: inner, .. } = self.f.blocks[db].insts[di]
            && ((is32 && matches!(dst_ty, Ty::F32 | Ty::I32)) || (is64 && matches!(dst_ty, Ty::F64 | Ty::I64)))
        {
            let ity = self.f.val_ty.get(inner.index()).copied();
            if (is32 && matches!(ity, Some(Ty::F32 | Ty::I32))) || (is64 && matches!(ity, Some(Ty::F64 | Ty::I64))) {
                cur = self.strip_copies(inner);
            }
        }
        let (eb, ei) = self.def_loc.get(cur.index()).copied().flatten()?;
        let Inst::VecExtract { elem: e2, vec, lane, .. } = self.f.blocks[eb].insts[ei] else {
            return None;
        };
        // For `VecExtract(F32, lane != 0)` / `VecExtract(F64, lane == 1)`, the extract ALREADY emits a splatted
        // `pshufd` in XMM, so leave those for the 0-cost `Mov` reuse path below (avoids a duplicate `pshufd`!).
        let ok_w = (is32
            && (e2 == crate::ir::VecElem::I32 || (e2 == crate::ir::VecElem::F32 && lane == 0))
            && lane < 4)
            || (is64
                && (e2 == crate::ir::VecElem::I64 || (e2 == crate::ir::VecElem::F64 && lane == 0))
                && lane < 2);
        ok_w.then_some((self.strip_copies(vec), lane))
    }

    /// True if `vec`'s `lane` (of `elem`) is already provably equal to `val` (e.g. `VecInsert(2, a)` on
    /// `VecInsert(1, b, VecSplat(a))`), so the `VecInsert` is a complete no-op!
    fn vec_lane_already_holds(&self, mut vec: Val, elem: crate::ir::VecElem, lane: u8, val: Val) -> bool {
        let is32 = matches!(elem, crate::ir::VecElem::F32 | crate::ir::VecElem::I32);
        let want = if is32 { self.canonical_f32_val(val) } else { self.strip_copies(val) };
        for _ in 0..4 {
            vec = self.strip_copies(vec);
            let Some((db, di)) = self.def_loc.get(vec.index()).copied().flatten() else {
                return false;
            };
            match self.f.blocks[db].insts[di] {
                Inst::VecSplat { elem: e0, src, .. } if e0 == elem => {
                    let s0 = if is32 { self.canonical_f32_val(src) } else { self.strip_copies(src) };
                    return s0 == want;
                }
                Inst::VecInsert { elem: e0, vec: prev, lane: l0, val: v0, .. } if e0 == elem => {
                    if l0 == lane {
                        let s0 = if is32 { self.canonical_f32_val(v0) } else { self.strip_copies(v0) };
                        return s0 == want;
                    }
                    vec = prev;
                }
                _ => return false,
            }
        }
        false
    }

    /// True if the x86_64 instruction defining `val` unconditionally zeroes upper bits `>= bits`.
    fn is_known_zext(&self, val: Val, bits: u32) -> bool {
        self.is_known_zext_depth(val, bits, 0)
    }

    fn is_known_zext_depth(&self, val: Val, bits: u32, depth: u8) -> bool {
        if !val.is_valid() || depth >= 4 {
            return false;
        }
        let Some((db, di)) = self.def_loc[val.index()] else {
            return false;
        };
        let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
        match self.f.blocks[db].insts[di] {
            Inst::Load { ty, .. }
            | Inst::LoadIdx { ty, .. }
            | Inst::SlotLoad { ty, .. }
            | Inst::AtomicLoad { ty, .. } => ty.is_scalar_gpr() && ty != Ty::I128 && ty.bits() <= bits,
            Inst::ICmp { .. } | Inst::ICmpImm { .. } | Inst::FCmp { .. } => true,
            Inst::Const { ty, val: c, .. } => {
                ty.is_scalar_gpr() && ty != Ty::I128 && ((c & ty.mask_u64()) & !mask) == 0
            }
            Inst::IntBinImm { ty, op: IntBinOp::And, lhs, imm, .. } if ty.is_scalar_gpr() && ty != Ty::I128 => {
                ((imm & ty.mask_u64()) & !mask) == 0 || self.is_known_zext_depth(lhs, bits, depth + 1)
            }
            Inst::IntBin { ty, op: IntBinOp::And, lhs, rhs, .. } if ty.is_scalar_gpr() && ty != Ty::I128 => {
                self.is_known_zext_depth(lhs, bits, depth + 1) || self.is_known_zext_depth(rhs, bits, depth + 1)
            }
            Inst::IntBinImm { ty, op: IntBinOp::LShr, imm, .. } if ty.is_scalar_gpr() && ty != Ty::I128 => {
                let amt = (imm & (ty.bits() as u64 - 1)) as u32;
                ty.bits().saturating_sub(amt) <= bits
            }
            Inst::Copy { ty, src, .. } if ty.is_scalar_gpr() && ty != Ty::I128 => {
                self.is_known_zext_depth(src, bits, depth + 1)
            }
            // Scalar GPR `Trunc` / `Bitcast` lowers to a direct `Mov` (preserving all 64 bits untouched!),
            // so `(h >> 57) as u8` stays provably 7-bit zero-extended with zero `movzbl` in inner loops!
            Inst::Trunc { dst_ty, src_ty, src, .. }
                if dst_ty.is_scalar_gpr()
                    && src_ty.is_scalar_gpr()
                    && dst_ty != Ty::I128
                    && src_ty != Ty::I128 =>
            {
                self.is_known_zext_depth(src, bits, depth + 1)
            }
            Inst::Bitcast { dst_ty, src, .. }
                if dst_ty.is_scalar_gpr()
                    && dst_ty != Ty::I128
                    && src.is_valid()
                    && self.f.val_ty[src.index()].is_scalar_gpr()
                    && self.f.val_ty[src.index()] != Ty::I128 =>
            {
                self.is_known_zext_depth(src, bits, depth + 1)
            }
            Inst::ZExt { dst_ty, src_ty, .. } => dst_ty != Ty::I128 && src_ty.bits() <= bits,
            Inst::IntUn { ty, op: crate::ir::IntUnOp::Clz | crate::ir::IntUnOp::Popcnt, .. } if ty != Ty::I128 => {
                bits >= 7
            }
            Inst::VecFirstTrue { .. } => bits >= 5,
            Inst::IntOvf { dst_ovf, .. } => val == dst_ovf,
            Inst::AtomicCas { dst_ok, .. } => val == dst_ok,
            // Any 32-bit x86_64 write (`r32`) implicitly zero-extends bits 63..32!
            Inst::IntBin { ty: Ty::I32, .. }
            | Inst::IntBinImm { ty: Ty::I32, .. }
            | Inst::IntUn { ty: Ty::I32, .. }
            | Inst::MAdd { ty: Ty::I32, .. } => bits >= 32,
            Inst::Select { ty, tval, fval, .. } if ty.is_scalar_gpr() && ty != Ty::I128 => {
                (ty == Ty::I32 && bits >= 32)
                    || (self.is_known_zext_depth(tval, bits, depth + 1)
                        && self.is_known_zext_depth(fval, bits, depth + 1))
            }
            _ => false,
        }
    }

    /// Zero- or sign-extends narrow `I8`/`I16` values into a 32-bit register (no-op for `I32`/`I64`/`Ptr` or known-zext).
    fn clean_narrow(&mut self, out: &mut Vec<X64Inst>, val: Val, ty: Ty, signed: bool) -> X64Reg {
        let src = self.vreg(val);
        if !signed && matches!(ty, Ty::I8 | Ty::I16) && self.is_known_zext(val, ty.bits()) {
            return src;
        }
        match ty {
            Ty::I8 => {
                let tmp = self.mf.new_vreg(X64RegClass::Gpr);
                out.push(X64Inst::Extend { dst: tmp, dst_64: false, src_bits: 8, signed, src });
                tmp
            }
            Ty::I16 => {
                let tmp = self.mf.new_vreg(X64RegClass::Gpr);
                out.push(X64Inst::Extend { dst: tmp, dst_64: false, src_bits: 16, signed, src });
                tmp
            }
            _ => src,
        }
    }

    /// The register to pass `val` in. Functions of this program ignore what is above an `I8` or `I16`; C functions,
    /// which an import or a function pointer may be, count on zeros there.
    fn arg_reg(&mut self, out: &mut Vec<X64Inst>, target: &CallTarget, val: Val, ty: Ty) -> X64Reg {
        if matches!(target, CallTarget::Direct(_)) { self.vreg(val) } else { self.clean_narrow(out, val, ty, false) }
    }

    /// Materializes a 64-bit/32-bit constant into a GPR, hoisting loop-invariant >32-bit 64-bit constants to the
    /// function entry block (capped at 4 per function; `regalloc` still rematerializes them if pressure is high) and
    /// CSE-ing repeated immediates within the same basic block.
    fn mat_imm(&mut self, out: &mut Vec<X64Inst>, is64: bool, val: u64) -> X64Reg {
        let norm = if is64 { val } else { val & 0xFFFF_FFFF };
        if is64
            && fit_i32(norm, true).is_none()
            && self.cur_bi > 0
            && self.f.blocks[self.cur_bi].loop_depth >= 1
            && !self.f.blocks[self.cur_bi].is_cold
        {
            if let Some(&r) = self.entry_big_consts.get(&norm) {
                return r;
            }
            if self.entry_big_consts.len() < 6 {
                let r = self.mf.new_vreg(X64RegClass::Gpr);
                self.hoisted_consts.push(X64Inst::MovImm { dst: r, is64: true, val: norm });
                self.entry_big_consts.insert(norm, r);
                return r;
            }
        }
        if let Some(&r) = self.blk_consts.get(&(is64, norm)) {
            return r;
        }
        let tmp = self.mf.new_vreg(X64RegClass::Gpr);
        out.push(X64Inst::MovImm { dst: tmp, is64, val: norm });
        self.blk_consts.insert((is64, norm), tmp);
        tmp
    }

    /// True if `v` is provably a byte-uniform SIMD comparison mask (`0x00` or `0xFF` in every byte), so SSE4.1
    /// `pblendvb` (1 instruction) is bit-exact for `VecBsl(v, tval, fval)`!
    fn is_byte_uniform_vec_mask(&self, v: Val) -> bool {
        if !v.is_valid() {
            return false;
        }
        let Some((db, di)) = self.def_loc[v.index()] else {
            return false;
        };
        match self.f.blocks[db].insts[di] {
            Inst::VecBin { op: VecBinOp::CmEq | VecBinOp::CmGtS | VecBinOp::CmLtS | VecBinOp::CmGtU, .. } => true,
            Inst::VecUn { op: VecUnOp::Not, src, .. } => self.is_byte_uniform_vec_mask(src),
            _ => false,
        }
    }

    /// True if no memory-modifying or barrier instruction lies strictly between `load_ii` and `use_ii` in block `bi`.
    fn can_fold_load_at(&self, bi: usize, load_ii: usize, use_ii: usize) -> bool {
        if load_ii >= use_ii {
            return false;
        }
        for inst in &self.f.blocks[bi].insts[(load_ii + 1)..use_ii] {
            if matches!(
                inst,
                Inst::Store { .. }
                    | Inst::StoreIdx { .. }
                    | Inst::SlotStore { .. }
                    | Inst::SlotCopy { .. }
                    | Inst::MemCpy { .. }
                    | Inst::AtomicStore { .. }
                    | Inst::AtomicRmw { .. }
                    | Inst::AtomicCas { .. }
                    | Inst::Fence { .. }
                    | Inst::VecStore { .. }
                    | Inst::Call(_)
            ) {
                return false;
            }
        }
        true
    }

    /// Returns `Some(load_ii)` if `v` is a single-use intra-block `Load`/`LoadIdx`/`SlotLoad` of exact type `want_ty`
    /// (`I32`/`I64`/`Ptr`) safe to fold into an ALU/Cmp memory operand at `use_ii`.
    fn fusible_mem_load(&self, bi: usize, v: Val, want_ty: Ty, use_ii: usize) -> Option<usize> {
        if !matches!(want_ty, Ty::I32 | Ty::I64 | Ty::Ptr) {
            return None;
        }
        self.fusible_any_mem_load(bi, v, want_ty, use_ii)
    }

    /// Returns `Some(load_ii)` if `v` is a single-use intra-block `F32`/`F64` `Load`/`LoadIdx`/`SlotLoad`
    /// safe to fold into `FltBinMem` (`addsd/subsd/mulsd/divsd xmm, [mem]`) or `UComiMem` (`ucomisd xmm, [mem]`).
    fn fusible_flt_load(&self, bi: usize, v: Val, want_ty: Ty, use_ii: usize) -> Option<usize> {
        self.fusible_flt_load_n(bi, v, want_ty, use_ii, 1)
    }

    /// Generalized float load fusion check requiring `use_count[v] == expected_uses` (e.g. `2` for fused
    /// `Select(FCmp(Lt|Gt, a, b), a, b)` -> `FltMinMaxMem` where `b` is used solely by `FCmp` and `Select`).
    fn fusible_flt_load_n(&self, bi: usize, v: Val, want_ty: Ty, use_ii: usize, expected_uses: u32) -> Option<usize> {
        if !matches!(want_ty, Ty::F32 | Ty::F64) || !v.is_valid() {
            return None;
        }
        if self.use_cnt[v.index()] != expected_uses {
            return None;
        }
        let (db, li) = self.def_loc[v.index()]?;
        if db != bi || self.fused[bi][li] {
            return None;
        }
        if !self.can_fold_load_at(bi, li, use_ii) {
            return None;
        }
        match self.f.blocks[bi].insts[li] {
            Inst::Load { ty, .. } | Inst::SlotLoad { ty, .. } if ty == want_ty => Some(li),
            Inst::LoadIdx { ty, scale, .. } if ty == want_ty && scale <= 3 => Some(li),
            _ => None,
        }
    }

    /// Provable unsigned upper bound `max_val` on `(val & ty.mask_u64())` for zero-bounds-check jump tables.
    fn max_unsigned_bound(&self, mut val: Val, ty: Ty) -> u64 {
        let mask = ty.mask_u64();
        let mut bound = mask;
        for _ in 0..4 {
            if !val.is_valid() {
                break;
            }
            let Some((db, di)) = self.def_loc[val.index()] else { break };
            match self.f.blocks[db].insts[di] {
                Inst::Copy { src, .. } => {
                    val = src;
                }
                Inst::ZExt { src_ty, src, .. } => {
                    bound = bound.min(src_ty.mask_u64() & mask);
                    val = src;
                }
                Inst::IntBinImm { op: IntBinOp::And, imm, .. } => {
                    bound = bound.min((imm as u64) & mask);
                    break;
                }
                Inst::IntBin { op: IntBinOp::And, lhs, rhs, .. } => {
                    if let Some(c) = self.const_gpr_val(rhs, ty).or_else(|| self.const_gpr_val(lhs, ty)) {
                        bound = bound.min(c & mask);
                    }
                    break;
                }
                Inst::IntBinImm { ty: ity, op: IntBinOp::LShr, imm, .. } if ity.bits() <= 64 => {
                    let amt = (imm as u32) & (ity.bits().saturating_sub(1));
                    bound = bound.min((ity.mask_u64() >> amt) & mask);
                    break;
                }
                Inst::IntBinImm { op: IntBinOp::URem, imm, .. } => {
                    let d = (imm as u64) & mask;
                    if d > 0 {
                        bound = bound.min(d - 1);
                    }
                    break;
                }
                Inst::Const { val: c, .. } => {
                    bound = bound.min(c & mask);
                    break;
                }
                _ => break,
            }
        }
        bound
    }

    /// Returns `Some(load_ii)` if `v` is a single-use intra-block `Load`/`LoadIdx`/`SlotLoad` of ANY scalar integer
    /// type (`I8|I16|I32|I64|Ptr`) safe to fold into `CmpMemImm` / `TestMemImm` at `use_ii`.
    fn fusible_any_mem_load(&self, bi: usize, v: Val, want_ty: Ty, use_ii: usize) -> Option<usize> {
        if !want_ty.is_scalar_gpr() || want_ty == Ty::I128 {
            return None;
        }
        let li = self.single_use_in_block(v, bi)?;
        if !self.can_fold_load_at(bi, li, use_ii) {
            return None;
        }
        match self.f.blocks[bi].insts[li] {
            Inst::Load { ty, .. } | Inst::SlotLoad { ty, .. } if ty == want_ty => Some(li),
            Inst::LoadIdx { ty, scale, .. } if ty == want_ty && scale <= 3 => Some(li),
            _ => None,
        }
    }

    /// Returns the masked constant value if `v` is defined by an `Inst::Const` of a scalar GPR type.
    fn const_gpr_val(&self, v: Val, ty: Ty) -> Option<u64> {
        if !v.is_valid() || !ty.is_scalar_gpr() || ty == Ty::I128 {
            return None;
        }
        let (db, di) = self.def_loc[v.index()]?;
        match self.f.blocks[db].insts[di] {
            Inst::Const { ty: cty, val, .. } if cty.is_scalar_gpr() && cty != Ty::I128 => {
                Some(val & ty.mask_u64())
            }
            _ => None,
        }
    }

    /// Fits an immediate of scalar GPR type `ty` into the signed `i32` used by `CmpMemImm` / `StoreImm`.
    #[inline]
    fn fit_mem_imm(ty: Ty, val: u64) -> Option<i32> {
        let m = val & ty.mask_u64();
        match ty {
            Ty::I8 => Some(m as u8 as i8 as i32),
            Ty::I16 => Some(m as u16 as i16 as i32),
            Ty::I32 => Some(m as u32 as i32),
            Ty::I64 | Ty::Ptr => fit_i32(m, true),
            _ => None,
        }
    }

    /// Fits an immediate bitmask of scalar GPR type `ty` into the `i32` used by `TestMemImm`.
    #[inline]
    fn fit_test_mem_imm(ty: Ty, val: u64) -> Option<i32> {
        let m = val & ty.mask_u64();
        match ty {
            Ty::I8 => Some(m as u8 as i32),
            Ty::I16 => Some(m as u16 as i32),
            Ty::I32 => Some(m as u32 as i32),
            Ty::I64 | Ty::Ptr => fit_i32(m, true),
            _ => None,
        }
    }

    /// Returns `Some(load_ii)` if `v` is a single-use intra-block narrow `Load`/`LoadIdx`/`SlotLoad` (`I8|I16|I32`)
    /// safe to fold directly into `ZExt`/`SExt` as a single `movzx`/`movsx`/`movsxd r, [mem]`!
    fn fusible_ext_load(&self, bi: usize, v: Val, src_ty: Ty, use_ii: usize) -> Option<usize> {
        if !matches!(src_ty, Ty::I8 | Ty::I16 | Ty::I32) {
            return None;
        }
        let li = self.single_use_in_block(v, bi)?;
        if !self.can_fold_load_at(bi, li, use_ii) {
            return None;
        }
        match self.f.blocks[bi].insts[li] {
            Inst::Load { ty, .. } | Inst::SlotLoad { ty, .. } if ty == src_ty => Some(li),
            Inst::LoadIdx { ty, scale, .. } if ty == src_ty && scale <= 3 => Some(li),
            _ => None,
        }
    }

    /// Returns `Some(load_ii)` if `v` is a single-use intra-block `VecLoad` from a provably 16-byte-aligned
    /// local `StackSlot` (`StackAddr { slot, off }` with `slot.align >= 16` and `(s_off + off) % 16 == 0`),
    /// safe to fold directly into SSE2/SSE4.1 `VecBinMem` (zero unaligned `#GP` risk!).
    fn fusible_aligned16_vec_load(&self, bi: usize, v: Val, use_ii: usize) -> Option<usize> {
        let li = self.single_use_in_block(v, bi)?;
        if !self.can_fold_load_at(bi, li, use_ii) {
            return None;
        }
        let Inst::VecLoad { ptr, off, .. } = self.f.blocks[bi].insts[li] else {
            return None;
        };
        let (pb, pi) = self.def_loc[ptr.index()]?;
        let Inst::StackAddr { slot, off: s_off, .. } = self.f.blocks[pb].insts[pi] else {
            return None;
        };
        let si = slot.index();
        let slot_ok = self.f.slots.get(si).is_some_and(|s| !s.dead && s.align >= 16);
        let disp_ok = s_off.checked_add(off).is_some_and(|d| (d & 15) == 0);
        if slot_ok && disp_ok { Some(li) } else { None }
    }

    /// Resolves a fused `VecLoad` from a provably 16-byte-aligned `StackSlot` into `X64Mem::Slot`.
    fn resolve_fused_aligned16_vec_load(&self, bi: usize, v: Val) -> Option<X64Mem> {
        let (db, di) = self.def_loc[v.index()]?;
        if db != bi || !self.fused[bi][di] {
            return None;
        }
        let Inst::VecLoad { ptr, off, .. } = self.f.blocks[bi].insts[di] else {
            return None;
        };
        let (pb, pi) = self.def_loc[ptr.index()]?;
        let Inst::StackAddr { slot, off: s_off, .. } = self.f.blocks[pb].insts[pi] else {
            return None;
        };
        let disp = s_off.checked_add(off)?;
        Some(X64Mem::Slot { slot, disp })
    }

    /// Strength-reduces multiply by an immediate `masked` into 1-cycle `Lea` (`2/3/5/9`), 2-step `Lea`/`Shl`
    /// struct strides (`6/7/10/12/15/18/20/24/25/27/36/40/45/72/81`), `ImulImm`, or `Imul`.
    fn emit_mul_imm(&mut self, out: &mut Vec<X64Inst>, is64: bool, d: X64Reg, l: X64Reg, masked: u64) {
        if is64 && matches!(masked, 2 | 3 | 5 | 9) {
            out.push(X64Inst::Lea {
                dst: d,
                mem: X64Mem::Sib { base: l, idx: l, scale: (masked - 1) as u8, disp: 0 },
            });
        } else if is64 && masked == 7 {
            let t = self.mf.new_vreg(X64RegClass::Gpr);
            out.push(X64Inst::ShiftImm { dst: t, is64: true, op: X64ShiftOp::Shl, lhs: l, amt: 3 });
            out.push(X64Inst::Alu { dst: d, is64: true, op: X64AluOp::Sub, lhs: t, rhs: l });
        } else if is64
            && let Some((s1, shift)) = match masked {
                6 => Some((2u8, 1u8)),
                10 => Some((4, 1)),
                12 => Some((2, 2)),
                18 => Some((8, 1)),
                20 => Some((4, 2)),
                24 => Some((2, 3)),
                36 => Some((8, 2)),
                40 => Some((4, 3)),
                72 => Some((8, 3)),
                _ => None,
            }
        {
            let t = self.mf.new_vreg(X64RegClass::Gpr);
            out.push(X64Inst::Lea { dst: t, mem: X64Mem::Sib { base: l, idx: l, scale: s1, disp: 0 } });
            out.push(X64Inst::ShiftImm { dst: d, is64: true, op: X64ShiftOp::Shl, lhs: t, amt: shift });
        } else if is64
            && let Some((s1, s2)) = match masked {
                15 => Some((2u8, 4u8)),
                25 => Some((4, 4)),
                27 => Some((2, 8)),
                45 => Some((4, 8)),
                81 => Some((8, 8)),
                _ => None,
            }
        {
            let t = self.mf.new_vreg(X64RegClass::Gpr);
            out.push(X64Inst::Lea { dst: t, mem: X64Mem::Sib { base: l, idx: l, scale: s1, disp: 0 } });
            out.push(X64Inst::Lea { dst: d, mem: X64Mem::Sib { base: t, idx: t, scale: s2, disp: 0 } });
        } else if let Some(d32) = fit_i32(masked, is64) {
            out.push(X64Inst::ImulImm { dst: d, is64, src: l, imm: d32 });
        } else {
            let r = self.mat_imm(out, is64, masked);
            out.push(X64Inst::Imul { dst: d, is64, lhs: l, rhs: r });
        }
    }

    /// Resolves a fused `Load`/`LoadIdx`/`SlotLoad` instruction into its `X64Mem` operand.
    fn resolve_fused_load_mem(&self, bi: usize, v: Val) -> Option<X64Mem> {
        let (db, di) = self.def_loc[v.index()]?;
        if db != bi || !self.fused[bi][di] {
            return None;
        }
        match self.f.blocks[bi].insts[di] {
            Inst::Load { ptr, off, .. } => Some(self.resolve_mem_addr(bi, ptr, off)),
            Inst::LoadIdx { base, idx, scale, .. } if scale <= 3 => {
                Some(X64Mem::Sib { base: self.vreg(base), idx: self.vreg(idx), scale: 1u8 << scale, disp: 0 })
            }
            Inst::SlotLoad { slot, off, .. } => Some(X64Mem::Slot { slot, disp: off as i32 }),
            _ => None,
        }
    }

    /// True if `val` is directly tested against 0 by this block's conditional branch (`sub r, N; jne` macro-fusion!).
    fn is_block_zero_branch_lhs(&self, bi: usize, val: Val) -> bool {
        match self.f.blocks[bi].term {
            Terminator::BrICmpImm { op: ICmpOp::Eq | ICmpOp::Ne, ty, lhs, imm, .. } => {
                lhs == val && (imm & ty.mask_u64()) == 0
            }
            _ => false,
        }
    }

    /// Matches rotate idiom `(x << k) |/^/+ (x >> (W - k))` on single-use intra-block shifts (`I32`/`I64`).
    /// Returns `(lhs_idx, rhs_idx, x, rol_amt)`.
    /// Matches `(a << k) |/^/+ (b >> (W - k))` (`0 < k < W`):
    /// - When `a == b`: rotate idiom (`rol a, k` / BMI2 `rorx a, W-k`).
    /// - When `a != b`: 1-instruction baseline x86_64 funnel shift (`shld a, b, k`)!
    fn match_rotate_idiom(&self, bi: usize, ty: Ty, lhs: Val, rhs: Val) -> Option<(usize, usize, Val, Val, u8)> {
        if !matches!(ty, Ty::I32 | Ty::I64) {
            return None;
        }
        let li = self.single_use_in_block(lhs, bi)?;
        let ri = self.single_use_in_block(rhs, bi)?;
        if li == ri {
            return None;
        }
        let bits = ty.bits() as u64;
        let extract = |idx: usize| -> Option<(IntBinOp, Val, u64)> {
            match self.f.blocks[bi].insts[idx] {
                Inst::IntBinImm { ty: sty, op: op @ (IntBinOp::Shl | IntBinOp::LShr), lhs: x, imm, .. }
                    if sty == ty =>
                {
                    let a = imm & (bits - 1);
                    if a > 0 { Some((op, x, a)) } else { None }
                }
                _ => None,
            }
        };
        let (op1, x1, a1) = extract(li)?;
        let (op2, x2, a2) = extract(ri)?;
        if a1 + a2 != bits {
            return None;
        }
        match (op1, op2) {
            (IntBinOp::Shl, IntBinOp::LShr) => Some((li, ri, x1, x2, a1 as u8)),
            (IntBinOp::LShr, IntBinOp::Shl) => Some((li, ri, x2, x1, a2 as u8)),
            _ => None,
        }
    }

    /// Resolves an already-fused rotate/funnel-shift idiom into `(shl_val, shr_val, shl_amt)`.
    fn resolve_fused_rotate(&self, bi: usize, ty: Ty, lhs: Val, rhs: Val) -> Option<(Val, Val, u8)> {
        if !matches!(ty, Ty::I32 | Ty::I64) {
            return None;
        }
        let (lb, li) = self.def_loc[lhs.index()]?;
        let (rb, ri) = self.def_loc[rhs.index()]?;
        if lb != bi || rb != bi || li == ri || !self.fused[bi][li] || !self.fused[bi][ri] {
            return None;
        }
        let bits = ty.bits() as u64;
        let extract = |idx: usize| -> Option<(IntBinOp, Val, u64)> {
            match self.f.blocks[bi].insts[idx] {
                Inst::IntBinImm { ty: sty, op: op @ (IntBinOp::Shl | IntBinOp::LShr), lhs: x, imm, .. }
                    if sty == ty =>
                {
                    let a = imm & (bits - 1);
                    if a > 0 { Some((op, x, a)) } else { None }
                }
                _ => None,
            }
        };
        let (op1, x1, a1) = extract(li)?;
        let (op2, x2, a2) = extract(ri)?;
        if a1 + a2 != bits {
            return None;
        }
        match (op1, op2) {
            (IntBinOp::Shl, IntBinOp::LShr) => Some((x1, x2, a1 as u8)),
            (IntBinOp::LShr, IntBinOp::Shl) => Some((x2, x1, a2 as u8)),
            _ => None,
        }
    }

    /// Resolves a fused single-use 64-bit `Mul(x, 3|5|9)` / `PtrIdx` / `Add(a, b << 0..=3)` producer into an
    /// `X64Mem::Sib` with added `disp` (`lea dst, [base + idx*scale + disp]`).
    fn resolve_fused_lea_base(&self, bi: usize, v: Val, disp: i32) -> Option<X64Mem> {
        let (db, di) = self.def_loc[v.index()]?;
        if db != bi || !self.fused[bi][di] {
            return None;
        }
        match self.f.blocks[bi].insts[di] {
            Inst::IntBinImm { ty, op: IntBinOp::Shl, lhs: x, imm: 1, .. } if ty.is_64() => {
                Some(X64Mem::Sib { base: self.vreg(x), idx: self.vreg(x), scale: 1, disp })
            }
            Inst::IntBinImm { ty, op: IntBinOp::Mul, lhs: x, imm, .. } if ty.is_64() && matches!(imm, 3 | 5 | 9) => {
                Some(X64Mem::Sib { base: self.vreg(x), idx: self.vreg(x), scale: (imm - 1) as u8, disp })
            }
            Inst::PtrIdx { base, idx, scale, .. } if scale <= 3 => {
                Some(X64Mem::Sib { base: self.vreg(base), idx: self.vreg(idx), scale: 1u8 << scale, disp })
            }
            Inst::IntBin { ty, op: IntBinOp::Add, lhs: a, rhs: b, .. } if ty.is_64() => {
                if let Some((sb, si)) = self.def_loc[b.index()]
                    && sb == bi
                    && self.fused[bi][si]
                    && let Inst::IntBinImm { ty: sty, op: IntBinOp::Shl, lhs: idx, imm, .. } =
                        self.f.blocks[bi].insts[si]
                    && sty.is_64()
                    && (1..=3).contains(&imm)
                {
                    return Some(X64Mem::Sib {
                        base: self.vreg(a),
                        idx: self.vreg(idx),
                        scale: 1u8 << imm,
                        disp,
                    });
                }
                if let Some((sb, si)) = self.def_loc[a.index()]
                    && sb == bi
                    && self.fused[bi][si]
                    && let Inst::IntBinImm { ty: sty, op: IntBinOp::Shl, lhs: idx, imm, .. } =
                        self.f.blocks[bi].insts[si]
                    && sty.is_64()
                    && (1..=3).contains(&imm)
                {
                    return Some(X64Mem::Sib {
                        base: self.vreg(b),
                        idx: self.vreg(idx),
                        scale: 1u8 << imm,
                        disp,
                    });
                }
                Some(X64Mem::Sib { base: self.vreg(a), idx: self.vreg(b), scale: 1, disp })
            }
            _ => None,
        }
    }

    /// Marks fusible single-use address producers for `Load`/`Store`/`VecLoad`/`VecStore`:
    /// `PtrIdx(scale 0..=3)`, `StackAddr`, `AddImm(disp32)`, `SubImm(disp32)`, `Add(base, ShlImm(idx, 0..=3))`, `Add(base, idx)`.
    fn premark_mem_addr(&mut self, bi: usize, ptr: Val, off: i32) {
        let Some(di) = self.single_use_in_block(ptr, bi) else {
            return;
        };
        let inst = self.f.blocks[bi].insts[di].clone();
        match inst {
            Inst::PtrIdx { scale, .. } if scale <= 3 => {
                self.mark_fused(bi, di);
            }
            Inst::StackAddr { off: soff, .. } if soff.checked_add(off).is_some() => {
                self.mark_fused(bi, di);
            }
            // Linux x86_64 Local-Exec direct `%fs:[-tpoff]` folding (3 insns -> 1 frameless insn, 0 GPRs!).
            Inst::GlobalAddr { kind: GlobalKind::Tls(tlv), .. }
                if off == 0
                    && !self.target.macos
                    && !self.target.lib
                    && self.pin_info.pinned_reg_for_global(GlobalKind::Tls(tlv)).is_none() =>
            {
                self.mark_fused(bi, di);
            }
            Inst::IntBinImm { ty, op: IntBinOp::Add, imm, .. }
                if ty.is_64()
                    && let Some(d) = fit_i32(imm, true)
                    && off.checked_add(d).is_some() =>
            {
                self.mark_fused(bi, di);
            }
            Inst::IntBinImm { ty, op: IntBinOp::Sub, imm, .. }
                if ty.is_64()
                    && let Some(d) = fit_i32(imm, true)
                    && off.checked_sub(d).is_some() =>
            {
                self.mark_fused(bi, di);
            }
            Inst::IntBin { ty, op: IntBinOp::Add, lhs, rhs, .. } if ty.is_64() => {
                self.mark_fused(bi, di);
                if let Some(si) = self.single_use_in_block(rhs, bi)
                    && let Inst::IntBinImm { ty: sty, op: IntBinOp::Shl, imm, .. } = self.f.blocks[bi].insts[si]
                    && sty.is_64()
                    && imm <= 3
                {
                    self.mark_fused(bi, si);
                } else if let Some(si) = self.single_use_in_block(lhs, bi)
                    && let Inst::IntBinImm { ty: sty, op: IntBinOp::Shl, imm, .. } = self.f.blocks[bi].insts[si]
                    && sty.is_64()
                    && imm <= 3
                {
                    self.mark_fused(bi, si);
                }
            }
            _ => {}
        }
    }

    /// Resolves a fused single-use pointer chain into an `X64Mem` operand (`Slot`, `Sib`, or `BaseDisp`).
    fn resolve_mem_addr(&self, bi: usize, ptr: Val, off: i32) -> X64Mem {
        if let Some((db, di)) = self.def_loc[ptr.index()]
            && db == bi
            && self.fused[bi][di]
        {
            match self.f.blocks[bi].insts[di] {
                Inst::PtrIdx { base, idx, scale, .. } if scale <= 3 => {
                    return X64Mem::Sib { base: self.vreg(base), idx: self.vreg(idx), scale: 1u8 << scale, disp: off };
                }
                Inst::StackAddr { slot, off: soff, .. } => {
                    if let Some(disp) = soff.checked_add(off) {
                        return X64Mem::Slot { slot, disp };
                    }
                }
                Inst::GlobalAddr { kind: GlobalKind::Tls(tlv), .. }
                    if off == 0
                        && !self.target.macos
                        && !self.target.lib
                        && self.pin_info.pinned_reg_for_global(GlobalKind::Tls(tlv)).is_none() =>
                {
                    return X64Mem::TlsLocalExec { tlv };
                }
                Inst::IntBinImm { ty, op: IntBinOp::Add, lhs, imm, .. } if ty.is_64() => {
                    if let Some(d) = fit_i32(imm, true)
                        && let Some(disp) = off.checked_add(d)
                    {
                        return X64Mem::BaseDisp { base: self.vreg(lhs), disp };
                    }
                }
                Inst::IntBinImm { ty, op: IntBinOp::Sub, lhs, imm, .. } if ty.is_64() => {
                    if let Some(d) = fit_i32(imm, true)
                        && let Some(disp) = off.checked_sub(d)
                    {
                        return X64Mem::BaseDisp { base: self.vreg(lhs), disp };
                    }
                }
                Inst::IntBin { ty, op: IntBinOp::Add, lhs, rhs, .. } if ty.is_64() => {
                    if let Some((sb, si)) = self.def_loc[rhs.index()]
                        && sb == bi
                        && self.fused[bi][si]
                        && let Inst::IntBinImm { ty: sty, op: IntBinOp::Shl, lhs: idx, imm, .. } =
                            self.f.blocks[bi].insts[si]
                        && sty.is_64()
                        && imm <= 3
                    {
                        return X64Mem::Sib {
                            base: self.vreg(lhs),
                            idx: self.vreg(idx),
                            scale: 1u8 << imm,
                            disp: off,
                        };
                    }
                    if let Some((sb, si)) = self.def_loc[lhs.index()]
                        && sb == bi
                        && self.fused[bi][si]
                        && let Inst::IntBinImm { ty: sty, op: IntBinOp::Shl, lhs: idx, imm, .. } =
                            self.f.blocks[bi].insts[si]
                        && sty.is_64()
                        && imm <= 3
                    {
                        return X64Mem::Sib {
                            base: self.vreg(rhs),
                            idx: self.vreg(idx),
                            scale: 1u8 << imm,
                            disp: off,
                        };
                    }
                    return X64Mem::Sib { base: self.vreg(lhs), idx: self.vreg(rhs), scale: 1, disp: off };
                }
                _ => {}
            }
        }
        X64Mem::BaseDisp { base: self.vreg(ptr), disp: off }
    }

    fn premark_bit_test_lhs(&mut self, bi: usize, lhs: Val, ty: Ty, use_ii: usize) -> bool {
        if let Some(di) = self.single_use_in_block(lhs, bi) {
            match self.f.blocks[bi].insts[di] {
                Inst::IntBinImm { ty: ty2, op: IntBinOp::And, lhs: inner, imm, .. }
                    if ty2 == ty && ty.is_scalar_gpr() && ty != Ty::I128 =>
                {
                    let m = imm & ty.mask_u64();
                    let fits_u32_test = ty.is_64() && m <= u32::MAX as u64;
                    let fits_test = fit_i32(m, ty.is_64()).is_some() || fits_u32_test;
                    let fits_bt_imm = ty.is_64() && m.is_power_of_two();
                    if fits_test || fits_bt_imm {
                        self.mark_fused(bi, di);
                        if m == 1
                            && matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr)
                            && let Some(si) = self.single_use_in_block(inner, bi)
                        {
                            match self.f.blocks[bi].insts[si] {
                                Inst::IntBin { ty: sty, op: IntBinOp::LShr, .. }
                                | Inst::IntBinImm { ty: sty, op: IntBinOp::LShr, .. }
                                    if sty == ty =>
                                {
                                    self.mark_fused(bi, si);
                                    return true;
                                }
                                _ => {}
                            }
                        }
                        if fits_test
                            && (Self::fit_test_mem_imm(ty, imm).is_some() || fits_u32_test)
                            && let Some(li) = self.fusible_any_mem_load(bi, inner, ty, use_ii)
                        {
                            self.mark_fused(bi, li);
                            if let Inst::Load { ptr, off, .. } = self.f.blocks[bi].insts[li] {
                                self.premark_mem_addr(bi, ptr, off);
                            }
                        }
                        return true;
                    }
                }
                Inst::IntBinImm { ty: sty, op: IntBinOp::LShr | IntBinOp::AShr, imm, .. }
                    if sty == ty && matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) =>
                {
                    // Sign-bit shift comparison `((x >> (W-1)) ==/!= 0)` -> 1-insn `test x, x` + `jns`/`js`!
                    let max_sh = (ty.bits() - 1) as u64;
                    if (imm & max_sh) == max_sh {
                        self.mark_fused(bi, di);
                        return true;
                    }
                }
                Inst::IntBin { ty: ty2, op: IntBinOp::And, lhs: a, rhs: b, .. }
                    if ty2 == ty && matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) =>
                {
                    self.mark_fused(bi, di);
                    // Also fuse single-use `1 << k` into 1-instruction `bt x, k` (zero `rcx` clobber)!
                    for cand in [b, a] {
                        if let Some(si) = self.single_use_in_block(cand, bi)
                            && let Inst::IntBin { ty: sty, op: IntBinOp::Shl, lhs: one, .. } =
                                self.f.blocks[bi].insts[si]
                            && sty == ty
                            && self.const_gpr_val(one, ty) == Some(1)
                        {
                            self.mark_fused(bi, si);
                            break;
                        }
                    }
                    return true;
                }
                Inst::VecAnyTrue { .. } if self.target.has(super::X64Features::SSE41) => {
                    self.mark_fused(bi, di);
                    return true;
                }
                Inst::IntBin { ty: Ty::I64, op: IntBinOp::Or, lhs: a, rhs: b, .. }
                    if ty == Ty::I64 && self.target.has(super::X64Features::SSE41) =>
                {
                    // Collapse `Or(VecExtract(I64, v, 0), VecExtract(I64, v, 1)) ==/!= 0` (32B/16B SLP struct eq!)
                    // into 1 single SSE4.1 `ptest v, v` (eliminating 2× XMM->GPR crossings + `pshufd` + `or` + `test`!).
                    if let Some(ia) = self.single_use_in_block(a, bi)
                        && let Some(ib) = self.single_use_in_block(b, bi)
                        && ia != ib
                        && let Inst::VecExtract { elem: crate::ir::VecElem::I64, vec: va, lane: la, .. } =
                            self.f.blocks[bi].insts[ia]
                        && let Inst::VecExtract { elem: crate::ir::VecElem::I64, vec: vb, lane: lb, .. } =
                            self.f.blocks[bi].insts[ib]
                        && va == vb
                        && ((la == 0 && lb == 1) || (la == 1 && lb == 0))
                    {
                        self.mark_fused(bi, di);
                        self.mark_fused(bi, ia);
                        self.mark_fused(bi, ib);
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn premark_icmp_operands(&mut self, bi: usize, ty: Ty, op: ICmpOp, lhs: Val, rhs: Val, use_ii: usize) {
        if !ty.is_scalar_gpr() || ty == Ty::I128 {
            return;
        }
        if let Some(c) = self.const_gpr_val(rhs, ty)
            && ((c == 0 && matches!(op, ICmpOp::Eq | ICmpOp::Ne)) || fit_i32(c, ty.is_64()).is_some())
        {
            self.premark_icmp_imm_lhs(bi, ty, op, lhs, c, use_ii);
            return;
        }
        if let Some(c) = self.const_gpr_val(lhs, ty)
            && ((c == 0 && matches!(op, ICmpOp::Eq | ICmpOp::Ne)) || fit_i32(c, ty.is_64()).is_some())
        {
            let swapped = match op {
                ICmpOp::Eq => ICmpOp::Eq,
                ICmpOp::Ne => ICmpOp::Ne,
                ICmpOp::ULt => ICmpOp::UGt,
                ICmpOp::ULe => ICmpOp::UGe,
                ICmpOp::UGt => ICmpOp::ULt,
                ICmpOp::UGe => ICmpOp::ULe,
                ICmpOp::SLt => ICmpOp::SGt,
                ICmpOp::SLe => ICmpOp::SGe,
                ICmpOp::SGt => ICmpOp::SLt,
                ICmpOp::SGe => ICmpOp::SLe,
            };
            self.premark_icmp_imm_lhs(bi, ty, swapped, rhs, c, use_ii);
            return;
        }
        if matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr)
            && let Some(li) =
                self.fusible_mem_load(bi, rhs, ty, use_ii).or_else(|| self.fusible_mem_load(bi, lhs, ty, use_ii))
        {
            self.mark_fused(bi, li);
            if let Inst::Load { ptr, off, .. } = self.f.blocks[bi].insts[li] {
                self.premark_mem_addr(bi, ptr, off);
            }
        }
    }

    fn premark_icmp_imm_lhs(&mut self, bi: usize, ty: Ty, op: ICmpOp, lhs: Val, imm: u64, use_ii: usize) {
        if !ty.is_scalar_gpr() || ty == Ty::I128 {
            return;
        }
        let masked = imm & ty.mask_u64();
        if masked == 0
            && matches!(op, ICmpOp::Eq | ICmpOp::Ne)
            && self.premark_bit_test_lhs(bi, lhs, ty, use_ii)
        {
            return;
        }
        // GPR shortcut for `swar_movemask_u8x16(g_lo, g_hi) == 0 / != 0` when both halves are plain GPRs
        // (e.g. `bstr::utf8::validate::fast` 64-byte ASCII loop): `orq g_lo, g_hi; testq tmp, 0x8080..80`
        // skips `movq + pinsrq + pmovmskb + testl` (0 GPR<->XMM crossings!).
        if masked == 0
            && matches!(op, ICmpOp::Eq | ICmpOp::Ne)
            && let Some(mi) = self.single_use_in_block(lhs, bi)
            && let Inst::IntBin { ty: ity, op: IntBinOp::Or | IntBinOp::Add, lhs: a, rhs: b, .. } =
                self.f.blocks[bi].insts[mi]
            && ity == ty
            && let Some((Err(g_lo), Err(g_hi))) = self.match_swar_movemask_u8x16(ity, a, b)
            && !self.match_parallel_paired_tree(bi, g_lo, g_hi, 0, &mut Vec::new())
            && !self.match_lo64_vec_tree(bi, g_lo, 0, &mut Vec::new())
            && !self.match_lo64_vec_tree(bi, g_hi, 0, &mut Vec::new())
        {
            self.mark_fused(bi, mi);
            self.replace_pure_operands(bi, &[g_lo, g_hi], &[a, b]);
            return;
        }
        if Self::fit_mem_imm(ty, imm).is_some()
            && let Some(li) = self.fusible_any_mem_load(bi, lhs, ty, use_ii)
        {
            self.mark_fused(bi, li);
            if let Inst::Load { ptr, off, .. } = self.f.blocks[bi].insts[li] {
                self.premark_mem_addr(bi, ptr, off);
            }
            return;
        }
        // Peel single-use `ZExt`/`SExt` wrapping a narrow `Load`/`LoadIdx`/`SlotLoad` directly into 1-insn
        // `cmp byte/word/dword ptr [mem], imm` (zero `movzx`/`movsx`, e.g. `if *tag_ptr == 0`!).
        if let Some(zi) = self.single_use_in_block(lhs, bi) {
            match self.f.blocks[bi].insts[zi] {
                Inst::ZExt { src_ty, dst_ty, src, .. }
                    if dst_ty == ty
                        && matches!(src_ty, Ty::I8 | Ty::I16 | Ty::I32)
                        && matches!(
                            op,
                            ICmpOp::Eq | ICmpOp::Ne | ICmpOp::ULt | ICmpOp::ULe | ICmpOp::UGt | ICmpOp::UGe
                        )
                        && masked <= src_ty.mask_u64() =>
                {
                    if let Some(li) = self.fusible_any_mem_load(bi, src, src_ty, use_ii) {
                        self.mark_fused(bi, zi);
                        self.mark_fused(bi, li);
                        if let Inst::Load { ptr, off, .. } = self.f.blocks[bi].insts[li] {
                            self.premark_mem_addr(bi, ptr, off);
                        }
                    }
                }
                Inst::SExt { src_ty, dst_ty, src, .. }
                    if dst_ty == ty
                        && matches!(src_ty, Ty::I8 | Ty::I16 | Ty::I32)
                        && matches!(
                            op,
                            ICmpOp::Eq | ICmpOp::Ne | ICmpOp::SLt | ICmpOp::SLe | ICmpOp::SGt | ICmpOp::SGe
                        ) =>
                {
                    let sh = 64 - ty.bits();
                    let sext_imm = ((masked << sh) as i64) >> sh;
                    let fits = match src_ty {
                        Ty::I8 => (i8::MIN as i64..=i8::MAX as i64).contains(&sext_imm),
                        Ty::I16 => (i16::MIN as i64..=i16::MAX as i64).contains(&sext_imm),
                        Ty::I32 => (i32::MIN as i64..=i32::MAX as i64).contains(&sext_imm),
                        _ => false,
                    };
                    if fits && let Some(li) = self.fusible_any_mem_load(bi, src, src_ty, use_ii) {
                        self.mark_fused(bi, zi);
                        self.mark_fused(bi, li);
                        if let Inst::Load { ptr, off, .. } = self.f.blocks[bi].insts[li] {
                            self.premark_mem_addr(bi, ptr, off);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn premark_fusions(&mut self, bi: usize) {
        let blk = &self.f.blocks[bi];
        let term_ii = blk.insts.len();
        // 1. Terminator fusions (`BrIf(ICmp/ICmpImm/FCmp/AndImm/And)` and `BrICmpImm(CmpMemImm/TestMemImm/Test)`).
        match blk.term {
            Terminator::BrIf { cond, .. } => {
                if let Some(di) = self.single_use_in_block(cond, bi) {
                    match blk.insts[di] {
                        Inst::ICmp { ty, op, lhs, rhs, .. } if ty != Ty::I128 => {
                            self.mark_fused(bi, di);
                            self.premark_icmp_operands(bi, ty, op, lhs, rhs, term_ii);
                        }
                        Inst::ICmpImm { ty, op, lhs, imm, .. } if ty != Ty::I128 => {
                            self.mark_fused(bi, di);
                            self.premark_icmp_imm_lhs(bi, ty, op, lhs, imm, term_ii);
                        }
                        Inst::FCmp { ty, op, lhs, rhs, .. } if matches!(ty, Ty::F32 | Ty::F64) => {
                            self.mark_fused(bi, di);
                            let mem_cand = match op {
                                crate::ir::FCmpOp::Lt | crate::ir::FCmpOp::Le => lhs,
                                _ => rhs,
                            };
                            if let Some(li) = self.fusible_flt_load(bi, mem_cand, ty, term_ii) {
                                self.mark_fused(bi, li);
                                if let Inst::Load { ptr, off, .. } = self.f.blocks[bi].insts[li] {
                                    self.premark_mem_addr(bi, ptr, off);
                                }
                            }
                        }
                        Inst::IntBinImm { ty, op: IntBinOp::And | IntBinOp::LShr | IntBinOp::AShr, .. }
                        | Inst::IntBin { ty, op: IntBinOp::And | IntBinOp::Or, .. } => {
                            self.premark_bit_test_lhs(bi, cond, ty, term_ii);
                        }
                        Inst::VecAnyTrue { .. } if self.target.has(super::X64Features::SSE41) => {
                            self.mark_fused(bi, di);
                        }
                        _ => {}
                    }
                }
            }
            Terminator::BrICmp { ty, op, lhs, rhs, .. } if ty != Ty::I128 => {
                self.premark_icmp_operands(bi, ty, op, lhs, rhs, term_ii);
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, .. } if ty != Ty::I128 => {
                self.premark_icmp_imm_lhs(bi, ty, op, lhs, imm, term_ii);
            }
            _ => {}
        }

        // 2. Intra-block reverse scan for single-use DAG fusions.
        for ii in (0..blk.insts.len()).rev() {
            if self.fused[bi][ii] {
                continue;
            }
            match self.f.blocks[bi].insts[ii].clone() {
                // Rotate idiom `(x << k) |/^/+ (x >> (W - k))` -> 1-instruction `rol x, k`,
                // `Add(base, ShlImm(idx, 1..=3))` / `Add(a, AddImm(b, d))` -> 3-op `lea`,
                // else fold single-use intra-block `Load`/`LoadIdx`/`SlotLoad` into `AluMem`!
                Inst::IntBin { ty, op, lhs, rhs, .. }
                    if matches!(
                        op,
                        IntBinOp::Add | IntBinOp::Sub | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor | IntBinOp::Mul
                    ) =>
                {
                    // Wave 128/130: 16-byte SWAR `simd_bitmask` -> hardware SSE2 `pmovmskb` (with 16B paired & XMM bitwise trees!).
                    if matches!(op, IntBinOp::Or | IntBinOp::Add)
                        && let Some((s_lo, s_hi)) = self.match_swar_movemask_u8x16(ty, lhs, rhs)
                    {
                        let mut keep = Vec::new();
                        let paired_direct = matches!(
                            (s_lo, s_hi),
                            (Ok((v_lo, 0)), Ok((v_hi, 0)))
                                if self.paired_hi_to_lo[v_hi.index()] == Some(v_lo)
                        );
                        if paired_direct {
                            if let Ok((v_lo, 0)) = s_lo {
                                keep.push(v_lo);
                            }
                        } else if let (Err(g_lo), Err(g_hi)) = (s_lo, s_hi)
                            && {
                                let mut pairs = Vec::new();
                                if self.match_parallel_paired_tree(bi, g_lo, g_hi, 0, &mut pairs) {
                                    keep.extend(pairs.into_iter().map(|(l, _)| l));
                                    true
                                } else {
                                    false
                                }
                            }
                        {
                        } else {
                            for s in [s_lo, s_hi] {
                                match s {
                                    Ok((v, _)) => keep.push(v),
                                    Err(g) => {
                                        let mut leaves = Vec::new();
                                        if self.match_lo64_vec_tree(bi, g, 0, &mut leaves) {
                                            keep.extend(leaves);
                                        } else {
                                            keep.push(g);
                                        }
                                    }
                                }
                            }
                        }
                        self.replace_pure_operands(bi, &keep, &[lhs, rhs]);
                        let same_full_vec =
                            paired_direct || matches!((s_lo, s_hi), (Ok((a, 0)), Ok((b, 1))) if a == b);
                        if !same_full_vec {
                            if let Ok((v, 0)) = s_lo && self.rem_uses[v.index()] == 1 {
                                self.vec_lo64_only[v.index()] = true;
                            }
                            if let Ok((v, 0)) = s_hi && self.rem_uses[v.index()] == 1 {
                                self.vec_lo64_only[v.index()] = true;
                            }
                        }
                        continue;
                    }
                    // Wave 128: `glam` 2x32-bit `VecExtract` -> 1-instruction `VecExtract(I64)` (`movq`/`pextrq`).
                    if op == IntBinOp::Or
                        && let Some((vec, _)) = self.match_vec_unpack_u64(ty, lhs, rhs)
                    {
                        self.replace_pure_operands(bi, &[vec], &[lhs, rhs]);
                        continue;
                    }
                    if matches!(op, IntBinOp::Or | IntBinOp::Xor | IntBinOp::Add)
                        && let Some((li, ri, _, _, _)) = self.match_rotate_idiom(bi, ty, lhs, rhs)
                    {
                        self.mark_fused(bi, li);
                        self.mark_fused(bi, ri);
                        continue;
                    }
                    let mut fused_lea = false;
                    if op == IntBinOp::And
                        && matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr)
                        && self.target.has(super::X64Features::BMI1)
                    {
                        for cand in [lhs, rhs] {
                            if let Some(ni) = self.single_use_in_block(cand, bi)
                                && let Inst::IntUn { ty: nty, op: IntUnOp::Not, .. } = self.f.blocks[bi].insts[ni]
                                && nty == ty
                            {
                                self.mark_fused(bi, ni);
                                fused_lea = true;
                                break;
                            }
                        }
                    }
                    if op == IntBinOp::Add && ty.is_64() {
                        if let Some(si) = self.single_use_in_block(rhs, bi) {
                            match self.f.blocks[bi].insts[si] {
                                Inst::IntBinImm { ty: sty, op: IntBinOp::Shl, imm, .. }
                                    if sty.is_64() && (1..=3).contains(&imm) =>
                                {
                                    self.mark_fused(bi, si);
                                    fused_lea = true;
                                }
                                Inst::IntBinImm { ty: sty, op: IntBinOp::Add, imm, .. }
                                    if sty.is_64() && fit_i32(imm, true).is_some() =>
                                {
                                    self.mark_fused(bi, si);
                                    fused_lea = true;
                                }
                                Inst::IntBinImm { ty: sty, op: IntBinOp::Sub, imm, .. }
                                    if sty.is_64() && fit_i32(imm, true).and_then(i32::checked_neg).is_some() =>
                                {
                                    self.mark_fused(bi, si);
                                    fused_lea = true;
                                }
                                _ => {}
                            }
                        }
                        if !fused_lea
                            && let Some(si) = self.single_use_in_block(lhs, bi)
                        {
                            match self.f.blocks[bi].insts[si] {
                                Inst::IntBinImm { ty: sty, op: IntBinOp::Shl, imm, .. }
                                    if sty.is_64() && (1..=3).contains(&imm) =>
                                {
                                    self.mark_fused(bi, si);
                                    fused_lea = true;
                                }
                                Inst::IntBinImm { ty: sty, op: IntBinOp::Add, imm, .. }
                                    if sty.is_64() && fit_i32(imm, true).is_some() =>
                                {
                                    self.mark_fused(bi, si);
                                    fused_lea = true;
                                }
                                Inst::IntBinImm { ty: sty, op: IntBinOp::Sub, imm, .. }
                                    if sty.is_64() && fit_i32(imm, true).and_then(i32::checked_neg).is_some() =>
                                {
                                    self.mark_fused(bi, si);
                                    fused_lea = true;
                                }
                                _ => {}
                            }
                        }
                    }
                    if op == IntBinOp::Mul
                        && (self.const_gpr_val(rhs, ty).is_some() || self.const_gpr_val(lhs, ty).is_some())
                    {
                        fused_lea = true;
                    }
                    if !fused_lea && matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) {
                        let mem_li = self.fusible_mem_load(bi, rhs, ty, ii).or_else(|| {
                            if op != IntBinOp::Sub { self.fusible_mem_load(bi, lhs, ty, ii) } else { None }
                        });
                        if let Some(li) = mem_li {
                            self.mark_fused(bi, li);
                            if let Inst::Load { ptr, off, .. } = self.f.blocks[bi].insts[li] {
                                self.premark_mem_addr(bi, ptr, off);
                            }
                        }
                    }
                }
                // `AddImm`/`SubImm` on single-use 64-bit `Mul(x, 3|5|9)`, `PtrIdx`, or `Add(a, b << 0..=3)` ->
                // single 3-operand `lea dst, [base + idx*scale + disp]` (e.g. `3*n + 1` -> `lea r, [n + n*2 + 1]`)!
                Inst::IntBinImm { dst, ty, op: op @ (IntBinOp::Add | IntBinOp::Sub), lhs, imm }
                    if ty.is_64() && !self.is_block_zero_branch_lhs(bi, dst) =>
                {
                    let disp = fit_i32(imm & ty.mask_u64(), true)
                        .and_then(|d| if op == IntBinOp::Sub { d.checked_neg() } else { Some(d) });
                    if disp.is_some()
                        && let Some(li) = self.single_use_in_block(lhs, bi)
                    {
                        match self.f.blocks[bi].insts[li].clone() {
                            Inst::IntBinImm { ty: mty, op: IntBinOp::Shl, imm: 1, .. } if mty.is_64() => {
                                self.mark_fused(bi, li);
                            }
                            Inst::IntBinImm { ty: mty, op: IntBinOp::Mul, imm: mimm, .. }
                                if mty.is_64() && matches!(mimm, 3 | 5 | 9) =>
                            {
                                self.mark_fused(bi, li);
                            }
                            Inst::PtrIdx { scale, .. } if scale <= 3 => {
                                self.mark_fused(bi, li);
                            }
                            Inst::IntBin { ty: aty, op: IntBinOp::Add, lhs: a, rhs: b, .. } if aty.is_64() => {
                                self.mark_fused(bi, li);
                                if let Some(si) = self.single_use_in_block(b, bi)
                                    && let Inst::IntBinImm { ty: sty, op: IntBinOp::Shl, imm: simm, .. } =
                                        self.f.blocks[bi].insts[si]
                                    && sty.is_64()
                                    && (1..=3).contains(&simm)
                                {
                                    self.mark_fused(bi, si);
                                } else if let Some(si) = self.single_use_in_block(a, bi)
                                    && let Inst::IntBinImm { ty: sty, op: IntBinOp::Shl, imm: simm, .. } =
                                        self.f.blocks[bi].insts[si]
                                    && sty.is_64()
                                    && (1..=3).contains(&simm)
                                {
                                    self.mark_fused(bi, si);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                // Fold single-use `Load`/`LoadIdx`/`SlotLoad` into 3-op non-destructive `ImulMemImm` (`imul dst, [mem], imm32`)!
                Inst::IntBinImm { ty, op: IntBinOp::Mul, lhs, imm, .. }
                    if matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) =>
                {
                    let m = imm & ty.mask_u64();
                    if m != 0
                        && m != 1
                        && !m.is_power_of_two()
                        && fit_i32(m, ty.is_64()).is_some()
                        && let Some(li) = self.fusible_mem_load(bi, lhs, ty, ii)
                    {
                        self.mark_fused(bi, li);
                        if let Inst::Load { ptr, off, .. } = self.f.blocks[bi].insts[li] {
                            self.premark_mem_addr(bi, ptr, off);
                        }
                    }
                }
                Inst::ICmp { ty, op, lhs, rhs, .. } if ty != Ty::I128 => {
                    self.premark_icmp_operands(bi, ty, op, lhs, rhs, ii);
                }
                Inst::ICmpImm { ty, op, lhs, imm, .. } if ty != Ty::I128 => {
                    self.premark_icmp_imm_lhs(bi, ty, op, lhs, imm, ii);
                }
                // `Select(ICmp/ICmpImm/FCmp, tval, fval)` for scalar GPR OR float (`minsd/maxsd` / `CMov` / `CMovMem` / `adc`/`sbb`)!
                Inst::Select { ty, cond, tval, fval, .. }
                    if (ty.is_scalar_gpr() && ty != Ty::I128) || ty.is_float() =>
                {
                    let mut is_float_cond = false;
                    let mut fused_adc_sbb = false;
                    if let Some(ci) = self.single_use_in_block(cond, bi) {
                        match self.f.blocks[bi].insts[ci] {
                            Inst::FCmp { ty: fty, op, lhs, rhs, .. }
                                if ty.is_float()
                                    && fty == ty
                                    && matches!(op, crate::ir::FCmpOp::Lt | crate::ir::FCmpOp::Gt)
                                    && ((tval == lhs && fval == rhs) || (tval == rhs && fval == lhs)) =>
                            {
                                // 100% IEEE-754 exact `minss/minsd`/`maxss/maxsd` (incl. NaNs & ±0.0)!
                                // `minsd dst, src` = `(dst < src) ? dst : src` -> `rhs_op` is `fval`!
                                self.mark_fused(bi, ci);
                                is_float_cond = true;
                                if let Some(li) = self.fusible_flt_load_n(bi, fval, ty, ii, 2) {
                                    self.mark_fused(bi, li);
                                    if let Inst::Load { ptr, off, .. } = self.f.blocks[bi].insts[li] {
                                        self.premark_mem_addr(bi, ptr, off);
                                    }
                                }
                            }
                            Inst::ICmp { ty: cty, op, lhs, rhs, .. } if cty != Ty::I128 => {
                                self.mark_fused(bi, ci);
                                // Check CF-native `Select(ULt/UGt/UGe/ULe, x +/- 1, x)` -> 1-insn `adc/sbb x, 0`!
                                if matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) {
                                    let cf_inc_arm = match op {
                                        ICmpOp::ULt | ICmpOp::UGt => Some((tval, fval)),
                                        ICmpOp::UGe | ICmpOp::ULe => Some((fval, tval)),
                                        _ => None,
                                    };
                                    if let Some((inc_v, base_v)) = cf_inc_arm
                                        && let Some(ai) = self.single_use_in_block(inc_v, bi)
                                        && let Inst::IntBinImm {
                                            ty: ity,
                                            op: IntBinOp::Add | IntBinOp::Sub,
                                            lhs: x,
                                            imm: 1,
                                            ..
                                        } = self.f.blocks[bi].insts[ai]
                                        && ity == ty
                                        && x == base_v
                                    {
                                        self.mark_fused(bi, ai);
                                        fused_adc_sbb = true;
                                        let (eff_op, eff_l, eff_r) = match op {
                                            ICmpOp::UGt => (ICmpOp::ULt, rhs, lhs),
                                            ICmpOp::ULe => (ICmpOp::UGe, rhs, lhs),
                                            _ => (op, lhs, rhs),
                                        };
                                        self.premark_icmp_operands(bi, cty, eff_op, eff_l, eff_r, ii);
                                    }
                                }
                                if !fused_adc_sbb {
                                    self.premark_icmp_operands(bi, cty, op, lhs, rhs, ii);
                                }
                            }
                            Inst::ICmpImm { ty: cty, op, lhs, imm, .. } if cty != Ty::I128 => {
                                self.mark_fused(bi, ci);
                                if matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) {
                                    let cf_inc_arm = match op {
                                        ICmpOp::ULt => Some((tval, fval)),
                                        ICmpOp::UGe => Some((fval, tval)),
                                        _ => None,
                                    };
                                    if let Some((inc_v, base_v)) = cf_inc_arm
                                        && let Some(ai) = self.single_use_in_block(inc_v, bi)
                                        && let Inst::IntBinImm {
                                            ty: ity,
                                            op: IntBinOp::Add | IntBinOp::Sub,
                                            lhs: x,
                                            imm: 1,
                                            ..
                                        } = self.f.blocks[bi].insts[ai]
                                        && ity == ty
                                        && x == base_v
                                    {
                                        self.mark_fused(bi, ai);
                                        fused_adc_sbb = true;
                                    }
                                }
                                self.premark_icmp_imm_lhs(bi, cty, op, lhs, imm, ii);
                            }
                            Inst::FCmp { ty: fty, op, lhs, rhs, .. }
                                if matches!(fty, Ty::F32 | Ty::F64)
                                    && matches!(
                                        op,
                                        crate::ir::FCmpOp::Gt
                                            | crate::ir::FCmpOp::Ge
                                            | crate::ir::FCmpOp::Lt
                                            | crate::ir::FCmpOp::Le
                                    ) =>
                            {
                                self.mark_fused(bi, ci);
                                is_float_cond = true;
                                let mem_cand = match op {
                                    crate::ir::FCmpOp::Lt | crate::ir::FCmpOp::Le => lhs,
                                    _ => rhs,
                                };
                                if let Some(li) = self.fusible_flt_load(bi, mem_cand, fty, ii) {
                                    self.mark_fused(bi, li);
                                    if let Inst::Load { ptr, off, .. } = self.f.blocks[bi].insts[li] {
                                        self.premark_mem_addr(bi, ptr, off);
                                    }
                                }
                            }
                            Inst::VecAnyTrue { .. } if self.target.has(super::X64Features::SSE41) => {
                                self.mark_fused(bi, ci);
                            }
                            Inst::IntBin { ty: Ty::I64, op: IntBinOp::Or, lhs: a, rhs: b, .. }
                                if self.target.has(super::X64Features::SSE41) =>
                            {
                                if let Some(ia) = self.single_use_in_block(a, bi)
                                    && let Some(ib) = self.single_use_in_block(b, bi)
                                    && ia != ib
                                    && let Inst::VecExtract { elem: crate::ir::VecElem::I64, vec: va, lane: la, .. } =
                                        self.f.blocks[bi].insts[ia]
                                    && let Inst::VecExtract { elem: crate::ir::VecElem::I64, vec: vb, lane: lb, .. } =
                                        self.f.blocks[bi].insts[ib]
                                    && va == vb
                                    && ((la == 0 && lb == 1) || (la == 1 && lb == 0))
                                {
                                    self.mark_fused(bi, ci);
                                    self.mark_fused(bi, ia);
                                    self.mark_fused(bi, ib);
                                }
                            }
                            _ => {}
                        }
                    }
                    // Fold single-use unconditionally-executed intra-block `Load` into 1-insn `CMovMem`!
                    if !fused_adc_sbb
                        && matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr)
                        && (self.const_gpr_val(tval, ty).is_none() || self.const_gpr_val(fval, ty).is_none())
                    {
                        let fold_li = self.fusible_mem_load(bi, tval, ty, ii).or_else(|| {
                            if !is_float_cond { self.fusible_mem_load(bi, fval, ty, ii) } else { None }
                        });
                        if let Some(li) = fold_li {
                            self.mark_fused(bi, li);
                            if let Inst::Load { ptr, off, .. } = self.f.blocks[bi].insts[li] {
                                self.premark_mem_addr(bi, ptr, off);
                            }
                        }
                    }
                }
                // `VecBin`: SWAR 32-bit `rotr{1..31}`/`paddd`/`pslld`/`psrld` recovery, else 16B-aligned `StackSlot` `VecLoad` -> `VecBinMem`!
                Inst::VecBin { dst, elem, op, lhs, rhs } => {
                    if op == VecBinOp::Or
                        && let Some((src, _)) = self.match_swar_vec_rot_i32(lhs, rhs)
                    {
                        self.replace_pure_operands(bi, &[src], &[lhs, rhs]);
                        continue;
                    }
                    if op == VecBinOp::Xor
                        && let Some((a, b)) = self.match_swar_vec_add_i32(lhs, rhs)
                    {
                        self.replace_pure_operands(bi, &[a, b], &[lhs, rhs]);
                        continue;
                    }
                    if op == VecBinOp::And
                        && let Some((_, src)) = self.match_swar_vec_shift_i32(lhs, rhs)
                    {
                        self.replace_pure_operands(bi, &[src], &[lhs, rhs]);
                        continue;
                    }
                    if op == VecBinOp::And
                        && self.paired_vec[dst.index()].is_none()
                        && self.paired_hi_to_lo[dst.index()].is_none()
                        && let Some((ni, not_src, other)) = self.match_vec_and_not(bi, lhs, rhs)
                    {
                        self.mark_fused(bi, ni);
                        if self.vec_lo64_only[dst.index()] {
                            if not_src.is_valid() && self.rem_uses[not_src.index()] == 1 {
                                self.vec_lo64_only[not_src.index()] = true;
                            }
                            if other.is_valid() && self.rem_uses[other.index()] == 1 {
                                self.vec_lo64_only[other.index()] = true;
                            }
                        }
                        continue;
                    }
                    if self.vec_lo64_only[dst.index()] {
                        if lhs.is_valid() && self.rem_uses[lhs.index()] == 1 {
                            self.vec_lo64_only[lhs.index()] = true;
                        }
                        if rhs.is_valid() && self.rem_uses[rhs.index()] == 1 {
                            self.vec_lo64_only[rhs.index()] = true;
                        }
                    }
                    let comm = X64Inst::vec_bin_is_comm(op);
                    let fold_li = if super::regalloc::can_fold_vec_bin_mem(self.target.features, elem, op) {
                        self.fusible_aligned16_vec_load(bi, rhs, ii)
                            .or_else(|| if comm { self.fusible_aligned16_vec_load(bi, lhs, ii) } else { None })
                    } else if op == VecBinOp::CmLtS
                        && super::regalloc::can_fold_vec_bin_mem(self.target.features, elem, VecBinOp::CmGtS)
                    {
                        self.fusible_aligned16_vec_load(bi, lhs, ii)
                    } else {
                        None
                    };
                    if let Some(li) = fold_li {
                        self.mark_fused(bi, li);
                        if let Inst::VecLoad { ptr, off, .. } = self.f.blocks[bi].insts[li] {
                            self.premark_mem_addr(bi, ptr, off);
                        }
                    }
                }
                // `ZExt`/`SExt` of single-use narrow `Load`/`LoadIdx`/`SlotLoad` -> single `movzx`/`movsx r, [mem]`!
                Inst::ZExt { dst_ty, src_ty, src, .. }
                    if dst_ty != Ty::I128
                        && matches!(src_ty, Ty::I8 | Ty::I16 | Ty::I32)
                        && src_ty.bits() < dst_ty.bits() =>
                {
                    if let Some(li) = self.fusible_ext_load(bi, src, src_ty, ii) {
                        self.mark_fused(bi, li);
                        if let Inst::Load { ptr, off, .. } = self.f.blocks[bi].insts[li] {
                            self.premark_mem_addr(bi, ptr, off);
                        }
                    }
                }
                Inst::SExt { dst_ty, src_ty, src, .. }
                    if dst_ty.is_64() && matches!(src_ty, Ty::I8 | Ty::I16 | Ty::I32) =>
                {
                    if let Some(li) = self.fusible_ext_load(bi, src, src_ty, ii) {
                        self.mark_fused(bi, li);
                        if let Inst::Load { ptr, off, .. } = self.f.blocks[bi].insts[li] {
                            self.premark_mem_addr(bi, ptr, off);
                        }
                    }
                }
                Inst::FltBin { ty, op, lhs, rhs, .. } if matches!(ty, Ty::F32 | Ty::F64) => {
                    let comm = matches!(op, crate::ir::FltBinOp::FAdd | crate::ir::FltBinOp::FMul);
                    if let Some(li) = self
                        .fusible_flt_load(bi, rhs, ty, ii)
                        .or_else(|| if comm { self.fusible_flt_load(bi, lhs, ty, ii) } else { None })
                    {
                        self.mark_fused(bi, li);
                        if let Inst::Load { ptr, off, .. } = self.f.blocks[bi].insts[li] {
                            self.premark_mem_addr(bi, ptr, off);
                        }
                    }
                }
                Inst::MAdd { ty, lhs, rhs, .. } if matches!(ty, Ty::F32 | Ty::F64) => {
                    if let Some(li) =
                        self.fusible_flt_load(bi, rhs, ty, ii).or_else(|| self.fusible_flt_load(bi, lhs, ty, ii))
                    {
                        self.mark_fused(bi, li);
                        if let Inst::Load { ptr, off, .. } = self.f.blocks[bi].insts[li] {
                            self.premark_mem_addr(bi, ptr, off);
                        }
                    }
                }
                Inst::FCmp { ty, op, lhs, rhs, .. } if matches!(ty, Ty::F32 | Ty::F64) => {
                    let mem_cand = match op {
                        crate::ir::FCmpOp::Lt | crate::ir::FCmpOp::Le => lhs,
                        _ => rhs,
                    };
                    if let Some(li) = self.fusible_flt_load(bi, mem_cand, ty, ii) {
                        self.mark_fused(bi, li);
                        if let Inst::Load { ptr, off, .. } = self.f.blocks[bi].insts[li] {
                            self.premark_mem_addr(bi, ptr, off);
                        }
                    }
                }
                // `Load` / `Store` / `VecLoad` / `VecStore` address fusion into SIB / Slot / BaseDisp!
                Inst::IntUn { ty, op: IntUnOp::Clz, src, .. } => {
                    if let Some(inner) = self.match_clz_rbit(ty, src) {
                        self.replace_pure_operands(bi, &[inner], &[src]);
                    }
                }
                Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::LShr, lhs, imm } if (imm & 63) == 56 => {
                    if let Some(w) = self.match_swar_movemask_u8x8(dst) {
                        let s = self.strip_sign_byte_source(w);
                        let keep = match s { Ok((v, _)) => v, Err(g) => g };
                        self.replace_pure_operands(bi, &[keep], &[lhs]);
                    }
                }
                Inst::Bitcast { dst_ty, src, .. } if matches!(dst_ty, Ty::F32 | Ty::F64) => {
                    if let Some((_, fsrc)) = self.match_bitcast_flt_abs(dst_ty, src) {
                        self.replace_pure_operands(bi, &[fsrc], &[src]);
                    } else if dst_ty == Ty::F32
                        && let Some(res) = self.match_bitcast_f32_bypass(src)
                    {
                        let rep = match res {
                            Ok(fsrc) => fsrc,
                            Err(gsrc) => gsrc,
                        };
                        self.replace_pure_operands(bi, &[rep], &[src]);
                    }
                }
                Inst::VecInsert { elem, vec, lane, val, .. } => {
                    if self.vec_lane_already_holds(vec, elem, lane, val) {
                        self.consume_pure(val);
                    } else if let Some((ptr, off0, fused_idxs)) =
                        self.match_vec_pack_4x32_load(bi, ii, elem, vec, lane, val, false)
                    {
                        for fi in fused_idxs {
                            self.mark_fused(bi, fi);
                        }
                        self.premark_mem_addr(bi, ptr, off0);
                    } else if let Some((w0, w1)) = self.match_vec_pack_from_u64_pair(elem, vec, lane, val) {
                        self.replace_pure_operands(bi, &[w0, w1], &[vec, val]);
                    } else if elem == crate::ir::VecElem::I64 && lane == 1 {
                        // `pinsrq $1` unconditionally overwrites bits 64..127, so a single-use `VecSplat(I64)`
                        // only needs `movq`/`movsd` (skipping the dead `punpcklqdq` splat)!
                        let mut cur = vec;
                        while cur.is_valid() && self.rem_uses[cur.index()] == 1 {
                            if self.paired_vec[cur.index()].is_none() {
                                self.vec_lo64_only[cur.index()] = true;
                            }
                            if let Some((db, di)) = self.def_loc[cur.index()]
                                && let Inst::Copy { src, .. } = self.f.blocks[db].insts[di]
                            {
                                cur = src;
                            } else {
                                break;
                            }
                        }
                    }
                }
                Inst::VecExtract { elem: crate::ir::VecElem::I64, vec, lane: 0, .. } => {
                    if vec.is_valid() && self.rem_uses[vec.index()] == 1 {
                        self.vec_lo64_only[vec.index()] = true;
                    }
                }
                Inst::VecSplat { dst, elem, src } => {
                    if elem == crate::ir::VecElem::I64
                        && let Some(PairedVec::Load16 { ptr, off, .. }) = self.paired_vec[dst.index()]
                    {
                        self.premark_mem_addr(bi, ptr, off);
                    } else if let Some((vec, lane)) = self.match_splat_from_vec_extract(elem, src) {
                        self.replace_pure_operands(bi, &[vec], &[src]);
                        if matches!(elem, crate::ir::VecElem::I32 | crate::ir::VecElem::F32) || lane == 1 {
                            self.vec_lo64_only[vec.index()] = false;
                        }
                    } else if elem == crate::ir::VecElem::I64
                        && self.vec_lo64_only[dst.index()]
                        && self.rem_uses[src.index()] == 1
                        && let Some(li) = self.fusible_any_mem_load(bi, src, Ty::I64, ii)
                    {
                        self.mark_fused(bi, li);
                        if let Inst::Load { ptr, off, .. } = self.f.blocks[bi].insts[li] {
                            self.premark_mem_addr(bi, ptr, off);
                        }
                    } else if matches!(elem, crate::ir::VecElem::I32 | crate::ir::VecElem::F32)
                        && let Some((li, ldst, ptr, eff_off)) = self.match_splat32_from_load64(bi, ii, src)
                    {
                        self.replace_pure_operands(bi, &[ptr], &[src]);
                        self.premark_mem_addr(bi, ptr, eff_off);
                        if !self.fused[bi][li] && self.rem_uses[ldst.index()] == 0 {
                            self.mark_fused(bi, li);
                        }
                    }
                }
                Inst::VecTbl { idx, .. } => {
                    if let Some(inner) = self.match_vec_tbl_strip_0x8f_mask(idx) {
                        self.replace_pure_operands(bi, &[inner], &[idx]);
                    }
                }
                Inst::Load { ty, ptr, off, .. } if ty != Ty::I128 => {
                    self.premark_mem_addr(bi, ptr, off);
                }
                Inst::Store { ty, ptr, off, .. } if ty != Ty::I128 => {
                    self.premark_mem_addr(bi, ptr, off);
                }
                Inst::VecLoad { ptr, off, .. }
                | Inst::VecStore { ptr, off, .. }
                | Inst::Prefetch { ptr, off, .. } => {
                    self.premark_mem_addr(bi, ptr, off);
                }
                _ => {}
            }
        }
    }

    fn select_block(&mut self, bi: usize) -> Option<()> {
        self.cur_bi = bi;
        self.blk_consts.clear();
        let n_insts = self.f.blocks[bi].insts.len();
        let mut out = std::mem::take(&mut self.mf.blocks[bi].insts);

        // Defense-in-depth: in non-entry blocks (landing pads), always materialize `Inst::Param` (live-in unwind
        // exception pointer `RAX`) FIRST before any other instruction can allocate or clobber `RAX`.
        if bi != 0 {
            for ii in 0..n_insts {
                if !self.fused[bi][ii] && matches!(self.f.blocks[bi].insts[ii], Inst::Param { .. }) {
                    let inst = self.f.blocks[bi].insts[ii].clone();
                    self.select_inst(bi, ii, inst, &mut out)?;
                }
            }
        }

        for ii in 0..n_insts {
            if self.fused[bi][ii] || (bi != 0 && matches!(self.f.blocks[bi].insts[ii], Inst::Param { .. })) {
                continue;
            }
            let inst = self.f.blocks[bi].insts[ii].clone();
            self.select_inst(bi, ii, inst, &mut out)?;
        }

        let term = self.f.blocks[bi].term.clone();
        self.select_term(bi, term, &mut out)?;
        self.mf.blocks[bi].insts = out;
        Some(())
    }

    fn emit_icmp_flags(&mut self, out: &mut Vec<X64Inst>, ty: Ty, op: ICmpOp, lhs: Val, rhs: Val) -> X64Cc {
        let bi = self.cur_bi;
        // Fold constant RHS (or LHS with swapped op) straight into `CmpImm` / `Test` (zero `MovImm`!).
        let const_of = |v: Val| -> Option<u64> {
            let (db, di) = self.def_loc[v.index()]?;
            match self.f.blocks[db].insts[di] {
                Inst::Const { ty: cty, val, .. } if cty.is_scalar_gpr() && cty != Ty::I128 => {
                    Some(val & ty.mask_u64())
                }
                _ => None,
            }
        };
        if let Some(c) = const_of(rhs)
            && ((c == 0 && matches!(op, ICmpOp::Eq | ICmpOp::Ne)) || fit_i32(c, ty.is_64()).is_some())
        {
            return self.emit_icmp_imm_flags(bi, out, ty, op, lhs, c);
        }
        if let Some(c) = const_of(lhs)
            && ((c == 0 && matches!(op, ICmpOp::Eq | ICmpOp::Ne)) || fit_i32(c, ty.is_64()).is_some())
        {
            let swapped = match op {
                ICmpOp::Eq => ICmpOp::Eq,
                ICmpOp::Ne => ICmpOp::Ne,
                ICmpOp::ULt => ICmpOp::UGt,
                ICmpOp::ULe => ICmpOp::UGe,
                ICmpOp::UGt => ICmpOp::ULt,
                ICmpOp::UGe => ICmpOp::ULe,
                ICmpOp::SLt => ICmpOp::SGt,
                ICmpOp::SLe => ICmpOp::SGe,
                ICmpOp::SGt => ICmpOp::SLt,
                ICmpOp::SGe => ICmpOp::SLe,
            };
            return self.emit_icmp_imm_flags(bi, out, ty, swapped, rhs, c);
        }
        if matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) {
            let is64 = ty.is_64();
            if let Some(mem) = self.resolve_fused_load_mem(bi, rhs) {
                out.push(X64Inst::CmpMem { is64, lhs: self.vreg(lhs), mem });
                return X64Cc::from_icmp(op);
            }
            if let Some(mem) = self.resolve_fused_load_mem(bi, lhs) {
                let swapped = match op {
                    ICmpOp::Eq => ICmpOp::Eq,
                    ICmpOp::Ne => ICmpOp::Ne,
                    ICmpOp::ULt => ICmpOp::UGt,
                    ICmpOp::ULe => ICmpOp::UGe,
                    ICmpOp::UGt => ICmpOp::ULt,
                    ICmpOp::UGe => ICmpOp::ULe,
                    ICmpOp::SLt => ICmpOp::SGt,
                    ICmpOp::SLe => ICmpOp::SGe,
                    ICmpOp::SGt => ICmpOp::SLt,
                    ICmpOp::SGe => ICmpOp::SLe,
                };
                out.push(X64Inst::CmpMem { is64, lhs: self.vreg(rhs), mem });
                return X64Cc::from_icmp(swapped);
            }
        }
        let signed = matches!(op, ICmpOp::SLt | ICmpOp::SLe | ICmpOp::SGt | ICmpOp::SGe);
        let is64 = ty.is_64();
        let l = self.clean_narrow(out, lhs, ty, signed);
        let r = self.clean_narrow(out, rhs, ty, signed);
        out.push(X64Inst::Cmp { is64, lhs: l, rhs: r });
        X64Cc::from_icmp(op)
    }

    fn emit_icmp_imm_flags(
        &mut self,
        bi: usize,
        out: &mut Vec<X64Inst>,
        ty: Ty,
        op: ICmpOp,
        lhs: Val,
        imm: u64,
    ) -> X64Cc {
        let masked = imm & ty.mask_u64();
        if let Some(mem) = self.resolve_fused_load_mem(bi, lhs) {
            let size = X64MemSize::from_ty(ty);
            if let Some(imm) = Self::fit_mem_imm(ty, masked) {
                out.push(X64Inst::CmpMemImm { size, mem, imm });
                return X64Cc::from_icmp(op);
            }
            out.push(X64Inst::Load { dst: self.vreg(lhs), size, mem });
        }
        if let Some((zb, zi)) = self.def_loc[lhs.index()]
            && zb == bi
            && self.fused[bi][zi]
        {
            match self.f.blocks[bi].insts[zi] {
                Inst::ZExt { src_ty, dst_ty, src, .. }
                    if dst_ty == ty
                        && matches!(src_ty, Ty::I8 | Ty::I16 | Ty::I32)
                        && let Some(mem) = self.resolve_fused_load_mem(bi, src)
                        && let Some(imm_i32) = Self::fit_mem_imm(src_ty, masked) =>
                {
                    out.push(X64Inst::CmpMemImm { size: X64MemSize::from_ty(src_ty), mem, imm: imm_i32 });
                    return X64Cc::from_icmp(op);
                }
                Inst::SExt { src_ty, dst_ty, src, .. }
                    if dst_ty == ty
                        && matches!(src_ty, Ty::I8 | Ty::I16 | Ty::I32)
                        && let Some(mem) = self.resolve_fused_load_mem(bi, src) =>
                {
                    let sh = 64 - ty.bits();
                    let sext_imm = ((masked << sh) as i64) >> sh;
                    out.push(X64Inst::CmpMemImm {
                        size: X64MemSize::from_ty(src_ty),
                        mem,
                        imm: sext_imm as i32,
                    });
                    return X64Cc::from_icmp(op);
                }
                _ => {}
            }
        }
        if masked == 0 && matches!(op, ICmpOp::Eq | ICmpOp::Ne) {
            if let Some((db, di)) = self.def_loc[lhs.index()]
                && db == bi
                && self.fused[bi][di]
            {
                match self.f.blocks[bi].insts[di] {
                    Inst::IntBinImm { ty: ty2, op: IntBinOp::And, lhs: inner, imm: mask_imm, .. } if ty2 == ty => {
                        let is64 = ty.is_64();
                        let m = mask_imm & ty.mask_u64();
                        if m == 1
                            && matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr)
                            && let Some((sb, si)) = self.def_loc[inner.index()]
                            && sb == bi
                            && self.fused[bi][si]
                        {
                            match self.f.blocks[bi].insts[si] {
                                Inst::IntBin { ty: sty, op: IntBinOp::LShr, lhs: base, rhs: bit, .. }
                                    if sty == ty =>
                                {
                                    out.push(X64Inst::Bt { is64, lhs: self.vreg(base), bit: self.vreg(bit) });
                                    return if op == ICmpOp::Eq { X64Cc::Ae } else { X64Cc::B };
                                }
                                Inst::IntBinImm { ty: sty, op: IntBinOp::LShr, lhs: base, imm: k, .. }
                                    if sty == ty =>
                                {
                                    let bit = (k & if is64 { 63 } else { 31 }) as u8;
                                    if bit < 8 {
                                        out.push(X64Inst::TestImm {
                                            is64: false,
                                            lhs: self.vreg(base),
                                            imm: 1i32 << bit,
                                        });
                                        return X64Cc::from_icmp(op);
                                    }
                                    out.push(X64Inst::BtImm { is64: bit >= 32, lhs: self.vreg(base), bit });
                                    return if op == ICmpOp::Eq { X64Cc::Ae } else { X64Cc::B };
                                }
                                _ => {}
                            }
                        }
                        if let Some(mem) = self.resolve_fused_load_mem(bi, inner) {
                            if let Some(m32) = Self::fit_test_mem_imm(ty, mask_imm) {
                                out.push(X64Inst::TestMemImm { size: X64MemSize::from_ty(ty), mem, imm: m32 });
                                return X64Cc::from_icmp(op);
                            }
                            if is64 && m <= u32::MAX as u64 {
                                out.push(X64Inst::TestMemImm {
                                    size: X64MemSize::U32,
                                    mem,
                                    imm: m as u32 as i32,
                                });
                                return X64Cc::from_icmp(op);
                            }
                        }
                        let l = self.clean_narrow(out, inner, ty, false);
                        if let Some(i32_m) = fit_i32(m, is64) {
                            out.push(X64Inst::TestImm { is64, lhs: l, imm: i32_m });
                            return X64Cc::from_icmp(op);
                        }
                        if is64 && m <= u32::MAX as u64 {
                            out.push(X64Inst::TestImm { is64: false, lhs: l, imm: m as u32 as i32 });
                            return X64Cc::from_icmp(op);
                        }
                        if is64 && m.is_power_of_two() {
                            out.push(X64Inst::BtImm { is64: true, lhs: l, bit: m.trailing_zeros() as u8 });
                            return if op == ICmpOp::Eq { X64Cc::Ae } else { X64Cc::B };
                        }
                    }
                    Inst::IntBinImm { ty: sty, op: IntBinOp::LShr | IntBinOp::AShr, lhs: base, imm: k, .. }
                        if sty == ty && matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) =>
                    {
                        let max_sh = (ty.bits() - 1) as u64;
                        if (k & max_sh) == max_sh {
                            let b = self.vreg(base);
                            out.push(X64Inst::Test { is64: ty.is_64(), lhs: b, rhs: b });
                            return if op == ICmpOp::Eq { X64Cc::Ns } else { X64Cc::S };
                        }
                    }
                    Inst::IntBin { ty: ty2, op: IntBinOp::Or | IntBinOp::Add, lhs: a, rhs: b, .. }
                        if ty2 == ty
                            && let Some((Err(g_lo), Err(g_hi))) = self.match_swar_movemask_u8x16(ty2, a, b) =>
                    {
                        let tmp = self.mf.new_vreg(X64RegClass::Gpr);
                        out.push(X64Inst::Alu {
                            dst: tmp,
                            is64: true,
                            op: X64AluOp::Or,
                            lhs: self.vreg(g_lo),
                            rhs: self.vreg(g_hi),
                        });
                        let mask = self.mat_imm(out, true, 0x8080_8080_8080_8080);
                        out.push(X64Inst::Test { is64: true, lhs: tmp, rhs: mask });
                        return X64Cc::from_icmp(op);
                    }
                    Inst::IntBin { ty: ty2, op: IntBinOp::And, lhs: a, rhs: b, .. } if ty2 == ty => {
                        let is64 = ty.is_64();
                        for (base, mask_v) in [(a, b), (b, a)] {
                            if let Some((sb, si)) = self.def_loc[mask_v.index()]
                                && sb == bi
                                && self.fused[bi][si]
                                && let Inst::IntBin { ty: sty, op: IntBinOp::Shl, lhs: one, rhs: bit, .. } =
                                    self.f.blocks[bi].insts[si]
                                && sty == ty
                                && self.const_gpr_val(one, ty) == Some(1)
                            {
                                out.push(X64Inst::Bt { is64, lhs: self.vreg(base), bit: self.vreg(bit) });
                                return if op == ICmpOp::Eq { X64Cc::Ae } else { X64Cc::B };
                            }
                        }
                        out.push(X64Inst::Test { is64, lhs: self.vreg(a), rhs: self.vreg(b) });
                        return X64Cc::from_icmp(op);
                    }
                    Inst::VecAnyTrue { vec, .. } if self.target.has(super::X64Features::SSE41) => {
                        out.push(X64Inst::PTest { vec: self.vreg(vec) });
                        return X64Cc::from_icmp(op);
                    }
                    Inst::IntBin { ty: Ty::I64, op: IntBinOp::Or, lhs: a, .. }
                        if self.target.has(super::X64Features::SSE41) =>
                    {
                        if let Some((eb, ei)) = self.def_loc[a.index()]
                            && eb == bi
                            && self.fused[bi][ei]
                            && let Inst::VecExtract { vec, .. } = self.f.blocks[bi].insts[ei]
                        {
                            out.push(X64Inst::PTest { vec: self.vreg(vec) });
                            return X64Cc::from_icmp(op);
                        }
                    }
                    _ => {}
                }
            }
            let is64 = ty.is_64();
            let l = self.clean_narrow(out, lhs, ty, false);
            out.push(X64Inst::Test { is64, lhs: l, rhs: l });
            return X64Cc::from_icmp(op);
        }

        let signed = matches!(op, ICmpOp::SLt | ICmpOp::SLe | ICmpOp::SGt | ICmpOp::SGe);
        let is64 = ty.is_64();
        let l = self.clean_narrow(out, lhs, ty, signed);
        let eff_imm = if signed && matches!(ty, Ty::I8 | Ty::I16) {
            let sh = 64 - ty.bits();
            (((masked << sh) as i64) >> sh) as u64
        } else {
            masked
        };
        if let Some(i32_v) = fit_i32(eff_imm, is64) {
            out.push(X64Inst::CmpImm { is64, lhs: l, imm: i32_v });
        } else {
            let r = self.mat_imm(out, is64, eff_imm);
            out.push(X64Inst::Cmp { is64, lhs: l, rhs: r });
        }
        X64Cc::from_icmp(op)
    }

    fn select_inst(&mut self, bi: usize, ii: usize, inst: Inst, out: &mut Vec<X64Inst>) -> Option<()> {
        match inst {
            Inst::Param { dst, ty, reg } => {
                // Entry block params are already materialized via `f.params` `ParCopy`;
                // non-entry `Inst::Param` appears at landing pad entries (`OP_RETVAL` exception ptr in `RAX`!).
                if bi != 0 {
                    if reg == AbiReg::Gpr(0) && ty.is_scalar_gpr() && ty != Ty::I128 {
                        let d = self.vreg(dst);
                        self.mf.set_hint(d, RAX);
                        out.push(X64Inst::Mov { dst: d, src: X64Reg::phys(RAX), class: X64RegClass::Gpr });
                    } else {
                        return None;
                    }
                }
            }
            Inst::Const { dst, ty, val } => match ty {
                Ty::F32 => {
                    let tmp = self.mat_imm(out, false, val & 0xFFFF_FFFF);
                    out.push(X64Inst::MovGprXmm { dst: self.vreg(dst), src: tmp, is64: false, to_xmm: true });
                }
                Ty::F64 => {
                    let tmp = self.mat_imm(out, true, val);
                    out.push(X64Inst::MovGprXmm { dst: self.vreg(dst), src: tmp, is64: true, to_xmm: true });
                }
                Ty::I128 => {
                    out.push(X64Inst::MovImm { dst: self.vreg(dst), is64: true, val });
                    out.push(X64Inst::MovImm { dst: self.vhi(dst), is64: true, val: 0 });
                }
                Ty::V128 => return None,
                _ => {
                    let is64 = ty.is_64();
                    let masked = val & ty.mask_u64();
                    let d = self.vreg(dst);
                    out.push(X64Inst::MovImm { dst: d, is64, val: masked });
                    self.blk_consts.entry((is64, masked)).or_insert(d);
                }
            },
            Inst::Const128 { dst, lo, hi } => {
                if self.f.val_ty[dst.index()] != Ty::I128 {
                    return None;
                }
                out.push(X64Inst::MovImm { dst: self.vreg(dst), is64: true, val: lo });
                out.push(X64Inst::MovImm { dst: self.vhi(dst), is64: true, val: hi });
            }
            Inst::Copy { dst, ty, src } => {
                if ty == Ty::I128 {
                    out.push(X64Inst::Mov { dst: self.vreg(dst), src: self.vreg(src), class: X64RegClass::Gpr });
                    out.push(X64Inst::Mov { dst: self.vhi(dst), src: self.vhi(src), class: X64RegClass::Gpr });
                } else {
                    let class = if matches!(ty, Ty::F32 | Ty::F64 | Ty::V128) {
                        X64RegClass::Xmm
                    } else {
                        X64RegClass::Gpr
                    };
                    out.push(X64Inst::Mov { dst: self.vreg(dst), src: self.vreg(src), class });
                }
            }
            Inst::StackAddr { dst, slot, off } => {
                out.push(X64Inst::Lea { dst: self.vreg(dst), mem: X64Mem::Slot { slot, disp: off } });
            }
            Inst::ParamAddr { dst, off } => {
                self.mf.uses_fp = true;
                out.push(X64Inst::Lea { dst: self.vreg(dst), mem: X64Mem::StackParam { off } });
            }
            Inst::GlobalAddr { dst, kind } => {
                if let Some(pin_r) = self.pin_info.pinned_reg_for_global(kind) {
                    // I-02 Phase 6: pinned `GlobalKind::{Tls, Data, Rodata}` base already live in `r13`/`r14`/`r15`
                    // (0 `_tlv_get_addr` calls, 0 `lea [rip]`, 0 `%fs:` loads — copy-propagated directly into `[r13 + off]`!).
                    out.push(X64Inst::Mov {
                        dst: self.vreg(dst),
                        src: X64Reg::phys(pin_r),
                        class: X64RegClass::Gpr,
                    });
                } else if let GlobalKind::Tls(tlv) = kind {
                    let d = self.vreg(dst);
                    if self.target.macos || self.target.lib {
                        self.mf.has_calls = true;
                        self.mf.set_hint(d, RAX);
                        // Darwin's thunk keeps every general register but these two (LLVM's CSR_64_TLS_Darwin). A
                        // descriptor's function on Linux counts as any other call.
                        let (target, clobber_gpr) = if self.target.macos {
                            (X64CallTarget::Tlv(tlv), 1 << RAX | 1 << RDI)
                        } else {
                            (X64CallTarget::TlsDesc(tlv), CALLER_SAVED_GPR_MASK)
                        };
                        out.push(X64Inst::Call {
                            target,
                            arg_gpr_mask: 0,
                            arg_xmm_mask: 0,
                            ret_gpr_mask: 1 << RAX,
                            ret_xmm_mask: 0,
                            clobber_gpr,
                            clobber_xmm: CALLER_SAVED_XMM_MASK,
                            lpad: None,
                            lpad_catch: false,
                        });
                        out.push(X64Inst::Mov { dst: d, src: X64Reg::phys(RAX), class: X64RegClass::Gpr });
                    } else {
                        out.push(X64Inst::TlsAddr { dst: d, tlv });
                    }
                } else {
                    out.push(X64Inst::GlobalAddr { dst: self.vreg(dst), kind });
                }
            }

            // ---- Integer Binary Ops ----
            Inst::IntBin { dst, ty, op, lhs, rhs } => {
                if ty == Ty::I128 {
                    return self.select_i128_bin(out, dst, op, lhs, rhs);
                }
                let is64 = ty.is_64();
                let d = self.vreg(dst);
                if matches!(op, IntBinOp::Or | IntBinOp::Add)
                    && let Some((s_lo, s_hi)) = self.match_swar_movemask_u8x16(ty, lhs, rhs)
                {
                    self.emit_swar_movemask_u8x16(bi, out, d, s_lo, s_hi);
                    return Some(());
                }
                if op == IntBinOp::Or
                    && let Some((vec, lane64)) = self.match_vec_unpack_u64(ty, lhs, rhs)
                {
                    out.push(X64Inst::VecExtract {
                        dst: d,
                        elem: crate::ir::VecElem::I64,
                        vec: self.vreg(vec),
                        lane: lane64,
                    });
                    return Some(());
                }
                if matches!(op, IntBinOp::Or | IntBinOp::Xor | IntBinOp::Add)
                    && let Some((shl_val, shr_val, rol_amt)) = self.resolve_fused_rotate(bi, ty, lhs, rhs)
                {
                    if shl_val == shr_val {
                        if self.target.has(super::X64Features::BMI2) {
                            let ror_amt = (ty.bits() as u8) - rol_amt;
                            out.push(X64Inst::Rorx { dst: d, is64, src: self.vreg(shl_val), amt: ror_amt });
                        } else {
                            out.push(X64Inst::ShiftImm {
                                dst: d,
                                is64,
                                op: X64ShiftOp::Rol,
                                lhs: self.vreg(shl_val),
                                amt: rol_amt,
                            });
                        }
                    } else {
                        // 1-instruction baseline x86_64 cross-word funnel shift: `(shl_val << k) | (shr_val >> (W - k))`.
                        out.push(X64Inst::ShldShrdImm {
                            dst: d,
                            is64,
                            is_right: false,
                            lhs: self.vreg(shl_val),
                            src: self.vreg(shr_val),
                            amt: rol_amt,
                        });
                    }
                    return Some(());
                }
                match op {
                    IntBinOp::Add => {
                        if is64 {
                            // Check fused `Add(a, ShlImm(b, 1..=3))` / `Add(a, AddImm|SubImm(b, d))` -> 3-op `lea`!
                            if let Some((sb, si)) = self.def_loc[rhs.index()]
                                && sb == bi
                                && self.fused[bi][si]
                            {
                                match self.f.blocks[bi].insts[si] {
                                    Inst::IntBinImm { op: IntBinOp::Shl, lhs: idx, imm, .. }
                                        if (1..=3).contains(&imm) =>
                                    {
                                        out.push(X64Inst::Lea {
                                            dst: d,
                                            mem: X64Mem::Sib {
                                                base: self.vreg(lhs),
                                                idx: self.vreg(idx),
                                                scale: 1u8 << imm,
                                                disp: 0,
                                            },
                                        });
                                        return Some(());
                                    }
                                    Inst::IntBinImm { op: IntBinOp::Add, lhs: b, imm, .. }
                                        if let Some(d32) = fit_i32(imm, true) =>
                                    {
                                        out.push(X64Inst::Lea {
                                            dst: d,
                                            mem: X64Mem::Sib {
                                                base: self.vreg(lhs),
                                                idx: self.vreg(b),
                                                scale: 1,
                                                disp: d32,
                                            },
                                        });
                                        return Some(());
                                    }
                                    Inst::IntBinImm { op: IntBinOp::Sub, lhs: b, imm, .. }
                                        if let Some(d32) = fit_i32(imm, true).and_then(i32::checked_neg) =>
                                    {
                                        out.push(X64Inst::Lea {
                                            dst: d,
                                            mem: X64Mem::Sib {
                                                base: self.vreg(lhs),
                                                idx: self.vreg(b),
                                                scale: 1,
                                                disp: d32,
                                            },
                                        });
                                        return Some(());
                                    }
                                    _ => {}
                                }
                            }
                            if let Some((sb, si)) = self.def_loc[lhs.index()]
                                && sb == bi
                                && self.fused[bi][si]
                            {
                                match self.f.blocks[bi].insts[si] {
                                    Inst::IntBinImm { op: IntBinOp::Shl, lhs: idx, imm, .. }
                                        if (1..=3).contains(&imm) =>
                                    {
                                        out.push(X64Inst::Lea {
                                            dst: d,
                                            mem: X64Mem::Sib {
                                                base: self.vreg(rhs),
                                                idx: self.vreg(idx),
                                                scale: 1u8 << imm,
                                                disp: 0,
                                            },
                                        });
                                        return Some(());
                                    }
                                    Inst::IntBinImm { op: IntBinOp::Add, lhs: b, imm, .. }
                                        if let Some(d32) = fit_i32(imm, true) =>
                                    {
                                        out.push(X64Inst::Lea {
                                            dst: d,
                                            mem: X64Mem::Sib {
                                                base: self.vreg(rhs),
                                                idx: self.vreg(b),
                                                scale: 1,
                                                disp: d32,
                                            },
                                        });
                                        return Some(());
                                    }
                                    Inst::IntBinImm { op: IntBinOp::Sub, lhs: b, imm, .. }
                                        if let Some(d32) = fit_i32(imm, true).and_then(i32::checked_neg) =>
                                    {
                                        out.push(X64Inst::Lea {
                                            dst: d,
                                            mem: X64Mem::Sib {
                                                base: self.vreg(rhs),
                                                idx: self.vreg(b),
                                                scale: 1,
                                                disp: d32,
                                            },
                                        });
                                        return Some(());
                                    }
                                    _ => {}
                                }
                            }
                            // Non-destructive 3-op 64-bit add via `lea dst, [lhs + rhs]` when `lhs` has other uses
                            // and neither operand is a fused memory load!
                            if self.use_cnt[lhs.index()] > 1
                                && self.resolve_fused_load_mem(bi, rhs).is_none()
                                && self.resolve_fused_load_mem(bi, lhs).is_none()
                            {
                                out.push(X64Inst::Lea {
                                    dst: d,
                                    mem: X64Mem::Sib { base: self.vreg(lhs), idx: self.vreg(rhs), scale: 1, disp: 0 },
                                });
                                return Some(());
                            }
                        }
                        if let Some(mem) = self.resolve_fused_load_mem(bi, rhs) {
                            out.push(X64Inst::AluMem { dst: d, is64, op: X64AluOp::Add, lhs: self.vreg(lhs), mem });
                        } else if let Some(mem) = self.resolve_fused_load_mem(bi, lhs) {
                            out.push(X64Inst::AluMem { dst: d, is64, op: X64AluOp::Add, lhs: self.vreg(rhs), mem });
                        } else if let Some(c) = self.const_gpr_val(rhs, ty).and_then(|v| fit_i32(v, is64)) {
                            if is64 && self.use_cnt[lhs.index()] > 1 {
                                out.push(X64Inst::Lea {
                                    dst: d,
                                    mem: X64Mem::BaseDisp { base: self.vreg(lhs), disp: c },
                                });
                            } else {
                                out.push(X64Inst::AluImm { dst: d, is64, op: X64AluOp::Add, lhs: self.vreg(lhs), imm: c });
                            }
                        } else if let Some(c) = self.const_gpr_val(lhs, ty).and_then(|v| fit_i32(v, is64)) {
                            if is64 && self.use_cnt[rhs.index()] > 1 {
                                out.push(X64Inst::Lea {
                                    dst: d,
                                    mem: X64Mem::BaseDisp { base: self.vreg(rhs), disp: c },
                                });
                            } else {
                                out.push(X64Inst::AluImm { dst: d, is64, op: X64AluOp::Add, lhs: self.vreg(rhs), imm: c });
                            }
                        } else {
                            out.push(X64Inst::Alu {
                                dst: d,
                                is64,
                                op: X64AluOp::Add,
                                lhs: self.vreg(lhs),
                                rhs: self.vreg(rhs),
                            });
                        }
                    }
                    IntBinOp::Sub => {
                        if let Some(mem) = self.resolve_fused_load_mem(bi, rhs) {
                            out.push(X64Inst::AluMem { dst: d, is64, op: X64AluOp::Sub, lhs: self.vreg(lhs), mem });
                        } else if let Some(c) = self.const_gpr_val(rhs, ty).and_then(|v| fit_i32(v, is64)) {
                            out.push(X64Inst::AluImm { dst: d, is64, op: X64AluOp::Sub, lhs: self.vreg(lhs), imm: c });
                        } else {
                            out.push(X64Inst::Alu {
                                dst: d,
                                is64,
                                op: X64AluOp::Sub,
                                lhs: self.vreg(lhs),
                                rhs: self.vreg(rhs),
                            });
                        }
                    }
                    IntBinOp::And => {
                        let mut emitted_andn = false;
                        if matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr)
                            && self.target.has(super::X64Features::BMI1)
                        {
                            for (cand, other) in [(lhs, rhs), (rhs, lhs)] {
                                if let Some((nb, ni)) = self.def_loc[cand.index()]
                                    && nb == bi
                                    && self.fused[bi][ni]
                                    && let Inst::IntUn { ty: nty, op: IntUnOp::Not, src: inner, .. } =
                                        self.f.blocks[bi].insts[ni]
                                    && nty == ty
                                {
                                    out.push(X64Inst::Andn {
                                        dst: d,
                                        is64,
                                        not_lhs: self.vreg(inner),
                                        rhs: self.vreg(other),
                                    });
                                    emitted_andn = true;
                                    break;
                                }
                            }
                        }
                        if !emitted_andn
                            && matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr)
                            && self.target.has(super::X64Features::BMI2)
                        {
                            // BMI2 `bzhi`: match `x & ((1 << n_masked) - 1)` where `n_masked = n & mask` (`mask < width`).
                            let max_idx = if is64 { 63u64 } else { 31u64 };
                            for (mask_v, val_v) in [(rhs, lhs), (lhs, rhs)] {
                                if self.resolve_fused_load_mem(bi, mask_v).is_none()
                                    && self.resolve_fused_load_mem(bi, val_v).is_none()
                                    && let Some((sb, si)) = self.def_loc[mask_v.index()]
                                    && let Inst::IntBin { ty: sty, op: IntBinOp::Sub, lhs: shl_v, rhs: one_v, .. } =
                                        self.f.blocks[sb].insts[si]
                                    && sty == ty
                                    && self.const_gpr_val(one_v, ty) == Some(1)
                                    && let Some((lb, li)) = self.def_loc[shl_v.index()]
                                    && let Inst::IntBin { ty: lty, op: IntBinOp::Shl, lhs: shl_one, rhs: n_v, .. } =
                                        self.f.blocks[lb].insts[li]
                                    && lty == ty
                                    && self.const_gpr_val(shl_one, ty) == Some(1)
                                    && let Some((mb, mi)) = self.def_loc[n_v.index()]
                                    && let Inst::IntBin { op: IntBinOp::And, lhs: ma, rhs: mb_v, .. } =
                                        self.f.blocks[mb].insts[mi]
                                    && (self.const_gpr_val(mb_v, ty).is_some_and(|c| c <= max_idx)
                                        || self.const_gpr_val(ma, ty).is_some_and(|c| c <= max_idx))
                                {
                                    out.push(X64Inst::Bzhi {
                                        dst: d,
                                        is64,
                                        src: self.vreg(val_v),
                                        idx: self.vreg(n_v),
                                    });
                                    emitted_andn = true;
                                    break;
                                }
                            }
                        }
                        if emitted_andn {
                        } else if let Some(mem) = self.resolve_fused_load_mem(bi, rhs) {
                            out.push(X64Inst::AluMem { dst: d, is64, op: X64AluOp::And, lhs: self.vreg(lhs), mem });
                        } else if let Some(mem) = self.resolve_fused_load_mem(bi, lhs) {
                            out.push(X64Inst::AluMem { dst: d, is64, op: X64AluOp::And, lhs: self.vreg(rhs), mem });
                        } else if matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr)
                            && self.target.has(super::X64Features::BMI1)
                            && let Some((uop, src_v)) = [(rhs, lhs), (lhs, rhs)].into_iter().find_map(|(cand, other)| {
                                let (cb, ci) = self.def_loc[cand.index()]?;
                                match self.f.blocks[cb].insts[ci] {
                                    Inst::IntBin { ty: cty, op: IntBinOp::Sub, lhs: a, rhs: b, .. }
                                        if cty == ty && a == other && self.const_gpr_val(b, ty) == Some(1) =>
                                    {
                                        Some((X64UnaryOp::Blsr, other))
                                    }
                                    Inst::IntBin { ty: cty, op: IntBinOp::Add, lhs: a, rhs: b, .. }
                                        if cty == ty
                                            && ((a == other && self.const_gpr_val(b, ty).is_some_and(|v| fit_i32(v, is64) == Some(-1)))
                                                || (b == other && self.const_gpr_val(a, ty).is_some_and(|v| fit_i32(v, is64) == Some(-1)))) =>
                                    {
                                        Some((X64UnaryOp::Blsr, other))
                                    }
                                    Inst::IntBin { ty: cty, op: IntBinOp::Sub, lhs: a, rhs: b, .. }
                                        if cty == ty && b == other && self.const_gpr_val(a, ty) == Some(0) =>
                                    {
                                        Some((X64UnaryOp::Blsi, other))
                                    }
                                    Inst::IntUn { ty: cty, op: IntUnOp::Neg, src, .. } if cty == ty && src == other => {
                                        Some((X64UnaryOp::Blsi, other))
                                    }
                                    _ => None,
                                }
                            })
                        {
                            out.push(X64Inst::Unary { dst: d, is64, op: uop, src: self.vreg(src_v) });
                        } else if let Some((other, v)) = self
                            .const_gpr_val(rhs, ty)
                            .map(|v| (lhs, v))
                            .or_else(|| self.const_gpr_val(lhs, ty).map(|v| (rhs, v)))
                            && (v == 0xFF || v == 0xFFFF || (is64 && v == 0xFFFF_FFFF) || fit_i32(v, is64).is_some())
                        {
                            if v == 0xFF {
                                out.push(X64Inst::Extend { dst: d, dst_64: is64, src_bits: 8, signed: false, src: self.vreg(other) });
                            } else if v == 0xFFFF {
                                out.push(X64Inst::Extend { dst: d, dst_64: is64, src_bits: 16, signed: false, src: self.vreg(other) });
                            } else if is64 && v == 0xFFFF_FFFF {
                                out.push(X64Inst::Extend { dst: d, dst_64: true, src_bits: 32, signed: false, src: self.vreg(other) });
                            } else {
                                out.push(X64Inst::AluImm {
                                    dst: d,
                                    is64,
                                    op: X64AluOp::And,
                                    lhs: self.vreg(other),
                                    imm: fit_i32(v, is64).unwrap(),
                                });
                            }
                        } else {
                            out.push(X64Inst::Alu {
                                dst: d,
                                is64,
                                op: X64AluOp::And,
                                lhs: self.vreg(lhs),
                                rhs: self.vreg(rhs),
                            });
                        }
                    }
                    IntBinOp::Or => {
                        if let Some(mem) = self.resolve_fused_load_mem(bi, rhs) {
                            out.push(X64Inst::AluMem { dst: d, is64, op: X64AluOp::Or, lhs: self.vreg(lhs), mem });
                        } else if let Some(mem) = self.resolve_fused_load_mem(bi, lhs) {
                            out.push(X64Inst::AluMem { dst: d, is64, op: X64AluOp::Or, lhs: self.vreg(rhs), mem });
                        } else if let Some((other, c)) = self
                            .const_gpr_val(rhs, ty)
                            .and_then(|v| fit_i32(v, is64).map(|c| (lhs, c)))
                            .or_else(|| self.const_gpr_val(lhs, ty).and_then(|v| fit_i32(v, is64).map(|c| (rhs, c))))
                        {
                            out.push(X64Inst::AluImm { dst: d, is64, op: X64AluOp::Or, lhs: self.vreg(other), imm: c });
                        } else {
                            out.push(X64Inst::Alu {
                                dst: d,
                                is64,
                                op: X64AluOp::Or,
                                lhs: self.vreg(lhs),
                                rhs: self.vreg(rhs),
                            });
                        }
                    }
                    IntBinOp::Xor => {
                        if let Some(mem) = self.resolve_fused_load_mem(bi, rhs) {
                            out.push(X64Inst::AluMem { dst: d, is64, op: X64AluOp::Xor, lhs: self.vreg(lhs), mem });
                        } else if let Some(mem) = self.resolve_fused_load_mem(bi, lhs) {
                            out.push(X64Inst::AluMem { dst: d, is64, op: X64AluOp::Xor, lhs: self.vreg(rhs), mem });
                        } else if matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr)
                            && self.target.has(super::X64Features::BMI1)
                            && let Some(src_v) = [(rhs, lhs), (lhs, rhs)].into_iter().find_map(|(cand, other)| {
                                let (cb, ci) = self.def_loc[cand.index()]?;
                                match self.f.blocks[cb].insts[ci] {
                                    Inst::IntBin { ty: cty, op: IntBinOp::Sub, lhs: a, rhs: b, .. }
                                        if cty == ty && a == other && self.const_gpr_val(b, ty) == Some(1) =>
                                    {
                                        Some(other)
                                    }
                                    Inst::IntBin { ty: cty, op: IntBinOp::Add, lhs: a, rhs: b, .. }
                                        if cty == ty
                                            && ((a == other && self.const_gpr_val(b, ty).is_some_and(|v| fit_i32(v, is64) == Some(-1)))
                                                || (b == other && self.const_gpr_val(a, ty).is_some_and(|v| fit_i32(v, is64) == Some(-1)))) =>
                                    {
                                        Some(other)
                                    }
                                    _ => None,
                                }
                            })
                        {
                            out.push(X64Inst::Unary {
                                dst: d,
                                is64,
                                op: X64UnaryOp::Blsmsk,
                                src: self.vreg(src_v),
                            });
                        } else if let Some((other, c)) = self
                            .const_gpr_val(rhs, ty)
                            .and_then(|v| fit_i32(v, is64).map(|c| (lhs, c)))
                            .or_else(|| self.const_gpr_val(lhs, ty).and_then(|v| fit_i32(v, is64).map(|c| (rhs, c))))
                        {
                            out.push(X64Inst::AluImm { dst: d, is64, op: X64AluOp::Xor, lhs: self.vreg(other), imm: c });
                        } else {
                            out.push(X64Inst::Alu {
                                dst: d,
                                is64,
                                op: X64AluOp::Xor,
                                lhs: self.vreg(lhs),
                                rhs: self.vreg(rhs),
                            });
                        }
                    }
                    IntBinOp::Mul => {
                        if let Some(c) = self.const_gpr_val(rhs, ty) {
                            self.emit_mul_imm(out, is64, d, self.vreg(lhs), c);
                        } else if let Some(c) = self.const_gpr_val(lhs, ty) {
                            self.emit_mul_imm(out, is64, d, self.vreg(rhs), c);
                        } else if let Some(mem) = self.resolve_fused_load_mem(bi, rhs) {
                            out.push(X64Inst::ImulMem { dst: d, is64, lhs: self.vreg(lhs), mem });
                        } else if let Some(mem) = self.resolve_fused_load_mem(bi, lhs) {
                            out.push(X64Inst::ImulMem { dst: d, is64, lhs: self.vreg(rhs), mem });
                        } else {
                            out.push(X64Inst::Imul { dst: d, is64, lhs: self.vreg(lhs), rhs: self.vreg(rhs) });
                        }
                    }
                    IntBinOp::MulHU | IntBinOp::MulHS => {
                        let signed = op == IntBinOp::MulHS;
                        if matches!(ty, Ty::I8 | Ty::I16) {
                            let l = self.clean_narrow(out, lhs, ty, signed);
                            let r = self.clean_narrow(out, rhs, ty, signed);
                            let prod = self.mf.new_vreg(X64RegClass::Gpr);
                            out.push(X64Inst::Imul { dst: prod, is64: false, lhs: l, rhs: r });
                            out.push(X64Inst::ShiftImm {
                                dst: d,
                                is64: false,
                                op: if signed { X64ShiftOp::Sar } else { X64ShiftOp::Shr },
                                lhs: prod,
                                amt: ty.bits() as u8,
                            });
                        } else if !signed && self.target.has(super::X64Features::BMI2) {
                            let l = self.vreg(lhs);
                            let r = self.vreg(rhs);
                            self.mf.set_hint(l, RDX);
                            out.push(X64Inst::Mov { dst: X64Reg::phys(RDX), src: l, class: X64RegClass::Gpr });
                            out.push(X64Inst::Mulx { dst_hi: d, dst_lo: None, is64, rhs: r });
                        } else {
                            let l = self.vreg(lhs);
                            let r = self.vreg(rhs);
                            self.mf.set_hint(l, RAX);
                            self.mf.set_hint(d, RDX);
                            out.push(X64Inst::Mov { dst: X64Reg::phys(RAX), src: l, class: X64RegClass::Gpr });
                            out.push(X64Inst::MulHi { is64, signed, rhs: r });
                            out.push(X64Inst::Mov { dst: d, src: X64Reg::phys(RDX), class: X64RegClass::Gpr });
                        }
                    }
                    IntBinOp::SDiv | IntBinOp::UDiv | IntBinOp::SRem | IntBinOp::URem => {
                        let signed = matches!(op, IntBinOp::SDiv | IntBinOp::SRem);
                        let is_rem = matches!(op, IntBinOp::SRem | IntBinOp::URem);
                        let l = self.clean_narrow(out, lhs, ty, signed);
                        let r = self.clean_narrow(out, rhs, ty, signed);
                        self.mf.set_hint(l, RAX);
                        let out_phys = if is_rem { RDX } else { RAX };
                        self.mf.set_hint(d, out_phys);
                        out.push(X64Inst::Mov { dst: X64Reg::phys(RAX), src: l, class: X64RegClass::Gpr });
                        out.push(X64Inst::DivMod { is64, signed, rhs: r });
                        out.push(X64Inst::Mov { dst: d, src: X64Reg::phys(out_phys), class: X64RegClass::Gpr });
                    }
                    IntBinOp::Shl | IntBinOp::LShr | IntBinOp::AShr | IntBinOp::Ror => {
                        if matches!(ty, Ty::I8 | Ty::I16) && op == IntBinOp::Ror {
                            let bits = ty.bits() as i32;
                            let mask = bits - 1;
                            let clean = self.clean_narrow(out, lhs, ty, false);
                            let amt_m = self.mf.new_vreg(X64RegClass::Gpr);
                            out.push(X64Inst::AluImm {
                                dst: amt_m,
                                is64: false,
                                op: X64AluOp::And,
                                lhs: self.vreg(rhs),
                                imm: mask,
                            });
                            let neg_amt = self.mf.new_vreg(X64RegClass::Gpr);
                            let sh_l = self.mf.new_vreg(X64RegClass::Gpr);
                            out.push(X64Inst::Unary { dst: neg_amt, is64: false, op: X64UnaryOp::Neg, src: amt_m });
                            out.push(X64Inst::AluImm {
                                dst: sh_l,
                                is64: false,
                                op: X64AluOp::And,
                                lhs: neg_amt,
                                imm: mask,
                            });
                            let lo = self.mf.new_vreg(X64RegClass::Gpr);
                            let hi = self.mf.new_vreg(X64RegClass::Gpr);
                            out.push(X64Inst::Mov { dst: X64Reg::phys(RCX), src: amt_m, class: X64RegClass::Gpr });
                            out.push(X64Inst::ShiftCl { dst: lo, is64: false, op: X64ShiftOp::Shr, lhs: clean });
                            out.push(X64Inst::Mov { dst: X64Reg::phys(RCX), src: sh_l, class: X64RegClass::Gpr });
                            out.push(X64Inst::ShiftCl { dst: hi, is64: false, op: X64ShiftOp::Shl, lhs: clean });
                            out.push(X64Inst::Alu { dst: d, is64: false, op: X64AluOp::Or, lhs: lo, rhs: hi });
                            return Some(());
                        }
                        let l = match op {
                            IntBinOp::LShr => self.clean_narrow(out, lhs, ty, false),
                            IntBinOp::AShr => self.clean_narrow(out, lhs, ty, true),
                            _ => self.vreg(lhs),
                        };
                        let r = self.vreg(rhs);
                        let shift_op = match op {
                            IntBinOp::Shl => X64ShiftOp::Shl,
                            IntBinOp::LShr => X64ShiftOp::Shr,
                            IntBinOp::AShr => X64ShiftOp::Sar,
                            IntBinOp::Ror => X64ShiftOp::Ror,
                            _ => unreachable!(),
                        };
                        if self.target.has(super::X64Features::BMI2)
                            && matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr)
                            && matches!(shift_op, X64ShiftOp::Shl | X64ShiftOp::Shr | X64ShiftOp::Sar)
                        {
                            // BMI2 3-op `shlx`/`shrx`/`sarx`: ZERO `RCX` fixed-register clobber & preserves flags!
                            out.push(X64Inst::BmiShift { dst: d, is64, op: shift_op, lhs: l, rhs: r });
                        } else {
                            self.mf.set_hint(r, RCX);
                            out.push(X64Inst::Mov { dst: X64Reg::phys(RCX), src: r, class: X64RegClass::Gpr });
                            out.push(X64Inst::ShiftCl { dst: d, is64, op: shift_op, lhs: l });
                        }
                    }
                }
            }

            // ---- Integer Binary-Immediate Ops ----
            Inst::IntBinImm { dst, ty, op, lhs, imm } => {
                if ty == Ty::I128 {
                    let (d_lo, d_hi) = (self.vreg(dst), self.vhi(dst));
                    let (l_lo, l_hi) = (self.vreg(lhs), self.vhi(lhs));
                    if matches!(op, IntBinOp::Shl | IntBinOp::LShr | IntBinOp::AShr) {
                        let amt = (imm & 127) as u8;
                        if amt == 0 {
                            out.push(X64Inst::Mov { dst: d_lo, src: l_lo, class: X64RegClass::Gpr });
                            out.push(X64Inst::Mov { dst: d_hi, src: l_hi, class: X64RegClass::Gpr });
                        } else if amt < 64 {
                            match op {
                                IntBinOp::Shl => {
                                    out.push(X64Inst::ShldShrdImm {
                                        dst: d_hi,
                                        is64: true,
                                        is_right: false,
                                        lhs: l_hi,
                                        src: l_lo,
                                        amt,
                                    });
                                    out.push(X64Inst::ShiftImm {
                                        dst: d_lo,
                                        is64: true,
                                        op: X64ShiftOp::Shl,
                                        lhs: l_lo,
                                        amt,
                                    });
                                }
                                IntBinOp::LShr | IntBinOp::AShr => {
                                    out.push(X64Inst::ShldShrdImm {
                                        dst: d_lo,
                                        is64: true,
                                        is_right: true,
                                        lhs: l_lo,
                                        src: l_hi,
                                        amt,
                                    });
                                    out.push(X64Inst::ShiftImm {
                                        dst: d_hi,
                                        is64: true,
                                        op: if op == IntBinOp::AShr { X64ShiftOp::Sar } else { X64ShiftOp::Shr },
                                        lhs: l_hi,
                                        amt,
                                    });
                                }
                                _ => unreachable!(),
                            }
                        } else {
                            let sub = amt - 64;
                            match op {
                                IntBinOp::Shl => {
                                    out.push(X64Inst::MovImm { dst: d_lo, is64: true, val: 0 });
                                    if sub == 0 {
                                        out.push(X64Inst::Mov { dst: d_hi, src: l_lo, class: X64RegClass::Gpr });
                                    } else {
                                        out.push(X64Inst::ShiftImm {
                                            dst: d_hi,
                                            is64: true,
                                            op: X64ShiftOp::Shl,
                                            lhs: l_lo,
                                            amt: sub,
                                        });
                                    }
                                }
                                IntBinOp::LShr => {
                                    out.push(X64Inst::MovImm { dst: d_hi, is64: true, val: 0 });
                                    if sub == 0 {
                                        out.push(X64Inst::Mov { dst: d_lo, src: l_hi, class: X64RegClass::Gpr });
                                    } else {
                                        out.push(X64Inst::ShiftImm {
                                            dst: d_lo,
                                            is64: true,
                                            op: X64ShiftOp::Shr,
                                            lhs: l_hi,
                                            amt: sub,
                                        });
                                    }
                                }
                                IntBinOp::AShr => {
                                    if sub == 0 {
                                        out.push(X64Inst::Mov { dst: d_lo, src: l_hi, class: X64RegClass::Gpr });
                                    } else {
                                        out.push(X64Inst::ShiftImm {
                                            dst: d_lo,
                                            is64: true,
                                            op: X64ShiftOp::Sar,
                                            lhs: l_hi,
                                            amt: sub,
                                        });
                                    }
                                    out.push(X64Inst::ShiftImm {
                                        dst: d_hi,
                                        is64: true,
                                        op: X64ShiftOp::Sar,
                                        lhs: l_hi,
                                        amt: 63,
                                    });
                                }
                                _ => unreachable!(),
                            }
                        }
                        return Some(());
                    }
                    let r = self.mf.new_vreg(X64RegClass::Gpr);
                    out.push(X64Inst::MovImm { dst: r, is64: true, val: imm });
                    let z = self.mf.new_vreg(X64RegClass::Gpr);
                    out.push(X64Inst::MovImm { dst: z, is64: true, val: 0 });
                    return self.select_i128_bin_regs(out, dst, op, l_lo, l_hi, r, z);
                }
                let is64 = ty.is_64();
                let d = self.vreg(dst);
                let l = self.vreg(lhs);
                let masked = imm & ty.mask_u64();
                match op {
                    IntBinOp::Add => {
                        if let Some(d32) = fit_i32(masked, is64) {
                            if is64
                                && let Some(mem) = self.resolve_fused_lea_base(bi, lhs, d32)
                            {
                                out.push(X64Inst::Lea { dst: d, mem });
                            } else if is64
                                && d32 != 0
                                && self.use_cnt[lhs.index()] > 1
                                && !self.is_block_zero_branch_lhs(bi, dst)
                            {
                                out.push(X64Inst::Lea { dst: d, mem: X64Mem::BaseDisp { base: l, disp: d32 } });
                            } else {
                                out.push(X64Inst::AluImm { dst: d, is64, op: X64AluOp::Add, lhs: l, imm: d32 });
                            }
                        } else {
                            let r = self.mat_imm(out, is64, masked);
                            out.push(X64Inst::Alu { dst: d, is64, op: X64AluOp::Add, lhs: l, rhs: r });
                        }
                    }
                    IntBinOp::Sub => {
                        if let Some(d32) = fit_i32(masked, is64) {
                            if is64
                                && let Some(neg) = d32.checked_neg()
                                && let Some(mem) = self.resolve_fused_lea_base(bi, lhs, neg)
                            {
                                out.push(X64Inst::Lea { dst: d, mem });
                            } else if is64
                                && d32 != 0
                                && self.use_cnt[lhs.index()] > 1
                                && !self.is_block_zero_branch_lhs(bi, dst)
                                && let Some(neg) = d32.checked_neg()
                            {
                                out.push(X64Inst::Lea { dst: d, mem: X64Mem::BaseDisp { base: l, disp: neg } });
                            } else {
                                out.push(X64Inst::AluImm { dst: d, is64, op: X64AluOp::Sub, lhs: l, imm: d32 });
                            }
                        } else {
                            let r = self.mat_imm(out, is64, masked);
                            out.push(X64Inst::Alu { dst: d, is64, op: X64AluOp::Sub, lhs: l, rhs: r });
                        }
                    }
                    IntBinOp::And | IntBinOp::Or | IntBinOp::Xor => {
                        let aop = match op {
                            IntBinOp::And => X64AluOp::And,
                            IntBinOp::Or => X64AluOp::Or,
                            IntBinOp::Xor => X64AluOp::Xor,
                            _ => unreachable!(),
                        };
                        if op == IntBinOp::And && is64 && masked == 0xFFFF_FFFF {
                            // 32-bit zero-extension `mov r32, r32` (2 bytes, zero-extends 64-bit reg!).
                            out.push(X64Inst::Extend { dst: d, dst_64: true, src_bits: 32, signed: false, src: l });
                        } else if let Some(d32) = fit_i32(masked, is64) {
                            out.push(X64Inst::AluImm { dst: d, is64, op: aop, lhs: l, imm: d32 });
                        } else {
                            let r = self.mat_imm(out, is64, masked);
                            out.push(X64Inst::Alu { dst: d, is64, op: aop, lhs: l, rhs: r });
                        }
                    }
                    IntBinOp::Mul => {
                        if matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr)
                            && let Some(mem) = self.resolve_fused_load_mem(bi, lhs)
                            && let Some(d32) = fit_i32(masked, is64)
                        {
                            out.push(X64Inst::ImulMemImm { dst: d, is64, mem, imm: d32 });
                        } else {
                            self.emit_mul_imm(out, is64, d, l, masked);
                        }
                    }
                    IntBinOp::Shl | IntBinOp::LShr | IntBinOp::AShr | IntBinOp::Ror => {
                        let amt = (imm & (ty.bits() as u64 - 1)) as u8;
                        if op == IntBinOp::LShr
                            && ty == Ty::I64
                            && amt == 56
                            && let Some(w) = self.match_swar_movemask_u8x8(dst)
                        {
                            let tmp_m = self.mf.new_vreg(X64RegClass::Gpr);
                            match self.strip_sign_byte_source(w) {
                                Ok((v, 0)) => {
                                    out.push(X64Inst::VecAnyTrue { dst: tmp_m, vec: self.vreg(v), is_mask: true });
                                    out.push(X64Inst::Extend {
                                        dst: d,
                                        dst_64: false,
                                        src_bits: 8,
                                        signed: false,
                                        src: tmp_m,
                                    });
                                }
                                Ok((v, _)) => {
                                    out.push(X64Inst::VecAnyTrue { dst: tmp_m, vec: self.vreg(v), is_mask: true });
                                    out.push(X64Inst::ShiftImm {
                                        dst: d,
                                        is64: false,
                                        op: X64ShiftOp::Shr,
                                        lhs: tmp_m,
                                        amt: 8,
                                    });
                                }
                                Err(g) => {
                                    let xv = self.mf.new_vreg(X64RegClass::Xmm);
                                    out.push(X64Inst::MovGprXmm {
                                        dst: xv,
                                        src: self.vreg(g),
                                        is64: true,
                                        to_xmm: true,
                                    });
                                    out.push(X64Inst::VecAnyTrue { dst: tmp_m, vec: xv, is_mask: true });
                                    out.push(X64Inst::Extend {
                                        dst: d,
                                        dst_64: false,
                                        src_bits: 8,
                                        signed: false,
                                        src: tmp_m,
                                    });
                                }
                            }
                            return Some(());
                        }
                        if matches!(ty, Ty::I8 | Ty::I16) && op == IntBinOp::Ror {
                            let clean = self.clean_narrow(out, lhs, ty, false);
                            if amt == 0 {
                                out.push(X64Inst::Mov { dst: d, src: clean, class: X64RegClass::Gpr });
                            } else {
                                let lo = self.mf.new_vreg(X64RegClass::Gpr);
                                let hi = self.mf.new_vreg(X64RegClass::Gpr);
                                out.push(X64Inst::ShiftImm {
                                    dst: lo,
                                    is64: false,
                                    op: X64ShiftOp::Shr,
                                    lhs: clean,
                                    amt,
                                });
                                out.push(X64Inst::ShiftImm {
                                    dst: hi,
                                    is64: false,
                                    op: X64ShiftOp::Shl,
                                    lhs: clean,
                                    amt: (ty.bits() as u8) - amt,
                                });
                                out.push(X64Inst::Alu { dst: d, is64: false, op: X64AluOp::Or, lhs: lo, rhs: hi });
                            }
                            return Some(());
                        }
                        let src = match op {
                            IntBinOp::LShr => self.clean_narrow(out, lhs, ty, false),
                            IntBinOp::AShr => self.clean_narrow(out, lhs, ty, true),
                            _ => l,
                        };
                        let (sop, eff_amt) = match op {
                            IntBinOp::Shl => (X64ShiftOp::Shl, amt),
                            IntBinOp::LShr => (X64ShiftOp::Shr, amt),
                            IntBinOp::AShr => (X64ShiftOp::Sar, amt),
                            IntBinOp::Ror if self.target.has(super::X64Features::BMI2) && matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) => {
                                out.push(X64Inst::Rorx { dst: d, is64, src, amt });
                                return Some(());
                            }
                            IntBinOp::Ror if amt == (ty.bits() as u8) - 1 => (X64ShiftOp::Rol, 1),
                            IntBinOp::Ror => (X64ShiftOp::Ror, amt),
                            _ => unreachable!(),
                        };
                        out.push(X64Inst::ShiftImm { dst: d, is64, op: sop, lhs: src, amt: eff_amt });
                    }
                    IntBinOp::SDiv | IntBinOp::UDiv | IntBinOp::SRem | IntBinOp::URem => {
                        let signed = matches!(op, IntBinOp::SDiv | IntBinOp::SRem);
                        let is_rem = matches!(op, IntBinOp::SRem | IntBinOp::URem);
                        let clean_l = self.clean_narrow(out, lhs, ty, signed);
                        let eff_r = if signed && matches!(ty, Ty::I8 | Ty::I16) {
                            let sh = 64 - ty.bits();
                            (((masked << sh) as i64) >> sh) as u64
                        } else {
                            masked
                        };
                        let r = self.mat_imm(out, is64, eff_r);
                        let out_phys = if is_rem { RDX } else { RAX };
                        self.mf.set_hint(clean_l, RAX);
                        self.mf.set_hint(d, out_phys);
                        out.push(X64Inst::Mov { dst: X64Reg::phys(RAX), src: clean_l, class: X64RegClass::Gpr });
                        out.push(X64Inst::DivMod { is64, signed, rhs: r });
                        out.push(X64Inst::Mov { dst: d, src: X64Reg::phys(out_phys), class: X64RegClass::Gpr });
                    }
                    IntBinOp::MulHU | IntBinOp::MulHS => {
                        let signed = op == IntBinOp::MulHS;
                        let r = self.mat_imm(out, is64, masked);
                        let clean_l = self.clean_narrow(out, lhs, ty, signed);
                        if matches!(ty, Ty::I8 | Ty::I16) {
                            let prod = self.mf.new_vreg(X64RegClass::Gpr);
                            out.push(X64Inst::Imul { dst: prod, is64: false, lhs: clean_l, rhs: r });
                            out.push(X64Inst::ShiftImm {
                                dst: d,
                                is64: false,
                                op: if signed { X64ShiftOp::Sar } else { X64ShiftOp::Shr },
                                lhs: prod,
                                amt: ty.bits() as u8,
                            });
                        } else {
                            self.mf.set_hint(clean_l, RAX);
                            self.mf.set_hint(d, RDX);
                            out.push(X64Inst::Mov { dst: X64Reg::phys(RAX), src: clean_l, class: X64RegClass::Gpr });
                            out.push(X64Inst::MulHi { is64, signed, rhs: r });
                            out.push(X64Inst::Mov { dst: d, src: X64Reg::phys(RDX), class: X64RegClass::Gpr });
                        }
                    }
                }
            }

            // ---- Integer Unary Ops ----
            Inst::IntUn { dst, ty, op, src } => {
                if ty == Ty::I128 {
                    let d_lo = self.vreg(dst);
                    let d_hi = self.vhi(dst);
                    let s_lo = self.vreg(src);
                    let s_hi = self.vhi(src);
                    match op {
                        IntUnOp::Not => {
                            out.push(X64Inst::Unary { dst: d_lo, is64: true, op: X64UnaryOp::Not, src: s_lo });
                            out.push(X64Inst::Unary { dst: d_hi, is64: true, op: X64UnaryOp::Not, src: s_hi });
                        }
                        IntUnOp::Neg => {
                            let z = self.mat_imm(out, true, 0);
                            let z2 = self.mat_imm(out, true, 0);
                            out.push(X64Inst::Alu { dst: d_lo, is64: true, op: X64AluOp::Sub, lhs: z, rhs: s_lo });
                            out.push(X64Inst::AdcSbb { dst: d_hi, is64: true, is_sub: true, lhs: z2, rhs: s_hi });
                        }
                        IntUnOp::Bswap => {
                            out.push(X64Inst::Unary { dst: d_lo, is64: true, op: X64UnaryOp::Bswap, src: s_hi });
                            out.push(X64Inst::Unary { dst: d_hi, is64: true, op: X64UnaryOp::Bswap, src: s_lo });
                        }
                        _ => return None,
                    }
                    return Some(());
                }
                let is64 = ty.is_64();
                let d = self.vreg(dst);
                match op {
                    IntUnOp::Neg => {
                        out.push(X64Inst::Unary { dst: d, is64, op: X64UnaryOp::Neg, src: self.vreg(src) });
                    }
                    IntUnOp::Not => {
                        out.push(X64Inst::Unary { dst: d, is64, op: X64UnaryOp::Not, src: self.vreg(src) });
                    }
                    IntUnOp::Bswap => match ty {
                        Ty::I8 => {
                            out.push(X64Inst::Mov { dst: d, src: self.vreg(src), class: X64RegClass::Gpr });
                        }
                        Ty::I16 => {
                            out.push(X64Inst::Unary { dst: d, is64: false, op: X64UnaryOp::Bswap16, src: self.vreg(src) });
                        }
                        _ => {
                            out.push(X64Inst::Unary { dst: d, is64, op: X64UnaryOp::Bswap, src: self.vreg(src) });
                        }
                    },
                    IntUnOp::Clz => {
                        if let Some(inner) = self.match_clz_rbit(ty, src) {
                            if matches!(ty, Ty::I8 | Ty::I16) {
                                let clean = self.clean_narrow(out, inner, ty, false);
                                let tagged = self.mf.new_vreg(X64RegClass::Gpr);
                                out.push(X64Inst::AluImm {
                                    dst: tagged,
                                    is64: false,
                                    op: X64AluOp::Or,
                                    lhs: clean,
                                    imm: 1i32 << ty.bits(),
                                });
                                out.push(X64Inst::Unary {
                                    dst: d,
                                    is64: false,
                                    op: X64UnaryOp::TzcntNz,
                                    src: tagged,
                                });
                            } else {
                                let inner_clean = self.strip_copies(inner);
                                let nz = self.def_loc.get(inner_clean.index()).copied().flatten().is_some_and(
                                    |(db, di)| {
                                        matches!(
                                            self.f.blocks[db].insts[di],
                                            Inst::IntBinImm { op: IntBinOp::Or, imm, .. }
                                                if (imm & ty.mask_u64()) != 0
                                        )
                                    },
                                );
                                out.push(X64Inst::Unary {
                                    dst: d,
                                    is64,
                                    op: if nz { X64UnaryOp::TzcntNz } else { X64UnaryOp::Tzcnt },
                                    src: self.vreg(inner),
                                });
                            }
                        } else {
                            let clean = self.clean_narrow(out, src, ty, false);
                            if matches!(ty, Ty::I8 | Ty::I16) {
                                let lz = self.mf.new_vreg(X64RegClass::Gpr);
                                out.push(X64Inst::Unary { dst: lz, is64: false, op: X64UnaryOp::Lzcnt, src: clean });
                                let adj = (32 - ty.bits()) as i32;
                                out.push(X64Inst::AluImm { dst: d, is64: false, op: X64AluOp::Sub, lhs: lz, imm: adj });
                            } else {
                                out.push(X64Inst::Unary { dst: d, is64, op: X64UnaryOp::Lzcnt, src: clean });
                            }
                        }
                    }
                    IntUnOp::Popcnt => {
                        let clean = self.clean_narrow(out, src, ty, false);
                        if self.target.has(super::X64Features::POPCNT) {
                            out.push(X64Inst::Unary { dst: d, is64, op: X64UnaryOp::Popcnt, src: clean });
                        } else if !is64 {
                            // Baseline SSE2/x86_64 branchless 32-bit SWAR popcnt (0 stencil bailout on `.count_ones()`!).
                            let s1 = self.mf.new_vreg(X64RegClass::Gpr);
                            let m1 = self.mf.new_vreg(X64RegClass::Gpr);
                            let x1 = self.mf.new_vreg(X64RegClass::Gpr);
                            let a2 = self.mf.new_vreg(X64RegClass::Gpr);
                            let s2 = self.mf.new_vreg(X64RegClass::Gpr);
                            let b2 = self.mf.new_vreg(X64RegClass::Gpr);
                            let x2 = self.mf.new_vreg(X64RegClass::Gpr);
                            let s4 = self.mf.new_vreg(X64RegClass::Gpr);
                            let x3 = self.mf.new_vreg(X64RegClass::Gpr);
                            let x4 = self.mf.new_vreg(X64RegClass::Gpr);
                            let x5 = self.mf.new_vreg(X64RegClass::Gpr);
                            out.push(X64Inst::ShiftImm { dst: s1, is64: false, op: X64ShiftOp::Shr, lhs: clean, amt: 1 });
                            out.push(X64Inst::AluImm { dst: m1, is64: false, op: X64AluOp::And, lhs: s1, imm: 0x5555_5555 });
                            out.push(X64Inst::Alu { dst: x1, is64: false, op: X64AluOp::Sub, lhs: clean, rhs: m1 });
                            out.push(X64Inst::AluImm { dst: a2, is64: false, op: X64AluOp::And, lhs: x1, imm: 0x3333_3333 });
                            out.push(X64Inst::ShiftImm { dst: s2, is64: false, op: X64ShiftOp::Shr, lhs: x1, amt: 2 });
                            out.push(X64Inst::AluImm { dst: b2, is64: false, op: X64AluOp::And, lhs: s2, imm: 0x3333_3333 });
                            out.push(X64Inst::Alu { dst: x2, is64: false, op: X64AluOp::Add, lhs: a2, rhs: b2 });
                            out.push(X64Inst::ShiftImm { dst: s4, is64: false, op: X64ShiftOp::Shr, lhs: x2, amt: 4 });
                            out.push(X64Inst::Alu { dst: x3, is64: false, op: X64AluOp::Add, lhs: x2, rhs: s4 });
                            out.push(X64Inst::AluImm { dst: x4, is64: false, op: X64AluOp::And, lhs: x3, imm: 0x0F0F_0F0F });
                            out.push(X64Inst::ImulImm { dst: x5, is64: false, src: x4, imm: 0x0101_0101 });
                            out.push(X64Inst::ShiftImm { dst: d, is64: false, op: X64ShiftOp::Shr, lhs: x5, amt: 24 });
                        } else {
                            // Baseline SSE2/x86_64 branchless 64-bit SWAR popcnt (loop-hoisted `mat_imm` constants!).
                            let k55 = self.mat_imm(out, true, 0x5555_5555_5555_5555);
                            let k33 = self.mat_imm(out, true, 0x3333_3333_3333_3333);
                            let k0f = self.mat_imm(out, true, 0x0F0F_0F0F_0F0F_0F0F);
                            let k01 = self.mat_imm(out, true, 0x0101_0101_0101_0101);
                            let s1 = self.mf.new_vreg(X64RegClass::Gpr);
                            let m1 = self.mf.new_vreg(X64RegClass::Gpr);
                            let x1 = self.mf.new_vreg(X64RegClass::Gpr);
                            let a2 = self.mf.new_vreg(X64RegClass::Gpr);
                            let s2 = self.mf.new_vreg(X64RegClass::Gpr);
                            let b2 = self.mf.new_vreg(X64RegClass::Gpr);
                            let x2 = self.mf.new_vreg(X64RegClass::Gpr);
                            let s4 = self.mf.new_vreg(X64RegClass::Gpr);
                            let x3 = self.mf.new_vreg(X64RegClass::Gpr);
                            let x4 = self.mf.new_vreg(X64RegClass::Gpr);
                            let x5 = self.mf.new_vreg(X64RegClass::Gpr);
                            out.push(X64Inst::ShiftImm { dst: s1, is64: true, op: X64ShiftOp::Shr, lhs: clean, amt: 1 });
                            out.push(X64Inst::Alu { dst: m1, is64: true, op: X64AluOp::And, lhs: s1, rhs: k55 });
                            out.push(X64Inst::Alu { dst: x1, is64: true, op: X64AluOp::Sub, lhs: clean, rhs: m1 });
                            out.push(X64Inst::Alu { dst: a2, is64: true, op: X64AluOp::And, lhs: x1, rhs: k33 });
                            out.push(X64Inst::ShiftImm { dst: s2, is64: true, op: X64ShiftOp::Shr, lhs: x1, amt: 2 });
                            out.push(X64Inst::Alu { dst: b2, is64: true, op: X64AluOp::And, lhs: s2, rhs: k33 });
                            out.push(X64Inst::Alu { dst: x2, is64: true, op: X64AluOp::Add, lhs: a2, rhs: b2 });
                            out.push(X64Inst::ShiftImm { dst: s4, is64: true, op: X64ShiftOp::Shr, lhs: x2, amt: 4 });
                            out.push(X64Inst::Alu { dst: x3, is64: true, op: X64AluOp::Add, lhs: x2, rhs: s4 });
                            out.push(X64Inst::Alu { dst: x4, is64: true, op: X64AluOp::And, lhs: x3, rhs: k0f });
                            out.push(X64Inst::Imul { dst: x5, is64: true, lhs: x4, rhs: k01 });
                            out.push(X64Inst::ShiftImm { dst: d, is64: true, op: X64ShiftOp::Shr, lhs: x5, amt: 56 });
                        }
                    }
                    IntUnOp::Rbit => {
                        if matches!(ty, Ty::I8 | Ty::I16) {
                            let rev = self.mf.new_vreg(X64RegClass::Gpr);
                            out.push(X64Inst::Unary { dst: rev, is64: false, op: X64UnaryOp::BitRev, src: self.vreg(src) });
                            out.push(X64Inst::ShiftImm {
                                dst: d,
                                is64: false,
                                op: X64ShiftOp::Shr,
                                lhs: rev,
                                amt: (32 - ty.bits()) as u8,
                            });
                        } else {
                            out.push(X64Inst::Unary { dst: d, is64, op: X64UnaryOp::BitRev, src: self.vreg(src) });
                        }
                    }
                }
            }

            // ---- MAdd (`acc +/- lhs * rhs`) ----
            Inst::MAdd { dst, ty, lhs, rhs, acc, is_sub } => {
                if ty.is_float() {
                    let is64 = ty == Ty::F64;
                    let prod = self.mf.new_vreg(X64RegClass::Xmm);
                    if let Some(mem) = self.resolve_fused_load_mem(bi, rhs) {
                        out.push(X64Inst::FltBinMem {
                            dst: prod,
                            is64,
                            op: crate::ir::FltBinOp::FMul,
                            lhs: self.vreg(lhs),
                            mem,
                        });
                    } else if let Some(mem) = self.resolve_fused_load_mem(bi, lhs) {
                        out.push(X64Inst::FltBinMem {
                            dst: prod,
                            is64,
                            op: crate::ir::FltBinOp::FMul,
                            lhs: self.vreg(rhs),
                            mem,
                        });
                    } else {
                        out.push(X64Inst::FltBin {
                            dst: prod,
                            is64,
                            op: crate::ir::FltBinOp::FMul,
                            lhs: self.vreg(lhs),
                            rhs: self.vreg(rhs),
                        });
                    }
                    out.push(X64Inst::FltBin {
                        dst: self.vreg(dst),
                        is64,
                        op: if is_sub { crate::ir::FltBinOp::FSub } else { crate::ir::FltBinOp::FAdd },
                        lhs: self.vreg(acc),
                        rhs: prod,
                    });
                } else if ty.is_scalar_gpr() && ty != Ty::I128 {
                    let is64 = ty.is_64();
                    let prod = self.mf.new_vreg(X64RegClass::Gpr);
                    out.push(X64Inst::Imul { dst: prod, is64, lhs: self.vreg(lhs), rhs: self.vreg(rhs) });
                    out.push(X64Inst::Alu {
                        dst: self.vreg(dst),
                        is64,
                        op: if is_sub { X64AluOp::Sub } else { X64AluOp::Add },
                        lhs: self.vreg(acc),
                        rhs: prod,
                    });
                } else {
                    return None;
                }
            }

            // ---- Floating-Point ----
            Inst::FltBin { dst, ty, op, lhs, rhs } => {
                let is64 = ty == Ty::F64;
                let comm = matches!(op, crate::ir::FltBinOp::FAdd | crate::ir::FltBinOp::FMul);
                if let Some(mem) = self.resolve_fused_load_mem(bi, rhs) {
                    out.push(X64Inst::FltBinMem { dst: self.vreg(dst), is64, op, lhs: self.vreg(lhs), mem });
                } else if comm && let Some(mem) = self.resolve_fused_load_mem(bi, lhs) {
                    out.push(X64Inst::FltBinMem { dst: self.vreg(dst), is64, op, lhs: self.vreg(rhs), mem });
                } else {
                    out.push(X64Inst::FltBin { dst: self.vreg(dst), is64, op, lhs: self.vreg(lhs), rhs: self.vreg(rhs) });
                }
            }
            Inst::FltUn { dst, ty, op, src } => {
                let is64 = ty == Ty::F64;
                out.push(X64Inst::FltUn { dst: self.vreg(dst), is64, op, src: self.vreg(src) });
            }

            // ---- Comparisons & Select ----
            Inst::ICmp { dst, ty, op, lhs, rhs } => {
                if ty == Ty::I128 {
                    return self.select_i128_cmp(out, dst, op, lhs, rhs);
                }
                let cc = self.emit_icmp_flags(out, ty, op, lhs, rhs);
                out.push(X64Inst::SetCc { dst: self.vreg(dst), cc });
            }
            Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                if ty == Ty::I128 {
                    let r_lo = self.mat_imm(out, true, imm);
                    let r_hi = self.mat_imm(out, true, 0);
                    return self.select_i128_cmp_regs(out, dst, op, self.vreg(lhs), self.vhi(lhs), r_lo, r_hi);
                }
                let cc = self.emit_icmp_imm_flags(bi, out, ty, op, lhs, imm);
                out.push(X64Inst::SetCc { dst: self.vreg(dst), cc });
            }
            Inst::FCmp { dst, ty, op, lhs, rhs } => {
                let is64 = ty == Ty::F64;
                // Swap `Lt`/`Le` -> `UComi(rhs, lhs)` + `Gt`/`Ge` (`seta`/`setae` = 1 insn vs 4, 100% NaN-exact!).
                let (l, r, eff_op) = match op {
                    crate::ir::FCmpOp::Lt => (rhs, lhs, crate::ir::FCmpOp::Gt),
                    crate::ir::FCmpOp::Le => (rhs, lhs, crate::ir::FCmpOp::Ge),
                    _ => (lhs, rhs, op),
                };
                if let Some(mem) = self.resolve_fused_load_mem(bi, r) {
                    out.push(X64Inst::UComiMem { is64, lhs: self.vreg(l), mem });
                } else {
                    out.push(X64Inst::UComi { is64, lhs: self.vreg(l), rhs: self.vreg(r) });
                }
                out.push(X64Inst::SetFcc { dst: self.vreg(dst), op: eff_op });
            }
            Inst::Select { dst, ty, cond, tval, fval } => {
                if ty == Ty::I128 {
                    let c = self.clean_narrow(out, cond, self.f.val_ty[cond.index()], false);
                    out.push(X64Inst::Test { is64: false, lhs: c, rhs: c });
                    out.push(X64Inst::CMov {
                        dst: self.vreg(dst),
                        is64: true,
                        cc: X64Cc::Ne,
                        fval: self.vreg(fval),
                        tval: self.vreg(tval),
                    });
                    out.push(X64Inst::CMov {
                        dst: self.vhi(dst),
                        is64: true,
                        cc: X64Cc::Ne,
                        fval: self.vhi(fval),
                        tval: self.vhi(tval),
                    });
                    return Some(());
                }
                if ty.is_float() {
                    let is64 = ty == Ty::F64;
                    // 1. Direct 1-insn IEEE-754 exact `minss/minsd`/`maxss/maxsd` (`FltMinMax`/`FltMinMaxMem`)!
                    //    `minsd dst, src` returns `(dst < src) ? dst : src` (exact on NaN & ±0.0 == ±0.0):
                    //    - `Select(FCmp(Lt, a, b), a, b)` -> `min(a, b)`
                    //    - `Select(FCmp(Gt, a, b), a, b)` -> `max(a, b)`
                    //    - `Select(FCmp(Gt, a, b), b, a)` -> `min(b, a)`
                    //    - `Select(FCmp(Lt, a, b), b, a)` -> `max(b, a)`
                    if let Some((cb, ci)) = self.def_loc[cond.index()]
                        && cb == bi
                        && self.fused[bi][ci]
                        && let Inst::FCmp { ty: fty, op, lhs, rhs, .. } = self.f.blocks[bi].insts[ci]
                        && fty == ty
                        && matches!(op, crate::ir::FCmpOp::Lt | crate::ir::FCmpOp::Gt)
                        && ((tval == lhs && fval == rhs) || (tval == rhs && fval == lhs))
                    {
                        let is_max = (op == crate::ir::FCmpOp::Gt) == (tval == lhs);
                        if let Some(mem) = self.resolve_fused_load_mem(bi, fval) {
                            out.push(X64Inst::FltMinMaxMem {
                                dst: self.vreg(dst),
                                is64,
                                is_max,
                                lhs: self.vreg(tval),
                                mem,
                            });
                        } else {
                            out.push(X64Inst::FltMinMax {
                                dst: self.vreg(dst),
                                is64,
                                is_max,
                                lhs: self.vreg(tval),
                                rhs: self.vreg(fval),
                            });
                        }
                        return Some(());
                    }
                    // 2. General branchless XMM select via GPR bitcast + fused `cmp`/`ucomi` + `cmov`!
                    //    Note: emit `MovGprXmm` BEFORE setting flags (it doesn't touch flags, and keeps flag producer adjacent to CMov!).
                    let tg = self.mf.new_vreg(X64RegClass::Gpr);
                    let fg = self.mf.new_vreg(X64RegClass::Gpr);
                    let og = self.mf.new_vreg(X64RegClass::Gpr);
                    out.push(X64Inst::MovGprXmm { dst: tg, src: self.vreg(tval), is64, to_xmm: false });
                    out.push(X64Inst::MovGprXmm { dst: fg, src: self.vreg(fval), is64, to_xmm: false });
                    let cc = if let Some((cb, ci)) = self.def_loc[cond.index()]
                        && cb == bi
                        && self.fused[bi][ci]
                    {
                        match self.f.blocks[bi].insts[ci] {
                            Inst::ICmp { ty: cty, op, lhs, rhs, .. } => self.emit_icmp_flags(out, cty, op, lhs, rhs),
                            Inst::ICmpImm { ty: cty, op, lhs, imm, .. } => {
                                self.emit_icmp_imm_flags(bi, out, cty, op, lhs, imm)
                            }
                            Inst::FCmp { ty: fty, op, lhs, rhs, .. } => {
                                let f64 = fty == Ty::F64;
                                let (l, r, cc) = match op {
                                    crate::ir::FCmpOp::Gt => (lhs, rhs, X64Cc::A),
                                    crate::ir::FCmpOp::Ge => (lhs, rhs, X64Cc::Ae),
                                    crate::ir::FCmpOp::Lt => (rhs, lhs, X64Cc::A),
                                    crate::ir::FCmpOp::Le => (rhs, lhs, X64Cc::Ae),
                                    _ => unreachable!(),
                                };
                                if let Some(mem) = self.resolve_fused_load_mem(bi, r) {
                                    out.push(X64Inst::UComiMem { is64: f64, lhs: self.vreg(l), mem });
                                } else {
                                    out.push(X64Inst::UComi { is64: f64, lhs: self.vreg(l), rhs: self.vreg(r) });
                                }
                                cc
                            }
                            Inst::VecAnyTrue { vec, .. } => {
                                out.push(X64Inst::PTest { vec: self.vreg(vec) });
                                X64Cc::Ne
                            }
                            Inst::IntBin { ty: Ty::I64, op: IntBinOp::Or, lhs: a, .. } => {
                                let (eb, ei) = self.def_loc[a.index()]?;
                                let Inst::VecExtract { vec, .. } = self.f.blocks[eb].insts[ei] else {
                                    return None;
                                };
                                out.push(X64Inst::PTest { vec: self.vreg(vec) });
                                X64Cc::Ne
                            }
                            _ => unreachable!(),
                        }
                    } else {
                        let c = self.clean_narrow(out, cond, self.f.val_ty[cond.index()], false);
                        out.push(X64Inst::Test { is64: false, lhs: c, rhs: c });
                        X64Cc::Ne
                    };
                    out.push(X64Inst::CMov { dst: og, is64, cc, fval: fg, tval: tg });
                    out.push(X64Inst::MovGprXmm { dst: self.vreg(dst), src: og, is64, to_xmm: true });
                    return Some(());
                }
                if !ty.is_scalar_gpr() {
                    return None;
                }
                let is64 = ty.is_64();
                // Check fused CF-native `Select(ULt/UGt/UGe/ULe, x +/- 1, x)` -> 1-insn `adc/sbb dst, 0`!
                let fused_inc_arm = |v: Val| -> Option<(bool, Val)> {
                    let (ab, ai) = self.def_loc[v.index()]?;
                    if ab != bi || !self.fused[bi][ai] {
                        return None;
                    }
                    match self.f.blocks[bi].insts[ai] {
                        Inst::IntBinImm { ty: ity, op: IntBinOp::Add, lhs: x, imm: 1, .. } if ity == ty => {
                            Some((false, x))
                        }
                        Inst::IntBinImm { ty: ity, op: IntBinOp::Sub, lhs: x, imm: 1, .. } if ity == ty => {
                            Some((true, x))
                        }
                        _ => None,
                    }
                };
                if let Some((cb, ci)) = self.def_loc[cond.index()]
                    && cb == bi
                    && self.fused[bi][ci]
                    && matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr)
                {
                    match self.f.blocks[bi].insts[ci] {
                        Inst::ICmp { ty: cty, op, lhs, rhs, .. }
                            if matches!(op, ICmpOp::ULt | ICmpOp::UGt | ICmpOp::UGe | ICmpOp::ULe) =>
                        {
                            let (inc_v, base_v) = match op {
                                ICmpOp::ULt | ICmpOp::UGt => (tval, fval),
                                ICmpOp::UGe | ICmpOp::ULe => (fval, tval),
                                _ => unreachable!(),
                            };
                            if let Some((is_sub, x)) = fused_inc_arm(inc_v)
                                && x == base_v
                            {
                                let (eff_op, eff_l, eff_r) = match op {
                                    ICmpOp::UGt => (ICmpOp::ULt, rhs, lhs),
                                    ICmpOp::ULe => (ICmpOp::UGe, rhs, lhs),
                                    _ => (op, lhs, rhs),
                                };
                                let _ = self.emit_icmp_flags(out, cty, eff_op, eff_l, eff_r);
                                out.push(X64Inst::AdcSbbImm {
                                    dst: self.vreg(dst),
                                    is64,
                                    is_sub,
                                    lhs: self.vreg(x),
                                    imm: 0,
                                });
                                return Some(());
                            }
                        }
                        Inst::ICmpImm { ty: cty, op, lhs, imm, .. }
                            if matches!(op, ICmpOp::ULt | ICmpOp::UGe) =>
                        {
                            let (inc_v, base_v) = if op == ICmpOp::ULt { (tval, fval) } else { (fval, tval) };
                            if let Some((is_sub, x)) = fused_inc_arm(inc_v)
                                && x == base_v
                            {
                                let _ = self.emit_icmp_imm_flags(bi, out, cty, op, lhs, imm);
                                out.push(X64Inst::AdcSbbImm {
                                    dst: self.vreg(dst),
                                    is64,
                                    is_sub,
                                    lhs: self.vreg(x),
                                    imm: 0,
                                });
                                return Some(());
                            }
                        }
                        _ => {}
                    }
                }
                let (cc, is_float_flags) = if let Some((cb, ci)) = self.def_loc[cond.index()]
                    && cb == bi
                    && self.fused[bi][ci]
                {
                    match self.f.blocks[bi].insts[ci] {
                        Inst::ICmp { ty: cty, op, lhs, rhs, .. } => (self.emit_icmp_flags(out, cty, op, lhs, rhs), false),
                        Inst::ICmpImm { ty: cty, op, lhs, imm, .. } => {
                            (self.emit_icmp_imm_flags(bi, out, cty, op, lhs, imm), false)
                        }
                        Inst::FCmp { ty: fty, op, lhs, rhs, .. } => {
                            let f64 = fty == Ty::F64;
                            let (l, r, cc) = match op {
                                crate::ir::FCmpOp::Gt => (lhs, rhs, X64Cc::A),
                                crate::ir::FCmpOp::Ge => (lhs, rhs, X64Cc::Ae),
                                crate::ir::FCmpOp::Lt => (rhs, lhs, X64Cc::A),
                                crate::ir::FCmpOp::Le => (rhs, lhs, X64Cc::Ae),
                                _ => unreachable!(),
                            };
                            if let Some(mem) = self.resolve_fused_load_mem(bi, r) {
                                out.push(X64Inst::UComiMem { is64: f64, lhs: self.vreg(l), mem });
                            } else {
                                out.push(X64Inst::UComi { is64: f64, lhs: self.vreg(l), rhs: self.vreg(r) });
                            }
                            (cc, true)
                        }
                        Inst::VecAnyTrue { vec, .. } => {
                            out.push(X64Inst::PTest { vec: self.vreg(vec) });
                            (X64Cc::Ne, false)
                        }
                        Inst::IntBin { ty: Ty::I64, op: IntBinOp::Or, lhs: a, .. } => {
                            let (eb, ei) = self.def_loc[a.index()]?;
                            let Inst::VecExtract { vec, .. } = self.f.blocks[eb].insts[ei] else {
                                return None;
                            };
                            out.push(X64Inst::PTest { vec: self.vreg(vec) });
                            (X64Cc::Ne, false)
                        }
                        _ => unreachable!(),
                    }
                } else {
                    let c = self.clean_narrow(out, cond, self.f.val_ty[cond.index()], false);
                    out.push(X64Inst::Test { is64: false, lhs: c, rhs: c });
                    (X64Cc::Ne, false)
                };
                // Collapse `Select(cond, 1, 0)` -> `SetCc(cc)`, `Select(cond, 0, 1)` -> `SetCc(cc.invert())`,
                // AND `Select(cond, -1, 0)` / `(0, -1)` -> `SetCc + Neg` (peep collapses `SetCc(B)+Neg` -> 1-insn `sbb d, d`!)!
                if let (Some(tc), Some(fc)) = (self.const_gpr_val(tval, ty), self.const_gpr_val(fval, ty)) {
                    let mask = ty.mask_u64();
                    if tc == 1 && fc == 0 {
                        out.push(X64Inst::SetCc { dst: self.vreg(dst), cc });
                        return Some(());
                    }
                    if !is_float_flags && tc == 0 && fc == 1 {
                        out.push(X64Inst::SetCc { dst: self.vreg(dst), cc: cc.invert() });
                        return Some(());
                    }
                    if matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) {
                        if tc == mask && fc == 0 {
                            let d = self.vreg(dst);
                            out.push(X64Inst::SetCc { dst: d, cc });
                            out.push(X64Inst::Unary { dst: d, is64, op: X64UnaryOp::Neg, src: d });
                            return Some(());
                        }
                        if !is_float_flags && tc == 0 && fc == mask {
                            let d = self.vreg(dst);
                            out.push(X64Inst::SetCc { dst: d, cc: cc.invert() });
                            out.push(X64Inst::Unary { dst: d, is64, op: X64UnaryOp::Neg, src: d });
                            return Some(());
                        }
                    }
                }
                // Memory-folded `CMovMem`: `Select(cond, Load(mem), fval)` or `Select(cond, tval, Load(mem))`!
                if matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) {
                    if let Some(mem) = self.resolve_fused_load_mem(bi, tval) {
                        out.push(X64Inst::CMovMem { dst: self.vreg(dst), is64, cc, fval: self.vreg(fval), mem });
                        return Some(());
                    }
                    if !is_float_flags
                        && let Some(mem) = self.resolve_fused_load_mem(bi, fval)
                    {
                        out.push(X64Inst::CMovMem {
                            dst: self.vreg(dst),
                            is64,
                            cc: cc.invert(),
                            fval: self.vreg(tval),
                            mem,
                        });
                        return Some(());
                    }
                }
                out.push(X64Inst::CMov {
                    dst: self.vreg(dst),
                    is64,
                    cc,
                    fval: self.vreg(fval),
                    tval: self.vreg(tval),
                });
            }

            // ---- Conversions ----
            Inst::ZExt { dst, dst_ty, src_ty, src } => {
                if dst_ty == Ty::I128 {
                    let s = self.clean_narrow(out, src, src_ty, false);
                    if src_ty == Ty::I32 {
                        out.push(X64Inst::Extend {
                            dst: self.vreg(dst),
                            dst_64: true,
                            src_bits: 32,
                            signed: false,
                            src: s,
                        });
                    } else {
                        out.push(X64Inst::Mov { dst: self.vreg(dst), src: s, class: X64RegClass::Gpr });
                    }
                    out.push(X64Inst::MovImm { dst: self.vhi(dst), is64: true, val: 0 });
                    return Some(());
                }
                let d = self.vreg(dst);
                if matches!(src_ty, Ty::I8 | Ty::I16 | Ty::I32)
                    && src_ty.bits() < dst_ty.bits()
                    && let Some(mem) = self.resolve_fused_load_mem(bi, src)
                {
                    out.push(X64Inst::Load { dst: d, size: X64MemSize::from_ty(src_ty), mem });
                    return Some(());
                }
                let s = self.vreg(src);
                if src_ty.bits() >= dst_ty.bits() || self.is_known_zext(src, src_ty.bits()) {
                    out.push(X64Inst::Mov { dst: d, src: s, class: X64RegClass::Gpr });
                } else {
                    out.push(X64Inst::Extend {
                        dst: d,
                        dst_64: dst_ty.is_64(),
                        src_bits: src_ty.bits() as u8,
                        signed: false,
                        src: s,
                    });
                }
            }
            Inst::SExt { dst, dst_ty, src_ty, src } => {
                if dst_ty == Ty::I128 {
                    let d_lo = self.vreg(dst);
                    let d_hi = self.vhi(dst);
                    if src_ty.bits() < 64 {
                        out.push(X64Inst::Extend {
                            dst: d_lo,
                            dst_64: true,
                            src_bits: src_ty.bits() as u8,
                            signed: true,
                            src: self.vreg(src),
                        });
                    } else {
                        out.push(X64Inst::Mov { dst: d_lo, src: self.vreg(src), class: X64RegClass::Gpr });
                    }
                    out.push(X64Inst::ShiftImm { dst: d_hi, is64: true, op: X64ShiftOp::Sar, lhs: d_lo, amt: 63 });
                    return Some(());
                }
                let d = self.vreg(dst);
                if dst_ty.is_64()
                    && let Some(mem) = self.resolve_fused_load_mem(bi, src)
                    && let Some(sz) = match src_ty {
                        Ty::I8 => Some(X64MemSize::S8),
                        Ty::I16 => Some(X64MemSize::S16),
                        Ty::I32 => Some(X64MemSize::S32),
                        _ => None,
                    }
                {
                    out.push(X64Inst::Load { dst: d, size: sz, mem });
                    return Some(());
                }
                let s = self.vreg(src);
                if src_ty.bits() >= dst_ty.bits() {
                    out.push(X64Inst::Mov { dst: d, src: s, class: X64RegClass::Gpr });
                } else {
                    out.push(X64Inst::Extend {
                        dst: d,
                        dst_64: dst_ty.is_64(),
                        src_bits: src_ty.bits() as u8,
                        signed: true,
                        src: s,
                    });
                }
            }
            Inst::Trunc { dst, dst_ty, src_ty, src } => {
                if src_ty == Ty::I128 {
                    let s = self.vreg(src);
                    if dst_ty == Ty::I32 {
                        out.push(X64Inst::Extend {
                            dst: self.vreg(dst),
                            dst_64: false,
                            src_bits: 32,
                            signed: false,
                            src: s,
                        });
                    } else if matches!(dst_ty, Ty::I8 | Ty::I16) {
                        out.push(X64Inst::Extend {
                            dst: self.vreg(dst),
                            dst_64: false,
                            src_bits: dst_ty.bits() as u8,
                            signed: false,
                            src: s,
                        });
                    } else {
                        out.push(X64Inst::Mov { dst: self.vreg(dst), src: s, class: X64RegClass::Gpr });
                    }
                    return Some(());
                }
                let d = self.vreg(dst);
                let s = self.vreg(src);
                if matches!(dst_ty, Ty::I8 | Ty::I16 | Ty::I32) && self.is_known_zext(src, dst_ty.bits()) {
                    out.push(X64Inst::Mov { dst: d, src: s, class: X64RegClass::Gpr });
                } else {
                    match dst_ty {
                        Ty::I8 => {
                            out.push(X64Inst::Extend { dst: d, dst_64: false, src_bits: 8, signed: false, src: s });
                        }
                        Ty::I16 => {
                            out.push(X64Inst::Extend { dst: d, dst_64: false, src_bits: 16, signed: false, src: s });
                        }
                        Ty::I32 => {
                            out.push(X64Inst::Extend { dst: d, dst_64: false, src_bits: 32, signed: false, src: s });
                        }
                        _ => {
                            out.push(X64Inst::Mov { dst: d, src: s, class: X64RegClass::Gpr });
                        }
                    }
                }
            }
            Inst::IntToFlt { dst, dst_ty, src_ty, signed, src } => {
                if src_ty == Ty::I128 {
                    return None;
                }
                let s = self.clean_narrow(out, src, src_ty, signed);
                let src_64 = src_ty.is_64();
                let dst_64 = dst_ty == Ty::F64;
                out.push(X64Inst::IntToFlt { dst: self.vreg(dst), dst_64, src_64, signed, src: s });
            }
            Inst::FltToInt { dst, dst_ty, src_ty, signed, src } => {
                if dst_ty == Ty::I128 {
                    return None;
                }
                let src_64 = src_ty == Ty::F64;
                let dst_64 = dst_ty.is_64();
                out.push(X64Inst::FltToInt { dst: self.vreg(dst), dst_64, src_64, signed, src: self.vreg(src) });
            }
            Inst::FpExt { dst, src } => {
                out.push(X64Inst::FpCvt { dst: self.vreg(dst), to_64: true, src: self.vreg(src) });
            }
            Inst::FpTrunc { dst, src } => {
                out.push(X64Inst::FpCvt { dst: self.vreg(dst), to_64: false, src: self.vreg(src) });
            }
            Inst::Bitcast { dst, dst_ty, src } => {
                let src_ty = self.f.val_ty[src.index()];
                if src_ty == Ty::I128 || dst_ty == Ty::I128 {
                    return None;
                }
                let src_xmm = matches!(src_ty, Ty::F32 | Ty::F64 | Ty::V128);
                let dst_xmm = matches!(dst_ty, Ty::F32 | Ty::F64 | Ty::V128);
                match (src_xmm, dst_xmm) {
                    (false, false) => {
                        out.push(X64Inst::Mov { dst: self.vreg(dst), src: self.vreg(src), class: X64RegClass::Gpr });
                    }
                    (true, true) => {
                        out.push(X64Inst::Mov { dst: self.vreg(dst), src: self.vreg(src), class: X64RegClass::Xmm });
                    }
                    (false, true) => {
                        if dst_ty == Ty::V128 {
                            return None;
                        }
                        if let Some((elem, fsrc)) = self.match_bitcast_flt_abs(dst_ty, src) {
                            out.push(X64Inst::VecUn {
                                dst: self.vreg(dst),
                                elem,
                                op: crate::ir::VecUnOp::Abs,
                                src: self.vreg(fsrc),
                            });
                            return Some(());
                        }
                        if dst_ty == Ty::F32
                            && let Some(res) = self.match_bitcast_f32_bypass(src)
                        {
                            match res {
                                Ok(fsrc) => {
                                    out.push(X64Inst::Mov {
                                        dst: self.vreg(dst),
                                        src: self.vreg(fsrc),
                                        class: X64RegClass::Xmm,
                                    });
                                }
                                Err(gsrc) => {
                                    out.push(X64Inst::MovGprXmm {
                                        dst: self.vreg(dst),
                                        src: self.vreg(gsrc),
                                        is64: false,
                                        to_xmm: true,
                                    });
                                }
                            }
                            return Some(());
                        }
                        out.push(X64Inst::MovGprXmm {
                            dst: self.vreg(dst),
                            src: self.vreg(src),
                            is64: dst_ty == Ty::F64,
                            to_xmm: true,
                        });
                    }
                    (true, false) => {
                        if src_ty == Ty::V128 {
                            return None;
                        }
                        out.push(X64Inst::MovGprXmm {
                            dst: self.vreg(dst),
                            src: self.vreg(src),
                            is64: src_ty == Ty::F64,
                            to_xmm: false,
                        });
                    }
                }
            }

            // ---- Overflow-Checked Arithmetic ----
            Inst::IntOvf { dst_val, dst_ovf, ty, op, lhs, rhs } => {
                if ty == Ty::I128 {
                    return None;
                }
                out.push(X64Inst::IntOvf {
                    dst_val: self.vreg(dst_val),
                    dst_ovf: self.vreg(dst_ovf),
                    ty,
                    op,
                    lhs: self.vreg(lhs),
                    rhs: self.vreg(rhs),
                });
            }

            // ---- Memory & Addressing ----
            Inst::PtrIdx { dst, base, idx, scale } => {
                if scale <= 3 {
                    out.push(X64Inst::Lea {
                        dst: self.vreg(dst),
                        mem: X64Mem::Sib { base: self.vreg(base), idx: self.vreg(idx), scale: 1u8 << scale, disp: 0 },
                    });
                } else if scale == 4 {
                    let sh = self.mf.new_vreg(X64RegClass::Gpr);
                    out.push(X64Inst::ShiftImm { dst: sh, is64: true, op: X64ShiftOp::Shl, lhs: self.vreg(idx), amt: 4 });
                    out.push(X64Inst::Lea {
                        dst: self.vreg(dst),
                        mem: X64Mem::Sib { base: self.vreg(base), idx: sh, scale: 1, disp: 0 },
                    });
                } else {
                    return None;
                }
            }
            Inst::Load { dst, ty, ptr, off } => {
                if ty == Ty::I128 {
                    let b = self.vreg(ptr);
                    out.push(X64Inst::Load {
                        dst: self.vreg(dst),
                        size: X64MemSize::U64,
                        mem: X64Mem::BaseDisp { base: b, disp: off },
                    });
                    out.push(X64Inst::Load {
                        dst: self.vhi(dst),
                        size: X64MemSize::U64,
                        mem: X64Mem::BaseDisp { base: b, disp: off + 8 },
                    });
                } else {
                    let mem = self.resolve_mem_addr(bi, ptr, off);
                    out.push(X64Inst::Load { dst: self.vreg(dst), size: X64MemSize::from_ty(ty), mem });
                }
            }
            Inst::LoadIdx { dst, ty, base, idx, scale } => {
                let mem = self.make_idx_mem(out, base, idx, scale)?;
                if ty == Ty::I128 {
                    let addr = self.mf.new_vreg(X64RegClass::Gpr);
                    out.push(X64Inst::Lea { dst: addr, mem });
                    out.push(X64Inst::Load {
                        dst: self.vreg(dst),
                        size: X64MemSize::U64,
                        mem: X64Mem::BaseDisp { base: addr, disp: 0 },
                    });
                    out.push(X64Inst::Load {
                        dst: self.vhi(dst),
                        size: X64MemSize::U64,
                        mem: X64Mem::BaseDisp { base: addr, disp: 8 },
                    });
                } else {
                    out.push(X64Inst::Load { dst: self.vreg(dst), size: X64MemSize::from_ty(ty), mem });
                }
            }
            Inst::Store { ty, ptr, off, val } => {
                if ty == Ty::I128 {
                    let b = self.vreg(ptr);
                    out.push(X64Inst::Store {
                        src: self.vreg(val),
                        size: X64MemSize::U64,
                        mem: X64Mem::BaseDisp { base: b, disp: off },
                    });
                    out.push(X64Inst::Store {
                        src: self.vhi(val),
                        size: X64MemSize::U64,
                        mem: X64Mem::BaseDisp { base: b, disp: off + 8 },
                    });
                } else {
                    let mem = self.resolve_mem_addr(bi, ptr, off);
                    if let Some(c) = self.const_gpr_val(val, ty)
                        && let Some(imm) = Self::fit_mem_imm(ty, c)
                    {
                        out.push(X64Inst::StoreImm { size: X64MemSize::from_ty(ty), mem, imm });
                    } else {
                        out.push(X64Inst::Store { src: self.vreg(val), size: X64MemSize::from_ty(ty), mem });
                    }
                }
            }
            Inst::StoreIdx { ty, base, idx, scale, val } => {
                let mem = self.make_idx_mem(out, base, idx, scale)?;
                if ty == Ty::I128 {
                    let addr = self.mf.new_vreg(X64RegClass::Gpr);
                    out.push(X64Inst::Lea { dst: addr, mem });
                    out.push(X64Inst::Store {
                        src: self.vreg(val),
                        size: X64MemSize::U64,
                        mem: X64Mem::BaseDisp { base: addr, disp: 0 },
                    });
                    out.push(X64Inst::Store {
                        src: self.vhi(val),
                        size: X64MemSize::U64,
                        mem: X64Mem::BaseDisp { base: addr, disp: 8 },
                    });
                } else if let Some(c) = self.const_gpr_val(val, ty)
                    && let Some(imm) = Self::fit_mem_imm(ty, c)
                {
                    out.push(X64Inst::StoreImm { size: X64MemSize::from_ty(ty), mem, imm });
                } else {
                    out.push(X64Inst::Store { src: self.vreg(val), size: X64MemSize::from_ty(ty), mem });
                }
            }
            Inst::SlotLoad { dst, ty, slot, off } => {
                if ty == Ty::I128 {
                    out.push(X64Inst::Load {
                        dst: self.vreg(dst),
                        size: X64MemSize::U64,
                        mem: X64Mem::Slot { slot, disp: off as i32 },
                    });
                    out.push(X64Inst::Load {
                        dst: self.vhi(dst),
                        size: X64MemSize::U64,
                        mem: X64Mem::Slot { slot, disp: (off + 8) as i32 },
                    });
                } else {
                    out.push(X64Inst::Load {
                        dst: self.vreg(dst),
                        size: X64MemSize::from_ty(ty),
                        mem: X64Mem::Slot { slot, disp: off as i32 },
                    });
                }
            }
            Inst::SlotStore { ty, slot, off, val } => {
                if ty == Ty::I128 {
                    out.push(X64Inst::Store {
                        src: self.vreg(val),
                        size: X64MemSize::U64,
                        mem: X64Mem::Slot { slot, disp: off as i32 },
                    });
                    out.push(X64Inst::Store {
                        src: self.vhi(val),
                        size: X64MemSize::U64,
                        mem: X64Mem::Slot { slot, disp: (off + 8) as i32 },
                    });
                } else if let Some(c) = self.const_gpr_val(val, ty)
                    && let Some(imm) = Self::fit_mem_imm(ty, c)
                {
                    out.push(X64Inst::StoreImm {
                        size: X64MemSize::from_ty(ty),
                        mem: X64Mem::Slot { slot, disp: off as i32 },
                        imm,
                    });
                } else {
                    out.push(X64Inst::Store {
                        src: self.vreg(val),
                        size: X64MemSize::from_ty(ty),
                        mem: X64Mem::Slot { slot, disp: off as i32 },
                    });
                }
            }
            Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                out.push(X64Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len });
            }
            Inst::MemCpy { dst, src, len } => {
                out.push(X64Inst::MemCpy { dst: self.vreg(dst), src: self.vreg(src), len });
            }
            Inst::Prefetch { ptr, off, write, locality } => {
                let mem = self.resolve_mem_addr(bi, ptr, off);
                out.push(X64Inst::Prefetch {
                    mem,
                    access: if write {
                        crate::prefetch::PrefetchAccess::Write
                    } else {
                        crate::prefetch::PrefetchAccess::Read
                    },
                    locality: crate::prefetch::PrefetchLocality::from_u8(locality),
                });
            }

            // ---- Atomics ----
            Inst::AtomicLoad { dst, ty, ord, ptr } => {
                if ty == Ty::I128 {
                    return None;
                }
                out.push(X64Inst::AtomicLoad { dst: self.vreg(dst), ty, ord, ptr: self.vreg(ptr) });
            }
            Inst::AtomicStore { ty, ord, ptr, val } => {
                if ty == Ty::I128 {
                    return None;
                }
                out.push(X64Inst::AtomicStore { ty, ord, ptr: self.vreg(ptr), val: self.vreg(val) });
            }
            Inst::AtomicRmw { dst, ty, op, ord, ptr, val } => {
                if ty == Ty::I128 {
                    return None;
                }
                out.push(X64Inst::AtomicRmw {
                    dst: self.vreg(dst),
                    ty,
                    op,
                    ord,
                    ptr: self.vreg(ptr),
                    val: self.vreg(val),
                });
            }
            Inst::AtomicCas { dst_old, dst_ok, ty, ord, ptr, expected, desired } => {
                if ty == Ty::I128 {
                    return None;
                }
                let exp = self.vreg(expected);
                let old_d = self.vreg(dst_old);
                self.mf.set_hint(exp, RAX);
                self.mf.set_hint(old_d, RAX);
                out.push(X64Inst::Mov { dst: X64Reg::phys(RAX), src: exp, class: X64RegClass::Gpr });
                out.push(X64Inst::AtomicCas {
                    dst_ok: self.vreg(dst_ok),
                    ty,
                    ord,
                    ptr: self.vreg(ptr),
                    desired: self.vreg(desired),
                });
                out.push(X64Inst::Mov { dst: old_d, src: X64Reg::phys(RAX), class: X64RegClass::Gpr });
            }
            Inst::Fence { ord } => {
                out.push(X64Inst::Fence { ord });
            }

            // ---- 128-bit SSE2 / SSE4.1 SIMD (`V128`) ----
            Inst::VecSplat { dst, elem, src } => {
                // Direct 0-cycle `pxor`/`pcmpeqd` for zero/all-ones splat, else 1-insn PC-relative `VecConst128`!
                if let Some((db, di)) = self.def_loc[src.index()]
                    && let Inst::Const { ty, val, .. } = self.f.blocks[db].insts[di]
                    && !matches!(elem, crate::ir::VecElem::F32 | crate::ir::VecElem::F64)
                {
                    let (mask, mul) = match elem {
                        crate::ir::VecElem::I8 => (0xFFu64, 0x0101_0101_0101_0101u64),
                        crate::ir::VecElem::I16 => (0xFFFF, 0x0001_0001_0001_0001),
                        crate::ir::VecElem::I32 => (0xFFFF_FFFF, 0x0000_0001_0000_0001),
                        crate::ir::VecElem::I64 => (u64::MAX, 1),
                        _ => unreachable!(),
                    };
                    let masked = (val & ty.mask_u64()) & mask;
                    if masked == 0 {
                        out.push(X64Inst::VecConst { dst: self.vreg(dst), all_ones: false });
                        return Some(());
                    }
                    if masked == mask {
                        out.push(X64Inst::VecConst { dst: self.vreg(dst), all_ones: true });
                        return Some(());
                    }
                    let w64 = masked.wrapping_mul(mul);
                    out.push(X64Inst::VecConst128 { dst: self.vreg(dst), lo: w64, hi: w64 });
                    return Some(());
                }
                if elem == crate::ir::VecElem::I64
                    && let Some(PairedVec::Load16 { ptr, off, .. }) = self.paired_vec[dst.index()]
                {
                    let mem = self.resolve_mem_addr(bi, ptr, off);
                    out.push(X64Inst::Load { dst: self.vreg(dst), size: X64MemSize::V128, mem });
                    return Some(());
                }
                // `VecSplat(32|64b, VecExtract(vec, lane))` -> 1 XMM-domain `pshufd`/`movddup` (0 `pextrd+movd`)!
                if let Some((vec, lane)) = self.match_splat_from_vec_extract(elem, src) {
                    let is32 = matches!(elem, crate::ir::VecElem::I32 | crate::ir::VecElem::F32);
                    let fe = if is32 { crate::ir::VecElem::F32 } else { crate::ir::VecElem::F64 };
                    if !is32 && lane == 0 && self.vec_lo64_only[dst.index()] {
                        out.push(X64Inst::Mov { dst: self.vreg(dst), src: self.vreg(vec), class: X64RegClass::Xmm });
                    } else if lane == 0 {
                        out.push(X64Inst::VecSplat { dst: self.vreg(dst), elem: fe, src: self.vreg(vec) });
                    } else {
                        out.push(X64Inst::VecExtract { dst: self.vreg(dst), elem: fe, vec: self.vreg(vec), lane });
                    }
                    return Some(());
                }
                if elem == crate::ir::VecElem::I64 && self.vec_lo64_only[dst.index()] {
                    if let Some(mem) = self.resolve_fused_load_mem(bi, src) {
                        out.push(X64Inst::Load { dst: self.vreg(dst), size: X64MemSize::F64, mem });
                    } else {
                        out.push(X64Inst::MovGprXmm {
                            dst: self.vreg(dst),
                            src: self.vreg(src),
                            is64: true,
                            to_xmm: true,
                        });
                    }
                    return Some(());
                }
                // `VecSplat(I32|F32, lo32/hi32(Load(I64, ptr, off)))` -> direct `movss + pshufd $0` (0 GPR->XMM)!
                if matches!(elem, crate::ir::VecElem::I32 | crate::ir::VecElem::F32)
                    && let Some((_, _, ptr, eff_off)) = self.match_splat32_from_load64(bi, ii, src)
                {
                    let mem = self.resolve_mem_addr(bi, ptr, eff_off);
                    let tmp = self.mf.new_vreg(X64RegClass::Xmm);
                    out.push(X64Inst::Load { dst: tmp, size: X64MemSize::F32, mem });
                    out.push(X64Inst::VecSplat { dst: self.vreg(dst), elem: crate::ir::VecElem::F32, src: tmp });
                    return Some(());
                }
                // `VecExtract(F32, lane != 0)` emits `pshufd $(l * 0x55)` and `VecExtract(F64, lane == 1)` emits
                // `pshufd $0xEE`, so both are ALREADY splatted across all lanes -> 0-cost `Mov`!
                let src_clean = self.strip_copies(src);
                if matches!(elem, crate::ir::VecElem::F32 | crate::ir::VecElem::F64)
                    && let Some((db, di)) = self.def_loc.get(src_clean.index()).copied().flatten()
                    && let Inst::VecExtract { elem: e2, lane, .. } = self.f.blocks[db].insts[di]
                    && e2 == elem
                    && ((elem == crate::ir::VecElem::F32 && (lane & 3) != 0)
                        || (elem == crate::ir::VecElem::F64 && (lane & 1) == 1))
                {
                    out.push(X64Inst::Mov { dst: self.vreg(dst), src: self.vreg(src), class: X64RegClass::Xmm });
                    return Some(());
                }
                out.push(X64Inst::VecSplat { dst: self.vreg(dst), elem, src: self.vreg(src) });
            }
            Inst::VecLoad { dst, ptr, off } => {
                let mem = self.resolve_mem_addr(bi, ptr, off);
                out.push(X64Inst::Load { dst: self.vreg(dst), size: X64MemSize::V128, mem });
            }
            Inst::VecStore { ptr, off, val } => {
                let mem = self.resolve_mem_addr(bi, ptr, off);
                out.push(X64Inst::Store { src: self.vreg(val), size: X64MemSize::V128, mem });
            }
            Inst::VecBin { dst, elem, op, lhs, rhs } => {
                let d = self.vreg(dst);
                if op == VecBinOp::Or
                    && let Some((src, ror_amt)) = self.match_swar_vec_rot_i32(lhs, rhs)
                {
                    let pshufb = self.target.has(super::X64Features::SSSE3) && matches!(ror_amt & 31, 8 | 16 | 24);
                    out.push(X64Inst::VecRot32Imm { dst: d, src: self.vreg(src), ror_amt, pshufb });
                    return Some(());
                }
                if op == VecBinOp::Xor
                    && let Some((a, b)) = self.match_swar_vec_add_i32(lhs, rhs)
                {
                    out.push(X64Inst::VecBin {
                        dst: d,
                        elem: crate::ir::VecElem::I32,
                        op: VecBinOp::Add,
                        lhs: self.vreg(a),
                        rhs: self.vreg(b),
                    });
                    return Some(());
                }
                if op == VecBinOp::And
                    && let Some((sh_op, src)) = self.match_swar_vec_shift_i32(lhs, rhs)
                {
                    out.push(X64Inst::VecUn {
                        dst: d,
                        elem: crate::ir::VecElem::I32,
                        op: sh_op,
                        src: self.vreg(src),
                    });
                    return Some(());
                }
                if op == VecBinOp::And
                    && self.paired_vec[dst.index()].is_none()
                    && self.paired_hi_to_lo[dst.index()].is_none()
                    && let Some((not_src, other)) = self.resolve_fused_vec_and_not(bi, lhs, rhs)
                {
                    out.push(X64Inst::VecAndNot { dst: d, not_lhs: self.vreg(not_src), rhs: self.vreg(other) });
                    return Some(());
                }
                if super::regalloc::can_fold_vec_bin_mem(self.target.features, elem, op) {
                    if let Some(mem) = self.resolve_fused_aligned16_vec_load(bi, rhs) {
                        out.push(X64Inst::VecBinMem { dst: d, elem, op, lhs: self.vreg(lhs), mem });
                        return Some(());
                    }
                    let comm = X64Inst::vec_bin_is_comm(op);
                    if comm && let Some(mem) = self.resolve_fused_aligned16_vec_load(bi, lhs) {
                        out.push(X64Inst::VecBinMem { dst: d, elem, op, lhs: self.vreg(rhs), mem });
                        return Some(());
                    }
                } else if op == VecBinOp::CmLtS
                    && super::regalloc::can_fold_vec_bin_mem(self.target.features, elem, VecBinOp::CmGtS)
                    && let Some(mem) = self.resolve_fused_aligned16_vec_load(bi, lhs)
                {
                    out.push(X64Inst::VecBinMem { dst: d, elem, op: VecBinOp::CmGtS, lhs: self.vreg(rhs), mem });
                    return Some(());
                }
                out.push(X64Inst::VecBin {
                    dst: d,
                    elem,
                    op,
                    lhs: self.vreg(lhs),
                    rhs: self.vreg(rhs),
                });
            }
            Inst::VecUn { dst, elem, op, src } => {
                out.push(X64Inst::VecUn { dst: self.vreg(dst), elem, op, src: self.vreg(src) });
            }
            Inst::VecBsl { dst, mask, tval, fval } => {
                if self.is_byte_uniform_vec_mask(mask) {
                    let m = self.vreg(mask);
                    self.mf.set_hint(m, 0);
                    out.push(X64Inst::Mov { dst: X64Reg::phys(0), src: m, class: X64RegClass::Xmm });
                    out.push(X64Inst::VecBlendv {
                        dst: self.vreg(dst),
                        fval: self.vreg(fval),
                        tval: self.vreg(tval),
                    });
                } else {
                    out.push(X64Inst::VecBsl {
                        dst: self.vreg(dst),
                        mask: self.vreg(mask),
                        tval: self.vreg(tval),
                        fval: self.vreg(fval),
                    });
                }
            }
            Inst::VecExtract { dst, elem, vec, lane, .. } => {
                if lane == 0 && matches!(elem, crate::ir::VecElem::F32 | crate::ir::VecElem::F64) {
                    out.push(X64Inst::Mov { dst: self.vreg(dst), src: self.vreg(vec), class: X64RegClass::Xmm });
                } else {
                    out.push(X64Inst::VecExtract { dst: self.vreg(dst), elem, vec: self.vreg(vec), lane });
                }
            }
            Inst::VecInsert { dst, elem, vec, lane, val } => {
                if self.vec_lane_already_holds(vec, elem, lane, val) {
                    out.push(X64Inst::Mov { dst: self.vreg(dst), src: self.vreg(vec), class: X64RegClass::Xmm });
                    return Some(());
                }
                if let Some((ptr, off0, _)) = self.match_vec_pack_4x32_load(bi, ii, elem, vec, lane, val, true) {
                    let mem = self.resolve_mem_addr(bi, ptr, off0);
                    out.push(X64Inst::Load { dst: self.vreg(dst), size: X64MemSize::V128, mem });
                    return Some(());
                }
                if let Some((w0, w1)) = self.match_vec_pack_from_u64_pair(elem, vec, lane, val) {
                    let d = self.vreg(dst);
                    let x0 = self.mf.new_vreg(X64RegClass::Xmm);
                    out.push(X64Inst::MovGprXmm { dst: x0, src: self.vreg(w0), is64: true, to_xmm: true });
                    if self.target.has(super::X64Features::SSE41) {
                        out.push(X64Inst::VecInsert {
                            dst: d,
                            elem: crate::ir::VecElem::I64,
                            vec: x0,
                            lane: 1,
                            val: self.vreg(w1),
                        });
                    } else {
                        let x1 = self.mf.new_vreg(X64RegClass::Xmm);
                        out.push(X64Inst::MovGprXmm { dst: x1, src: self.vreg(w1), is64: true, to_xmm: true });
                        out.push(X64Inst::VecUnpackLo64 { dst: d, lo: x0, hi: x1 });
                    }
                    return Some(());
                }
                out.push(X64Inst::VecInsert {
                    dst: self.vreg(dst),
                    elem,
                    vec: self.vreg(vec),
                    lane,
                    val: self.vreg(val),
                });
            }
            Inst::VecReduceAdd { dst, elem, vec, .. } => {
                out.push(X64Inst::VecReduceAdd { dst: self.vreg(dst), elem, vec: self.vreg(vec) });
            }
            Inst::VecAnyTrue { dst, vec } => {
                let is_mask = self.is_byte_uniform_vec_mask(vec);
                if !is_mask && self.target.has(super::X64Features::SSE41) {
                    // SSE4.1 2-insn `ptest v, v; setne dst` (0 scratch XMM vs 4-insn SSE2 sequence!).
                    out.push(X64Inst::PTest { vec: self.vreg(vec) });
                    out.push(X64Inst::SetCc { dst: self.vreg(dst), cc: X64Cc::Ne });
                } else {
                    out.push(X64Inst::VecAnyTrue { dst: self.vreg(dst), vec: self.vreg(vec), is_mask });
                }
            }
            Inst::VecFirstTrue { dst, elem, mask } => {
                out.push(X64Inst::VecFirstTrue { dst: self.vreg(dst), elem, mask: self.vreg(mask) });
            }
            Inst::VecTbl { dst, table, idx } => {
                if let Some(inner) = self.match_vec_tbl_strip_0x8f_mask(idx) {
                    out.push(X64Inst::VecTbl {
                        dst: self.vreg(dst),
                        table: self.vreg(table),
                        idx: self.vreg(inner),
                        idx_lt16: true,
                    });
                    return Some(());
                }
                let idx_lt16 = self.vec_tbl_idx_is_pshufb_exact(idx);
                out.push(X64Inst::VecTbl {
                    dst: self.vreg(dst),
                    table: self.vreg(table),
                    idx: self.vreg(idx),
                    idx_lt16,
                });
            }

            Inst::VecConst { dst, lo, hi } => {
                let d = self.vreg(dst);
                if lo == 0 && hi == 0 {
                    out.push(X64Inst::VecConst { dst: d, all_ones: false });
                } else if lo == u64::MAX && hi == u64::MAX {
                    out.push(X64Inst::VecConst { dst: d, all_ones: true });
                } else {
                    out.push(X64Inst::VecConst128 { dst: d, lo, hi });
                }
            }

            // Never created for x86-64: `vectorize::target::supports` does not offer them.
            Inst::VecLow { .. }
            | Inst::VecReduce { .. }
            | Inst::VecExt { .. } => return None,

            // ---- SysV AMD64 Call ----
            Inst::Call(ci) => {
                self.mf.has_calls = true;
                let mut arg_moves: Vec<X64CopyMove> = Vec::new();
                let mut arg_gpr_mask = 0u16;
                let mut arg_xmm_mask = 0u16;

                // 1. Store outgoing stack arguments first (`[rsp + off]`).
                for &(reg, ty, val) in &ci.args {
                    if let AbiReg::Stack { off, .. } = reg {
                        if ty == Ty::I128 {
                            out.push(X64Inst::Store {
                                src: self.vreg(val),
                                size: X64MemSize::U64,
                                mem: X64Mem::StackArg { off },
                            });
                            out.push(X64Inst::Store {
                                src: self.vhi(val),
                                size: X64MemSize::U64,
                                mem: X64Mem::StackArg { off: off + 8 },
                            });
                            self.mf.out_args = self.mf.out_args.max(off + 16);
                        } else if let Some(c) = self.const_gpr_val(val, ty)
                            && let Some(imm) = Self::fit_mem_imm(ty, c)
                        {
                            out.push(X64Inst::StoreImm {
                                size: X64MemSize::from_ty(ty),
                                mem: X64Mem::StackArg { off },
                                imm,
                            });
                            self.mf.out_args = self.mf.out_args.max(off + ty.bytes());
                        } else {
                            out.push(X64Inst::Store {
                                src: self.vreg(val),
                                size: X64MemSize::from_ty(ty),
                                mem: X64Mem::StackArg { off },
                            });
                            self.mf.out_args = self.mf.out_args.max(off + ty.bytes());
                        }
                    }
                }

                // 2. Map register arguments (`SYSV_ARG_GPRS` + `SYSV_ARG_XMMS`), applying I-02 Context Register Pinning!
                let boundary_site = self.pin_info.boundary_site_at(BlockId(bi as u32), ii);
                let drop_pin_gpr = if let Some(site) = boundary_site {
                    let pin_r = site.reg.phys_reg();
                    arg_moves.push(X64CopyMove {
                        dst: X64Reg::phys(pin_r),
                        src: self.vreg(site.ctx_arg),
                        class: X64RegClass::Gpr,
                    });
                    arg_gpr_mask |= 1u16 << pin_r;
                    Some(site.callee_param_gpr)
                } else if let CallTarget::Direct(callee) = ci.target
                    && let Some(plan) = self.ctx_pin
                    && let Some(dg) = plan.should_drop_arg(self.f.func_id, callee)
                {
                    if let Some((pin_r, _, _)) = self.pin_info.pinned_param {
                        arg_gpr_mask |= 1u16 << pin_r;
                    }
                    Some(dg)
                } else {
                    None
                };
                // I-02 Phase 6: keep pinned global/TLS base register live into direct `PinnedCallee` calls
                // (prevents dead-def elimination of `BoundaryRoot` entry `GlobalAddr`/`TlsAddr`/`Mov(r13, rax)`!).
                if let Some(gsite) = self.pin_info.global_pins.boundary_site_at(BlockId(bi as u32), ii) {
                    arg_gpr_mask |= 1u16 << gsite.reg.phys_reg();
                } else if let CallTarget::Direct(callee) = ci.target
                    && let Some(plan) = self.ctx_pin
                    && let Some((_, preg)) = plan.global_base_info_for(callee).pinned_global
                {
                    arg_gpr_mask |= 1u16 << preg.phys_reg();
                }
                for &(reg, ty, val) in &ci.args {
                    if let AbiReg::Gpr(k) = reg
                        && Some(k) == drop_pin_gpr
                    {
                        continue;
                    }
                    match reg {
                        AbiReg::Gpr(k) => {
                            if ty == Ty::I128 {
                                if (k as usize) + 1 >= SYSV_ARG_GPRS.len() {
                                    return None;
                                }
                                let r0 = SYSV_ARG_GPRS[k as usize];
                                let r1 = SYSV_ARG_GPRS[k as usize + 1];
                                self.mf.set_hint(self.vreg(val), r0);
                                self.mf.set_hint(self.vhi(val), r1);
                                arg_moves.push(X64CopyMove {
                                    dst: X64Reg::phys(r0),
                                    src: self.vreg(val),
                                    class: X64RegClass::Gpr,
                                });
                                arg_moves.push(X64CopyMove {
                                    dst: X64Reg::phys(r1),
                                    src: self.vhi(val),
                                    class: X64RegClass::Gpr,
                                });
                                arg_gpr_mask |= (1u16 << r0) | (1u16 << r1);
                            } else {
                                let &r = SYSV_ARG_GPRS.get(k as usize)?;
                                let src = self.arg_reg(out, &ci.target, val, ty);
                                self.mf.set_hint(src, r);
                                arg_moves.push(X64CopyMove { dst: X64Reg::phys(r), src, class: X64RegClass::Gpr });
                                arg_gpr_mask |= 1u16 << r;
                            }
                        }
                        AbiReg::GprSext(k) => {
                            let &r = SYSV_ARG_GPRS.get(k as usize)?;
                            let ext = self.clean_narrow(out, val, ty, true);
                            self.mf.set_hint(ext, r);
                            arg_moves.push(X64CopyMove { dst: X64Reg::phys(r), src: ext, class: X64RegClass::Gpr });
                            arg_gpr_mask |= 1u16 << r;
                        }
                        AbiReg::Fpr(k) => {
                            let &r = SYSV_ARG_XMMS.get(k as usize)?;
                            self.mf.set_hint(self.vreg(val), r);
                            arg_moves.push(X64CopyMove {
                                dst: X64Reg::phys(r),
                                src: self.vreg(val),
                                class: X64RegClass::Xmm,
                            });
                            arg_xmm_mask |= 1u16 << r;
                        }
                        AbiReg::Stack { .. } => {}
                    }
                }

                // 3. Pin indirect target to `R10` (caller-saved outside `SYSV_ARG_GPRS` and `SCRATCH_GPR=R11`!).
                let target = match ci.target {
                    CallTarget::Direct(fid) => X64CallTarget::Direct(fid),
                    CallTarget::Ext(imp) => X64CallTarget::Ext(imp),
                    CallTarget::Indirect(v) => {
                        self.mf.set_hint(self.vreg(v), R10);
                        arg_moves.push(X64CopyMove {
                            dst: X64Reg::phys(R10),
                            src: self.vreg(v),
                            class: X64RegClass::Gpr,
                        });
                        arg_gpr_mask |= 1u16 << R10;
                        X64CallTarget::Indirect(X64Reg::phys(R10))
                    }
                };

                if let Some(lp) = ci.lpad {
                    let lpad_copies = self.edge_phi_copies(bi, lp);
                    if !lpad_copies.is_empty() {
                        out.push(X64Inst::ParCopy(lpad_copies));
                    }
                }
                if !arg_moves.is_empty() {
                    out.push(X64Inst::ParCopy(arg_moves));
                }
                // SysV AMD64 variadic ABI: external calls expect `%al` = number of XMM vector args passed.
                if matches!(ci.target, CallTarget::Ext(_)) {
                    let n_xmm = arg_xmm_mask.count_ones() as u64;
                    out.push(X64Inst::MovImm { dst: X64Reg::phys(RAX), is64: false, val: n_xmm });
                    arg_gpr_mask |= 1u16 << RAX;
                }

                let mut ret_moves: Vec<X64CopyMove> = Vec::new();
                let mut ret_gpr_mask = 0u16;
                let mut ret_xmm_mask = 0u16;
                for &(reg, ty, val) in &ci.rets {
                    match reg {
                        AbiReg::Gpr(k) | AbiReg::GprSext(k) => {
                            if ty == Ty::I128 {
                                if k != 0 {
                                    return None;
                                }
                                self.mf.set_hint(self.vreg(val), RAX);
                                self.mf.set_hint(self.vhi(val), RDX);
                                ret_moves.push(X64CopyMove {
                                    dst: self.vreg(val),
                                    src: X64Reg::phys(RAX),
                                    class: X64RegClass::Gpr,
                                });
                                ret_moves.push(X64CopyMove {
                                    dst: self.vhi(val),
                                    src: X64Reg::phys(RDX),
                                    class: X64RegClass::Gpr,
                                });
                                ret_gpr_mask |= (1u16 << RAX) | (1u16 << RDX);
                            } else {
                                let &r = SYSV_RET_GPRS.get(k as usize)?;
                                self.mf.set_hint(self.vreg(val), r);
                                ret_moves.push(X64CopyMove {
                                    dst: self.vreg(val),
                                    src: X64Reg::phys(r),
                                    class: X64RegClass::Gpr,
                                });
                                ret_gpr_mask |= 1u16 << r;
                            }
                        }
                        AbiReg::Fpr(k) => {
                            let &r = SYSV_RET_XMMS.get(k as usize)?;
                            self.mf.set_hint(self.vreg(val), r);
                            ret_moves.push(X64CopyMove {
                                dst: self.vreg(val),
                                src: X64Reg::phys(r),
                                class: X64RegClass::Xmm,
                            });
                            ret_xmm_mask |= 1u16 << r;
                        }
                        AbiReg::Stack { .. } => return None,
                    }
                }

                out.push(X64Inst::Call {
                    target,
                    arg_gpr_mask,
                    arg_xmm_mask,
                    ret_gpr_mask,
                    ret_xmm_mask,
                    clobber_gpr: CALLER_SAVED_GPR_MASK,
                    clobber_xmm: CALLER_SAVED_XMM_MASK,
                    lpad: ci.lpad.map(|b| b.0),
                    lpad_catch: ci.lpad_catch,
                });
                if let Some(lp) = ci.lpad {
                    self.mf.blocks[bi].succs.push(lp.0);
                }
                if !ret_moves.is_empty() {
                    out.push(X64Inst::ParCopy(ret_moves));
                }
            }
        }
        Some(())
    }

    fn make_idx_mem(&mut self, out: &mut Vec<X64Inst>, base: Val, idx: Val, scale: u8) -> Option<X64Mem> {
        if scale <= 3 {
            Some(X64Mem::Sib { base: self.vreg(base), idx: self.vreg(idx), scale: 1u8 << scale, disp: 0 })
        } else if scale == 4 {
            let sh = self.mf.new_vreg(X64RegClass::Gpr);
            out.push(X64Inst::ShiftImm { dst: sh, is64: true, op: X64ShiftOp::Shl, lhs: self.vreg(idx), amt: 4 });
            Some(X64Mem::Sib { base: self.vreg(base), idx: sh, scale: 1, disp: 0 })
        } else {
            None
        }
    }

    fn select_i128_bin(&mut self, out: &mut Vec<X64Inst>, dst: Val, op: IntBinOp, lhs: Val, rhs: Val) -> Option<()> {
        self.select_i128_bin_regs(out, dst, op, self.vreg(lhs), self.vhi(lhs), self.vreg(rhs), self.vhi(rhs))
    }

    #[allow(clippy::too_many_arguments)]
    fn select_i128_bin_regs(
        &mut self,
        out: &mut Vec<X64Inst>,
        dst: Val,
        op: IntBinOp,
        l_lo: X64Reg,
        l_hi: X64Reg,
        r_lo: X64Reg,
        r_hi: X64Reg,
    ) -> Option<()> {
        let d_lo = self.vreg(dst);
        let d_hi = self.vhi(dst);
        match op {
            IntBinOp::Add => {
                out.push(X64Inst::Alu { dst: d_lo, is64: true, op: X64AluOp::Add, lhs: l_lo, rhs: r_lo });
                out.push(X64Inst::AdcSbb { dst: d_hi, is64: true, is_sub: false, lhs: l_hi, rhs: r_hi });
            }
            IntBinOp::Sub => {
                out.push(X64Inst::Alu { dst: d_lo, is64: true, op: X64AluOp::Sub, lhs: l_lo, rhs: r_lo });
                out.push(X64Inst::AdcSbb { dst: d_hi, is64: true, is_sub: true, lhs: l_hi, rhs: r_hi });
            }
            IntBinOp::And | IntBinOp::Or | IntBinOp::Xor => {
                let aop = match op {
                    IntBinOp::And => X64AluOp::And,
                    IntBinOp::Or => X64AluOp::Or,
                    IntBinOp::Xor => X64AluOp::Xor,
                    _ => unreachable!(),
                };
                out.push(X64Inst::Alu { dst: d_lo, is64: true, op: aop, lhs: l_lo, rhs: r_lo });
                out.push(X64Inst::Alu { dst: d_hi, is64: true, op: aop, lhs: l_hi, rhs: r_hi });
            }
            IntBinOp::Mul => {
                // `(lo, hi) = (l_lo * r_lo)_128 + ((l_lo * r_hi + l_hi * r_lo) << 64)`.
                let mul_hi = self.mf.new_vreg(X64RegClass::Gpr);
                if self.target.has(super::X64Features::BMI2) {
                    self.mf.set_hint(l_lo, RDX);
                    out.push(X64Inst::Mov { dst: X64Reg::phys(RDX), src: l_lo, class: X64RegClass::Gpr });
                    out.push(X64Inst::Mulx { dst_hi: mul_hi, dst_lo: Some(d_lo), is64: true, rhs: r_lo });
                } else {
                    out.push(X64Inst::Mov { dst: X64Reg::phys(RAX), src: l_lo, class: X64RegClass::Gpr });
                    out.push(X64Inst::MulHi { is64: true, signed: false, rhs: r_lo });
                    out.push(X64Inst::Mov { dst: d_lo, src: X64Reg::phys(RAX), class: X64RegClass::Gpr });
                    out.push(X64Inst::Mov { dst: mul_hi, src: X64Reg::phys(RDX), class: X64RegClass::Gpr });
                }
                let c1 = self.mf.new_vreg(X64RegClass::Gpr);
                let c2 = self.mf.new_vreg(X64RegClass::Gpr);
                let s1 = self.mf.new_vreg(X64RegClass::Gpr);
                out.push(X64Inst::Imul { dst: c1, is64: true, lhs: l_lo, rhs: r_hi });
                out.push(X64Inst::Imul { dst: c2, is64: true, lhs: l_hi, rhs: r_lo });
                out.push(X64Inst::Alu { dst: s1, is64: true, op: X64AluOp::Add, lhs: mul_hi, rhs: c1 });
                out.push(X64Inst::Alu { dst: d_hi, is64: true, op: X64AluOp::Add, lhs: s1, rhs: c2 });
            }
            _ => return None,
        }
        Some(())
    }

    fn select_i128_cmp(&mut self, out: &mut Vec<X64Inst>, dst: Val, op: ICmpOp, lhs: Val, rhs: Val) -> Option<()> {
        self.select_i128_cmp_regs(out, dst, op, self.vreg(lhs), self.vhi(lhs), self.vreg(rhs), self.vhi(rhs))
    }

    #[allow(clippy::too_many_arguments)]
    fn select_i128_cmp_regs(
        &mut self,
        out: &mut Vec<X64Inst>,
        dst: Val,
        op: ICmpOp,
        l_lo: X64Reg,
        l_hi: X64Reg,
        r_lo: X64Reg,
        r_hi: X64Reg,
    ) -> Option<()> {
        let d = self.vreg(dst);
        match op {
            ICmpOp::Eq | ICmpOp::Ne => {
                let x0 = self.mf.new_vreg(X64RegClass::Gpr);
                let x1 = self.mf.new_vreg(X64RegClass::Gpr);
                let comb = self.mf.new_vreg(X64RegClass::Gpr);
                out.push(X64Inst::Alu { dst: x0, is64: true, op: X64AluOp::Xor, lhs: l_lo, rhs: r_lo });
                out.push(X64Inst::Alu { dst: x1, is64: true, op: X64AluOp::Xor, lhs: l_hi, rhs: r_hi });
                out.push(X64Inst::Alu { dst: comb, is64: true, op: X64AluOp::Or, lhs: x0, rhs: x1 });
                out.push(X64Inst::Test { is64: true, lhs: comb, rhs: comb });
                out.push(X64Inst::SetCc { dst: d, cc: if op == ICmpOp::Eq { X64Cc::E } else { X64Cc::Ne } });
            }
            ICmpOp::ULt | ICmpOp::UGe | ICmpOp::SLt | ICmpOp::SGe => {
                // `sub l_lo, r_lo; sbb l_hi, r_hi` sets CF/SF/OF identically to 128-bit comparison!
                let t_lo = self.mf.new_vreg(X64RegClass::Gpr);
                let t_hi = self.mf.new_vreg(X64RegClass::Gpr);
                out.push(X64Inst::Alu { dst: t_lo, is64: true, op: X64AluOp::Sub, lhs: l_lo, rhs: r_lo });
                out.push(X64Inst::AdcSbb { dst: t_hi, is64: true, is_sub: true, lhs: l_hi, rhs: r_hi });
                out.push(X64Inst::SetCc { dst: d, cc: X64Cc::from_icmp(op) });
            }
            ICmpOp::UGt | ICmpOp::ULe | ICmpOp::SGt | ICmpOp::SLe => {
                // Swap operands: `l > r` <=> `r < l`, `l <= r` <=> `r >= l`.
                let swapped = match op {
                    ICmpOp::UGt => ICmpOp::ULt,
                    ICmpOp::ULe => ICmpOp::UGe,
                    ICmpOp::SGt => ICmpOp::SLt,
                    ICmpOp::SLe => ICmpOp::SGe,
                    _ => unreachable!(),
                };
                let t_lo = self.mf.new_vreg(X64RegClass::Gpr);
                let t_hi = self.mf.new_vreg(X64RegClass::Gpr);
                out.push(X64Inst::Alu { dst: t_lo, is64: true, op: X64AluOp::Sub, lhs: r_lo, rhs: l_lo });
                out.push(X64Inst::AdcSbb { dst: t_hi, is64: true, is_sub: true, lhs: r_hi, rhs: l_hi });
                out.push(X64Inst::SetCc { dst: d, cc: X64Cc::from_icmp(swapped) });
            }
        }
        Some(())
    }

    fn edge_phi_copies(&self, src_bi: usize, dst_bb: BlockId) -> Vec<X64CopyMove> {
        let src_id = BlockId(src_bi as u32);
        let mut moves = Vec::new();
        for phi in &self.f.blocks[dst_bb.index()].phis {
            if let Some(&(_, arg_val)) = phi.args.iter().find(|&&(p, _)| p == src_id) {
                if phi.ty == Ty::I128 {
                    moves.push(X64CopyMove {
                        dst: self.vreg(phi.dst),
                        src: self.vreg(arg_val),
                        class: X64RegClass::Gpr,
                    });
                    moves.push(X64CopyMove {
                        dst: self.vhi(phi.dst),
                        src: self.vhi(arg_val),
                        class: X64RegClass::Gpr,
                    });
                } else {
                    let class = if matches!(phi.ty, Ty::F32 | Ty::F64 | Ty::V128) {
                        X64RegClass::Xmm
                    } else {
                        X64RegClass::Gpr
                    };
                    moves.push(X64CopyMove { dst: self.vreg(phi.dst), src: self.vreg(arg_val), class });
                }
            }
        }
        moves
    }

    /// Resolves a branch edge `(bi -> target)`, inserting a split block iff `target` has Phis AND `bi` has multiple
    /// outgoing edges (sound critical-edge splitting for SSA Phi destruction!).
    fn resolve_branch_target(&mut self, bi: usize, target: BlockId, is_multi_succ: bool) -> u32 {
        let moves = self.edge_phi_copies(bi, target);
        if moves.is_empty() || !is_multi_succ {
            return target.0;
        }
        let split_id = self.mf.blocks.len() as u32;
        let loop_depth = self.mf.blocks[bi].loop_depth.min(self.mf.blocks[target.index()].loop_depth);
        let is_cold = self.mf.blocks[bi].is_cold || self.mf.blocks[target.index()].is_cold;
        self.mf.blocks.push(X64Block {
            insts: vec![X64Inst::ParCopy(moves), X64Inst::Jmp(target.0)],
            succs: vec![target.0],
            loop_depth,
            is_cold,
        });
        split_id
    }

    fn build_sparse_switch_block(
        &mut self,
        cases: &[(u64, u32)],
        v: X64Reg,
        is64: bool,
        def_tgt: u32,
        loop_depth: u16,
        is_cold: bool,
    ) -> u32 {
        let mut insts = Vec::new();
        let mut succs = Vec::new();
        self.emit_sparse_switch_bsearch(cases, v, is64, def_tgt, loop_depth, is_cold, &mut insts, &mut succs);
        let blk_id = self.mf.blocks.len() as u32;
        self.mf.blocks.push(X64Block { insts, succs, loop_depth, is_cold });
        blk_id
    }

    fn emit_sparse_switch_bsearch(
        &mut self,
        cases: &[(u64, u32)],
        v: X64Reg,
        is64: bool,
        def_tgt: u32,
        loop_depth: u16,
        is_cold: bool,
        out: &mut Vec<X64Inst>,
        succs: &mut Vec<u32>,
    ) {
        if cases.len() <= 3 {
            for &(cv, tgt) in cases {
                if cv == 0 {
                    out.push(X64Inst::Test { is64, lhs: v, rhs: v });
                } else if let Some(c32) = fit_i32(cv, is64) {
                    out.push(X64Inst::CmpImm { is64, lhs: v, imm: c32 });
                } else {
                    let cr = self.mat_imm(out, is64, cv);
                    out.push(X64Inst::Cmp { is64, lhs: v, rhs: cr });
                }
                out.push(X64Inst::Jcc { cc: X64Cc::E, target: tgt });
                if !succs.contains(&tgt) {
                    succs.push(tgt);
                }
            }
            out.push(X64Inst::Jmp(def_tgt));
            if !succs.contains(&def_tgt) {
                succs.push(def_tgt);
            }
            return;
        }
        let mid = cases.len() / 2;
        let (mid_cv, mid_tgt) = cases[mid];
        let lo_id = self.build_sparse_switch_block(&cases[..mid], v, is64, def_tgt, loop_depth, is_cold);
        let hi_id = self.build_sparse_switch_block(&cases[mid + 1..], v, is64, def_tgt, loop_depth, is_cold);
        if let Some(c32) = fit_i32(mid_cv, is64) {
            out.push(X64Inst::CmpImm { is64, lhs: v, imm: c32 });
        } else {
            let cr = self.mat_imm(out, is64, mid_cv);
            out.push(X64Inst::Cmp { is64, lhs: v, rhs: cr });
        }
        out.push(X64Inst::Jcc { cc: X64Cc::E, target: mid_tgt });
        out.push(X64Inst::Jcc { cc: X64Cc::B, target: lo_id });
        out.push(X64Inst::Jmp(hi_id));
        for t in [mid_tgt, lo_id, hi_id] {
            if !succs.contains(&t) {
                succs.push(t);
            }
        }
    }

    fn select_term(&mut self, bi: usize, term: Terminator, out: &mut Vec<X64Inst>) -> Option<()> {
        match term {
            Terminator::Jump(target) => {
                let moves = self.edge_phi_copies(bi, target);
                if !moves.is_empty() {
                    out.push(X64Inst::ParCopy(moves));
                }
                out.push(X64Inst::Jmp(target.0));
                self.mf.blocks[bi].succs.push(target.0);
            }
            Terminator::BrIf { cond, then_bb, else_bb } => {
                if then_bb == else_bb {
                    let moves = self.edge_phi_copies(bi, then_bb);
                    if !moves.is_empty() {
                        out.push(X64Inst::ParCopy(moves));
                    }
                    out.push(X64Inst::Jmp(then_bb.0));
                    self.mf.blocks[bi].succs.push(then_bb.0);
                    return Some(());
                }
                let t_tgt = self.resolve_branch_target(bi, then_bb, true);
                let e_tgt = self.resolve_branch_target(bi, else_bb, true);
                if let Some((cb, ci)) = self.def_loc[cond.index()]
                    && cb == bi
                    && self.fused[bi][ci]
                {
                    match self.f.blocks[bi].insts[ci] {
                        Inst::ICmp { ty, op, lhs, rhs, .. } => {
                            let cc = self.emit_icmp_flags(out, ty, op, lhs, rhs);
                            out.push(X64Inst::Jcc { cc, target: t_tgt });
                            out.push(X64Inst::Jmp(e_tgt));
                        }
                        Inst::ICmpImm { ty, op, lhs, imm, .. } => {
                            let cc = self.emit_icmp_imm_flags(bi, out, ty, op, lhs, imm);
                            out.push(X64Inst::Jcc { cc, target: t_tgt });
                            out.push(X64Inst::Jmp(e_tgt));
                        }
                        Inst::FCmp { ty, op, lhs, rhs, .. } => {
                            let (l, r, eff_op) = match op {
                                crate::ir::FCmpOp::Lt => (rhs, lhs, crate::ir::FCmpOp::Gt),
                                crate::ir::FCmpOp::Le => (rhs, lhs, crate::ir::FCmpOp::Ge),
                                _ => (lhs, rhs, op),
                            };
                            if let Some(mem) = self.resolve_fused_load_mem(bi, r) {
                                out.push(X64Inst::UComiMem { is64: ty == Ty::F64, lhs: self.vreg(l), mem });
                            } else {
                                out.push(X64Inst::UComi { is64: ty == Ty::F64, lhs: self.vreg(l), rhs: self.vreg(r) });
                            }
                            out.push(X64Inst::JmpFcc { op: eff_op, target: t_tgt });
                            out.push(X64Inst::Jmp(e_tgt));
                        }
                        Inst::IntBinImm { ty, op: IntBinOp::And | IntBinOp::LShr | IntBinOp::AShr, .. }
                        | Inst::IntBin { ty, op: IntBinOp::And | IntBinOp::Or, .. } => {
                            let cc = self.emit_icmp_imm_flags(bi, out, ty, ICmpOp::Ne, cond, 0);
                            out.push(X64Inst::Jcc { cc, target: t_tgt });
                            out.push(X64Inst::Jmp(e_tgt));
                        }
                        Inst::VecAnyTrue { vec, .. } => {
                            out.push(X64Inst::PTest { vec: self.vreg(vec) });
                            out.push(X64Inst::Jcc { cc: X64Cc::Ne, target: t_tgt });
                            out.push(X64Inst::Jmp(e_tgt));
                        }
                        _ => unreachable!(),
                    }
                } else {
                    let c = self.clean_narrow(out, cond, self.f.val_ty[cond.index()], false);
                    out.push(X64Inst::Test { is64: false, lhs: c, rhs: c });
                    out.push(X64Inst::Jcc { cc: X64Cc::Ne, target: t_tgt });
                    out.push(X64Inst::Jmp(e_tgt));
                }
                self.mf.blocks[bi].succs.push(t_tgt);
                self.mf.blocks[bi].succs.push(e_tgt);
            }
            Terminator::BrICmp { op, ty, lhs, rhs, then_bb, else_bb } => {
                if ty == Ty::I128 {
                    let tmp = self.mf.new_vreg(X64RegClass::Gpr);
                    let l_lo = self.vreg(lhs);
                    let l_hi = self.vhi(lhs);
                    let r_lo = self.vreg(rhs);
                    let r_hi = self.vhi(rhs);
                    let t_tgt = self.resolve_branch_target(bi, then_bb, true);
                    let e_tgt = self.resolve_branch_target(bi, else_bb, true);
                    match op {
                        ICmpOp::Eq | ICmpOp::Ne => {
                            let x0 = self.mf.new_vreg(X64RegClass::Gpr);
                            let x1 = self.mf.new_vreg(X64RegClass::Gpr);
                            out.push(X64Inst::Alu { dst: x0, is64: true, op: X64AluOp::Xor, lhs: l_lo, rhs: r_lo });
                            out.push(X64Inst::Alu { dst: x1, is64: true, op: X64AluOp::Xor, lhs: l_hi, rhs: r_hi });
                            out.push(X64Inst::Alu { dst: tmp, is64: true, op: X64AluOp::Or, lhs: x0, rhs: x1 });
                            out.push(X64Inst::Test { is64: true, lhs: tmp, rhs: tmp });
                            out.push(X64Inst::Jcc {
                                cc: if op == ICmpOp::Eq { X64Cc::E } else { X64Cc::Ne },
                                target: t_tgt,
                            });
                        }
                        ICmpOp::ULt | ICmpOp::UGe | ICmpOp::SLt | ICmpOp::SGe => {
                            let t_hi = self.mf.new_vreg(X64RegClass::Gpr);
                            out.push(X64Inst::Alu { dst: tmp, is64: true, op: X64AluOp::Sub, lhs: l_lo, rhs: r_lo });
                            out.push(X64Inst::AdcSbb { dst: t_hi, is64: true, is_sub: true, lhs: l_hi, rhs: r_hi });
                            out.push(X64Inst::Jcc { cc: X64Cc::from_icmp(op), target: t_tgt });
                        }
                        ICmpOp::UGt | ICmpOp::ULe | ICmpOp::SGt | ICmpOp::SLe => {
                            let swapped = match op {
                                ICmpOp::UGt => ICmpOp::ULt,
                                ICmpOp::ULe => ICmpOp::UGe,
                                ICmpOp::SGt => ICmpOp::SLt,
                                ICmpOp::SLe => ICmpOp::SGe,
                                _ => unreachable!(),
                            };
                            let t_hi = self.mf.new_vreg(X64RegClass::Gpr);
                            out.push(X64Inst::Alu { dst: tmp, is64: true, op: X64AluOp::Sub, lhs: r_lo, rhs: l_lo });
                            out.push(X64Inst::AdcSbb { dst: t_hi, is64: true, is_sub: true, lhs: r_hi, rhs: l_hi });
                            out.push(X64Inst::Jcc { cc: X64Cc::from_icmp(swapped), target: t_tgt });
                        }
                    }
                    out.push(X64Inst::Jmp(e_tgt));
                    self.mf.blocks[bi].succs.push(t_tgt);
                    self.mf.blocks[bi].succs.push(e_tgt);
                    return Some(());
                }
                let t_tgt = self.resolve_branch_target(bi, then_bb, true);
                let e_tgt = self.resolve_branch_target(bi, else_bb, true);
                let cc = self.emit_icmp_flags(out, ty, op, lhs, rhs);
                out.push(X64Inst::Jcc { cc, target: t_tgt });
                out.push(X64Inst::Jmp(e_tgt));
                self.mf.blocks[bi].succs.push(t_tgt);
                self.mf.blocks[bi].succs.push(e_tgt);
            }
            Terminator::BrICmpImm { op, ty, lhs, imm, then_bb, else_bb } => {
                if ty == Ty::I128 {
                    return None;
                }
                let t_tgt = self.resolve_branch_target(bi, then_bb, true);
                let e_tgt = self.resolve_branch_target(bi, else_bb, true);
                let cc = self.emit_icmp_imm_flags(bi, out, ty, op, lhs, imm);
                out.push(X64Inst::Jcc { cc, target: t_tgt });
                out.push(X64Inst::Jmp(e_tgt));
                self.mf.blocks[bi].succs.push(t_tgt);
                self.mf.blocks[bi].succs.push(e_tgt);
            }
            Terminator::Switch { val, ty, default, cases } => {
                if ty == Ty::I128 {
                    return None;
                }
                let is64 = ty.is_64();
                let v = self.clean_narrow(out, val, ty, false);
                let mask = ty.mask_u64();
                let mut uniq: Vec<(u64, BlockId)> = Vec::with_capacity(cases.len());
                for &(cval, bb) in &cases {
                    let cv = cval & mask;
                    if !uniq.iter().any(|&(k, _)| k == cv) {
                        uniq.push((cv, bb));
                    }
                }

                // Dense O(1) PIE jump table when `uniq >= 5`, `span <= uniq * 2`, `span <= 512`.
                let jt_range: Option<(u64, u64, bool)> = if uniq.len() >= 5 {
                    let mut u_min = u64::MAX;
                    let mut u_max = 0u64;
                    let mut s_min = i64::MAX;
                    let mut s_max = i64::MIN;
                    let shift = 64 - ty.bits();
                    for &(cv, _) in &uniq {
                        u_min = u_min.min(cv);
                        u_max = u_max.max(cv);
                        let sv = ((cv << shift) as i64) >> shift;
                        s_min = s_min.min(sv);
                        s_max = s_max.max(sv);
                    }
                    let u_span = u_max.saturating_sub(u_min).saturating_add(1);
                    let s_span = s_max.abs_diff(s_min).saturating_add(1);
                    let density_mult = if uniq.len() >= 8 { 3 } else { 2 };
                    let max_span = ((uniq.len() as u64) * density_mult).min(512);
                    if u_span <= max_span && u_span <= 512 {
                        Some((u_min, u_span, false))
                    } else if s_span <= max_span && s_span <= 512 {
                        Some((s_min as u64, s_span, true))
                    } else {
                        None
                    }
                } else {
                    None
                };

                let def_tgt = self.resolve_branch_target(bi, default, true);
                if let Some((base, span, is_signed)) = jt_range {
                    let idx_reg = self.mf.new_vreg(X64RegClass::Gpr);
                    let base_val = if is_signed { base } else { base & mask };
                    let v_ext = if is_signed && matches!(ty, Ty::I8 | Ty::I16) {
                        self.clean_narrow(out, val, ty, true)
                    } else {
                        v
                    };
                    if base_val == 0 {
                        let already_zext64 =
                            !is_signed && (matches!(ty, Ty::I8 | Ty::I16) || (ty == Ty::I32 && self.is_known_zext(val, 32)));
                        if !is64 && !already_zext64 {
                            out.push(X64Inst::Extend {
                                dst: idx_reg,
                                dst_64: true,
                                src_bits: 32,
                                signed: false,
                                src: v_ext,
                            });
                        } else {
                            out.push(X64Inst::Mov { dst: idx_reg, src: v_ext, class: X64RegClass::Gpr });
                        }
                    } else if let Some(b32) = fit_i32(base_val, is64) {
                        let sub_r = self.mf.new_vreg(X64RegClass::Gpr);
                        out.push(X64Inst::AluImm { dst: sub_r, is64, op: X64AluOp::Sub, lhs: v_ext, imm: b32 });
                        if !is64 {
                            out.push(X64Inst::Extend {
                                dst: idx_reg,
                                dst_64: true,
                                src_bits: 32,
                                signed: false,
                                src: sub_r,
                            });
                        } else {
                            out.push(X64Inst::Mov { dst: idx_reg, src: sub_r, class: X64RegClass::Gpr });
                        }
                    } else {
                        let br = self.mat_imm(out, is64, base_val);
                        out.push(X64Inst::Alu { dst: idx_reg, is64, op: X64AluOp::Sub, lhs: v_ext, rhs: br });
                    }
                    // Zero-bounds-check exhaustive jump tables: omit `cmp idx, span; jae default` when `val` is
                    // provably unsigned `< span` (e.g. `tag & 15` for 16 cases, `u8` for 256 cases, `x % 16`)!
                    let bounds_proven = !is_signed && base_val == 0 && self.max_unsigned_bound(val, ty) < span;
                    if !bounds_proven {
                        out.push(X64Inst::CmpImm { is64: true, lhs: idx_reg, imm: span as i32 });
                        out.push(X64Inst::Jcc { cc: X64Cc::Ae, target: def_tgt });
                        self.mf.blocks[bi].succs.push(def_tgt);
                    }

                    let mut targets = vec![def_tgt; span as usize];
                    let shift = 64 - ty.bits();
                    for &(cv, bb) in &uniq {
                        let off = if is_signed {
                            let sv = ((cv << shift) as i64) >> shift;
                            sv.wrapping_sub(base as i64) as usize
                        } else {
                            (cv - base) as usize
                        };
                        let tgt = self.resolve_branch_target(bi, bb, true);
                        targets[off] = tgt;
                        if !self.mf.blocks[bi].succs.contains(&tgt) {
                            self.mf.blocks[bi].succs.push(tgt);
                        }
                    }
                    if bounds_proven && targets.contains(&def_tgt) && !self.mf.blocks[bi].succs.contains(&def_tgt) {
                        self.mf.blocks[bi].succs.push(def_tgt);
                    }
                    out.push(X64Inst::JmpTable { idx: idx_reg, tmp: X64Reg::INVALID, targets });
                } else if uniq.len() >= 6 {
                    // Sparse `>= 6`-case switch: balanced O(log N) unsigned binary search (`cmp + je + jb + jmp`).
                    let mut edge_cache: Vec<(BlockId, u32)> = Vec::new();
                    let mut resolved: Vec<(u64, u32)> = Vec::with_capacity(uniq.len());
                    for &(cv, bb) in &uniq {
                        let tgt = if let Some(&(_, cached)) = edge_cache.iter().find(|&&(b, _)| b == bb) {
                            cached
                        } else {
                            let id = self.resolve_branch_target(bi, bb, true);
                            edge_cache.push((bb, id));
                            id
                        };
                        resolved.push((cv, tgt));
                    }
                    resolved.sort_unstable_by_key(|&(cv, _)| cv);
                    let loop_depth = self.mf.blocks[bi].loop_depth;
                    let is_cold = self.mf.blocks[bi].is_cold;
                    let mut extra_succs = Vec::new();
                    self.emit_sparse_switch_bsearch(&resolved, v, is64, def_tgt, loop_depth, is_cold, out, &mut extra_succs);
                    for s in extra_succs {
                        if !self.mf.blocks[bi].succs.contains(&s) {
                            self.mf.blocks[bi].succs.push(s);
                        }
                    }
                } else {
                    for &(cv, bb) in &uniq {
                        let tgt = self.resolve_branch_target(bi, bb, true);
                        if cv == 0 {
                            out.push(X64Inst::Test { is64, lhs: v, rhs: v });
                        } else if let Some(c32) = fit_i32(cv, is64) {
                            out.push(X64Inst::CmpImm { is64, lhs: v, imm: c32 });
                        } else {
                            let cr = self.mat_imm(out, is64, cv);
                            out.push(X64Inst::Cmp { is64, lhs: v, rhs: cr });
                        }
                        out.push(X64Inst::Jcc { cc: X64Cc::E, target: tgt });
                        if !self.mf.blocks[bi].succs.contains(&tgt) {
                            self.mf.blocks[bi].succs.push(tgt);
                        }
                    }
                    out.push(X64Inst::Jmp(def_tgt));
                    if !self.mf.blocks[bi].succs.contains(&def_tgt) {
                        self.mf.blocks[bi].succs.push(def_tgt);
                    }
                }
            }
            Terminator::Ret(rets) => {
                let mut ret_moves: Vec<X64CopyMove> = Vec::new();
                let mut ret_gpr_mask = 0u16;
                let mut ret_xmm_mask = 0u16;
                for &(reg, ty, val) in &rets {
                    match reg {
                        AbiReg::Gpr(k) | AbiReg::GprSext(k) => {
                            if ty == Ty::I128 {
                                if k != 0 {
                                    return None;
                                }
                                self.mf.set_hint(self.vreg(val), RAX);
                                self.mf.set_hint(self.vhi(val), RDX);
                                ret_moves.push(X64CopyMove {
                                    dst: X64Reg::phys(RAX),
                                    src: self.vreg(val),
                                    class: X64RegClass::Gpr,
                                });
                                ret_moves.push(X64CopyMove {
                                    dst: X64Reg::phys(RDX),
                                    src: self.vhi(val),
                                    class: X64RegClass::Gpr,
                                });
                                ret_gpr_mask |= (1u16 << RAX) | (1u16 << RDX);
                            } else {
                                let &r = SYSV_RET_GPRS.get(k as usize)?;
                                // C callers count on zeros above an `I8` or `I16`.
                                let src = self.clean_narrow(out, val, ty, false);
                                self.mf.set_hint(src, r);
                                ret_moves.push(X64CopyMove { dst: X64Reg::phys(r), src, class: X64RegClass::Gpr });
                                ret_gpr_mask |= 1u16 << r;
                            }
                        }
                        AbiReg::Fpr(k) => {
                            let &r = SYSV_RET_XMMS.get(k as usize)?;
                            self.mf.set_hint(self.vreg(val), r);
                            ret_moves.push(X64CopyMove {
                                dst: X64Reg::phys(r),
                                src: self.vreg(val),
                                class: X64RegClass::Xmm,
                            });
                            ret_xmm_mask |= 1u16 << r;
                        }
                        AbiReg::Stack { .. } => return None,
                    }
                }
                if !ret_moves.is_empty() {
                    out.push(X64Inst::ParCopy(ret_moves));
                }
                out.push(X64Inst::Ret { ret_gpr_mask, ret_xmm_mask });
            }
            Terminator::TailCall { target, args } => {
                // Reject stack args on tail call (caller stack frame ownership!).
                if args.iter().any(|&(r, _, _)| matches!(r, AbiReg::Stack { .. })) {
                    return None;
                }
                let mut arg_moves: Vec<X64CopyMove> = Vec::new();
                let mut arg_gpr_mask = 0u16;
                let mut arg_xmm_mask = 0u16;
                let drop_pin_gpr = if let CallTarget::Direct(callee) = target
                    && let Some(plan) = self.ctx_pin
                    && let Some(dg) = plan.should_drop_arg(self.f.func_id, callee)
                {
                    if let Some((pin_r, _, _)) = self.pin_info.pinned_param {
                        arg_gpr_mask |= 1u16 << pin_r;
                    }
                    Some(dg)
                } else {
                    None
                };
                if let CallTarget::Direct(callee) = target
                    && let Some(plan) = self.ctx_pin
                    && let Some((_, preg)) = plan.global_base_info_for(callee).pinned_global
                {
                    arg_gpr_mask |= 1u16 << preg.phys_reg();
                }
                for &(reg, ty, val) in &args {
                    if let AbiReg::Gpr(k) = reg
                        && Some(k) == drop_pin_gpr
                    {
                        continue;
                    }
                    match reg {
                        AbiReg::Gpr(k) => {
                            if ty == Ty::I128 {
                                if (k as usize) + 1 >= SYSV_ARG_GPRS.len() {
                                    return None;
                                }
                                let r0 = SYSV_ARG_GPRS[k as usize];
                                let r1 = SYSV_ARG_GPRS[k as usize + 1];
                                arg_moves.push(X64CopyMove {
                                    dst: X64Reg::phys(r0),
                                    src: self.vreg(val),
                                    class: X64RegClass::Gpr,
                                });
                                arg_moves.push(X64CopyMove {
                                    dst: X64Reg::phys(r1),
                                    src: self.vhi(val),
                                    class: X64RegClass::Gpr,
                                });
                                arg_gpr_mask |= (1u16 << r0) | (1u16 << r1);
                            } else {
                                let &r = SYSV_ARG_GPRS.get(k as usize)?;
                                let src = self.arg_reg(out, &target, val, ty);
                                arg_moves.push(X64CopyMove { dst: X64Reg::phys(r), src, class: X64RegClass::Gpr });
                                arg_gpr_mask |= 1u16 << r;
                            }
                        }
                        AbiReg::GprSext(k) => {
                            let &r = SYSV_ARG_GPRS.get(k as usize)?;
                            let ext = self.clean_narrow(out, val, ty, true);
                            arg_moves.push(X64CopyMove { dst: X64Reg::phys(r), src: ext, class: X64RegClass::Gpr });
                            arg_gpr_mask |= 1u16 << r;
                        }
                        AbiReg::Fpr(k) => {
                            let &r = SYSV_ARG_XMMS.get(k as usize)?;
                            arg_moves.push(X64CopyMove {
                                dst: X64Reg::phys(r),
                                src: self.vreg(val),
                                class: X64RegClass::Xmm,
                            });
                            arg_xmm_mask |= 1u16 << r;
                        }
                        AbiReg::Stack { .. } => return None,
                    }
                }
                let mt = match target {
                    CallTarget::Direct(fid) => X64CallTarget::Direct(fid),
                    CallTarget::Ext(imp) => X64CallTarget::Ext(imp),
                    CallTarget::Indirect(v) => {
                        arg_moves.push(X64CopyMove {
                            dst: X64Reg::phys(R10),
                            src: self.vreg(v),
                            class: X64RegClass::Gpr,
                        });
                        arg_gpr_mask |= 1u16 << R10;
                        X64CallTarget::Indirect(X64Reg::phys(R10))
                    }
                };
                if !arg_moves.is_empty() {
                    out.push(X64Inst::ParCopy(arg_moves));
                }
                if matches!(target, CallTarget::Ext(_)) {
                    let n_xmm = arg_xmm_mask.count_ones() as u64;
                    out.push(X64Inst::MovImm { dst: X64Reg::phys(RAX), is64: false, val: n_xmm });
                    arg_gpr_mask |= 1u16 << RAX;
                }
                if self.pin_info.should_block_tail_call_any(arg_gpr_mask as u32) {
                    // Soundness guard: a context/global `BoundaryRoot` epilogue restores its pinned callee-saved reg,
                    // so it MUST NOT tail-call a `PinnedCallee` that expects that reg live! Lower to `Call + Ret`.
                    self.mf.has_calls = true;
                    let ret_gpr_mask =
                        (1u16 << RAX) | (1u16 << RDX) | (1u16 << RCX) | (1u16 << RSI) | (1u16 << RDI) | (1u16 << R8);
                    let ret_xmm_mask = 0x00FF;
                    out.push(X64Inst::Call {
                        target: mt,
                        arg_gpr_mask,
                        arg_xmm_mask,
                        ret_gpr_mask,
                        ret_xmm_mask,
                        clobber_gpr: CALLER_SAVED_GPR_MASK,
                        clobber_xmm: CALLER_SAVED_XMM_MASK,
                        lpad: None,
                        lpad_catch: false,
                    });
                    out.push(X64Inst::Ret { ret_gpr_mask, ret_xmm_mask });
                } else {
                    out.push(X64Inst::TailCall { target: mt, arg_gpr_mask, arg_xmm_mask });
                }
            }
            Terminator::Trap | Terminator::Unreachable => {
                out.push(X64Inst::Trap);
            }
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{CallInfo, Phi, VecBinOp, VecElem};

    #[test]
    fn x64_isel_fuses_sib_lea_mul5_cmov_test_branch_and_sysv_abi() {
        let mut f = SsaFn::new(0, "x64_isel_patterns".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b2 = f.new_block();
        let ptr = f.new_val(Ty::Ptr);
        let idx = f.new_val(Ty::I64);
        let flag = f.new_val(Ty::I64);
        let addr = f.new_val(Ty::Ptr);
        let loaded = f.new_val(Ty::I64);
        let mul5 = f.new_val(Ty::I64);
        let cmp = f.new_val(Ty::I8);
        let sel = f.new_val(Ty::I64);
        let bit = f.new_val(Ty::I64);
        let b1_res = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, ptr),
            (AbiReg::Gpr(1), Ty::I64, idx),
            (AbiReg::Gpr(2), Ty::I64, flag),
        ];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: flag, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            // Single-use `PtrIdx` fused into `Load` SIB `[ptr + idx*8 + 16]`!
            Inst::PtrIdx { dst: addr, base: ptr, idx, scale: 3 },
            Inst::Load { dst: loaded, ty: Ty::I64, ptr: addr, off: 16 },
            // Multiply by 5 -> 1-cycle 3-op `lea dst, [x + x*4]`!
            Inst::IntBinImm { dst: mul5, ty: Ty::I64, op: IntBinOp::Mul, lhs: loaded, imm: 5 },
            // Compare + Select -> fused `CmpImm` + `CMov`!
            Inst::ICmpImm { dst: cmp, ty: Ty::I64, op: ICmpOp::SGt, lhs: mul5, imm: 100 },
            Inst::Select { dst: sel, ty: Ty::I64, cond: cmp, tval: mul5, fval: loaded },
            // Bit-test `AndImm` fused into `TestImm` + `Jcc(Ne)`!
            Inst::IntBinImm { dst: bit, ty: Ty::I64, op: IntBinOp::And, lhs: flag, imm: 8 },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmpImm {
            op: ICmpOp::Ne,
            ty: Ty::I64,
            lhs: bit,
            imm: 0,
            then_bb: b1,
            else_bb: b2,
        };
        f.blocks[b1.index()].insts = vec![Inst::IntBinImm {
            dst: b1_res,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: sel,
            imm: 1,
        }];
        f.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, b1_res)]);
        f.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sel)]);

        let mf = select_fn(&f, &X64Target::MACOS).expect("x64 isel must succeed");
        let b0_insts = &mf.blocks[0].insts;
        // Verify SysV entry params map to `RDI, RSI, RDX`.
        assert!(matches!(
            &b0_insts[0],
            X64Inst::ParCopy(m) if m.len() == 3 && m[0].src == X64Reg::phys(RDI) && m[1].src == X64Reg::phys(RSI) && m[2].src == X64Reg::phys(RDX)
        ));
        assert!(
            b0_insts.iter().any(|i| matches!(i, X64Inst::Load { mem: X64Mem::Sib { scale: 8, disp: 16, .. }, .. })),
            "PtrIdx + Load must fuse into SIB [ptr + idx*8 + 16]: {b0_insts:?}"
        );
        assert!(
            b0_insts.iter().any(|i| matches!(i, X64Inst::Lea { mem: X64Mem::Sib { scale: 4, disp: 0, .. }, .. })),
            "Mul(5) must select 3-op LEA [x + x*4]: {b0_insts:?}"
        );
        assert!(
            b0_insts.iter().any(|i| matches!(i, X64Inst::CMov { cc: X64Cc::G, .. })),
            "ICmpImm + Select must fuse into CMov(G): {b0_insts:?}"
        );
        assert!(
            b0_insts.iter().any(|i| matches!(i, X64Inst::TestImm { imm: 8, .. })),
            "AndImm(8) + BrICmpImm(Ne, 0) must fuse into TestImm(8): {b0_insts:?}"
        );
    }

    #[test]
    fn x64_isel_selects_dense_jump_table_v128_simd_and_critical_edge_phi() {
        let mut f = SsaFn::new(0, "x64_jt_simd_phi".into());
        let b0 = f.new_block();
        let b_merge = f.new_block();
        let mut cases = Vec::new();
        let mut case_vals = Vec::new();
        for k in 0..6u64 {
            let cb = f.new_block();
            let cv = f.new_val(Ty::I64);
            f.blocks[cb.index()].insts = vec![Inst::Const { dst: cv, ty: Ty::I64, val: k * 10 }];
            f.blocks[cb.index()].term = Terminator::Jump(b_merge);
            cases.push((k, cb));
            case_vals.push((cb, cv));
        }
        let x = f.new_val(Ty::I64);
        let p = f.new_val(Ty::Ptr);
        let v0 = f.new_val(Ty::V128);
        let v1 = f.new_val(Ty::V128);
        let vsum = f.new_val(Ty::V128);
        let red = f.new_val(Ty::I64);
        let phi_v = f.new_val(Ty::I64);
        let call_r = f.new_val(Ty::I64);
        let out = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::Ptr, p)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::VecLoad { dst: v0, ptr: p, off: 0 },
            Inst::VecLoad { dst: v1, ptr: p, off: 16 },
            Inst::VecBin { dst: vsum, elem: VecElem::I64, op: VecBinOp::Add, lhs: v0, rhs: v1 },
            Inst::VecReduceAdd { dst: red, dst_ty: Ty::I64, elem: VecElem::I64, vec: vsum },
        ];
        f.blocks[b0.index()].term = Terminator::Switch { val: x, ty: Ty::I64, default: b_merge, cases };
        case_vals.push((b0, red));
        f.blocks[b_merge.index()].phis = vec![Phi { dst: phi_v, ty: Ty::I64, args: case_vals }];
        f.blocks[b_merge.index()].insts = vec![
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, phi_v)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, call_r)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: call_r, rhs: phi_v },
        ];
        f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);

        let mf = select_fn(&f, &X64Target::MACOS).expect("x64 isel must succeed");
        assert!(
            mf.blocks[0].insts.iter().any(|i| matches!(i, X64Inst::JmpTable { targets, .. } if targets.len() == 6)),
            "6 dense cases must emit JmpTable"
        );
        assert!(mf.blocks[0].insts.iter().any(|i| matches!(i, X64Inst::VecBin { .. })));
        assert!(mf.blocks[0].insts.iter().any(|i| matches!(i, X64Inst::VecReduceAdd { .. })));
        // Critical edge `(b0 -> b_merge)` with Phi MUST have been split into a dedicated ParCopy block!
        assert!(mf.blocks.len() > f.blocks.len(), "critical edge b0 -> b_merge must be split!");
        // External call must set `%al = 0` (`MovImm(RAX, 0)`) per SysV variadic ABI!
        assert!(
            mf.blocks[b_merge.index()]
                .insts
                .iter()
                .any(|i| matches!(i, X64Inst::MovImm { dst, is64: false, val: 0 } if *dst == X64Reg::phys(RAX))),
            "external call must zero %al for SysV variadic ABI"
        );
    }

    /// Only Darwin promises that the call for a thread-local's address keeps registers.
    #[test]
    fn a_linux_thread_local_descriptor_may_overwrite_what_any_call_may() {
        let mut f = SsaFn::new(0, "tls".into());
        let b = f.new_block();
        let v = f.new_val(Ty::I64);
        f.blocks[b.index()].insts.push(Inst::GlobalAddr { dst: v, kind: GlobalKind::Tls(3) });
        f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v)]);
        let clobbers = |t: X64Target| {
            let mf = select_fn(&f, &t).unwrap();
            mf.blocks[0].insts.iter().find_map(|i| match *i {
                X64Inst::Call { target, clobber_gpr, clobber_xmm, .. } => Some((target, clobber_gpr, clobber_xmm)),
                _ => None,
            })
        };
        let lib = X64Target { lib: true, ..X64Target::LINUX };
        let all = (CALLER_SAVED_GPR_MASK, CALLER_SAVED_XMM_MASK);
        assert_eq!(clobbers(lib), Some((X64CallTarget::TlsDesc(3), all.0, all.1)));
        assert_eq!(clobbers(X64Target::MACOS), Some((X64CallTarget::Tlv(3), 1 << RAX | 1 << RDI, all.1)));
        assert_eq!(clobbers(X64Target::LINUX), None);
    }

    #[test]
    fn wave90_x64_isel_fuses_narrow_load_zext_sext_into_movzx_movsx() {
        let mut f = SsaFn::new(0, "_w90_x64_load_ext".into());
        let b0 = f.new_block();
        let p = f.new_val(Ty::Ptr);
        let b_u8 = f.new_val(Ty::I8);
        let z_u8 = f.new_val(Ty::I64);
        let b_i16 = f.new_val(Ty::I16);
        let s_i16 = f.new_val(Ty::I64);
        let b_i32 = f.new_val(Ty::I32);
        let s_i32 = f.new_val(Ty::I64);
        let t1 = f.new_val(Ty::I64);
        let out = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: b_u8, ty: Ty::I8, ptr: p, off: 0 },
            Inst::ZExt { dst: z_u8, dst_ty: Ty::I64, src_ty: Ty::I8, src: b_u8 },
            Inst::Load { dst: b_i16, ty: Ty::I16, ptr: p, off: 2 },
            Inst::SExt { dst: s_i16, dst_ty: Ty::I64, src_ty: Ty::I16, src: b_i16 },
            Inst::Load { dst: b_i32, ty: Ty::I32, ptr: p, off: 4 },
            Inst::SExt { dst: s_i32, dst_ty: Ty::I64, src_ty: Ty::I32, src: b_i32 },
            Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: z_u8, rhs: s_i16 },
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: t1, rhs: s_i32 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);

        let mf = select_fn(&f, &X64Target::MACOS).expect("x64 isel");
        let ins = &mf.blocks[0].insts;
        assert!(
            !ins.iter().any(|i| matches!(i, X64Inst::Extend { .. })),
            "all narrow Load+ZExt/SExt must fuse directly into Load(U8/S16/S32) with ZERO Extend: {ins:?}"
        );
        assert!(ins.iter().any(|i| matches!(i, X64Inst::Load { size: X64MemSize::U8, .. })));
        assert!(ins.iter().any(|i| matches!(i, X64Inst::Load { size: X64MemSize::S16, .. })));
        assert!(ins.iter().any(|i| matches!(i, X64Inst::Load { size: X64MemSize::S32, .. })));
    }

    #[test]
    fn wave125_x64_isel_cold_block_does_not_share_entry_hoisted_movabs() {
        let mut f = SsaFn::new(0, "_w125_x64_cold_movabs".into());
        let b_entry = f.new_block();
        let b_hot = f.new_block();
        let b_cold = f.new_block();
        let b_exit = f.new_block();
        f.blocks[b_hot.index()].loop_depth = 1;
        f.blocks[b_cold.index()].loop_depth = 1;
        f.blocks[b_cold.index()].is_cold = true;

        let p = f.new_val(Ty::I64);
        let c_hot = f.new_val(Ty::I64);
        let h_mul = f.new_val(Ty::I64);
        let cond = f.new_val(Ty::I8);
        let c_cold = f.new_val(Ty::I64);
        let cold_mul = f.new_val(Ty::I64);
        let cold_res = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, p)];

        f.blocks[b_entry.index()].insts = vec![Inst::Param { dst: p, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        f.blocks[b_entry.index()].term = Terminator::Jump(b_hot);

        f.blocks[b_hot.index()].insts = vec![
            Inst::Const { dst: c_hot, ty: Ty::I64, val: 0x9e37_79b9_7f4a_7c15 },
            Inst::IntBin { dst: h_mul, ty: Ty::I64, op: IntBinOp::Mul, lhs: p, rhs: c_hot },
            Inst::ICmpImm { dst: cond, ty: Ty::I64, op: ICmpOp::Eq, lhs: h_mul, imm: 0 },
        ];
        f.blocks[b_hot.index()].term = Terminator::BrIf { cond, then_bb: b_cold, else_bb: b_exit };

        f.blocks[b_cold.index()].insts = vec![
            Inst::Const { dst: c_cold, ty: Ty::I64, val: 0x9e37_79b9_7f4a_7c15 },
            Inst::IntBin { dst: cold_mul, ty: Ty::I64, op: IntBinOp::Mul, lhs: p, rhs: c_cold },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, cold_mul)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, cold_res)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f.blocks[b_cold.index()].term = Terminator::Trap;

        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, h_mul)]);

        let mf = select_fn(&f, &X64Target::MACOS).expect("x64 isel");
        let entry_const = mf.blocks[b_entry.index()].insts.iter().find_map(|i| match *i {
            X64Inst::MovImm { dst, is64: true, val: 0x9e37_79b9_7f4a_7c15 } => Some(dst),
            _ => None,
        });
        let entry_reg = entry_const.expect("hot loop 64-bit constant must be hoisted to entry");
        // Cold block MUST materialize its own local `movabs` instead of reusing `entry_reg` across its cold call!
        let cold_const = mf.blocks[b_cold.index()].insts.iter().find_map(|i| match *i {
            X64Inst::MovImm { dst, is64: true, val: 0x9e37_79b9_7f4a_7c15 } => Some(dst),
            _ => None,
        });
        assert!(
            cold_const.is_some_and(|r| r != entry_reg),
            "cold block must NOT share entry-hoisted movabs {entry_reg:?}: {:?}",
            mf.blocks[b_cold.index()].insts
        );
    }
}
