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
    if f.blocks.is_empty() {
        return None;
    }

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

    let entry_prefix_len = mf.blocks[0].insts.len();
    let mut ctx = SelCx {
        f,
        mf: &mut mf,
        val_vreg: &val_vreg,
        val_hi: &val_hi,
        use_cnt: &use_cnt,
        def_loc: &def_loc,
        fused: &mut fused,
        blk_consts: FxMap::default(),
        entry_big_consts: FxMap::default(),
        hoisted_consts: Vec::new(),
        cur_bi: 0,
        target: *target,
    };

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

struct SelCx<'a> {
    f: &'a SsaFn,
    mf: &'a mut X64Func,
    val_vreg: &'a [X64Reg],
    val_hi: &'a [X64Reg],
    use_cnt: &'a [u32],
    def_loc: &'a [Option<(usize, usize)>],
    fused: &'a mut [Vec<bool>],
    blk_consts: FxMap<(bool, u64), X64Reg>,
    entry_big_consts: FxMap<u64, X64Reg>,
    hoisted_consts: Vec<X64Inst>,
    cur_bi: usize,
    target: X64Target,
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

    /// True if the x86_64 instruction defining `val` unconditionally zeroes upper bits `>= bits`.
    fn is_known_zext(&self, val: Val, bits: u32) -> bool {
        if !val.is_valid() {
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
            Inst::IntBinImm { ty, op: IntBinOp::And, imm, .. } => {
                ty.is_scalar_gpr() && ty != Ty::I128 && ((imm & ty.mask_u64()) & !mask) == 0
            }
            Inst::ZExt { dst_ty, src_ty, .. } => dst_ty != Ty::I128 && src_ty.bits() <= bits,
            Inst::IntOvf { dst_ovf, .. } => val == dst_ovf,
            Inst::AtomicCas { dst_ok, .. } => val == dst_ok,
            // Any 32-bit x86_64 write (`r32`) implicitly zero-extends bits 63..32!
            Inst::IntBin { ty: Ty::I32, .. }
            | Inst::IntBinImm { ty: Ty::I32, .. }
            | Inst::IntUn { ty: Ty::I32, .. }
            | Inst::MAdd { ty: Ty::I32, .. }
            | Inst::Select { ty: Ty::I32, .. } => bits >= 32,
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
        if is64 && fit_i32(norm, true).is_none() && self.cur_bi > 0 && self.f.blocks[self.cur_bi].loop_depth >= 1 {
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
    fn match_rotate_idiom(&self, bi: usize, ty: Ty, lhs: Val, rhs: Val) -> Option<(usize, usize, Val, u8)> {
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
        if x1 != x2 || a1 + a2 != bits {
            return None;
        }
        match (op1, op2) {
            (IntBinOp::Shl, IntBinOp::LShr) => Some((li, ri, x1, a1 as u8)),
            (IntBinOp::LShr, IntBinOp::Shl) => Some((li, ri, x1, a2 as u8)),
            _ => None,
        }
    }

    /// Resolves an already-fused rotate idiom (`lhs` and `rhs` both marked fused) into `(x, rol_amt)`.
    fn resolve_fused_rotate(&self, bi: usize, ty: Ty, lhs: Val, rhs: Val) -> Option<(Val, u8)> {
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
        if x1 != x2 || a1 + a2 != bits {
            return None;
        }
        match (op1, op2) {
            (IntBinOp::Shl, IntBinOp::LShr) => Some((x1, a1 as u8)),
            (IntBinOp::LShr, IntBinOp::Shl) => Some((x1, a2 as u8)),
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

    fn premark_bit_test_lhs(&mut self, bi: usize, lhs: Val, ty: Ty) {
        if let Some(di) = self.single_use_in_block(lhs, bi) {
            match self.f.blocks[bi].insts[di] {
                Inst::IntBinImm { ty: ty2, op: IntBinOp::And, imm, .. }
                    if ty2 == ty
                        && ty.is_scalar_gpr()
                        && ty != Ty::I128
                        && fit_i32(imm & ty.mask_u64(), ty.is_64()).is_some() =>
                {
                    self.mark_fused(bi, di);
                }
                Inst::IntBin { ty: ty2, op: IntBinOp::And, .. }
                    if ty2 == ty && matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) =>
                {
                    self.mark_fused(bi, di);
                }
                _ => {}
            }
        }
    }

    fn premark_fusions(&mut self, bi: usize) {
        let blk = &self.f.blocks[bi];
        // 1. Terminator fusions (`BrIf(ICmp/ICmpImm/FCmp/AndImm/And)` and `BrICmpImm(Eq|Ne, And/AndImm, 0)`).
        match blk.term {
            Terminator::BrIf { cond, .. } => {
                if let Some(di) = self.single_use_in_block(cond, bi) {
                    match blk.insts[di] {
                        Inst::ICmp { ty, .. } if ty != Ty::I128 => {
                            self.mark_fused(bi, di);
                        }
                        Inst::ICmpImm { ty, op, lhs, imm, .. } if ty != Ty::I128 => {
                            self.mark_fused(bi, di);
                            if (imm & ty.mask_u64()) == 0 && matches!(op, ICmpOp::Eq | ICmpOp::Ne) {
                                self.premark_bit_test_lhs(bi, lhs, ty);
                            }
                        }
                        Inst::FCmp { .. } => self.mark_fused(bi, di),
                        Inst::IntBinImm { ty, op: IntBinOp::And, imm, .. }
                            if ty.is_scalar_gpr()
                                && ty != Ty::I128
                                && fit_i32(imm & ty.mask_u64(), ty.is_64()).is_some() =>
                        {
                            self.mark_fused(bi, di);
                        }
                        Inst::IntBin { ty, op: IntBinOp::And, .. }
                            if matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) =>
                        {
                            self.mark_fused(bi, di);
                        }
                        _ => {}
                    }
                }
            }
            Terminator::BrICmp { ty, lhs, rhs, .. } if matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) => {
                let use_ii = blk.insts.len();
                if let Some(li) =
                    self.fusible_mem_load(bi, rhs, ty, use_ii).or_else(|| self.fusible_mem_load(bi, lhs, ty, use_ii))
                {
                    self.mark_fused(bi, li);
                    if let Inst::Load { ptr, off, .. } = self.f.blocks[bi].insts[li] {
                        self.premark_mem_addr(bi, ptr, off);
                    }
                }
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, .. }
                if ty != Ty::I128 && (imm & ty.mask_u64()) == 0 && matches!(op, ICmpOp::Eq | ICmpOp::Ne) =>
            {
                self.premark_bit_test_lhs(bi, lhs, ty);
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
                    if matches!(op, IntBinOp::Add | IntBinOp::Sub | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor) =>
                {
                    if matches!(op, IntBinOp::Or | IntBinOp::Xor | IntBinOp::Add)
                        && let Some((li, ri, _, _)) = self.match_rotate_idiom(bi, ty, lhs, rhs)
                    {
                        self.mark_fused(bi, li);
                        self.mark_fused(bi, ri);
                        continue;
                    }
                    let mut fused_lea = false;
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
                Inst::ICmp { ty, lhs, rhs, .. } if matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) => {
                    if let Some(li) =
                        self.fusible_mem_load(bi, rhs, ty, ii).or_else(|| self.fusible_mem_load(bi, lhs, ty, ii))
                    {
                        self.mark_fused(bi, li);
                        if let Inst::Load { ptr, off, .. } = self.f.blocks[bi].insts[li] {
                            self.premark_mem_addr(bi, ptr, off);
                        }
                    }
                }
                // `Select(ICmp/ICmpImm, tval, fval)` for scalar GPR -> `Cmp`/`CmpImm`/`Test` + `CMov`!
                Inst::Select { ty, cond, .. } if ty.is_scalar_gpr() && ty != Ty::I128 => {
                    if let Some(ci) = self.single_use_in_block(cond, bi) {
                        match self.f.blocks[bi].insts[ci] {
                            Inst::ICmp { ty: cty, .. } if cty != Ty::I128 => self.mark_fused(bi, ci),
                            Inst::ICmpImm { ty: cty, op, lhs, imm, .. } if cty != Ty::I128 => {
                                self.mark_fused(bi, ci);
                                if (imm & cty.mask_u64()) == 0 && matches!(op, ICmpOp::Eq | ICmpOp::Ne) {
                                    self.premark_bit_test_lhs(bi, lhs, cty);
                                }
                            }
                            _ => {}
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
                // `Load` / `Store` / `VecLoad` / `VecStore` address fusion into SIB / Slot / BaseDisp!
                Inst::Load { ty, ptr, off, .. } if ty != Ty::I128 => {
                    self.premark_mem_addr(bi, ptr, off);
                }
                Inst::Store { ty, ptr, off, .. } if ty != Ty::I128 => {
                    self.premark_mem_addr(bi, ptr, off);
                }
                Inst::VecLoad { ptr, off, .. } | Inst::VecStore { ptr, off, .. } => {
                    self.premark_mem_addr(bi, ptr, off);
                }
                _ => {}
            }
        }
    }

    fn select_block(&mut self, bi: usize) -> Option<()> {
        self.cur_bi = bi;
        self.blk_consts.clear();
        self.premark_fusions(bi);
        let n_insts = self.f.blocks[bi].insts.len();
        let mut out = std::mem::take(&mut self.mf.blocks[bi].insts);

        // Defense-in-depth: in non-entry blocks (landing pads), always materialize `Inst::Param` (live-in unwind
        // exception pointer `RAX`) FIRST before any other instruction can allocate or clobber `RAX`.
        if bi != 0 {
            for ii in 0..n_insts {
                if !self.fused[bi][ii] && matches!(self.f.blocks[bi].insts[ii], Inst::Param { .. }) {
                    let inst = self.f.blocks[bi].insts[ii].clone();
                    self.select_inst(bi, inst, &mut out)?;
                }
            }
        }

        for ii in 0..n_insts {
            if self.fused[bi][ii] || (bi != 0 && matches!(self.f.blocks[bi].insts[ii], Inst::Param { .. })) {
                continue;
            }
            let inst = self.f.blocks[bi].insts[ii].clone();
            self.select_inst(bi, inst, &mut out)?;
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
            // `fusible_mem_load` folds loads of these types only.
            let size = if ty.is_64() { X64MemSize::U64 } else { X64MemSize::U32 };
            if let Some(imm) = fit_i32(masked, ty.is_64()) {
                out.push(X64Inst::CmpMemImm { size, mem, imm });
                return X64Cc::from_icmp(op);
            }
            out.push(X64Inst::Load { dst: self.vreg(lhs), size, mem });
        }
        if masked == 0 && matches!(op, ICmpOp::Eq | ICmpOp::Ne) {
            if let Some((db, di)) = self.def_loc[lhs.index()]
                && db == bi
                && self.fused[bi][di]
            {
                match self.f.blocks[bi].insts[di] {
                    Inst::IntBinImm { ty: ty2, op: IntBinOp::And, lhs: inner, imm: mask_imm, .. } if ty2 == ty => {
                        let is64 = ty.is_64();
                        let l = self.clean_narrow(out, inner, ty, false);
                        let m = mask_imm & ty.mask_u64();
                        if let Some(i32_m) = fit_i32(m, is64) {
                            out.push(X64Inst::TestImm { is64, lhs: l, imm: i32_m });
                            return X64Cc::from_icmp(op);
                        }
                    }
                    Inst::IntBin { ty: ty2, op: IntBinOp::And, lhs: a, rhs: b, .. } if ty2 == ty => {
                        out.push(X64Inst::Test { is64: ty.is_64(), lhs: self.vreg(a), rhs: self.vreg(b) });
                        return X64Cc::from_icmp(op);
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

    fn select_inst(&mut self, bi: usize, inst: Inst, out: &mut Vec<X64Inst>) -> Option<()> {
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
                if let GlobalKind::Tls(tlv) = kind {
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
                if matches!(op, IntBinOp::Or | IntBinOp::Xor | IntBinOp::Add)
                    && let Some((x, rol_amt)) = self.resolve_fused_rotate(bi, ty, lhs, rhs)
                {
                    out.push(X64Inst::ShiftImm {
                        dst: d,
                        is64,
                        op: X64ShiftOp::Rol,
                        lhs: self.vreg(x),
                        amt: rol_amt,
                    });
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
                        if let Some(mem) = self.resolve_fused_load_mem(bi, rhs) {
                            out.push(X64Inst::AluMem { dst: d, is64, op: X64AluOp::And, lhs: self.vreg(lhs), mem });
                        } else if let Some(mem) = self.resolve_fused_load_mem(bi, lhs) {
                            out.push(X64Inst::AluMem { dst: d, is64, op: X64AluOp::And, lhs: self.vreg(rhs), mem });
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
                        out.push(X64Inst::Imul { dst: d, is64, lhs: self.vreg(lhs), rhs: self.vreg(rhs) });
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
                            return None;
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
                        self.mf.set_hint(r, RCX);
                        out.push(X64Inst::Mov { dst: X64Reg::phys(RCX), src: r, class: X64RegClass::Gpr });
                        out.push(X64Inst::ShiftCl { dst: d, is64, op: shift_op, lhs: l });
                    }
                }
            }

            // ---- Integer Binary-Immediate Ops ----
            Inst::IntBinImm { dst, ty, op, lhs, imm } => {
                if ty == Ty::I128 {
                    let r = self.mf.new_vreg(X64RegClass::Gpr);
                    out.push(X64Inst::MovImm { dst: r, is64: true, val: imm });
                    let z = self.mf.new_vreg(X64RegClass::Gpr);
                    out.push(X64Inst::MovImm { dst: z, is64: true, val: 0 });
                    return self.select_i128_bin_regs(out, dst, op, self.vreg(lhs), self.vhi(lhs), r, z);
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
                        // 1-cycle 3-op `lea` for multiply by 2, 3, 5, 9!
                        if is64 && matches!(masked, 2 | 3 | 5 | 9) {
                            out.push(X64Inst::Lea {
                                dst: d,
                                mem: X64Mem::Sib { base: l, idx: l, scale: (masked - 1) as u8, disp: 0 },
                            });
                        } else if let Some(d32) = fit_i32(masked, is64) {
                            out.push(X64Inst::ImulImm { dst: d, is64, src: l, imm: d32 });
                        } else {
                            let r = self.mat_imm(out, is64, masked);
                            out.push(X64Inst::Imul { dst: d, is64, lhs: l, rhs: r });
                        }
                    }
                    IntBinOp::Shl | IntBinOp::LShr | IntBinOp::AShr | IntBinOp::Ror => {
                        if matches!(ty, Ty::I8 | Ty::I16) && op == IntBinOp::Ror {
                            return None;
                        }
                        let amt = (imm & (ty.bits() as u64 - 1)) as u8;
                        let src = match op {
                            IntBinOp::LShr => self.clean_narrow(out, lhs, ty, false),
                            IntBinOp::AShr => self.clean_narrow(out, lhs, ty, true),
                            _ => l,
                        };
                        let (sop, eff_amt) = match op {
                            IntBinOp::Shl => (X64ShiftOp::Shl, amt),
                            IntBinOp::LShr => (X64ShiftOp::Shr, amt),
                            IntBinOp::AShr => (X64ShiftOp::Sar, amt),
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
                    // (Not in the baseline; `idiom.rs` does without.)
                    IntUnOp::Popcnt => return None,
                    IntUnOp::Rbit => {
                        if matches!(ty, Ty::I8 | Ty::I16) {
                            return None;
                        }
                        out.push(X64Inst::Unary { dst: d, is64, op: X64UnaryOp::BitRev, src: self.vreg(src) });
                    }
                }
            }

            // ---- MAdd (`acc +/- lhs * rhs`) ----
            Inst::MAdd { dst, ty, lhs, rhs, acc, is_sub } => {
                if ty.is_float() {
                    let is64 = ty == Ty::F64;
                    let prod = self.mf.new_vreg(X64RegClass::Xmm);
                    out.push(X64Inst::FltBin {
                        dst: prod,
                        is64,
                        op: crate::ir::FltBinOp::FMul,
                        lhs: self.vreg(lhs),
                        rhs: self.vreg(rhs),
                    });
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
                out.push(X64Inst::FltBin { dst: self.vreg(dst), is64, op, lhs: self.vreg(lhs), rhs: self.vreg(rhs) });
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
                out.push(X64Inst::UComi { is64, lhs: self.vreg(lhs), rhs: self.vreg(rhs) });
                out.push(X64Inst::SetFcc { dst: self.vreg(dst), op });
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
                    // Branchless XMM select via GPR bitcast + `cmov` (avoids CFG splitting inside select_inst!).
                    let is64 = ty == Ty::F64;
                    let tg = self.mf.new_vreg(X64RegClass::Gpr);
                    let fg = self.mf.new_vreg(X64RegClass::Gpr);
                    let og = self.mf.new_vreg(X64RegClass::Gpr);
                    out.push(X64Inst::MovGprXmm { dst: tg, src: self.vreg(tval), is64, to_xmm: false });
                    out.push(X64Inst::MovGprXmm { dst: fg, src: self.vreg(fval), is64, to_xmm: false });
                    let c = self.clean_narrow(out, cond, self.f.val_ty[cond.index()], false);
                    out.push(X64Inst::Test { is64: false, lhs: c, rhs: c });
                    out.push(X64Inst::CMov { dst: og, is64, cc: X64Cc::Ne, fval: fg, tval: tg });
                    out.push(X64Inst::MovGprXmm { dst: self.vreg(dst), src: og, is64, to_xmm: true });
                    return Some(());
                }
                if !ty.is_scalar_gpr() {
                    return None;
                }
                let is64 = ty.is_64();
                let cc = if let Some((cb, ci)) = self.def_loc[cond.index()]
                    && cb == bi
                    && self.fused[bi][ci]
                {
                    match self.f.blocks[bi].insts[ci] {
                        Inst::ICmp { ty: cty, op, lhs, rhs, .. } => self.emit_icmp_flags(out, cty, op, lhs, rhs),
                        Inst::ICmpImm { ty: cty, op, lhs, imm, .. } => {
                            self.emit_icmp_imm_flags(bi, out, cty, op, lhs, imm)
                        }
                        _ => unreachable!(),
                    }
                } else {
                    let c = self.clean_narrow(out, cond, self.f.val_ty[cond.index()], false);
                    out.push(X64Inst::Test { is64: false, lhs: c, rhs: c });
                    X64Cc::Ne
                };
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
                    out.push(X64Inst::Store { src: self.vreg(val), size: X64MemSize::from_ty(ty), mem });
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
                // Direct 0-cycle `pxor xmm, xmm` for zero splat and `pcmpeqd xmm, xmm` for all-ones splat!
                if let Some((db, di)) = self.def_loc[src.index()]
                    && let Inst::Const { ty, val, .. } = self.f.blocks[db].insts[di]
                    && !matches!(elem, crate::ir::VecElem::F32 | crate::ir::VecElem::F64)
                {
                    let mask = match elem {
                        crate::ir::VecElem::I8 => 0xFF,
                        crate::ir::VecElem::I16 => 0xFFFF,
                        crate::ir::VecElem::I32 => 0xFFFF_FFFF,
                        crate::ir::VecElem::I64 => u64::MAX,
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
                out.push(X64Inst::VecBin {
                    dst: self.vreg(dst),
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
                out.push(X64Inst::VecExtract { dst: self.vreg(dst), elem, vec: self.vreg(vec), lane });
            }
            Inst::VecInsert { dst, elem, vec, lane, val } => {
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

            // Never created for x86-64: `vectorize::target::supports` does not offer them.
            Inst::VecConst { .. }
            | Inst::VecLow { .. }
            | Inst::VecReduce { .. }
            | Inst::VecAnyTrue { .. }
            | Inst::VecFirstTrue { .. }
            | Inst::VecExt { .. }
            | Inst::VecTbl { .. } => return None,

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

                // 2. Map register arguments (`SYSV_ARG_GPRS` + `SYSV_ARG_XMMS`).
                for &(reg, ty, val) in &ci.args {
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
                out.push(X64Inst::Mov { dst: X64Reg::phys(RAX), src: l_lo, class: X64RegClass::Gpr });
                out.push(X64Inst::MulHi { is64: true, signed: false, rhs: r_lo });
                let mul_hi = self.mf.new_vreg(X64RegClass::Gpr);
                out.push(X64Inst::Mov { dst: d_lo, src: X64Reg::phys(RAX), class: X64RegClass::Gpr });
                out.push(X64Inst::Mov { dst: mul_hi, src: X64Reg::phys(RDX), class: X64RegClass::Gpr });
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
                            out.push(X64Inst::UComi { is64: ty == Ty::F64, lhs: self.vreg(lhs), rhs: self.vreg(rhs) });
                            out.push(X64Inst::JmpFcc { op, target: t_tgt });
                            out.push(X64Inst::Jmp(e_tgt));
                        }
                        Inst::IntBinImm { ty, op: IntBinOp::And, lhs, imm, .. } => {
                            let is64 = ty.is_64();
                            let l = self.clean_narrow(out, lhs, ty, false);
                            let i32_m = fit_i32(imm & ty.mask_u64(), is64)?;
                            out.push(X64Inst::TestImm { is64, lhs: l, imm: i32_m });
                            out.push(X64Inst::Jcc { cc: X64Cc::Ne, target: t_tgt });
                            out.push(X64Inst::Jmp(e_tgt));
                        }
                        Inst::IntBin { ty, op: IntBinOp::And, lhs, rhs, .. } => {
                            out.push(X64Inst::Test { is64: ty.is_64(), lhs: self.vreg(lhs), rhs: self.vreg(rhs) });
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
                        if !is64 {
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
                    out.push(X64Inst::CmpImm { is64: true, lhs: idx_reg, imm: span as i32 });
                    out.push(X64Inst::Jcc { cc: X64Cc::Ae, target: def_tgt });
                    self.mf.blocks[bi].succs.push(def_tgt);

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
                    out.push(X64Inst::JmpTable { idx: idx_reg, targets });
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
                for &(reg, ty, val) in &args {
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
                out.push(X64Inst::TailCall { target: mt, arg_gpr_mask, arg_xmm_mask });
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
}
