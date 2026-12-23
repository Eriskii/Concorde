//! Dominator-tree GVN/CSE, aggressive InstCombine, Granlund-Montgomery constant div/mod,
//! branchless diamond if-conversion (`Select`), and Dead Code Elimination (DCE).

use crate::attrs::FnAttrs;
use crate::ir::{
    AbiReg, BlockId, CallTarget, DomTree, FCmpOp, FltBinOp, FltUnOp, GlobalKind, ICmpOp, Inst, IntBinOp, IntUnOp,
    SlotId, SsaFn, Terminator, Ty, Val, VecBinOp, VecElem, VecUnOp,
};
use crate::sccp::{apply_val_replacements, fold_fcmp, fold_flt_bin, fold_flt_un, fold_icmp, fold_int_bin, fold_int_un};
use concorde_cpu::{FxMap, FxSet};

const MAX_GVN_INSTS: usize = 32_768;

/// Unsigned Granlund-Montgomery magic multiplier for `n / d` (`d >= 3`, non-power-of-two).
#[derive(Clone, Copy, Debug)]
struct UMagic {
    mult: u64,
    add: bool,
    shift: u32,
}

/// Computes unsigned magic `(mult, add, shift)` for width `W` (`32` or `64`) and divisor `d >= 3` (non-pow2).
/// Follows Hacker's Delight (2nd ed., Ch. 10-9, `magicu`) using overflow-free incremental division in `u128`.
fn compute_umagic(bits: u32, d: u64) -> Option<UMagic> {
    if d < 3 || d.is_power_of_two() || (bits != 32 && bits != 64) {
        return None;
    }
    let d128 = d as u128;
    let two_wm1: u128 = 1u128 << (bits - 1);
    let two_w: u128 = 1u128 << bits;
    let max_u: u128 = two_w - 1;
    let nc: u128 = max_u - ((max_u - d128) % d128);
    let mut p: u32 = bits - 1;
    let mut q1: u128 = two_wm1 / nc;
    let mut r1: u128 = two_wm1 - q1 * nc;
    let mut q2: u128 = (two_wm1 - 1) / d128;
    let mut r2: u128 = (two_wm1 - 1) - q2 * d128;
    let mut add = false;
    loop {
        p += 1;
        if r1 >= nc - r1 {
            q1 = 2 * q1 + 1;
            r1 = 2 * r1 - nc;
        } else {
            q1 *= 2;
            r1 *= 2;
        }
        if r2 + 1 >= d128 - r2 {
            if q2 >= two_wm1 - 1 {
                add = true;
            }
            q2 = 2 * q2 + 1;
            r2 = 2 * r2 + 1 - d128;
        } else {
            if q2 >= two_wm1 {
                add = true;
            }
            q2 *= 2;
            r2 = 2 * r2 + 1;
        }
        let delta = d128 - 1 - r2;
        if !(p < 2 * bits && (q1 < delta || (q1 == delta && r1 == 0))) {
            break;
        }
    }
    let mult = ((q2 + 1) & max_u) as u64;
    let shift = p - bits;
    if (!add && shift >= bits) || (add && (shift == 0 || shift > bits)) {
        return None;
    }
    Some(UMagic { mult, add, shift })
}

/// Signed Granlund-Montgomery magic multiplier for `n / d` (`d >= 3`, non-power-of-two).
#[derive(Clone, Copy, Debug)]
struct SMagic {
    mult: i64,
    add_n: bool,
    shift: u32,
}

/// Computes signed magic `(mult, add_n, shift)` for width `W` (`32` or `64`) and positive divisor `d >= 3`.
/// Follows Hacker's Delight (2nd ed., Ch. 10, `magic`).
fn compute_smagic_pos(bits: u32, d: i64) -> Option<SMagic> {
    if d < 3 || (d as u64).is_power_of_two() {
        return None;
    }
    let two_wm1: u128 = 1u128 << (bits - 1);
    let two_w: u128 = 1u128 << bits;
    let ad = d as u128;
    let t = two_wm1;
    let anc = t - 1 - (t % ad);
    let mut p = bits - 1;
    let mut q1 = two_wm1 / anc;
    let mut r1 = two_wm1 - q1 * anc;
    let mut q2 = two_wm1 / ad;
    let mut r2 = two_wm1 - q2 * ad;
    loop {
        p += 1;
        q1 *= 2;
        r1 *= 2;
        if r1 >= anc {
            q1 += 1;
            r1 -= anc;
        }
        q2 *= 2;
        r2 *= 2;
        if r2 >= ad {
            q2 += 1;
            r2 -= ad;
        }
        let delta = ad - r2;
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
        if p >= 2 * bits {
            return None;
        }
    }
    let mag_u = q2 + 1;
    let shift = p - bits;
    let add_n = mag_u >= two_wm1;
    let mult = if bits == 32 {
        (mag_u as u32 as i32) as i64
    } else {
        (mag_u % two_w) as i64
    };
    Some(SMagic { mult, add_n, shift })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ExprKey {
    Const(Ty, u64),
    StackAddr(SlotId, i32),
    GlobalAddr(GlobalKind),
    ParamAddr(u32),
    IntBin(Ty, IntBinOp, Val, Val),
    IntBinImm(Ty, IntBinOp, Val, u64),
    IntUn(Ty, IntUnOp, Val),
    FltBin(Ty, FltBinOp, Val, Val),
    FltUn(Ty, FltUnOp, Val),
    MAdd(Ty, Val, Val, Val, bool),
    ICmp(Ty, ICmpOp, Val, Val),
    ICmpImm(Ty, ICmpOp, Val, u64),
    FCmp(Ty, FCmpOp, Val, Val),
    Select(Ty, Val, Val, Val),
    ZExt(Ty, Ty, Val),
    SExt(Ty, Ty, Val),
    Trunc(Ty, Ty, Val),
    Bitcast(Ty, Val),
    PtrIdx(Val, Val, u8),
    VecSplat(VecElem, Val),
    VecBin(VecElem, VecBinOp, Val, Val),
    VecUn(VecElem, VecUnOp, Val),
    VecBsl(Val, Val, Val),
}

#[inline]
fn is_commutative_int(op: IntBinOp) -> bool {
    matches!(op, IntBinOp::Add | IntBinOp::Mul | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor | IntBinOp::MulHU | IntBinOp::MulHS)
}

/// Exact check whether `val` is encodable as an ARM64 logical bitmask immediate (for `and`/`orr`/`eor` imm).
fn is_a64_logical_imm(is64: bool, mut val: u64) -> bool {
    let bits: u32 = if is64 { 64 } else { 32 };
    if !is64 {
        val &= 0xFFFF_FFFF;
    }
    if val == 0 || (is64 && val == u64::MAX) || (!is64 && val == 0xFFFF_FFFF) {
        return false;
    }
    let mut size = bits;
    while size > 2 {
        let half = size / 2;
        let mask = (1u64 << half) - 1;
        if (val & mask) != ((val >> half) & mask) {
            break;
        }
        size = half;
        val &= mask;
    }
    let mask = if size == 64 { u64::MAX } else { (1u64 << size) - 1 };
    let v = val & mask;
    let ones = v.count_ones();
    if ones == 0 || ones == size {
        return false;
    }
    let rot = if (v & 1) != 0 && (v & (1u64 << (size - 1))) != 0 {
        let inv = (!v) & mask;
        let tz = inv.trailing_zeros();
        let inv_r = if tz == 0 { inv } else { ((inv >> tz) | (inv << (size - tz))) & mask };
        inv_r.count_ones() == size - ones && inv_r == (1u64 << (size - ones)) - 1
    } else {
        let tz = v.trailing_zeros();
        let vr = if tz == 0 { v } else { ((v >> tz) | (v << (size - tz))) & mask };
        vr == (1u64 << ones) - 1
    };
    rot
}

/// True if folding `IntBin(op, lhs, Const(c))` into `IntBinImm(op, lhs, c)` produces a native single-insn ARM64
/// immediate or triggers an algebraic/strength-reduction simplification (keeping large 64-bit `Mul`/`MulHU`/`MulHS`
/// constants as `Inst::Const` so LICM hoists them out of loops and `MAdd`/`MSub` fusion sees `DefInfo::Mul`).
pub(crate) fn is_cheap_a64_imm(ty: Ty, op: IntBinOp, c: u64) -> bool {
    let mask = ty.mask_u64();
    let cm = c & mask;
    match op {
        IntBinOp::Shl | IntBinOp::LShr | IntBinOp::AShr | IntBinOp::Ror => true,
        IntBinOp::UDiv | IntBinOp::URem | IntBinOp::SDiv | IntBinOp::SRem => true,
        IntBinOp::Add | IntBinOp::Sub => {
            let neg = cm.wrapping_neg() & mask;
            cm <= 4095
                || (cm & !0xFF_F000) == 0
                || neg <= 4095
                || (neg & !0xFF_F000) == 0
        }
        IntBinOp::And | IntBinOp::Or | IntBinOp::Xor => {
            cm == 0 || cm == mask || is_a64_logical_imm(ty.is_64(), cm)
        }
        IntBinOp::Mul => cm == 0 || cm == 1 || cm == mask || cm.is_power_of_two(),
        IntBinOp::MulHU | IntBinOp::MulHS => false,
    }
}

#[inline]
fn expr_key(inst: &Inst) -> Option<ExprKey> {
    Some(match *inst {
        Inst::Const { ty, val, .. } => ExprKey::Const(ty, val & ty.mask_u64()),
        Inst::StackAddr { slot, off, .. } => ExprKey::StackAddr(slot, off),
        Inst::GlobalAddr { kind, .. } => ExprKey::GlobalAddr(kind),
        Inst::ParamAddr { off, .. } => ExprKey::ParamAddr(off),
        Inst::IntBin { ty, op, lhs, rhs, .. }
            if !matches!(op, IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem) =>
        {
            let (a, b) = if is_commutative_int(op) && rhs < lhs { (rhs, lhs) } else { (lhs, rhs) };
            ExprKey::IntBin(ty, op, a, b)
        }
        Inst::IntBinImm { ty, op, lhs, imm, .. }
            if !matches!(op, IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem) || imm != 0 =>
        {
            ExprKey::IntBinImm(ty, op, lhs, imm & ty.mask_u64())
        }
        Inst::IntUn { ty, op, src, .. } => ExprKey::IntUn(ty, op, src),
        Inst::FltBin { ty, op, lhs, rhs, .. } => ExprKey::FltBin(ty, op, lhs, rhs),
        Inst::FltUn { ty, op, src, .. } => ExprKey::FltUn(ty, op, src),
        Inst::MAdd { ty, lhs, rhs, acc, is_sub, .. } => {
            let (a, b) = if ty.is_scalar_gpr() && rhs < lhs { (rhs, lhs) } else { (lhs, rhs) };
            ExprKey::MAdd(ty, a, b, acc, is_sub)
        }
        Inst::ICmp { ty, op, lhs, rhs, .. } => {
            let (op, a, b) = if matches!(op, ICmpOp::Eq | ICmpOp::Ne) && rhs < lhs {
                (op, rhs, lhs)
            } else {
                (op, lhs, rhs)
            };
            ExprKey::ICmp(ty, op, a, b)
        }
        Inst::ICmpImm { ty, op, lhs, imm, .. } => ExprKey::ICmpImm(ty, op, lhs, imm & ty.mask_u64()),
        Inst::FCmp { ty, op, lhs, rhs, .. } => ExprKey::FCmp(ty, op, lhs, rhs),
        Inst::Select { ty, cond, tval, fval, .. } => ExprKey::Select(ty, cond, tval, fval),
        Inst::ZExt { dst_ty, src_ty, src, .. } => ExprKey::ZExt(dst_ty, src_ty, src),
        Inst::SExt { dst_ty, src_ty, src, .. } => ExprKey::SExt(dst_ty, src_ty, src),
        Inst::Trunc { dst_ty, src_ty, src, .. } => ExprKey::Trunc(dst_ty, src_ty, src),
        Inst::Bitcast { dst_ty, src, .. } => ExprKey::Bitcast(dst_ty, src),
        Inst::PtrIdx { base, idx, scale, .. } => ExprKey::PtrIdx(base, idx, scale),
        Inst::VecSplat { elem, src, .. } => ExprKey::VecSplat(elem, src),
        Inst::VecBin { elem, op, lhs, rhs, .. } => ExprKey::VecBin(elem, op, lhs, rhs),
        Inst::VecUn { elem, op, src, .. } => ExprKey::VecUn(elem, op, src),
        Inst::VecBsl { mask, tval, fval, .. } => ExprKey::VecBsl(mask, tval, fval),
        _ => return None,
    })
}

/// Runs InstCombine + Granlund-Montgomery div/mod + Dominator-tree GVN + Diamond If-Conversion + DCE on `f`.
pub fn run(f: &mut SsaFn, opt_mode: u8) -> bool {
    run_with_attrs(f, opt_mode, None)
}

/// Runs InstCombine + Granlund-Montgomery div/mod + Dominator-tree GVN (with `PURE` call CSE) +
/// Switch Folding + Diamond If-Conversion + DCE on `f`.
pub fn run_with_attrs(f: &mut SsaFn, opt_mode: u8, attrs: Option<&[FnAttrs]>) -> bool {
    if f.blocks.is_empty() || f.inst_count() > MAX_GVN_INSTS {
        return dce(f);
    }
    let mut changed = false;
    changed |= instcombine(f, opt_mode);
    if opt_mode >= 2 && simplify_branch_implied(f) {
        changed = true;
        changed |= instcombine(f, opt_mode);
    }
    let gvn_changed = dom_gvn(f, attrs);
    changed |= gvn_changed;
    if opt_mode >= 2 {
        if fold_switch_chains(f) {
            changed = true;
        }
        let ic_changed = if_convert_diamonds(f);
        if ic_changed {
            changed = true;
            changed |= instcombine(f, opt_mode);
        }
        if (gvn_changed || ic_changed) && simplify_branch_implied(f) {
            changed = true;
            changed |= instcombine(f, opt_mode);
        }
        if reassociate_late_operand(f) {
            changed = true;
        }
    }
    changed |= dce(f);
    changed
}

/// Strength-reduces `a * k` (or `acc +/- a * k`) when `k = 2^s + 1` or `k = 2^s - 1` into 1–2 cycle
/// shift+add/sub ops (`add/sub d, a, a, lsl #s`) instead of 3-cycle `mul`/`madd`/`msub` + constant register.
fn emit_mul_shift_add_sub(
    f: &mut SsaFn,
    out: &mut Vec<Inst>,
    dst: Val,
    ty: Ty,
    a: Val,
    k: u64,
    acc_opt: Option<(Val, bool)>,
) -> bool {
    if !matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) {
        return false;
    }
    let bits = ty.bits() as u64;
    let km = k & ty.mask_u64();
    if km >= 3 && (km - 1).is_power_of_two() {
        let s = (km - 1).trailing_zeros() as u64;
        if s >= 1 && s < bits {
            let sh = f.new_val(ty);
            out.push(Inst::IntBinImm { dst: sh, ty, op: IntBinOp::Shl, lhs: a, imm: s });
            if let Some((acc, is_sub)) = acc_opt {
                let prod = f.new_val(ty);
                out.push(Inst::IntBin { dst: prod, ty, op: IntBinOp::Add, lhs: a, rhs: sh });
                out.push(Inst::IntBin {
                    dst,
                    ty,
                    op: if is_sub { IntBinOp::Sub } else { IntBinOp::Add },
                    lhs: acc,
                    rhs: prod,
                });
            } else {
                out.push(Inst::IntBin { dst, ty, op: IntBinOp::Add, lhs: a, rhs: sh });
            }
            return true;
        }
    }
    if km >= 3 && (km + 1).is_power_of_two() {
        let s = (km + 1).trailing_zeros() as u64;
        if s >= 2 && s < bits {
            if let Some((acc, is_sub)) = acc_opt {
                // `acc - a*(2^s - 1) == acc + (a - (a << s))`, `acc + a*(2^s - 1) == acc - (a - (a << s))`:
                // `Sub(a, Shl(a, s))` lowers to 1 ARM64 `sub t, a, a, lsl #s` (1 cyc) + 1 `add/sub` (1 cyc)!
                let sh = f.new_val(ty);
                out.push(Inst::IntBinImm { dst: sh, ty, op: IntBinOp::Shl, lhs: a, imm: s });
                let neg_prod = f.new_val(ty);
                out.push(Inst::IntBin { dst: neg_prod, ty, op: IntBinOp::Sub, lhs: a, rhs: sh });
                out.push(Inst::IntBin {
                    dst,
                    ty,
                    op: if is_sub { IntBinOp::Add } else { IntBinOp::Sub },
                    lhs: acc,
                    rhs: neg_prod,
                });
                return true;
            }
        }
    }
    false
}

/// Reassociates single-use commutative+associative integer chains `(early1 op late) op early2` into
/// `(early1 op early2) op late` when `depth(late) > max(depth(early1), depth(early2)) + 1`, hoisting
/// `early1 op early2` right after its operands so it runs in parallel with `late` (cutting loop-carried
/// critical-path latency and shrinking live ranges of `early1`/`early2`).
fn reassociate_late_operand(f: &mut SsaFn) -> bool {
    let nv = f.val_ty.len();
    if nv == 0 || f.blocks.is_empty() {
        return false;
    }
    let mut use_cnt = vec![0u32; nv];
    for blk in &f.blocks {
        for phi in &blk.phis {
            for &(_, v) in &phi.args {
                if v.is_valid() {
                    use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1);
                }
            }
        }
        for inst in &blk.insts {
            inst.for_each_use(|v| {
                if v.is_valid() {
                    use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1);
                }
            });
        }
        blk.term.for_each_use(|v| {
            if v.is_valid() {
                use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1);
            }
        });
    }

    let mut any_changed = false;
    let mut def_in_blk = vec![u32::MAX; nv];
    let mut depth = vec![0u16; nv];
    let mut touched: Vec<usize> = Vec::new();

    for bi in 0..f.blocks.len() {
        for _round in 0..2 {
            let n_insts = f.blocks[bi].insts.len();
            if n_insts < 3 {
                break;
            }
            touched.clear();
            let mut drop_mask = vec![false; n_insts];
            let mut replace_cur: Vec<(usize, Inst)> = Vec::new();
            let mut insert_front: Vec<Inst> = Vec::new();
            let mut insert_after: Vec<(usize, Inst)> = Vec::new();
            let mut claimed_inner: Vec<bool> = vec![false; n_insts];

            for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
                let mut max_in = 0u16;
                inst.for_each_use(|v| {
                    if v.is_valid() {
                        max_in = max_in.max(depth[v.index()]);
                    }
                });
                let lat: u16 = match *inst {
                    Inst::Const { .. }
                    | Inst::Const128 { .. }
                    | Inst::Param { .. }
                    | Inst::StackAddr { .. }
                    | Inst::GlobalAddr { .. }
                    | Inst::ParamAddr { .. } => 0,
                    Inst::IntBin { op: IntBinOp::Mul, .. } => 3,
                    Inst::IntBin { op: IntBinOp::MulHU | IntBinOp::MulHS, .. } => 4,
                    Inst::MAdd { .. } => 3,
                    Inst::IntBin { op: IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem, .. }
                    | Inst::IntBinImm { op: IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem, .. } => 10,
                    Inst::Load { .. } | Inst::LoadIdx { .. } | Inst::SlotLoad { .. } => 4,
                    Inst::FltBin { op: FltBinOp::FDiv, .. } => 10,
                    Inst::FltBin { .. } => 3,
                    _ => 1,
                };
                let d_val = max_in.saturating_add(lat);
                inst.for_each_def(|d| {
                    let di = d.index();
                    def_in_blk[di] = ii as u32;
                    depth[di] = d_val;
                    touched.push(di);
                });

                if let Inst::IntBin { dst, ty, op, lhs, rhs } = *inst
                    && matches!(op, IntBinOp::Add | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor)
                    && ty.is_scalar_gpr()
                    && lhs != rhs
                {
                    let try_side = |inner_v: Val, other_v: Val| -> Option<(usize, Val, Val, Val)> {
                        if use_cnt[inner_v.index()] != 1 {
                            return None;
                        }
                        let inner_idx = def_in_blk[inner_v.index()];
                        if inner_idx == u32::MAX {
                            return None;
                        }
                        let inner_i = inner_idx as usize;
                        if inner_i >= ii || claimed_inner[inner_i] {
                            return None;
                        }
                        let Inst::IntBin { ty: ity, op: iop, lhs: a, rhs: b, .. } = f.blocks[bi].insts[inner_i] else {
                            return None;
                        };
                        if ity != ty || iop != op {
                            return None;
                        }
                        let da = depth[a.index()];
                        let db = depth[b.index()];
                        let do_ = depth[other_v.index()];
                        if da > db && da > do_.saturating_add(1) {
                            Some((inner_i, a, b, other_v))
                        } else if db > da && db > do_.saturating_add(1) {
                            Some((inner_i, b, a, other_v))
                        } else {
                            None
                        }
                    };
                    let hit = try_side(lhs, rhs).map(|x| (lhs, x)).or_else(|| try_side(rhs, lhs).map(|x| (rhs, x)));
                    if let Some((inner_v, (inner_i, late, early1, early2))) = hit {
                        claimed_inner[inner_i] = true;
                        claimed_inner[ii] = true;
                        drop_mask[inner_i] = true;
                        let new_inner = Inst::IntBin { dst: inner_v, ty, op, lhs: early1, rhs: early2 };
                        let new_cur = Inst::IntBin { dst, ty, op, lhs: inner_v, rhs: late };
                        // Place `new_inner` right after the later intra-block def of `early1`/`early2`.
                        let p1 = def_in_blk[early1.index()];
                        let p2 = def_in_blk[early2.index()];
                        let after = match (p1 != u32::MAX, p2 != u32::MAX) {
                            (true, true) => Some((p1.max(p2) as usize).min(ii - 1)),
                            (true, false) => Some((p1 as usize).min(ii - 1)),
                            (false, true) => Some((p2 as usize).min(ii - 1)),
                            (false, false) => None,
                        };
                        match after {
                            Some(pos) => insert_after.push((pos, new_inner)),
                            None => insert_front.push(new_inner),
                        }
                        replace_cur.push((ii, new_cur));
                        // Update estimated depth of `inner_v` and `dst`.
                        let d_new_inner = depth[early1.index()].max(depth[early2.index()]).saturating_add(1);
                        depth[inner_v.index()] = d_new_inner;
                        depth[dst.index()] = d_new_inner.max(depth[late.index()]).saturating_add(1);
                    }
                }
            }

            for &di in &touched {
                def_in_blk[di] = u32::MAX;
                depth[di] = 0;
            }
            if replace_cur.is_empty() {
                break;
            }

            let old = std::mem::take(&mut f.blocks[bi].insts);
            let mut out = Vec::with_capacity(old.len());
            let mut cur_map = vec![None; n_insts];
            for (ci, inst) in replace_cur {
                cur_map[ci] = Some(inst);
            }
            insert_after.sort_by_key(|(pos, _)| *pos);
            let mut after_cursor = 0usize;
            let lead_params = old.iter().take_while(|i| matches!(i, Inst::Param { .. })).count();
            for (idx, inst) in old.into_iter().enumerate() {
                if idx == lead_params && !insert_front.is_empty() {
                    out.append(&mut insert_front);
                }
                if let Some(repl_i) = cur_map[idx].take() {
                    out.push(repl_i);
                } else if !drop_mask[idx] {
                    out.push(inst);
                }
                while after_cursor < insert_after.len() && insert_after[after_cursor].0 == idx {
                    out.push(insert_after[after_cursor].1.clone());
                    after_cursor += 1;
                }
            }
            if !insert_front.is_empty() {
                out.append(&mut insert_front);
            }
            f.blocks[bi].insts = out;
            any_changed = true;
        }
    }
    any_changed
}

/// Compact metadata about each SSA value's defining instruction for single-pass InstCombine.
#[derive(Clone, Copy)]
enum DefInfo {
    None,
    Const(u64),
    NonZero,
    BinImm(Ty, IntBinOp, Val, u64),
    Add(Ty, Val, Val),
    Sub(Ty, Val, Val),
    And(Ty, Val, Val),
    Or(Ty, Val, Val),
    Mul(Ty, Val, Val),
    FMul(Ty, Val, Val),
    Neg(Ty, Val),
    ZExt(Ty, Val),
    SExt(Ty, Val),
    PtrIdx(Val, Val, u8),
    ICmp(Ty, ICmpOp, Val, Val),
    ICmpImm(Ty, ICmpOp, Val, u64),
    FCmp,
    Bool01,
    Select(Val, Val, Val),
}

fn record_def(inst: &Inst, defs: &mut [DefInfo]) {
    match *inst {
        Inst::Const { dst, ty, val } => defs[dst.index()] = DefInfo::Const(val & ty.mask_u64()),
        Inst::StackAddr { dst, .. } | Inst::GlobalAddr { dst, .. } | Inst::ParamAddr { dst, .. } => {
            defs[dst.index()] = DefInfo::NonZero;
        }
        Inst::IntBinImm { dst, ty, op, lhs, imm } => defs[dst.index()] = DefInfo::BinImm(ty, op, lhs, imm),
        Inst::IntBin { dst, ty, op: IntBinOp::Add, lhs, rhs } => defs[dst.index()] = DefInfo::Add(ty, lhs, rhs),
        Inst::IntBin { dst, ty, op: IntBinOp::Sub, lhs, rhs } => defs[dst.index()] = DefInfo::Sub(ty, lhs, rhs),
        Inst::IntBin { dst, ty, op: IntBinOp::And, lhs, rhs } => defs[dst.index()] = DefInfo::And(ty, lhs, rhs),
        Inst::IntBin { dst, ty, op: IntBinOp::Or, lhs, rhs } => defs[dst.index()] = DefInfo::Or(ty, lhs, rhs),
        Inst::IntBin { dst, ty, op: IntBinOp::Mul, lhs, rhs } => defs[dst.index()] = DefInfo::Mul(ty, lhs, rhs),
        Inst::FltBin { dst, ty, op: FltBinOp::FMul, lhs, rhs } => defs[dst.index()] = DefInfo::FMul(ty, lhs, rhs),
        Inst::IntUn { dst, ty, op: IntUnOp::Neg, src } => defs[dst.index()] = DefInfo::Neg(ty, src),
        Inst::ZExt { dst, src_ty, src, .. } => defs[dst.index()] = DefInfo::ZExt(src_ty, src),
        Inst::SExt { dst, src_ty, src, .. } => defs[dst.index()] = DefInfo::SExt(src_ty, src),
        Inst::PtrIdx { dst, base, idx, scale } => defs[dst.index()] = DefInfo::PtrIdx(base, idx, scale),
        Inst::ICmp { dst, ty, op, lhs, rhs } => defs[dst.index()] = DefInfo::ICmp(ty, op, lhs, rhs),
        Inst::ICmpImm { dst, ty, op, lhs, imm } => defs[dst.index()] = DefInfo::ICmpImm(ty, op, lhs, imm),
        Inst::FCmp { dst, .. } => defs[dst.index()] = DefInfo::FCmp,
        Inst::AtomicCas { dst_ok, .. } => defs[dst_ok.index()] = DefInfo::Bool01,
        Inst::IntOvf { dst_ovf, .. } => defs[dst_ovf.index()] = DefInfo::Bool01,
        Inst::Select { dst, cond, tval, fval, .. } => defs[dst.index()] = DefInfo::Select(cond, tval, fval),
        _ => {}
    }
}

/// Strips high shifted-in lanes `a | (b << sh)` (where `(mask >> sh) == 0`) and redundant `x & m2`
/// (where `(m2 & mask) == mask`) from `v` when only bits in `mask` are observed.
fn strip_high_or_shl(mut v: Val, mask: u64, defs: &[DefInfo]) -> Val {
    for _ in 0..8 {
        match defs.get(v.index()).copied().unwrap_or(DefInfo::None) {
            DefInfo::Or(oty, a, b) if oty.is_scalar_gpr() => {
                let sh_mask = oty.bits() as u64 - 1;
                if let Some(DefInfo::BinImm(_, IntBinOp::Shl, _, sh)) = defs.get(b.index()).copied()
                    && {
                        let eff = sh & sh_mask;
                        eff > 0 && (eff >= 64 || (mask >> eff) == 0)
                    }
                {
                    v = a;
                    continue;
                }
                if let Some(DefInfo::BinImm(_, IntBinOp::Shl, _, sh)) = defs.get(a.index()).copied()
                    && {
                        let eff = sh & sh_mask;
                        eff > 0 && (eff >= 64 || (mask >> eff) == 0)
                    }
                {
                    v = b;
                    continue;
                }
            }
            DefInfo::BinImm(_, IntBinOp::And, inner, m2) if (m2 & mask) == mask => {
                v = inner;
                continue;
            }
            _ => {}
        }
        break;
    }
    v
}

fn is_bool01(v: Val, defs: &[DefInfo], depth: u8) -> bool {
    if depth == 0 || !v.is_valid() {
        return false;
    }
    match defs.get(v.index()).copied().unwrap_or(DefInfo::None) {
        DefInfo::ICmp(..) | DefInfo::ICmpImm(..) | DefInfo::FCmp | DefInfo::Bool01 | DefInfo::Const(0 | 1) => true,
        DefInfo::BinImm(_, IntBinOp::And, _, 1) => true,
        DefInfo::ZExt(_, inner) => is_bool01(inner, defs, depth - 1),
        DefInfo::Select(_, tv, fv) => is_bool01(tv, defs, depth - 1) && is_bool01(fv, defs, depth - 1),
        _ => false,
    }
}

/// Strips optional `ZExt` from a `0/1` boolean value, returning the underlying narrow boolean if `is_bool01`.
fn unwrap_bool01(v: Val, defs: &[DefInfo]) -> Option<Val> {
    if let Some(DefInfo::ZExt(_, inner)) = defs.get(v.index()).copied()
        && is_bool01(inner, defs, 4)
    {
        return Some(inner);
    }
    if is_bool01(v, defs, 4) { Some(v) } else { None }
}

/// Matches `val & (-zext(cond))` (or `(-zext(cond)) & val`, or `val & (-cond)`) where `cond` is a `0/1` boolean,
/// returning `Some((val, cond))`.
fn match_neg_mask(v: Val, defs: &[DefInfo]) -> Option<(Val, Val)> {
    let DefInfo::And(aty, a, b) = defs.get(v.index()).copied()? else {
        return None;
    };
    let check = |cand_val: Val, cand_mask: Val| -> Option<(Val, Val)> {
        let DefInfo::Neg(nty, nsrc) = defs.get(cand_mask.index()).copied()? else {
            return None;
        };
        if nty.bits() != aty.bits() {
            return None;
        }
        let cond = unwrap_bool01(nsrc, defs)?;
        Some((cand_val, cond))
    };
    check(a, b).or_else(|| check(b, a))
}

fn is_known_nonzero(v: Val, defs: &[DefInfo], block_nz: &FxSet<u32>, depth: u8) -> bool {
    if depth == 0 || !v.is_valid() {
        return false;
    }
    if block_nz.contains(&v.0) {
        return true;
    }
    match defs.get(v.index()).copied().unwrap_or(DefInfo::None) {
        DefInfo::Const(c) => c != 0,
        DefInfo::NonZero => true,
        DefInfo::Or(_, a, b) => {
            is_known_nonzero(a, defs, block_nz, depth - 1) || is_known_nonzero(b, defs, block_nz, depth - 1)
        }
        DefInfo::BinImm(_, IntBinOp::Or, _, c) => c != 0,
        DefInfo::ZExt(_, inner) => is_known_nonzero(inner, defs, block_nz, depth - 1),
        DefInfo::Select(_, a, b) => {
            is_known_nonzero(a, defs, block_nz, depth - 1) && is_known_nonzero(b, defs, block_nz, depth - 1)
        }
        _ => false,
    }
}

/// Computes per-block SSA values provably non-zero at block entry via dominator-tree propagation of:
/// - `StackAddr` / `GlobalAddr` / `ParamAddr` / non-zero `Const`,
/// - dominating single-predecessor `BrICmpImm(Ne/Eq, p, 0)` null-check edges (e.g. `Vec::with_capacity` OOM check),
/// - dominating dereferenced `Load`/`Store` base pointers,
/// - `Ty::Ptr` loop Phis seeded by proven non-zero pointers and stepped by inbounds `PtrIdx` or small `+1..=64` adds.
fn compute_block_nonzero(f: &SsaFn) -> Vec<FxSet<u32>> {
    let nb = f.blocks.len();
    let mut nz_out: Vec<FxSet<u32>> = vec![FxSet::default(); nb];
    let mut nz_in: Vec<FxSet<u32>> = vec![FxSet::default(); nb];
    let dom = DomTree::compute(f);
    if dom.rpo.is_empty() {
        return nz_in;
    }
    let preds = f.preds();
    let nv = f.val_ty.len();
    let mut is_ptr_step_of: Vec<Option<Val>> = vec![None; nv];
    let mut bool_vals = vec![false; nv];
    for blk in &f.blocks {
        for inst in &blk.insts {
            match *inst {
                Inst::ICmp { dst, .. } | Inst::ICmpImm { dst, .. } | Inst::FCmp { dst, .. } => {
                    bool_vals[dst.index()] = true;
                }
                Inst::ZExt { dst, src, .. } if bool_vals[src.index()] => {
                    bool_vals[dst.index()] = true;
                }
                Inst::PtrIdx { dst, base, idx, scale }
                    if scale <= 4 && (bool_vals[idx.index()] || matches!(f.val_ty(base), Ty::Ptr)) =>
                {
                    if bool_vals[idx.index()] {
                        is_ptr_step_of[dst.index()] = Some(base);
                    }
                }
                Inst::IntBinImm { dst, ty: Ty::Ptr, op: IntBinOp::Add, lhs, imm } if (1..=64).contains(&imm) => {
                    is_ptr_step_of[dst.index()] = Some(lhs);
                }
                _ => {}
            }
        }
    }

    let mut visited = vec![false; nb];
    for &b in &dom.rpo {
        let bi = b.index();
        let mut cur = if bi != BlockId::ENTRY.index() {
            let idom = dom.idom[bi];
            if idom != u32::MAX { nz_out[idom as usize].clone() } else { FxSet::default() }
        } else {
            FxSet::default()
        };

        // Single-predecessor branch edge facts: `BrICmpImm(Ne, p, 0, b, _)` or `BrICmpImm(Eq, p, 0, _, b)`.
        if preds[bi].len() == 1 {
            let p = preds[bi][0];
            match f.blocks[p.index()].term {
                Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb }
                    if then_bb != else_bb && (imm & ty.mask_u64()) == 0 =>
                {
                    if (op == ICmpOp::Ne && then_bb == b) || (op == ICmpOp::Eq && else_bb == b) {
                        cur.insert(lhs.0);
                    }
                }
                _ => {}
            }
        }

        // `Ty::Ptr` Phis (both diamond merges like `RawVec::with_capacity` and loop Phis) whose non-backedge
        // incoming values are all proven non-zero along their respective incoming edges `pr -> b`!
        for phi in &f.blocks[bi].phis {
            if phi.ty == Ty::Ptr && !phi.args.is_empty() {
                let mut saw_outside = false;
                let mut all_ok = true;
                for &(pr, v) in &phi.args {
                    if is_ptr_step_of[v.index()] == Some(phi.dst) {
                        continue;
                    }
                    if dom.dominates(b, pr) {
                        all_ok = false;
                        break;
                    }
                    saw_outside = true;
                    let edge_nz = cur.contains(&v.0)
                        || (visited[pr.index()] && nz_out[pr.index()].contains(&v.0))
                        || matches!(
                            f.blocks[pr.index()].term,
                            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb }
                                if lhs == v
                                    && then_bb != else_bb
                                    && (imm & ty.mask_u64()) == 0
                                    && ((op == ICmpOp::Ne && then_bb == b) || (op == ICmpOp::Eq && else_bb == b))
                        );
                    if !edge_nz {
                        all_ok = false;
                        break;
                    }
                }
                if saw_outside && all_ok {
                    cur.insert(phi.dst.0);
                }
            }
        }

        nz_in[bi] = cur.clone();

        for inst in &f.blocks[bi].insts {
            match *inst {
                Inst::StackAddr { dst, .. } | Inst::GlobalAddr { dst, .. } | Inst::ParamAddr { dst, .. } => {
                    cur.insert(dst.0);
                }
                Inst::Const { dst, ty, val } if (val & ty.mask_u64()) != 0 => {
                    cur.insert(dst.0);
                }
                Inst::Copy { dst, src, .. } | Inst::Bitcast { dst, src, .. } if cur.contains(&src.0) => {
                    cur.insert(dst.0);
                }
                Inst::IntBinImm { dst, ty: Ty::Ptr, op: IntBinOp::Add, lhs, imm }
                    if (1..=64).contains(&imm) && cur.contains(&lhs.0) =>
                {
                    cur.insert(dst.0);
                }
                Inst::PtrIdx { dst, base, .. }
                    if is_ptr_step_of[dst.index()] == Some(base) && cur.contains(&base.0) =>
                {
                    cur.insert(dst.0);
                }
                Inst::Select { dst, tval, fval, .. } if cur.contains(&tval.0) && cur.contains(&fval.0) => {
                    cur.insert(dst.0);
                }
                Inst::Load { ptr, off: 0, .. } | Inst::Store { ptr, off: 0, .. } => {
                    cur.insert(ptr.0);
                }
                _ => {}
            }
        }

        nz_out[bi] = cur;
        visited[bi] = true;
    }

    nz_in
}

fn instcombine(f: &mut SsaFn, opt_mode: u8) -> bool {
    let rpo = f.rpo();
    let nv = f.val_ty.len();
    let mut use_cnt = vec![0u32; nv];
    for &b in &rpo {
        let blk = &f.blocks[b.index()];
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

    let block_nz = compute_block_nonzero(f);
    let mut defs = vec![DefInfo::None; nv];
    let mut repl: Vec<Val> = (0..nv as u32).map(Val).collect();
    let mut changed = false;
    let mut cfg_changed = false;

    let resolve = |v: Val, repl: &[Val]| -> Val {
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
    };

    for &b in &rpo {
        let bi = b.index();
        let old_insts = std::mem::take(&mut f.blocks[bi].insts);
        let mut out = Vec::with_capacity(old_insts.len());

        for mut inst in old_insts {
            // Substitute already-simplified operands first.
            let mut op_remapped = false;
            inst.remap_uses(|v| {
                let r = resolve(*v, &repl);
                if r != *v {
                    *v = r;
                    op_remapped = true;
                }
            });
            if op_remapped {
                changed = true;
            }

            // Copy elimination.
            if let Inst::Copy { dst, src, .. } = inst {
                repl[dst.index()] = src;
                changed = true;
                continue;
            }

            // Simplify instruction in place (or emit expansion for magic div/mod).
            let mut emitted_multi = false;
            let out_start = out.len();
            match inst {
                Inst::IntBin { dst, ty, op, lhs, rhs } => {
                    let lc = match defs.get(lhs.index()).copied() {
                        Some(DefInfo::Const(v)) => Some(v),
                        _ => None,
                    };
                    let rc = match defs.get(rhs.index()).copied() {
                        Some(DefInfo::Const(v)) => Some(v),
                        _ => None,
                    };
                    if let (Some(a), Some(b)) = (lc, rc)
                        && let Some(c) = fold_int_bin(ty, op, a, b)
                    {
                        inst = Inst::Const { dst, ty, val: c };
                        changed = true;
                    } else if let Some(c) = rc
                        && is_cheap_a64_imm(ty, op, c)
                    {
                        inst = Inst::IntBinImm { dst, ty, op, lhs, imm: c & ty.mask_u64() };
                        changed = true;
                    } else if let Some(c) = lc
                        && is_commutative_int(op)
                        && is_cheap_a64_imm(ty, op, c)
                    {
                        inst = Inst::IntBinImm { dst, ty, op, lhs: rhs, imm: c & ty.mask_u64() };
                        changed = true;
                    } else if op == IntBinOp::Mul
                        && opt_mode >= 2
                        && let Some((a, k)) = rc.map(|c| (lhs, c)).or_else(|| lc.map(|c| (rhs, c)))
                        && emit_mul_shift_add_sub(f, &mut out, dst, ty, a, k, None)
                    {
                        changed = true;
                        emitted_multi = true;
                    } else if lhs == rhs {
                        match op {
                            IntBinOp::Sub | IntBinOp::Xor => {
                                inst = Inst::Const { dst, ty, val: 0 };
                                changed = true;
                            }
                            IntBinOp::And | IntBinOp::Or => {
                                repl[dst.index()] = lhs;
                                changed = true;
                                continue;
                            }
                            _ => {}
                        }
                    } else if op == IntBinOp::Add
                        && let Some(DefInfo::Sub(sty, b, a)) = defs.get(rhs.index()).copied()
                        && sty == ty
                        && a == lhs
                    {
                        repl[dst.index()] = b;
                        changed = true;
                        continue;
                    } else if op == IntBinOp::Add
                        && let Some(DefInfo::Sub(sty, b, a)) = defs.get(lhs.index()).copied()
                        && sty == ty
                        && a == rhs
                    {
                        repl[dst.index()] = b;
                        changed = true;
                        continue;
                    } else if op == IntBinOp::Sub
                        && let Some(DefInfo::Add(aty, a, b)) = defs.get(lhs.index()).copied()
                        && aty == ty
                        && (a == rhs || b == rhs)
                    {
                        repl[dst.index()] = if a == rhs { b } else { a };
                        changed = true;
                        continue;
                    } else if op == IntBinOp::Sub
                        && let Some(DefInfo::Sub(sty, a, b)) = defs.get(rhs.index()).copied()
                        && sty == ty
                        && a == lhs
                    {
                        repl[dst.index()] = b;
                        changed = true;
                        continue;
                    } else if matches!(op, IntBinOp::Add | IntBinOp::Sub) && matches!(ty, Ty::I32 | Ty::I64) {
                        // Fuse `acc +/- (a * b)` into `MAdd { is_sub }` (or 2-cyc shift+add/sub for `2^s +/- 1`)
                        // when multiply is single-use.
                        let is_sub = op == IntBinOp::Sub;
                        let fused_mul = if let Some(DefInfo::Mul(mty, ma, mb)) = defs.get(rhs.index()).copied()
                            && mty == ty
                            && use_cnt[rhs.index()] == 1
                        {
                            Some((ma, mb, lhs, is_sub))
                        } else if !is_sub
                            && let Some(DefInfo::Mul(mty, ma, mb)) = defs.get(lhs.index()).copied()
                            && mty == ty
                            && use_cnt[lhs.index()] == 1
                        {
                            Some((ma, mb, rhs, false))
                        } else {
                            None
                        };
                        if let Some((ma, mb, acc, sub)) = fused_mul {
                            let mk = match (defs.get(ma.index()).copied(), defs.get(mb.index()).copied()) {
                                (_, Some(DefInfo::Const(k))) => Some((ma, k)),
                                (Some(DefInfo::Const(k)), _) => Some((mb, k)),
                                _ => None,
                            };
                            if let Some((a, k)) = mk
                                && emit_mul_shift_add_sub(f, &mut out, dst, ty, a, k, Some((acc, sub)))
                            {
                                changed = true;
                                emitted_multi = true;
                            } else {
                                inst = Inst::MAdd { dst, ty, lhs: ma, rhs: mb, acc, is_sub: sub };
                                changed = true;
                            }
                        }
                    }
                }
                Inst::MAdd { dst, ty, lhs, rhs, acc, is_sub } if matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) => {
                    let mk = match (defs.get(lhs.index()).copied(), defs.get(rhs.index()).copied()) {
                        (_, Some(DefInfo::Const(k))) => Some((lhs, k)),
                        (Some(DefInfo::Const(k)), _) => Some((rhs, k)),
                        _ => None,
                    };
                    if let Some((a, k)) = mk
                        && emit_mul_shift_add_sub(f, &mut out, dst, ty, a, k, Some((acc, is_sub)))
                    {
                        changed = true;
                        emitted_multi = true;
                    }
                }
                Inst::FltBin { dst, ty, op, lhs, rhs } => {
                    let lc = match defs.get(lhs.index()).copied() {
                        Some(DefInfo::Const(v)) => Some(v),
                        _ => None,
                    };
                    let rc = match defs.get(rhs.index()).copied() {
                        Some(DefInfo::Const(v)) => Some(v),
                        _ => None,
                    };
                    if let (Some(a), Some(b)) = (lc, rc)
                        && let Some(c) = fold_flt_bin(ty, op, a, b)
                    {
                        inst = Inst::Const { dst, ty, val: c };
                        changed = true;
                    } else if matches!(op, FltBinOp::FAdd | FltBinOp::FSub) && opt_mode >= 2 {
                        let is_sub = op == FltBinOp::FSub;
                        if let Some(DefInfo::FMul(mty, ma, mb)) = defs.get(rhs.index()).copied()
                            && mty == ty
                            && use_cnt[rhs.index()] == 1
                        {
                            inst = Inst::MAdd { dst, ty, lhs: ma, rhs: mb, acc: lhs, is_sub };
                            changed = true;
                        } else if !is_sub
                            && let Some(DefInfo::FMul(mty, ma, mb)) = defs.get(lhs.index()).copied()
                            && mty == ty
                            && use_cnt[lhs.index()] == 1
                        {
                            inst = Inst::MAdd { dst, ty, lhs: ma, rhs: mb, acc: rhs, is_sub: false };
                            changed = true;
                        }
                    }
                }
                Inst::IntUn { dst, ty, op, src } => {
                    if let Some(DefInfo::Const(a)) = defs.get(src.index()).copied()
                        && let Some(c) = fold_int_un(ty, op, a)
                    {
                        inst = Inst::Const { dst, ty, val: c };
                        changed = true;
                    }
                }
                Inst::FltUn { dst, ty, op, src } => {
                    if let Some(DefInfo::Const(a)) = defs.get(src.index()).copied()
                        && let Some(c) = fold_flt_un(ty, op, a)
                    {
                        inst = Inst::Const { dst, ty, val: c };
                        changed = true;
                    }
                }
                Inst::ICmp { dst, ty, op, lhs, rhs } => {
                    let lc = match defs.get(lhs.index()).copied() {
                        Some(DefInfo::Const(v)) => Some(v),
                        _ => None,
                    };
                    let rc = match defs.get(rhs.index()).copied() {
                        Some(DefInfo::Const(v)) => Some(v),
                        _ => None,
                    };
                    if let (Some(a), Some(b)) = (lc, rc)
                        && let Some(c) = fold_icmp(ty, op, a, b)
                    {
                        inst = Inst::Const { dst, ty: Ty::I8, val: c };
                        changed = true;
                    } else if let Some(c) = rc {
                        inst = Inst::ICmpImm { dst, ty, op, lhs, imm: c & ty.mask_u64() };
                        changed = true;
                    } else if let Some(c) = lc {
                        inst = Inst::ICmpImm { dst, ty, op: op.swap(), lhs: rhs, imm: c & ty.mask_u64() };
                        changed = true;
                    } else if lhs == rhs {
                        let c = u64::from(matches!(op, ICmpOp::Eq | ICmpOp::ULe | ICmpOp::UGe | ICmpOp::SLe | ICmpOp::SGe));
                        inst = Inst::Const { dst, ty: Ty::I8, val: c };
                        changed = true;
                    }
                }
                Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                    if let Some(DefInfo::Const(a)) = defs.get(lhs.index()).copied()
                        && let Some(c) = fold_icmp(ty, op, a, imm)
                    {
                        inst = Inst::Const { dst, ty: Ty::I8, val: c };
                        changed = true;
                    } else {
                        let mut cur_ty = ty;
                        let mut cur_op = op;
                        let mut cur_lhs = lhs;
                        let mut cur_imm = imm & ty.mask_u64();
                        let mut simplified = false;
                        let mut folded_const: Option<u64> = None;

                        // Unwrap `Select(c, Const(c1), Const(c2))`, `ZExt`, `Select(c, nz, 0)`/`Select(c, 0, nz)`,
                        // and `Neg(ZExt(c)) & nz` niche chains!
                        for _ in 0..8 {
                            if let Some(DefInfo::Select(cond, tval, fval)) = defs.get(cur_lhs.index()).copied()
                                && let (Some(DefInfo::Const(c1)), Some(DefInfo::Const(c2))) =
                                    (defs.get(tval.index()).copied(), defs.get(fval.index()).copied())
                                && let (Some(t_hit), Some(f_hit)) = (
                                    fold_icmp(cur_ty, cur_op, c1, cur_imm),
                                    fold_icmp(cur_ty, cur_op, c2, cur_imm),
                                )
                            {
                                if t_hit == f_hit {
                                    folded_const = Some(t_hit);
                                    break;
                                }
                                cur_ty = f.val_ty(cond);
                                cur_op = if t_hit != 0 { ICmpOp::Ne } else { ICmpOp::Eq };
                                cur_lhs = cond;
                                cur_imm = 0;
                                simplified = true;
                                continue;
                            }
                            if !matches!(cur_op, ICmpOp::Eq | ICmpOp::Ne) {
                                break;
                            }
                            if let Some(DefInfo::ZExt(src_ty, inner)) = defs.get(cur_lhs.index()).copied()
                                && src_ty.is_scalar_gpr()
                            {
                                if cur_imm > src_ty.mask_u64() {
                                    folded_const = Some(u64::from(cur_op == ICmpOp::Ne));
                                    break;
                                }
                                cur_ty = src_ty;
                                cur_lhs = inner;
                                simplified = true;
                                continue;
                            }
                            if cur_imm == 0 {
                                if let Some(DefInfo::Select(cond, tval, fval)) = defs.get(cur_lhs.index()).copied() {
                                    let f_zero = matches!(defs.get(fval.index()).copied(), Some(DefInfo::Const(0)));
                                    let t_zero = matches!(defs.get(tval.index()).copied(), Some(DefInfo::Const(0)));
                                    if f_zero && is_known_nonzero(tval, &defs, &block_nz[bi], 4) {
                                        cur_ty = f.val_ty(cond);
                                        cur_lhs = cond;
                                        simplified = true;
                                        continue;
                                    } else if t_zero && is_known_nonzero(fval, &defs, &block_nz[bi], 4) {
                                        cur_ty = f.val_ty(cond);
                                        cur_op = cur_op.invert();
                                        cur_lhs = cond;
                                        simplified = true;
                                        continue;
                                    }
                                }
                                if let Some((val, cond)) = match_neg_mask(cur_lhs, &defs)
                                    && is_known_nonzero(val, &defs, &block_nz[bi], 4)
                                {
                                    cur_ty = f.val_ty(cond);
                                    cur_lhs = cond;
                                    simplified = true;
                                    continue;
                                }
                            }
                            break;
                        }

                        if let Some(c) = folded_const {
                            inst = Inst::Const { dst, ty: Ty::I8, val: c };
                            changed = true;
                        } else {
                            // Collapse redundant `0/1` boolean compare: `(b != 0)` / `(b == 1)` -> `b`,
                            // `(b == 0)` / `(b != 1)` -> `!b`, and `b == K`/`b != K` for `K > 1` -> `0`/`1`!
                            if matches!(cur_op, ICmpOp::Eq | ICmpOp::Ne) && is_bool01(cur_lhs, &defs, 4) {
                                if cur_imm > 1 {
                                    inst = Inst::Const { dst, ty: Ty::I8, val: u64::from(cur_op == ICmpOp::Ne) };
                                    changed = true;
                                    simplified = false;
                                } else {
                                    let identity =
                                        (cur_op == ICmpOp::Ne && cur_imm == 0) || (cur_op == ICmpOp::Eq && cur_imm == 1);
                                    if identity && f.val_ty(cur_lhs) == Ty::I8 {
                                        repl[dst.index()] = cur_lhs;
                                        changed = true;
                                        continue;
                                    } else if !identity {
                                        match defs.get(cur_lhs.index()).copied() {
                                            Some(DefInfo::ICmp(cty, cop, a, b)) => {
                                                inst = Inst::ICmp { dst, ty: cty, op: cop.invert(), lhs: a, rhs: b };
                                                changed = true;
                                                simplified = false;
                                            }
                                            Some(DefInfo::ICmpImm(cty, cop, a, ci)) => {
                                                inst = Inst::ICmpImm { dst, ty: cty, op: cop.invert(), lhs: a, imm: ci };
                                                changed = true;
                                                simplified = false;
                                            }
                                            _ if cur_op == ICmpOp::Ne && cur_imm == 1 => {
                                                cur_op = ICmpOp::Eq;
                                                cur_imm = 0;
                                                simplified = true;
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            }
                            if simplified {
                                inst = Inst::ICmpImm { dst, ty: cur_ty, op: cur_op, lhs: cur_lhs, imm: cur_imm };
                                changed = true;
                            }
                        }
                    }
                }
                Inst::FCmp { dst, ty, op, lhs, rhs } => {
                    if let (Some(DefInfo::Const(a)), Some(DefInfo::Const(b))) =
                        (defs.get(lhs.index()).copied(), defs.get(rhs.index()).copied())
                        && let Some(c) = fold_fcmp(ty, op, a, b)
                    {
                        inst = Inst::Const { dst, ty: Ty::I8, val: c };
                        changed = true;
                    }
                }
                Inst::Select { dst, ty, cond, tval, fval } => {
                    let mut cur_cond = cond;
                    let mut cur_tval = tval;
                    let mut cur_fval = fval;
                    let mut sel_changed = false;
                    let mut sel_skip = false;
                    for _ in 0..4 {
                        if cur_tval == cur_fval {
                            repl[dst.index()] = cur_tval;
                            changed = true;
                            sel_skip = true;
                            break;
                        }
                        if let Some(DefInfo::Const(c)) = defs.get(cur_cond.index()).copied() {
                            repl[dst.index()] = if (c & 0xFF) != 0 { cur_tval } else { cur_fval };
                            changed = true;
                            sel_skip = true;
                            break;
                        }
                        if let Some(DefInfo::Select(inner_c, ct, cf)) = defs.get(cur_cond.index()).copied()
                            && f.val_ty(inner_c) == Ty::I8
                            && let (Some(DefInfo::Const(c1)), Some(DefInfo::Const(c2))) =
                                (defs.get(ct.index()).copied(), defs.get(cf.index()).copied())
                        {
                            let t_nz = (c1 & 0xFF) != 0;
                            let f_nz = (c2 & 0xFF) != 0;
                            if t_nz == f_nz {
                                repl[dst.index()] = if t_nz { cur_tval } else { cur_fval };
                                changed = true;
                                sel_skip = true;
                                break;
                            }
                            cur_cond = inner_c;
                            if !t_nz {
                                std::mem::swap(&mut cur_tval, &mut cur_fval);
                            }
                            sel_changed = true;
                            continue;
                        }
                        if let Some(DefInfo::ICmpImm(_, ICmpOp::Eq, inner, 0)) = defs.get(cur_cond.index()).copied()
                            && f.val_ty(inner) == Ty::I8
                            && is_bool01(inner, &defs, 4)
                        {
                            cur_cond = inner;
                            std::mem::swap(&mut cur_tval, &mut cur_fval);
                            sel_changed = true;
                            continue;
                        }
                        if let Some(DefInfo::ICmpImm(_, ICmpOp::Ne, inner, 0)) = defs.get(cur_cond.index()).copied()
                            && f.val_ty(inner) == Ty::I8
                            && is_bool01(inner, &defs, 4)
                        {
                            cur_cond = inner;
                            sel_changed = true;
                            continue;
                        }
                        break;
                    }
                    if sel_skip {
                        continue;
                    }
                    if ty == Ty::I8 && f.val_ty(cur_cond) == Ty::I8 && is_bool01(cur_cond, &defs, 4) {
                        if matches!(defs.get(cur_tval.index()).copied(), Some(DefInfo::Const(1)))
                            && matches!(defs.get(cur_fval.index()).copied(), Some(DefInfo::Const(0)))
                        {
                            repl[dst.index()] = cur_cond;
                            changed = true;
                            continue;
                        } else if matches!(defs.get(cur_tval.index()).copied(), Some(DefInfo::Const(0)))
                            && matches!(defs.get(cur_fval.index()).copied(), Some(DefInfo::Const(1)))
                        {
                            match defs.get(cur_cond.index()).copied() {
                                Some(DefInfo::ICmp(cty, cop, a, b)) => {
                                    inst = Inst::ICmp { dst, ty: cty, op: cop.invert(), lhs: a, rhs: b };
                                }
                                Some(DefInfo::ICmpImm(cty, cop, a, ci)) => {
                                    inst = Inst::ICmpImm { dst, ty: cty, op: cop.invert(), lhs: a, imm: ci };
                                }
                                _ => {
                                    inst = Inst::ICmpImm { dst, ty: Ty::I8, op: ICmpOp::Eq, lhs: cur_cond, imm: 0 };
                                }
                            }
                            changed = true;
                            sel_changed = false;
                        }
                    }
                    if sel_changed {
                        inst = Inst::Select { dst, ty, cond: cur_cond, tval: cur_tval, fval: cur_fval };
                        changed = true;
                    }
                }
                Inst::ZExt { dst, dst_ty, src_ty, src } => {
                    if dst_ty == src_ty {
                        repl[dst.index()] = src;
                        changed = true;
                        continue;
                    } else if let Some(DefInfo::Const(v)) = defs.get(src.index()).copied()
                        && dst_ty.is_scalar_gpr()
                        && src_ty.is_scalar_gpr()
                    {
                        inst = Inst::Const { dst, ty: dst_ty, val: (v & src_ty.mask_u64()) & dst_ty.mask_u64() };
                        changed = true;
                    } else if let Some(DefInfo::ZExt(inner_src_ty, inner_src)) = defs.get(src.index()).copied() {
                        inst = Inst::ZExt { dst, dst_ty, src_ty: inner_src_ty, src: inner_src };
                        changed = true;
                    }
                }
                Inst::SExt { dst, dst_ty, src_ty, src } => {
                    if dst_ty == src_ty {
                        repl[dst.index()] = src;
                        changed = true;
                        continue;
                    } else if let Some(DefInfo::Const(v)) = defs.get(src.index()).copied()
                        && dst_ty.is_scalar_gpr()
                        && src_ty.is_scalar_gpr()
                    {
                        let sv = crate::sccp::sext_i64(src_ty, v) as u64;
                        inst = Inst::Const { dst, ty: dst_ty, val: sv & dst_ty.mask_u64() };
                        changed = true;
                    } else if let Some(DefInfo::SExt(inner_src_ty, inner_src)) = defs.get(src.index()).copied() {
                        inst = Inst::SExt { dst, dst_ty, src_ty: inner_src_ty, src: inner_src };
                        changed = true;
                    }
                }
                Inst::Trunc { dst, dst_ty, src_ty, src } => {
                    let mut cur_src_ty = src_ty;
                    let mut cur_src = src;
                    let mut shrunk = false;
                    let mut rewritten = false;
                    let mut tr_skip = false;
                    for _ in 0..8 {
                        if dst_ty == cur_src_ty {
                            repl[dst.index()] = cur_src;
                            changed = true;
                            tr_skip = true;
                            break;
                        }
                        if let Some(DefInfo::Const(v)) = defs.get(cur_src.index()).copied()
                            && dst_ty.is_scalar_gpr()
                            && cur_src_ty.is_scalar_gpr()
                        {
                            inst = Inst::Const { dst, ty: dst_ty, val: v & dst_ty.mask_u64() };
                            changed = true;
                            rewritten = true;
                            break;
                        }
                        if let Some(DefInfo::ZExt(inner_src_ty, inner_src)) = defs.get(cur_src.index()).copied()
                            && dst_ty.is_scalar_gpr()
                            && inner_src_ty.is_scalar_gpr()
                        {
                            if inner_src_ty == dst_ty {
                                repl[dst.index()] = inner_src;
                                changed = true;
                                tr_skip = true;
                                break;
                            } else if inner_src_ty.bits() > dst_ty.bits() {
                                cur_src_ty = inner_src_ty;
                                cur_src = inner_src;
                                shrunk = true;
                                continue;
                            } else {
                                inst = Inst::ZExt { dst, dst_ty, src_ty: inner_src_ty, src: inner_src };
                                changed = true;
                                rewritten = true;
                                break;
                            }
                        }
                        if let Some(DefInfo::SExt(inner_src_ty, inner_src)) = defs.get(cur_src.index()).copied()
                            && dst_ty.is_scalar_gpr()
                            && inner_src_ty.is_scalar_gpr()
                        {
                            if inner_src_ty == dst_ty {
                                repl[dst.index()] = inner_src;
                                changed = true;
                                tr_skip = true;
                                break;
                            } else if inner_src_ty.bits() > dst_ty.bits() {
                                cur_src_ty = inner_src_ty;
                                cur_src = inner_src;
                                shrunk = true;
                                continue;
                            } else {
                                inst = Inst::SExt { dst, dst_ty, src_ty: inner_src_ty, src: inner_src };
                                changed = true;
                                rewritten = true;
                                break;
                            }
                        }
                        if let Some(DefInfo::Or(oty, a, b)) = defs.get(cur_src.index()).copied()
                            && oty == cur_src_ty
                            && dst_ty.is_scalar_gpr()
                            && oty.is_scalar_gpr()
                        {
                            // `Trunc(dst_ty, a | (hi << sh))` where `eff_sh >= dst_ty.bits()` -> `Trunc(dst_ty, a)`.
                            let sh_mask = oty.bits() as u64 - 1;
                            let low_side = if let Some(DefInfo::BinImm(_, IntBinOp::Shl, _, sh)) =
                                defs.get(b.index()).copied()
                                && (sh & sh_mask) >= dst_ty.bits() as u64
                            {
                                Some(a)
                            } else if let Some(DefInfo::BinImm(_, IntBinOp::Shl, _, sh)) = defs.get(a.index()).copied()
                                && (sh & sh_mask) >= dst_ty.bits() as u64
                            {
                                Some(b)
                            } else {
                                None
                            };
                            if let Some(lo) = low_side {
                                cur_src = lo;
                                shrunk = true;
                                continue;
                            }
                        }
                        if let Some(DefInfo::BinImm(aty, IntBinOp::And, inner, mask)) =
                            defs.get(cur_src.index()).copied()
                            && aty == cur_src_ty
                            && dst_ty.is_scalar_gpr()
                            && (mask & dst_ty.mask_u64()) == dst_ty.mask_u64()
                        {
                            cur_src = inner;
                            shrunk = true;
                            continue;
                        }
                        break;
                    }
                    if tr_skip {
                        continue;
                    }
                    if !rewritten && shrunk {
                        inst = Inst::Trunc { dst, dst_ty, src_ty: cur_src_ty, src: cur_src };
                        changed = true;
                    }
                }
                Inst::Load { dst, ty, ptr, off: 0 } => {
                    if let Some(DefInfo::PtrIdx(base, idx, scale)) = defs.get(ptr.index()).copied()
                        && (scale == 0 || scale == ty.log2())
                    {
                        inst = Inst::LoadIdx { dst, ty, base, idx, scale };
                        changed = true;
                    } else if ty.log2() >= 1
                        && let Some(DefInfo::Add(aty, a, b)) = defs.get(ptr.index()).copied()
                        && matches!(aty, Ty::I64 | Ty::Ptr)
                    {
                        let s_want = ty.log2() as u64;
                        if let Some(DefInfo::BinImm(_, IntBinOp::Shl, idx, s)) = defs.get(b.index()).copied()
                            && s == s_want
                        {
                            inst = Inst::LoadIdx { dst, ty, base: a, idx, scale: ty.log2() };
                            changed = true;
                        } else if let Some(DefInfo::BinImm(_, IntBinOp::Shl, idx, s)) = defs.get(a.index()).copied()
                            && s == s_want
                        {
                            inst = Inst::LoadIdx { dst, ty, base: b, idx, scale: ty.log2() };
                            changed = true;
                        }
                    }
                }
                Inst::Store { ty, ptr, off: 0, val } => {
                    if let Some(DefInfo::PtrIdx(base, idx, scale)) = defs.get(ptr.index()).copied()
                        && (scale == 0 || scale == ty.log2())
                    {
                        inst = Inst::StoreIdx { ty, base, idx, scale, val };
                        changed = true;
                    } else if ty.log2() >= 1
                        && let Some(DefInfo::Add(aty, a, b)) = defs.get(ptr.index()).copied()
                        && matches!(aty, Ty::I64 | Ty::Ptr)
                    {
                        let s_want = ty.log2() as u64;
                        if let Some(DefInfo::BinImm(_, IntBinOp::Shl, idx, s)) = defs.get(b.index()).copied()
                            && s == s_want
                        {
                            inst = Inst::StoreIdx { ty, base: a, idx, scale: ty.log2(), val };
                            changed = true;
                        } else if let Some(DefInfo::BinImm(_, IntBinOp::Shl, idx, s)) = defs.get(a.index()).copied()
                            && s == s_want
                        {
                            inst = Inst::StoreIdx { ty, base: b, idx, scale: ty.log2(), val };
                            changed = true;
                        }
                    }
                }
                _ => {}
            }

            // Now simplify `Inst::IntBinImm` (including newly created ones from `IntBin` above).
            if let Inst::IntBinImm { dst, ty, op, lhs, imm } = inst {
                let mask = ty.mask_u64();
                let bits = ty.bits();
                let c = imm & mask;
                let mut skip = false;

                // 1. Constant fold if lhs is constant.
                if let Some(DefInfo::Const(a)) = defs.get(lhs.index()).copied()
                    && let Some(v) = fold_int_bin(ty, op, a, c)
                {
                    inst = Inst::Const { dst, ty, val: v };
                    changed = true;
                } else {
                    // 2. Reassociate `(x op c1) op c2` when same associative op.
                    if let Some(DefInfo::BinImm(bty, bop, x, c1)) = defs.get(lhs.index()).copied()
                        && bty == ty
                    {
                        match (bop, op) {
                            (IntBinOp::Add, IntBinOp::Add)
                            | (IntBinOp::Sub, IntBinOp::Sub) => {
                                let nc = c1.wrapping_add(c) & mask;
                                inst = Inst::IntBinImm { dst, ty, op, lhs: x, imm: nc };
                                changed = true;
                            }
                            (IntBinOp::Add, IntBinOp::Sub) => {
                                let nc = c1.wrapping_sub(c) & mask;
                                inst = Inst::IntBinImm { dst, ty, op: IntBinOp::Add, lhs: x, imm: nc };
                                changed = true;
                            }
                            (IntBinOp::Sub, IntBinOp::Add) => {
                                let nc = c.wrapping_sub(c1) & mask;
                                inst = Inst::IntBinImm { dst, ty, op: IntBinOp::Add, lhs: x, imm: nc };
                                changed = true;
                            }
                            (IntBinOp::Mul, IntBinOp::Mul) => {
                                let nc = c1.wrapping_mul(c) & mask;
                                inst = Inst::IntBinImm { dst, ty, op, lhs: x, imm: nc };
                                changed = true;
                            }
                            (IntBinOp::And, IntBinOp::And) => {
                                let nc = (c1 & c) & mask;
                                inst = Inst::IntBinImm { dst, ty, op, lhs: x, imm: nc };
                                changed = true;
                            }
                            (IntBinOp::Or, IntBinOp::Or) => {
                                let nc = (c1 | c) & mask;
                                inst = Inst::IntBinImm { dst, ty, op, lhs: x, imm: nc };
                                changed = true;
                            }
                            (IntBinOp::Xor, IntBinOp::Xor) => {
                                let nc = (c1 ^ c) & mask;
                                inst = Inst::IntBinImm { dst, ty, op, lhs: x, imm: nc };
                                changed = true;
                            }
                            (IntBinOp::Shl, IntBinOp::Shl)
                            | (IntBinOp::LShr, IntBinOp::LShr)
                            | (IntBinOp::AShr, IntBinOp::AShr) => {
                                let s = (c1 & (bits as u64 - 1)) + (c & (bits as u64 - 1));
                                if s < bits as u64 {
                                    inst = Inst::IntBinImm { dst, ty, op, lhs: x, imm: s };
                                    changed = true;
                                }
                            }
                            _ => {}
                        }
                    }

                    // 3. Algebraic identities & strength reduction on current `IntBinImm`.
                    if let Inst::IntBinImm { dst, ty, op, lhs, imm } = inst {
                        let c = imm & mask;
                        match op {
                            IntBinOp::Add | IntBinOp::Sub | IntBinOp::Or | IntBinOp::Xor if c == 0 => {
                                repl[dst.index()] = lhs;
                                changed = true;
                                skip = true;
                            }
                            IntBinOp::Shl | IntBinOp::LShr | IntBinOp::AShr | IntBinOp::Ror
                                if (c & (bits as u64 - 1)) == 0 =>
                            {
                                repl[dst.index()] = lhs;
                                changed = true;
                                skip = true;
                            }
                            IntBinOp::LShr => {
                                // `(ZExt(lo) | (ZExt(hi) << sh)) >> sh` -> `ZExt(hi)` when `lo.bits() <= sh` and
                                // `hi.bits() + sh <= ty.bits()` (cancels `lookup_pair` + `lookup_narrow` on `AtomicCas`!).
                                let sh = c & (bits as u64 - 1);
                                let match_hi = |lo_v: Val, hi_v: Val, oty_bits: u64| -> Option<(Val, Ty, Val)> {
                                    let Some(DefInfo::ZExt(lo_t, _)) = defs.get(lo_v.index()).copied() else {
                                        return None;
                                    };
                                    if (lo_t.bits() as u64) > sh {
                                        return None;
                                    }
                                    let Some(DefInfo::BinImm(_, IntBinOp::Shl, hi_inner, s)) = defs.get(hi_v.index()).copied()
                                    else {
                                        return None;
                                    };
                                    if (s & (oty_bits - 1)) != sh {
                                        return None;
                                    }
                                    let Some(DefInfo::ZExt(hi_t, hi_orig)) = defs.get(hi_inner.index()).copied() else {
                                        return None;
                                    };
                                    if (hi_t.bits() as u64) + sh <= oty_bits {
                                        Some((hi_inner, hi_t, hi_orig))
                                    } else {
                                        None
                                    }
                                };
                                if let Some(DefInfo::Or(oty, a, b)) = defs.get(lhs.index()).copied()
                                    && oty == ty
                                {
                                    if let Some((hi_val, _, _)) =
                                        match_hi(a, b, ty.bits() as u64).or_else(|| match_hi(b, a, ty.bits() as u64))
                                    {
                                        repl[dst.index()] = hi_val;
                                        changed = true;
                                        skip = true;
                                    }
                                } else if let Some(DefInfo::ZExt(z_src_ty, z_inner)) = defs.get(lhs.index()).copied()
                                    && z_src_ty.is_scalar_gpr()
                                    && sh < z_src_ty.bits() as u64
                                    && let Some(DefInfo::Or(oty, a, b)) = defs.get(z_inner.index()).copied()
                                    && oty == z_src_ty
                                    && let Some((_, hi_t, hi_orig)) = match_hi(a, b, z_src_ty.bits() as u64)
                                        .or_else(|| match_hi(b, a, z_src_ty.bits() as u64))
                                {
                                    inst = Inst::ZExt { dst, dst_ty: ty, src_ty: hi_t, src: hi_orig };
                                    changed = true;
                                }
                            }
                            IntBinOp::Mul if c == 0 => {
                                inst = Inst::Const { dst, ty, val: 0 };
                                changed = true;
                            }
                            IntBinOp::Mul if c == 1 => {
                                repl[dst.index()] = lhs;
                                changed = true;
                                skip = true;
                            }
                            IntBinOp::Mul if c == mask => {
                                inst = Inst::IntUn { dst, ty, op: IntUnOp::Neg, src: lhs };
                                changed = true;
                            }
                            IntBinOp::Mul if c.is_power_of_two() => {
                                inst = Inst::IntBinImm { dst, ty, op: IntBinOp::Shl, lhs, imm: c.trailing_zeros() as u64 };
                                changed = true;
                            }
                            IntBinOp::And if c == 0 => {
                                inst = Inst::Const { dst, ty, val: 0 };
                                changed = true;
                            }
                            IntBinOp::And if c == mask => {
                                repl[dst.index()] = lhs;
                                changed = true;
                                skip = true;
                            }
                            IntBinOp::And => {
                                let cur = strip_high_or_shl(lhs, c, &defs);
                                if let Some(DefInfo::ZExt(src_ty, inner)) = defs.get(cur.index()).copied()
                                    && src_ty.is_scalar_gpr()
                                {
                                    if (c & src_ty.mask_u64()) == src_ty.mask_u64() {
                                        repl[dst.index()] = cur;
                                        changed = true;
                                        skip = true;
                                    } else if c <= src_ty.mask_u64() {
                                        let inner2 = strip_high_or_shl(inner, c, &defs);
                                        if inner2 != inner
                                            && let Some(DefInfo::ZExt(s2, x)) = defs.get(inner2.index()).copied()
                                            && s2.is_scalar_gpr()
                                            && (c & s2.mask_u64()) == s2.mask_u64()
                                        {
                                            inst = Inst::ZExt { dst, dst_ty: ty, src_ty: s2, src: x };
                                            changed = true;
                                        } else if cur != lhs {
                                            inst = Inst::IntBinImm { dst, ty, op: IntBinOp::And, lhs: cur, imm: c };
                                            changed = true;
                                        }
                                    } else if cur != lhs {
                                        inst = Inst::IntBinImm { dst, ty, op: IntBinOp::And, lhs: cur, imm: c };
                                        changed = true;
                                    }
                                } else if cur != lhs {
                                    inst = Inst::IntBinImm { dst, ty, op: IntBinOp::And, lhs: cur, imm: c };
                                    changed = true;
                                }
                            }
                            IntBinOp::Or if c == mask => {
                                inst = Inst::Const { dst, ty, val: mask };
                                changed = true;
                            }
                            IntBinOp::UDiv | IntBinOp::SDiv if c == 1 => {
                                repl[dst.index()] = lhs;
                                changed = true;
                                skip = true;
                            }
                            IntBinOp::URem | IntBinOp::SRem if c == 1 => {
                                inst = Inst::Const { dst, ty, val: 0 };
                                changed = true;
                            }
                            IntBinOp::UDiv if c.is_power_of_two() => {
                                inst = Inst::IntBinImm { dst, ty, op: IntBinOp::LShr, lhs, imm: c.trailing_zeros() as u64 };
                                changed = true;
                            }
                            IntBinOp::URem if c.is_power_of_two() => {
                                inst = Inst::IntBinImm { dst, ty, op: IntBinOp::And, lhs, imm: c - 1 };
                                changed = true;
                            }
                            // Granlund-Montgomery constant unsigned division / modulo (`I32` & `I64`).
                            IntBinOp::UDiv | IntBinOp::URem
                                if opt_mode >= 1 && matches!(ty, Ty::I32 | Ty::I64) && c >= 3 && !c.is_power_of_two() =>
                            {
                                if let Some(m) = compute_umagic(bits, c) {
                                    let emit_q = |f: &mut SsaFn, out: &mut Vec<Inst>, q_dst: Val| {
                                        let m_val = f.new_val(ty);
                                        out.push(Inst::Const { dst: m_val, ty, val: m.mult });
                                        let t = if !m.add && m.shift == 0 { q_dst } else { f.new_val(ty) };
                                        out.push(Inst::IntBin { dst: t, ty, op: IntBinOp::MulHU, lhs, rhs: m_val });
                                        if m.add {
                                            let diff = f.new_val(ty);
                                            let half = f.new_val(ty);
                                            let sum = if m.shift == 1 { q_dst } else { f.new_val(ty) };
                                            out.push(Inst::IntBin { dst: diff, ty, op: IntBinOp::Sub, lhs, rhs: t });
                                            out.push(Inst::IntBinImm { dst: half, ty, op: IntBinOp::LShr, lhs: diff, imm: 1 });
                                            out.push(Inst::IntBin { dst: sum, ty, op: IntBinOp::Add, lhs: half, rhs: t });
                                            if m.shift > 1 {
                                                out.push(Inst::IntBinImm {
                                                    dst: q_dst,
                                                    ty,
                                                    op: IntBinOp::LShr,
                                                    lhs: sum,
                                                    imm: (m.shift - 1) as u64,
                                                });
                                            }
                                        } else if m.shift > 0 {
                                            out.push(Inst::IntBinImm {
                                                dst: q_dst,
                                                ty,
                                                op: IntBinOp::LShr,
                                                lhs: t,
                                                imm: m.shift as u64,
                                            });
                                        }
                                    };
                                    if op == IntBinOp::UDiv {
                                        emit_q(f, &mut out, dst);
                                    } else {
                                        let q = f.new_val(ty);
                                        emit_q(f, &mut out, q);
                                        if !emit_mul_shift_add_sub(f, &mut out, dst, ty, q, c, Some((lhs, true))) {
                                            let d_val = f.new_val(ty);
                                            out.push(Inst::Const { dst: d_val, ty, val: c });
                                            out.push(Inst::MAdd { dst, ty, lhs: q, rhs: d_val, acc: lhs, is_sub: true });
                                        }
                                    }
                                    changed = true;
                                    emitted_multi = true;
                                }
                            }
                            // Signed division / modulo by constant positive power-of-2 (`d = 2^k`, `1 <= k <= bits - 2`)
                            // or Granlund-Montgomery non-power-of-2 (`d >= 3`) on `I32` & `I64`.
                            IntBinOp::SDiv | IntBinOp::SRem
                                if opt_mode >= 1 && matches!(ty, Ty::I32 | Ty::I64) =>
                            {
                                let sd = crate::sccp::sext_i64(ty, c);
                                if sd >= 2 && (sd as u64).is_power_of_two() {
                                    let k = sd.trailing_zeros();
                                    let bias = if k == 1 {
                                        let b = f.new_val(ty);
                                        out.push(Inst::IntBinImm {
                                            dst: b,
                                            ty,
                                            op: IntBinOp::LShr,
                                            lhs,
                                            imm: (bits - 1) as u64,
                                        });
                                        b
                                    } else {
                                        let sign = f.new_val(ty);
                                        out.push(Inst::IntBinImm {
                                            dst: sign,
                                            ty,
                                            op: IntBinOp::AShr,
                                            lhs,
                                            imm: (bits - 1) as u64,
                                        });
                                        let b = f.new_val(ty);
                                        out.push(Inst::IntBinImm {
                                            dst: b,
                                            ty,
                                            op: IntBinOp::LShr,
                                            lhs: sign,
                                            imm: (bits - k) as u64,
                                        });
                                        b
                                    };
                                    let adj = f.new_val(ty);
                                    out.push(Inst::IntBin { dst: adj, ty, op: IntBinOp::Add, lhs, rhs: bias });
                                    if op == IntBinOp::SDiv {
                                        out.push(Inst::IntBinImm {
                                            dst,
                                            ty,
                                            op: IntBinOp::AShr,
                                            lhs: adj,
                                            imm: k as u64,
                                        });
                                    } else {
                                        let q_mul_d = f.new_val(ty);
                                        let clear_low = (!((1u64 << k) - 1)) & mask;
                                        out.push(Inst::IntBinImm {
                                            dst: q_mul_d,
                                            ty,
                                            op: IntBinOp::And,
                                            lhs: adj,
                                            imm: clear_low,
                                        });
                                        out.push(Inst::IntBin {
                                            dst,
                                            ty,
                                            op: IntBinOp::Sub,
                                            lhs,
                                            rhs: q_mul_d,
                                        });
                                    }
                                    changed = true;
                                    emitted_multi = true;
                                } else if sd >= 3
                                    && !(sd as u64).is_power_of_two()
                                    && let Some(m) = compute_smagic_pos(bits, sd)
                                {
                                    let emit_sq = |f: &mut SsaFn, out: &mut Vec<Inst>, q_dst: Val| {
                                        let m_val = f.new_val(ty);
                                        out.push(Inst::Const { dst: m_val, ty, val: (m.mult as u64) & mask });
                                        let mut cur = f.new_val(ty);
                                        out.push(Inst::IntBin { dst: cur, ty, op: IntBinOp::MulHS, lhs, rhs: m_val });
                                        if m.add_n {
                                            let next = f.new_val(ty);
                                            out.push(Inst::IntBin { dst: next, ty, op: IntBinOp::Add, lhs: cur, rhs: lhs });
                                            cur = next;
                                        }
                                        if m.shift > 0 {
                                            let next = f.new_val(ty);
                                            out.push(Inst::IntBinImm {
                                                dst: next,
                                                ty,
                                                op: IntBinOp::AShr,
                                                lhs: cur,
                                                imm: m.shift as u64,
                                            });
                                            cur = next;
                                        }
                                        let sign = f.new_val(ty);
                                        out.push(Inst::IntBinImm {
                                            dst: sign,
                                            ty,
                                            op: IntBinOp::LShr,
                                            lhs: cur,
                                            imm: (bits - 1) as u64,
                                        });
                                        out.push(Inst::IntBin { dst: q_dst, ty, op: IntBinOp::Add, lhs: cur, rhs: sign });
                                    };
                                    if op == IntBinOp::SDiv {
                                        emit_sq(f, &mut out, dst);
                                    } else {
                                        let q = f.new_val(ty);
                                        emit_sq(f, &mut out, q);
                                        if !emit_mul_shift_add_sub(f, &mut out, dst, ty, q, c, Some((lhs, true))) {
                                            let d_val = f.new_val(ty);
                                            out.push(Inst::Const { dst: d_val, ty, val: c });
                                            out.push(Inst::MAdd { dst, ty, lhs: q, rhs: d_val, acc: lhs, is_sub: true });
                                        }
                                    }
                                    changed = true;
                                    emitted_multi = true;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if skip {
                    continue;
                }
            }

            if emitted_multi {
                // Resize `defs`/`repl`/`use_cnt` if new values were allocated and record newly emitted defs.
                let new_nv = f.val_ty.len();
                if new_nv > defs.len() {
                    let old_len = repl.len();
                    defs.resize(new_nv, DefInfo::None);
                    use_cnt.resize(new_nv, 0);
                    repl.extend((old_len as u32..new_nv as u32).map(Val));
                }
                for ni in &out[out_start..] {
                    record_def(ni, &mut defs);
                }
                continue;
            }

            // Record simplified instruction into `defs` for downstream uses.
            record_def(&inst, &mut defs);
            out.push(inst);
        }
        f.blocks[bi].insts = out;

        // Remap terminator uses & fuse `BrIf(ICmp/ICmpImm)` and redundant `BrICmpImm` niche/bool checks!
        f.blocks[bi].term.remap_uses(|v| {
            let r = resolve(*v, &repl);
            if r != *v {
                *v = r;
                changed = true;
            }
        });
        if let Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } = f.blocks[bi].term {
            let mut cur_ty = ty;
            let mut cur_op = op;
            let mut cur_lhs = lhs;
            let mut cur_imm = imm & ty.mask_u64();
            let mut term_changed = false;
            let mut folded_const: Option<u64> = None;

            for _ in 0..8 {
                if let Some(DefInfo::Const(a)) = defs.get(cur_lhs.index()).copied()
                    && let Some(c) = fold_icmp(cur_ty, cur_op, a, cur_imm)
                {
                    folded_const = Some(c);
                    break;
                }
                if let Some(DefInfo::Select(cond, tval, fval)) = defs.get(cur_lhs.index()).copied()
                    && let (Some(DefInfo::Const(c1)), Some(DefInfo::Const(c2))) =
                        (defs.get(tval.index()).copied(), defs.get(fval.index()).copied())
                    && let (Some(t_hit), Some(f_hit)) = (
                        fold_icmp(cur_ty, cur_op, c1, cur_imm),
                        fold_icmp(cur_ty, cur_op, c2, cur_imm),
                    )
                {
                    if t_hit == f_hit {
                        folded_const = Some(t_hit);
                        break;
                    }
                    cur_ty = f.val_ty(cond);
                    cur_op = if t_hit != 0 { ICmpOp::Ne } else { ICmpOp::Eq };
                    cur_lhs = cond;
                    cur_imm = 0;
                    term_changed = true;
                    continue;
                }
                if !matches!(cur_op, ICmpOp::Eq | ICmpOp::Ne) {
                    break;
                }
                if let Some(DefInfo::ZExt(src_ty, inner)) = defs.get(cur_lhs.index()).copied()
                    && src_ty.is_scalar_gpr()
                {
                    if cur_imm > src_ty.mask_u64() {
                        folded_const = Some(u64::from(cur_op == ICmpOp::Ne));
                        break;
                    }
                    cur_ty = src_ty;
                    cur_lhs = inner;
                    term_changed = true;
                    continue;
                }
                if cur_imm == 0 {
                    if let Some(DefInfo::Select(cond, tval, fval)) = defs.get(cur_lhs.index()).copied() {
                        let f_zero = matches!(defs.get(fval.index()).copied(), Some(DefInfo::Const(0)));
                        let t_zero = matches!(defs.get(tval.index()).copied(), Some(DefInfo::Const(0)));
                        if f_zero && is_known_nonzero(tval, &defs, &block_nz[bi], 4) {
                            cur_ty = f.val_ty(cond);
                            cur_lhs = cond;
                            term_changed = true;
                            continue;
                        } else if t_zero && is_known_nonzero(fval, &defs, &block_nz[bi], 4) {
                            cur_ty = f.val_ty(cond);
                            cur_op = cur_op.invert();
                            cur_lhs = cond;
                            term_changed = true;
                            continue;
                        }
                    }
                    if let Some((val, cond)) = match_neg_mask(cur_lhs, &defs)
                        && is_known_nonzero(val, &defs, &block_nz[bi], 4)
                    {
                        cur_ty = f.val_ty(cond);
                        cur_lhs = cond;
                        term_changed = true;
                        continue;
                    }
                }
                break;
            }

            if let Some(c) = folded_const {
                f.blocks[bi].term = Terminator::Jump(if c != 0 { then_bb } else { else_bb });
                changed = true;
                cfg_changed = true;
            } else {
                if matches!(cur_op, ICmpOp::Eq | ICmpOp::Ne) && is_bool01(cur_lhs, &defs, 4) {
                    if cur_imm > 1 {
                        let hit = cur_op == ICmpOp::Ne;
                        f.blocks[bi].term = Terminator::Jump(if hit { then_bb } else { else_bb });
                        changed = true;
                        cfg_changed = true;
                        term_changed = false;
                    } else {
                        let identity =
                            (cur_op == ICmpOp::Ne && cur_imm == 0) || (cur_op == ICmpOp::Eq && cur_imm == 1);
                        let (t_bb, e_bb) = if identity { (then_bb, else_bb) } else { (else_bb, then_bb) };
                        match defs.get(cur_lhs.index()).copied() {
                            Some(DefInfo::ICmp(cty, cop, a, b)) => {
                                f.blocks[bi].term = Terminator::BrICmp {
                                    ty: cty,
                                    op: cop,
                                    lhs: a,
                                    rhs: b,
                                    then_bb: t_bb,
                                    else_bb: e_bb,
                                };
                                changed = true;
                                term_changed = false;
                            }
                            Some(DefInfo::ICmpImm(cty, cop, a, ci)) => {
                                f.blocks[bi].term = Terminator::BrICmpImm {
                                    ty: cty,
                                    op: cop,
                                    lhs: a,
                                    imm: ci,
                                    then_bb: t_bb,
                                    else_bb: e_bb,
                                };
                                changed = true;
                                term_changed = false;
                            }
                            _ if cur_imm == 1 => {
                                // Normalize `(bool01 == 1)` -> `(bool01 != 0)` and `(bool01 != 1)` -> `(bool01 == 0)`
                                // so ARM64 `isel` emits 1-insn `cbnz`/`cbz` instead of `cmp #1; b.eq/b.ne`!
                                cur_op = if cur_op == ICmpOp::Eq { ICmpOp::Ne } else { ICmpOp::Eq };
                                cur_imm = 0;
                                term_changed = true;
                            }
                            _ => {}
                        }
                    }
                }
                if term_changed {
                    f.blocks[bi].term =
                        Terminator::BrICmpImm { ty: cur_ty, op: cur_op, lhs: cur_lhs, imm: cur_imm, then_bb, else_bb };
                    changed = true;
                }
            }
        }
        if let Terminator::BrIf { cond, then_bb, else_bb } = f.blocks[bi].term {
            let mut cur_cond = cond;
            let mut cur_then = then_bb;
            let mut cur_else = else_bb;
            let mut br_changed = false;
            let mut folded_target: Option<BlockId> = None;
            for _ in 0..4 {
                match defs.get(cur_cond.index()).copied() {
                    Some(DefInfo::Const(c)) => {
                        folded_target = Some(if (c & 0xFF) != 0 { cur_then } else { cur_else });
                        break;
                    }
                    Some(DefInfo::Select(c, ct, cf)) => {
                        if let (Some(DefInfo::Const(c1)), Some(DefInfo::Const(c2))) =
                            (defs.get(ct.index()).copied(), defs.get(cf.index()).copied())
                        {
                            let t_nz = (c1 & 0xFF) != 0;
                            let f_nz = (c2 & 0xFF) != 0;
                            if t_nz == f_nz {
                                folded_target = Some(if t_nz { cur_then } else { cur_else });
                                break;
                            }
                            cur_cond = c;
                            if !t_nz {
                                std::mem::swap(&mut cur_then, &mut cur_else);
                            }
                            br_changed = true;
                            continue;
                        }
                    }
                    _ => {}
                }
                break;
            }
            if let Some(target) = folded_target {
                f.blocks[bi].term = Terminator::Jump(target);
                changed = true;
                cfg_changed = true;
            } else {
                match defs.get(cur_cond.index()).copied() {
                    Some(DefInfo::ICmp(ty, op, lhs, rhs)) => {
                        f.blocks[bi].term =
                            Terminator::BrICmp { ty, op, lhs, rhs, then_bb: cur_then, else_bb: cur_else };
                        changed = true;
                    }
                    Some(DefInfo::ICmpImm(ty, op, lhs, imm)) => {
                        f.blocks[bi].term =
                            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb: cur_then, else_bb: cur_else };
                        changed = true;
                    }
                    _ if br_changed => {
                        f.blocks[bi].term =
                            Terminator::BrIf { cond: cur_cond, then_bb: cur_then, else_bb: cur_else };
                        changed = true;
                    }
                    _ => {}
                }
            }
        }
    }

    if changed {
        apply_val_replacements(f, &mut repl);
    }
    if cfg_changed {
        crate::sccp::simplify_cfg(f);
    }
    changed
}

/// Propagates branch-implied `0/1` condition facts across single-predecessor edges `H -> S` (`preds[S] == [H]`)
/// and across the ENTIRE dominator subtree of `S` (including outgoing `(blk, v)` Phi edges from every block
/// dominated by `S` — critical for `hashbrown::raw::BitMaskIter::next` probe loops where the backedge
/// comes from a child block dominated by the loop body!):
/// - Replaces `val & (-zext(c))` and `Select(c, t, f)` with `val`/`t`/`f` across `S`'s dominator subtree
///   (and outgoing Phi edges) when `c` is implied true or false by `H`'s branch (collapsing `IterMut::next`
///   and `BitMaskIter::next`!).
/// - Replaces `PtrIdx(base, zext(c), scale)` (and `next_back`'s `Sub(end, zext(c) * k)`) used in `S`'s
///   dominator subtree or outgoing backedge Phis with constant-step `base + (1 << scale)` / `end - k` at top
///   of `S` so the branchless header chain becomes 100% dead!
fn simplify_branch_implied(f: &mut SsaFn) -> bool {
    let nb = f.blocks.len();
    let dom = DomTree::compute(f);
    if dom.rpo.is_empty() {
        return false;
    }
    let preds = f.preds();
    let nv = f.val_ty.len();
    let mut defs = vec![DefInfo::None; nv];
    for blk in &f.blocks {
        for inst in &blk.insts {
            record_def(inst, &mut defs);
        }
    }

    #[derive(Clone, Copy)]
    enum KnownCmp {
        Bin(Ty, ICmpOp, Val, Val),
        Imm(Ty, ICmpOp, Val, u64),
    }

    let match_known_cmp = |inst: &Inst, kc: KnownCmp| -> Option<bool> {
        match (inst, kc) {
            (Inst::ICmp { ty: ity, op: iop, lhs: a, rhs: b, .. }, KnownCmp::Bin(ty, eff, lhs, rhs))
                if *ity == ty =>
            {
                let inv = eff.invert();
                if (*iop == eff && *a == lhs && *b == rhs) || (*iop == eff.swap() && *a == rhs && *b == lhs) {
                    Some(true)
                } else if (*iop == inv && *a == lhs && *b == rhs) || (*iop == inv.swap() && *a == rhs && *b == lhs) {
                    Some(false)
                } else {
                    None
                }
            }
            (Inst::ICmpImm { ty: ity, op: iop, lhs: a, imm: iimm, .. }, KnownCmp::Imm(ty, eff, lhs, c_imm))
                if *ity == ty && *a == lhs && (*iimm & ty.mask_u64()) == c_imm =>
            {
                if *iop == eff {
                    Some(true)
                } else if *iop == eff.invert() {
                    Some(false)
                } else {
                    None
                }
            }
            _ => None,
        }
    };

    let cond_truth = |v: Val, defs: &[DefInfo], true_conds: &FxSet<u32>, false_conds: &FxSet<u32>| -> Option<bool> {
        if true_conds.contains(&v.0) {
            return Some(true);
        }
        if false_conds.contains(&v.0) {
            return Some(false);
        }
        if let Some(b) = unwrap_bool01(v, defs) {
            if true_conds.contains(&b.0) {
                return Some(true);
            }
            if false_conds.contains(&b.0) {
                return Some(false);
            }
        }
        None
    };

    let resolve_direct = |mut v: Val, direct_repl: &FxMap<u32, Val>| -> Val {
        for _ in 0..8 {
            if let Some(&nv) = direct_repl.get(&v.0)
                && nv != v
            {
                v = nv;
            } else {
                break;
            }
        }
        v
    };

    let mut changed = false;

    for hi in 0..nb {
        if dom.rpo_idx[hi] == u32::MAX {
            continue;
        }
        let h_id = BlockId(hi as u32);
        let (then_bb, else_bb) = match f.blocks[hi].term {
            Terminator::BrIf { then_bb, else_bb, .. }
            | Terminator::BrICmp { then_bb, else_bb, .. }
            | Terminator::BrICmpImm { then_bb, else_bb, .. }
                if then_bb != else_bb =>
            {
                (then_bb, else_bb)
            }
            _ => continue,
        };

        let term = f.blocks[hi].term.clone();
        let h_insts = f.blocks[hi].insts.clone();

        for &(succ, is_then) in &[(then_bb, true), (else_bb, false)] {
            let si = succ.index();
            if si == hi || preds[si].len() != 1 || preds[si][0] != h_id || dom.rpo_idx[si] == u32::MAX {
                continue;
            }

            let mut true_conds: FxSet<u32> = FxSet::default();
            let mut false_conds: FxSet<u32> = FxSet::default();
            let mut direct_repl: FxMap<u32, Val> = FxMap::default();
            let mut known_cmp: Option<KnownCmp> = None;

            match term {
                Terminator::BrIf { cond, .. } => {
                    if let Some(b) = unwrap_bool01(cond, &defs) {
                        if is_then {
                            true_conds.insert(b.0);
                        } else {
                            false_conds.insert(b.0);
                        }
                        match defs.get(b.index()).copied() {
                            Some(DefInfo::ICmp(ty, op, lhs, rhs)) => {
                                known_cmp = Some(KnownCmp::Bin(ty, if is_then { op } else { op.invert() }, lhs, rhs));
                            }
                            Some(DefInfo::ICmpImm(ty, op, lhs, imm)) => {
                                known_cmp = Some(KnownCmp::Imm(
                                    ty,
                                    if is_then { op } else { op.invert() },
                                    lhs,
                                    imm & ty.mask_u64(),
                                ));
                            }
                            _ => {}
                        }
                    }
                }
                Terminator::BrICmp { ty, op, lhs, rhs, .. } => {
                    let eff = if is_then { op } else { op.invert() };
                    known_cmp = Some(KnownCmp::Bin(ty, eff, lhs, rhs));
                }
                Terminator::BrICmpImm { ty, op, lhs, imm, .. } => {
                    let eff = if is_then { op } else { op.invert() };
                    let c_imm = imm & ty.mask_u64();
                    known_cmp = Some(KnownCmp::Imm(ty, eff, lhs, c_imm));
                    if c_imm <= 1
                        && let Some(b) = unwrap_bool01(lhs, &defs)
                    {
                        if (eff == ICmpOp::Ne && c_imm == 0) || (eff == ICmpOp::Eq && c_imm == 1) {
                            true_conds.insert(b.0);
                        } else if (eff == ICmpOp::Eq && c_imm == 0) || (eff == ICmpOp::Ne && c_imm == 1) {
                            false_conds.insert(b.0);
                        }
                    }
                    // Unconditional niche implication:
                    // - `(val & -zext(c)) != 0` => `val` & `c == 1`.
                    // - `Select(c, val, K) != K` => `val` & `c == 1`; `Select(c, K, val) != K` => `val` & `c == 0`.
                    if eff == ICmpOp::Ne {
                        if c_imm == 0
                            && let Some((val, c)) = match_neg_mask(lhs, &defs)
                        {
                            direct_repl.insert(lhs.0, val);
                            true_conds.insert(c.0);
                        } else if let Some(DefInfo::Select(c, tval, fval)) = defs.get(lhs.index()).copied()
                            && let Some(cb) = unwrap_bool01(c, &defs)
                        {
                            let mask = ty.mask_u64();
                            if matches!(defs.get(fval.index()).copied(), Some(DefInfo::Const(k)) if (k & mask) == c_imm)
                            {
                                direct_repl.insert(lhs.0, tval);
                                true_conds.insert(cb.0);
                            } else if matches!(defs.get(tval.index()).copied(), Some(DefInfo::Const(k)) if (k & mask) == c_imm)
                            {
                                direct_repl.insert(lhs.0, fval);
                                false_conds.insert(cb.0);
                            }
                        }
                    }
                }
                _ => continue,
            }

            if let Some(kc) = known_cmp {
                for inst in &h_insts {
                    if let Some(truth) = match_known_cmp(inst, kc)
                        && let Some(dst) = inst.dst()
                    {
                        if truth {
                            true_conds.insert(dst.0);
                        } else {
                            false_conds.insert(dst.0);
                        }
                    }
                }
            }

            if true_conds.is_empty() && false_conds.is_empty() && direct_repl.is_empty() {
                continue;
            }

            // Multi-pass fixed point over `H` propagating derived bools (`ICmpImm`, `ZExt`, `Select`) and
            // collapsing branchless `Select`/`Neg+And` webs!
            for _ in 0..4 {
                let before = true_conds.len() + false_conds.len() + direct_repl.len();
                for inst in &h_insts {
                    match *inst {
                        Inst::ICmpImm { dst, ty, op: op @ (ICmpOp::Eq | ICmpOp::Ne), lhs, imm } => {
                            if let Some(t) = cond_truth(lhs, &defs, &true_conds, &false_conds)
                                && let Some(r) = fold_icmp(ty, op, u64::from(t), imm)
                            {
                                if r != 0 {
                                    true_conds.insert(dst.0);
                                } else {
                                    false_conds.insert(dst.0);
                                }
                            }
                        }
                        Inst::ZExt { dst, src, .. } => {
                            if let Some(t) = cond_truth(src, &defs, &true_conds, &false_conds) {
                                if t {
                                    true_conds.insert(dst.0);
                                } else {
                                    false_conds.insert(dst.0);
                                }
                            }
                        }
                        Inst::IntBin { dst, op: IntBinOp::And, .. } => {
                            if let Some((val, c)) = match_neg_mask(dst, &defs)
                                && true_conds.contains(&c.0)
                            {
                                let r = resolve_direct(val, &direct_repl);
                                direct_repl.entry(dst.0).or_insert(r);
                            }
                        }
                        Inst::Select { dst, cond, tval, fval, .. } => {
                            if let Some(t) = cond_truth(cond, &defs, &true_conds, &false_conds) {
                                let chosen = resolve_direct(if t { tval } else { fval }, &direct_repl);
                                direct_repl.entry(dst.0).or_insert(chosen);
                                if matches!(defs.get(chosen.index()).copied(), Some(DefInfo::Const(1)))
                                    || true_conds.contains(&chosen.0)
                                {
                                    true_conds.insert(dst.0);
                                } else if matches!(defs.get(chosen.index()).copied(), Some(DefInfo::Const(0)))
                                    || false_conds.contains(&chosen.0)
                                {
                                    false_conds.insert(dst.0);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if true_conds.len() + false_conds.len() + direct_repl.len() == before {
                    break;
                }
            }

            let mut ptr_step_cands: Vec<(Val, Val, IntBinOp, u64)> = Vec::new();
            for inst in &h_insts {
                match *inst {
                    Inst::PtrIdx { dst, base, idx, scale } if scale <= 4 => {
                        if let Some(cb) = unwrap_bool01(idx, &defs)
                            && true_conds.contains(&cb.0)
                        {
                            ptr_step_cands.push((dst, base, IntBinOp::Add, 1u64 << scale));
                        }
                    }
                    Inst::IntBin { dst, ty: Ty::Ptr | Ty::I64, op: IntBinOp::Sub, lhs: base, rhs: step } => {
                        // `IterMut::next_back`: `end - zext(has_more) * elem_sz` when `has_more == 1` -> `end - elem_sz`.
                        let step_const = if let Some(cb) = unwrap_bool01(step, &defs)
                            && true_conds.contains(&cb.0)
                        {
                            Some(1u64)
                        } else if let Some(DefInfo::BinImm(_, IntBinOp::Mul, inner, k)) = defs.get(step.index()).copied()
                            && let Some(cb) = unwrap_bool01(inner, &defs)
                            && true_conds.contains(&cb.0)
                            && (1..=4095).contains(&k)
                        {
                            Some(k)
                        } else if let Some(DefInfo::BinImm(_, IntBinOp::Shl, inner, sh)) = defs.get(step.index()).copied()
                            && sh <= 11
                            && let Some(cb) = unwrap_bool01(inner, &defs)
                            && true_conds.contains(&cb.0)
                        {
                            Some(1u64 << sh)
                        } else {
                            None
                        };
                        if let Some(k) = step_const {
                            ptr_step_cands.push((dst, base, IntBinOp::Sub, k));
                        }
                    }
                    _ => {}
                }
            }

            // Collect the ENTIRE dominator subtree rooted at `succ` in pre-order (every block here is ONLY
            // reachable through edge `H -> succ`, so all facts implied by `H -> succ` hold throughout!).
            let mut sub_blks: Vec<BlockId> = Vec::new();
            let mut stack = vec![succ];
            while let Some(b) = stack.pop() {
                sub_blks.push(b);
                for &ch in dom.children[b.index()].iter().rev() {
                    stack.push(ch);
                }
            }

            // Also simplify any `Select`/`ICmp`/`ICmpImm`/`ZExt`/`Neg+And` defined INSIDE `succ`'s dominator subtree!
            for &blk in &sub_blks {
                for inst in &f.blocks[blk.index()].insts {
                    if let Some(kc) = known_cmp
                        && let Some(truth) = match_known_cmp(inst, kc)
                        && let Some(dst) = inst.dst()
                    {
                        if truth {
                            true_conds.insert(dst.0);
                        } else {
                            false_conds.insert(dst.0);
                        }
                    }
                    match *inst {
                        Inst::ICmpImm { dst, ty, op: op @ (ICmpOp::Eq | ICmpOp::Ne), lhs, imm } => {
                            if let Some(t) = cond_truth(lhs, &defs, &true_conds, &false_conds)
                                && let Some(r) = fold_icmp(ty, op, u64::from(t), imm)
                            {
                                if r != 0 {
                                    true_conds.insert(dst.0);
                                } else {
                                    false_conds.insert(dst.0);
                                }
                            }
                        }
                        Inst::ZExt { dst, src, .. } => {
                            if let Some(t) = cond_truth(src, &defs, &true_conds, &false_conds) {
                                if t {
                                    true_conds.insert(dst.0);
                                } else {
                                    false_conds.insert(dst.0);
                                }
                            }
                        }
                        Inst::IntBin { dst, op: IntBinOp::And, .. } => {
                            if let Some((val, c)) = match_neg_mask(dst, &defs)
                                && true_conds.contains(&c.0)
                            {
                                let r = resolve_direct(val, &direct_repl);
                                direct_repl.entry(dst.0).or_insert(r);
                            }
                        }
                        Inst::Select { dst, cond, tval, fval, .. } => {
                            if let Some(t) = cond_truth(cond, &defs, &true_conds, &false_conds) {
                                let chosen = resolve_direct(if t { tval } else { fval }, &direct_repl);
                                direct_repl.entry(dst.0).or_insert(chosen);
                                if matches!(defs.get(chosen.index()).copied(), Some(DefInfo::Const(1)))
                                    || true_conds.contains(&chosen.0)
                                {
                                    true_conds.insert(dst.0);
                                } else if matches!(defs.get(chosen.index()).copied(), Some(DefInfo::Const(0)))
                                    || false_conds.contains(&chosen.0)
                                {
                                    false_conds.insert(dst.0);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }

            if direct_repl.is_empty() && ptr_step_cands.is_empty() {
                continue;
            }

            // Collect all values actually used anywhere inside `succ`'s dominator subtree or on outgoing
            // `(blk, v)` Phi edges of any `blk` in `sub_blks`!
            let mut used_in_sub: FxSet<u32> = FxSet::default();
            if !ptr_step_cands.is_empty() {
                let mut succ_targets: Vec<BlockId> = Vec::new();
                for &blk in &sub_blks {
                    let b_idx = blk.index();
                    for inst in &f.blocks[b_idx].insts {
                        inst.for_each_use(|v| {
                            used_in_sub.insert(v.0);
                        });
                    }
                    f.blocks[b_idx].term.for_each_use(|v| {
                        used_in_sub.insert(v.0);
                    });
                    succ_targets.clear();
                    f.blocks[b_idx].term.for_each_succ(|t| succ_targets.push(t));
                    for &t in &succ_targets {
                        for phi in &f.blocks[t.index()].phis {
                            for &(p, v) in &phi.args {
                                if p == blk {
                                    used_in_sub.insert(v.0);
                                }
                            }
                        }
                    }
                }
            }

            // Materialize constant-step `base +/- k` at top of `succ` ONLY for actually-used `ptr_step_cands`.
            let mut prepends: Vec<Inst> = Vec::new();
            for (dst, base, op, k) in ptr_step_cands {
                if !used_in_sub.contains(&dst.0) {
                    continue;
                }
                let ty = f.val_ty(dst);
                let step_v = f.new_val(ty);
                prepends.push(Inst::IntBinImm { dst: step_v, ty, op, lhs: base, imm: k });
                direct_repl.insert(dst.0, step_v);
            }
            if f.val_ty.len() > defs.len() {
                defs.resize(f.val_ty.len(), DefInfo::None);
            }
            for inst in &prepends {
                record_def(inst, &mut defs);
            }

            let mut local_changed = false;
            if !direct_repl.is_empty() {
                let mut succ_targets: Vec<BlockId> = Vec::new();
                for &blk in &sub_blks {
                    let b_idx = blk.index();
                    for inst in &mut f.blocks[b_idx].insts {
                        let mut inst_mod = false;
                        inst.remap_uses(|v| {
                            let nv = resolve_direct(*v, &direct_repl);
                            if nv != *v {
                                *v = nv;
                                inst_mod = true;
                            }
                        });
                        if inst_mod {
                            record_def(inst, &mut defs);
                            local_changed = true;
                        }
                    }
                    f.blocks[b_idx].term.remap_uses(|v| {
                        let nv = resolve_direct(*v, &direct_repl);
                        if nv != *v {
                            *v = nv;
                            local_changed = true;
                        }
                    });
                    succ_targets.clear();
                    f.blocks[b_idx].term.for_each_succ(|t| succ_targets.push(t));
                    for &t in &succ_targets {
                        for phi in &mut f.blocks[t.index()].phis {
                            for (p, v) in &mut phi.args {
                                if *p == blk {
                                    let nv = resolve_direct(*v, &direct_repl);
                                    if nv != *v {
                                        *v = nv;
                                        local_changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !prepends.is_empty() {
                prepends.extend(std::mem::take(&mut f.blocks[si].insts));
                f.blocks[si].insts = prepends;
                local_changed = true;
            }
            if local_changed {
                changed = true;
            }
        }
    }

    changed
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct PureCallKey {
    fid: u32,
    args: Vec<(AbiReg, Ty, Val)>,
    ret_sigs: Vec<(AbiReg, Ty)>,
}

/// Scoped dominator-tree Global Value Numbering (CSE across dominated blocks, including `PURE` direct calls).
fn dom_gvn(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> bool {
    let dom = DomTree::compute(f);
    if dom.rpo.is_empty() {
        return false;
    }
    let nv = f.val_ty.len();
    let mut repl: Vec<Val> = (0..nv as u32).map(Val).collect();
    let mut table: FxMap<ExprKey, Val> = FxMap::default();
    let mut undo: Vec<(ExprKey, Option<Val>)> = Vec::with_capacity(256);
    let mut pure_calls: FxMap<PureCallKey, Vec<Val>> = FxMap::default();
    let mut undo_calls: Vec<(PureCallKey, Option<Vec<Val>>)> = Vec::new();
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

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        f: &mut SsaFn,
        dom: &DomTree,
        attrs: Option<&[FnAttrs]>,
        b: BlockId,
        repl: &mut [Val],
        table: &mut FxMap<ExprKey, Val>,
        undo: &mut Vec<(ExprKey, Option<Val>)>,
        pure_calls: &mut FxMap<PureCallKey, Vec<Val>>,
        undo_calls: &mut Vec<(PureCallKey, Option<Vec<Val>>)>,
        changed: &mut bool,
    ) {
        let mark = undo.len();
        let mark_calls = undo_calls.len();
        let bi = b.index();
        let old = std::mem::take(&mut f.blocks[bi].insts);
        let mut keep = Vec::with_capacity(old.len());
        for mut inst in old {
            inst.remap_uses(|v| {
                let r = resolve(*v, repl);
                if r != *v {
                    *v = r;
                    *changed = true;
                }
            });
            if let Inst::Copy { dst, src, .. } = inst {
                repl[dst.index()] = src;
                *changed = true;
                continue;
            }
            if let Inst::Call(ref ci) = inst
                && ci.lpad.is_none()
                && !ci.rets.is_empty()
                && let CallTarget::Direct(fid) = ci.target
                && attrs.and_then(|a| a.get(fid as usize)).is_some_and(|a| a.is_pure())
            {
                let key = PureCallKey {
                    fid,
                    args: ci.args.clone(),
                    ret_sigs: ci.rets.iter().map(|&(r, t, _)| (r, t)).collect(),
                };
                if let Some(prev_rets) = pure_calls.get(&key) {
                    for (&(_, _, d), &p) in ci.rets.iter().zip(prev_rets.iter()) {
                        repl[d.index()] = p;
                    }
                    *changed = true;
                    continue;
                }
                let cur_rets: Vec<Val> = ci.rets.iter().map(|&(_, _, d)| d).collect();
                let prev_entry = pure_calls.insert(key.clone(), cur_rets);
                undo_calls.push((key, prev_entry));
            }
            if let Some(dst) = inst.dst()
                && let Some(key) = expr_key(&inst)
            {
                if let Some(&prev) = table.get(&key) {
                    repl[dst.index()] = prev;
                    *changed = true;
                    continue;
                }
                let prev_entry = table.insert(key, dst);
                undo.push((key, prev_entry));
            }
            keep.push(inst);
        }
        f.blocks[bi].insts = keep;
        f.blocks[bi].term.remap_uses(|v| {
            let r = resolve(*v, repl);
            if r != *v {
                *v = r;
                *changed = true;
            }
        });

        for &child in &dom.children[bi] {
            dfs(f, dom, attrs, child, repl, table, undo, pure_calls, undo_calls, changed);
        }
        while undo.len() > mark {
            let (k, prev) = undo.pop().unwrap();
            match prev {
                Some(v) => {
                    table.insert(k, v);
                }
                None => {
                    table.remove(&k);
                }
            }
        }
        while undo_calls.len() > mark_calls {
            let (k, prev) = undo_calls.pop().unwrap();
            match prev {
                Some(v) => {
                    pure_calls.insert(k, v);
                }
                None => {
                    pure_calls.remove(&k);
                }
            }
        }
    }

    dfs(
        f,
        &dom,
        attrs,
        BlockId::ENTRY,
        &mut repl,
        &mut table,
        &mut undo,
        &mut pure_calls,
        &mut undo_calls,
        &mut changed,
    );
    if changed {
        apply_val_replacements(f, &mut repl);
    }
    changed
}

/// True if an instruction is pure, non-trapping, and safe to speculate into a dominating block during if-conversion.
fn is_speculable(inst: &Inst) -> bool {
    match *inst {
        Inst::Const { .. }
        | Inst::Copy { .. }
        | Inst::StackAddr { .. }
        | Inst::GlobalAddr { .. }
        | Inst::IntUn { .. }
        | Inst::FltBin { op: FltBinOp::FAdd | FltBinOp::FSub | FltBinOp::FMul, .. }
        | Inst::FltUn { op: FltUnOp::FNeg, .. }
        | Inst::MAdd { .. }
        | Inst::ICmp { .. }
        | Inst::ICmpImm { .. }
        | Inst::FCmp { .. }
        | Inst::Select { .. }
        | Inst::ZExt { .. }
        | Inst::SExt { .. }
        | Inst::Trunc { .. }
        | Inst::IntToFlt { .. }
        | Inst::FpExt { .. }
        | Inst::FpTrunc { .. }
        | Inst::Bitcast { .. }
        | Inst::PtrIdx { .. } => true,
        Inst::IntBin { op, .. } => !matches!(op, IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem),
        Inst::IntBinImm { op, imm, .. } => {
            !matches!(op, IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem) || imm != 0
        }
        _ => false,
    }
}

/// Converts small pure diamond (`H -> (T, E) -> M`) and triangle (`H -> T -> M, H -> M`) branches — including nested
/// multi-way `if / else if / else` chains feeding a multi-predecessor merge block `M` — into branchless `Inst::Select`
/// (`csel` on ARM64), unlocking NEON auto-vectorization and eliminating branch mispredicts.
fn if_convert_diamonds(f: &mut SsaFn) -> bool {
    const MAX_ARM_INSTS: usize = 8;
    let mut any_changed = false;

    for _round in 0..4 {
        let nb = f.blocks.len();
        if nb < 3 {
            break;
        }
        let preds = f.preds();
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

        let mut changed = false;
        let mut touched = vec![false; nb];

        for hi in 0..nb {
            if touched[hi] {
                continue;
            }
            let (then_bb, else_bb) = match f.blocks[hi].term {
                Terminator::BrIf { then_bb, else_bb, .. }
                | Terminator::BrICmp { then_bb, else_bb, .. }
                | Terminator::BrICmpImm { then_bb, else_bb, .. } => (then_bb, else_bb),
                _ => continue,
            };
            if then_bb == else_bb {
                continue;
            }
            let h_id = BlockId(hi as u32);
            let ti = then_bb.index();
            let ei = else_bb.index();
            if touched[ti] || touched[ei] {
                continue;
            }

            let arm_ok = |idx: usize| -> Option<BlockId> {
                if idx == 0 || idx == hi || is_lpad[idx] {
                    return None;
                }
                if preds[idx].len() != 1 || preds[idx][0] != h_id {
                    return None;
                }
                let b = &f.blocks[idx];
                if !b.phis.is_empty() || b.insts.len() > MAX_ARM_INSTS {
                    return None;
                }
                if !b.insts.iter().all(is_speculable) {
                    return None;
                }
                match b.term {
                    Terminator::Jump(m) if m.index() != idx && m != h_id => Some(m),
                    _ => None,
                }
            };

            // Case 1: Full diamond `H -> (T, E) -> M`.
            // Case 2: Triangle `H -> T -> E` (`M = E`).
            // Case 3: Reversed triangle `H -> E -> T` (`M = T`).
            let (merge_bb, t_hoist, e_hoist, t_pred, e_pred) = match (arm_ok(ti), arm_ok(ei)) {
                (Some(mt), Some(me)) if mt == me => (mt, true, true, then_bb, else_bb),
                (Some(mt), _) if mt == else_bb => (else_bb, true, false, then_bb, h_id),
                (_, Some(me)) if me == then_bb => (then_bb, false, true, h_id, else_bb),
                _ => continue,
            };
            let mi = merge_bb.index();
            if touched[mi] || is_lpad[mi] {
                continue;
            }
            if preds[mi].len() < 2 || !preds[mi].contains(&t_pred) || !preds[mi].contains(&e_pred) {
                continue;
            }
            // For a full diamond into a >2-pred merge block, `H` must not already be a direct predecessor of `M`
            // (otherwise rewriting `H -> M` would create duplicate predecessor entries in `M`'s Phis).
            let is_two_pred = preds[mi].len() == 2;
            if t_hoist && e_hoist && preds[mi].contains(&h_id) {
                continue;
            }
            if !f.blocks[mi].phis.iter().all(|p| p.ty.is_scalar_gpr() || p.ty.is_float()) {
                continue;
            }
            // Check every Phi in `merge_bb` has both `t_pred` and `e_pred`.
            let phis_ok = f.blocks[mi].phis.iter().all(|p| {
                p.args.iter().any(|&(pr, _)| pr == t_pred) && p.args.iter().any(|&(pr, _)| pr == e_pred)
            });
            if !phis_ok {
                continue;
            }

            // Materialize condition value in `H`.
            let cond = match f.blocks[hi].term {
                Terminator::BrIf { cond, .. } => cond,
                Terminator::BrICmp { ty, op, lhs, rhs, .. } => {
                    let c = f.new_val(Ty::I8);
                    f.blocks[hi].insts.push(Inst::ICmp { dst: c, ty, op, lhs, rhs });
                    c
                }
                Terminator::BrICmpImm { ty, op, lhs, imm, .. } => {
                    let c = f.new_val(Ty::I8);
                    f.blocks[hi].insts.push(Inst::ICmpImm { dst: c, ty, op, lhs, imm });
                    c
                }
                _ => unreachable!(),
            };

            // Hoist pure arm instructions into `H`.
            if t_hoist {
                let t_insts = std::mem::take(&mut f.blocks[ti].insts);
                f.blocks[hi].insts.extend(t_insts);
                f.blocks[ti].term = Terminator::Unreachable;
                touched[ti] = true;
            }
            if e_hoist {
                let e_insts = std::mem::take(&mut f.blocks[ei].insts);
                f.blocks[hi].insts.extend(e_insts);
                f.blocks[ei].term = Terminator::Unreachable;
                touched[ei] = true;
            }

            if is_two_pred {
                // Replace `merge_bb`'s Phis directly with `Inst::Select` in `H`.
                let m_phis = std::mem::take(&mut f.blocks[mi].phis);
                for phi in m_phis {
                    let tv = phi.args.iter().find(|&&(pr, _)| pr == t_pred).unwrap().1;
                    let fv = phi.args.iter().find(|&&(pr, _)| pr == e_pred).unwrap().1;
                    if tv == fv {
                        f.blocks[hi].insts.push(Inst::Copy { dst: phi.dst, ty: phi.ty, src: tv });
                    } else {
                        f.blocks[hi].insts.push(Inst::Select { dst: phi.dst, ty: phi.ty, cond, tval: tv, fval: fv });
                    }
                }
            } else {
                // Multi-pred merge block (e.g. inner arm of `if / else if / else`): fold `(t_pred, tv)` and
                // `(e_pred, fv)` into a single `(h_id, sel)` entry in each Phi of `M`!
                let n_phis = f.blocks[mi].phis.len();
                for pi in 0..n_phis {
                    let pty = f.blocks[mi].phis[pi].ty;
                    let tv = f.blocks[mi].phis[pi].args.iter().find(|&&(pr, _)| pr == t_pred).unwrap().1;
                    let fv = f.blocks[mi].phis[pi].args.iter().find(|&&(pr, _)| pr == e_pred).unwrap().1;
                    let merged_v = if tv == fv {
                        tv
                    } else {
                        let sel = f.new_val(pty);
                        f.blocks[hi].insts.push(Inst::Select { dst: sel, ty: pty, cond, tval: tv, fval: fv });
                        sel
                    };
                    f.blocks[mi].phis[pi].args.retain(|&(pr, _)| pr != t_pred && pr != e_pred);
                    f.blocks[mi].phis[pi].args.push((h_id, merged_v));
                }
            }
            f.blocks[hi].term = Terminator::Jump(merge_bb);
            touched[hi] = true;
            touched[mi] = true;
            changed = true;
        }

        if changed {
            crate::sccp::simplify_cfg(f);
            any_changed = true;
        } else {
            break;
        }
    }
    any_changed
}

/// Sign-extends `v` masked to `ty` into an `i64`.
#[inline]
fn sext_ty_i64(v: u64, ty: Ty) -> i64 {
    let sh = 64 - ty.bits();
    ((v << sh) as i64) >> sh
}

/// `(min_signed, max_signed)` bounds for an integer `Ty` (`I8`/`I16`/`I32`/`I64`).
#[inline]
fn signed_ty_bounds(ty: Ty) -> (i64, i64) {
    let bits = ty.bits();
    if bits >= 64 {
        (i64::MIN, i64::MAX)
    } else {
        (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
    }
}

/// Returns `true` if `cases` satisfies `isel.rs`'s exact O(1) PC-relative jump-table density criteria:
/// `uniq >= 5`, `span >= 4`, `span <= (uniq * 2).min(512)` (checking both unsigned and signed wrapping spans).
fn is_dense_jump_table(ty: Ty, cases: &[(u64, BlockId)]) -> bool {
    if cases.len() < 5 {
        return false;
    }
    let mask = ty.mask_u64();
    let mut u_min = u64::MAX;
    let mut u_max = 0u64;
    let mut s_min = i64::MAX;
    let mut s_max = i64::MIN;
    for &(raw, _) in cases {
        let cv = raw & mask;
        u_min = u_min.min(cv);
        u_max = u_max.max(cv);
        let sv = sext_ty_i64(cv, ty);
        s_min = s_min.min(sv);
        s_max = s_max.max(sv);
    }
    let u_span = u_max - u_min;
    let s_span = (s_max as i128 - s_min as i128) as u64;
    let span = u_span.min(s_span);
    let max_span = ((cases.len() as u64) * 2).min(512);
    span >= 4 && span <= max_span
}

/// Recognizes both linear `if`/`else if` chains (`Eq`/`Ne`) AND `concorde-lower`'s balanced binary-search
/// `match` trees (`ULt`/`SLt` + `Eq`) testing the same scalar integer `val` against dense constants, folding
/// them into a single `Terminator::Switch` so `isel.rs` + `emit_a64.rs` emit an O(1) PC-relative ARM64 jump table!
/// Recognizes dense `if/else if` chains and `concorde-lower`'s balanced binary-search `match` trees
/// (`emit_bsearch_tree`: `(ULt|SLt) + Eq`), collapsing them into `Terminator::Switch` so `isel.rs` emits
/// O(1) PC-relative ARM64 jump tables. Sparse trees are left untouched so they stay O(log N).
pub(crate) fn fold_switch_chains(f: &mut SsaFn) -> bool {
    let nb = f.blocks.len();
    if nb < 6 {
        return false;
    }
    let preds = f.preds();
    let nv = f.val_ty.len();

    // Precompute SSA value use counts & constant definitions so we can verify internal dispatch blocks are pure
    // and never define values used outside the block.
    let mut val_uses = vec![0u32; nv];
    let mut const_val: Vec<Option<u64>> = vec![None; nv];
    for b in &f.blocks {
        for phi in &b.phis {
            for &(_, v) in &phi.args {
                val_uses[v.index()] = val_uses[v.index()].saturating_add(1);
            }
        }
        for inst in &b.insts {
            if let Inst::Const { dst, val, .. } = *inst {
                const_val[dst.index()] = Some(val);
            }
            inst.for_each_use(|v| val_uses[v.index()] = val_uses[v.index()].saturating_add(1));
        }
        b.term.for_each_use(|v| val_uses[v.index()] = val_uses[v.index()].saturating_add(1));
    }

    #[derive(Clone, Copy)]
    enum DispatchTest {
        Eq { key: u64, hit_bb: BlockId, miss_bb: BlockId },
        USplit { split_hi: u64, lo_bb: BlockId, hi_bb: BlockId },
        SSplit { split_hi: i64, lo_bb: BlockId, hi_bb: BlockId },
    }

    #[derive(Clone, Copy)]
    enum Domain {
        Any,
        Unsigned { lo: u64, hi: u64 },
        Signed { lo: i64, hi: i64 },
    }

    impl Domain {
        fn contains(self, key: u64, ty: Ty) -> bool {
            let k = key & ty.mask_u64();
            match self {
                Domain::Any => true,
                Domain::Unsigned { lo, hi } => k >= lo && k <= hi,
                Domain::Signed { lo, hi } => {
                    let sk = sext_ty_i64(k, ty);
                    sk >= lo && sk <= hi
                }
            }
        }

        fn singleton(self, ty: Ty) -> Option<u64> {
            match self {
                Domain::Any => None,
                Domain::Unsigned { lo, hi } if lo == hi => Some(lo & ty.mask_u64()),
                Domain::Signed { lo, hi } if lo == hi => Some((lo as u64) & ty.mask_u64()),
                _ => None,
            }
        }

        fn exclude_edge(self, key: u64, ty: Ty) -> Option<Self> {
            let k = key & ty.mask_u64();
            match self {
                Domain::Any => Some(Domain::Any),
                Domain::Unsigned { lo, hi } => {
                    if lo == hi {
                        if k == lo { None } else { Some(self) }
                    } else if k == lo {
                        Some(Domain::Unsigned { lo: lo + 1, hi })
                    } else if k == hi {
                        Some(Domain::Unsigned { lo, hi: hi - 1 })
                    } else {
                        Some(self)
                    }
                }
                Domain::Signed { lo, hi } => {
                    let sk = sext_ty_i64(k, ty);
                    if lo == hi {
                        if sk == lo { None } else { Some(self) }
                    } else if sk == lo {
                        Some(Domain::Signed { lo: lo + 1, hi })
                    } else if sk == hi {
                        Some(Domain::Signed { lo, hi: hi - 1 })
                    } else {
                        Some(self)
                    }
                }
            }
        }
    }

    let parse_test = |blocks: &[crate::ir::Block], bb: BlockId, is_head: bool| -> Option<(Ty, Val, DispatchTest)> {
        let b = &blocks[bb.index()];
        if !is_head {
            if preds[bb.index()].len() != 1 || !b.phis.is_empty() || b.insts.len() > 3 {
                return None;
            }
            // Internal tree blocks must contain only pure test/constant instructions (external-use soundness is
            // verified post-walk across the full `internal` set so shared `c_mid` constants in `emit_bsearch_tree`
            // are allowed when used only inside the tree).
            for inst in &b.insts {
                if !matches!(inst, Inst::Const { .. } | Inst::ICmpImm { .. } | Inst::ICmp { .. } | Inst::Copy { .. }) {
                    return None;
                }
            }
        }

        let (ty, op, lhs, imm, then_bb, else_bb) = match b.term {
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => (ty, op, lhs, imm, then_bb, else_bb),
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                if let Some(c) = const_val[rhs.index()] {
                    (ty, op, lhs, c, then_bb, else_bb)
                } else if let Some(c) = const_val[lhs.index()] {
                    (ty, op.swap(), rhs, c, then_bb, else_bb)
                } else {
                    return None;
                }
            }
            Terminator::BrIf { cond, then_bb, else_bb } => {
                // Recognize `ICmpImm` / `ICmp` with const inside `b` feeding `BrIf`.
                let found = b.insts.iter().rev().find_map(|inst| match *inst {
                    Inst::ICmpImm { dst, ty, op, lhs, imm } if dst == cond => Some((ty, op, lhs, imm)),
                    Inst::ICmp { dst, ty, op, lhs, rhs } if dst == cond => {
                        if let Some(c) = const_val[rhs.index()] {
                            Some((ty, op, lhs, c))
                        } else if let Some(c) = const_val[lhs.index()] {
                            Some((ty, op.swap(), rhs, c))
                        } else {
                            None
                        }
                    }
                    _ => None,
                })?;
                (found.0, found.1, found.2, found.3, then_bb, else_bb)
            }
            _ => return None,
        };

        if !matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64) {
            return None;
        }
        let mask = ty.mask_u64();
        let c = imm & mask;
        let sc = sext_ty_i64(c, ty);
        let (min_s, max_s) = signed_ty_bounds(ty);
        let test = match op {
            ICmpOp::Eq => DispatchTest::Eq { key: c, hit_bb: then_bb, miss_bb: else_bb },
            ICmpOp::Ne => DispatchTest::Eq { key: c, hit_bb: else_bb, miss_bb: then_bb },
            ICmpOp::ULt => {
                if c == 0 {
                    return None;
                }
                DispatchTest::USplit { split_hi: c - 1, lo_bb: then_bb, hi_bb: else_bb }
            }
            ICmpOp::ULe => {
                if c == mask {
                    return None;
                }
                DispatchTest::USplit { split_hi: c, lo_bb: then_bb, hi_bb: else_bb }
            }
            ICmpOp::UGt => {
                if c == mask {
                    return None;
                }
                DispatchTest::USplit { split_hi: c, lo_bb: else_bb, hi_bb: then_bb }
            }
            ICmpOp::UGe => {
                if c == 0 {
                    return None;
                }
                DispatchTest::USplit { split_hi: c - 1, lo_bb: else_bb, hi_bb: then_bb }
            }
            ICmpOp::SLt => {
                if sc == min_s {
                    return None;
                }
                DispatchTest::SSplit { split_hi: sc - 1, lo_bb: then_bb, hi_bb: else_bb }
            }
            ICmpOp::SLe => {
                if sc == max_s {
                    return None;
                }
                DispatchTest::SSplit { split_hi: sc, lo_bb: then_bb, hi_bb: else_bb }
            }
            ICmpOp::SGt => {
                if sc == max_s {
                    return None;
                }
                DispatchTest::SSplit { split_hi: sc, lo_bb: else_bb, hi_bb: then_bb }
            }
            ICmpOp::SGe => {
                if sc == min_s {
                    return None;
                }
                DispatchTest::SSplit { split_hi: sc - 1, lo_bb: else_bb, hi_bb: then_bb }
            }
        };
        Some((ty, lhs, test))
    };

    let mut consumed = vec![false; nb];
    let mut any_changed = false;

    for hi in 0..nb {
        if consumed[hi] {
            continue;
        }
        let head_bb = BlockId(hi as u32);
        let Some((root_ty, root_val, root_test)) = parse_test(&f.blocks, head_bb, true) else {
            continue;
        };

        let mut internal: FxSet<BlockId> = FxSet::default();
        let mut cases_map: FxMap<u64, BlockId> = FxMap::default();
        let mut default_bb: Option<BlockId> = None;
        let mut aborted = false;

        // Iterative workstack walking the dispatch tree cleanly (no stack overflow on 500-arm chains!).
        let mut stack: Vec<(BlockId, Domain, Option<DispatchTest>)> = vec![(head_bb, Domain::Any, Some(root_test))];
        while let Some((bb, dom, pre_test)) = stack.pop() {
            if internal.len() >= 1024 {
                aborted = true;
                break;
            }
            let test_opt = if let Some(t) = pre_test {
                Some(t)
            } else if consumed[bb.index()] || internal.contains(&bb) {
                None
            } else {
                parse_test(&f.blocks, bb, false).and_then(|(ty, val, t)| {
                    if ty != root_ty || val != root_val {
                        return None;
                    }
                    // Never mix signed and unsigned ordering splits inside the same tree.
                    match (dom, t) {
                        (Domain::Signed { .. }, DispatchTest::USplit { .. })
                        | (Domain::Unsigned { .. }, DispatchTest::SSplit { .. }) => None,
                        _ => Some(t),
                    }
                })
            };

            let Some(test) = test_opt else {
                // Leaf exit: either singleton case or shared `default_bb`.
                if let Some(single_k) = dom.singleton(root_ty) {
                    cases_map.entry(single_k).or_insert(bb);
                } else if let Some(d) = default_bb {
                    if d != bb {
                        aborted = true;
                        break;
                    }
                } else {
                    default_bb = Some(bb);
                }
                continue;
            };

            // For pure linear `Eq` chains (`Domain::Any`), stop before an outlier key that would ruin jump-table
            // density once we already have `>= 5` dense cases (letting `bb` become `default_bb`)!
            if matches!(dom, Domain::Any)
                && let DispatchTest::Eq { key, .. } = test
                && bb != head_bb
                && cases_map.len() >= 5
                && !cases_map.contains_key(&key)
            {
                let cur_cases: Vec<(u64, BlockId)> = cases_map.iter().map(|(&k, &b)| (k, b)).collect();
                let mut with_next = cur_cases.clone();
                with_next.push((key, head_bb));
                if is_dense_jump_table(root_ty, &cur_cases) && !is_dense_jump_table(root_ty, &with_next) {
                    if let Some(d) = default_bb {
                        if d != bb {
                            aborted = true;
                            break;
                        }
                    } else {
                        default_bb = Some(bb);
                    }
                    continue;
                }
            }

            internal.insert(bb);
            match test {
                DispatchTest::Eq { key, hit_bb, miss_bb } => {
                    if dom.contains(key, root_ty) {
                        cases_map.entry(key).or_insert(hit_bb);
                    }
                    if let Some(miss_dom) = dom.exclude_edge(key, root_ty) {
                        stack.push((miss_bb, miss_dom, None));
                    }
                }
                DispatchTest::USplit { split_hi, lo_bb, hi_bb } => {
                    let mask = root_ty.mask_u64();
                    let (dlo, dhi) = match dom {
                        Domain::Any => (0u64, mask),
                        Domain::Unsigned { lo, hi } => (lo, hi),
                        Domain::Signed { .. } => {
                            aborted = true;
                            break;
                        }
                    };
                    if dlo <= split_hi {
                        stack.push((lo_bb, Domain::Unsigned { lo: dlo, hi: dhi.min(split_hi) }, None));
                    }
                    if split_hi < mask && dhi >= split_hi + 1 {
                        stack.push((hi_bb, Domain::Unsigned { lo: dlo.max(split_hi + 1), hi: dhi }, None));
                    }
                }
                DispatchTest::SSplit { split_hi, lo_bb, hi_bb } => {
                    let (min_s, max_s) = signed_ty_bounds(root_ty);
                    let (dlo, dhi) = match dom {
                        Domain::Any => (min_s, max_s),
                        Domain::Signed { lo, hi } => (lo, hi),
                        Domain::Unsigned { .. } => {
                            aborted = true;
                            break;
                        }
                    };
                    if dlo <= split_hi {
                        stack.push((lo_bb, Domain::Signed { lo: dlo, hi: dhi.min(split_hi) }, None));
                    }
                    if split_hi < max_s && dhi >= split_hi + 1 {
                        stack.push((hi_bb, Domain::Signed { lo: dlo.max(split_hi + 1), hi: dhi }, None));
                    }
                }
            }
        }

        if aborted || internal.len() < 2 || cases_map.len() < 5 {
            continue;
        }
        // Soundness: every value defined inside swallowed internal blocks (`ib != head_bb`) must be used ONLY
        // inside those swallowed internal blocks (handles shared `c_mid` constants in `emit_bsearch_tree` while
        // rejecting any live value escaping to an arm/exit block).
        let mut internal_uses: FxMap<Val, u32> = FxMap::default();
        for &ib in &internal {
            if ib == head_bb {
                continue;
            }
            let b = &f.blocks[ib.index()];
            for inst in &b.insts {
                inst.for_each_use(|u| *internal_uses.entry(u).or_insert(0) += 1);
            }
            b.term.for_each_use(|u| *internal_uses.entry(u).or_insert(0) += 1);
        }
        let mut escapes = false;
        for &ib in &internal {
            if ib == head_bb {
                continue;
            }
            for inst in &f.blocks[ib.index()].insts {
                if let Some(d) = inst.dst() {
                    let iu = internal_uses.get(&d).copied().unwrap_or(0);
                    if val_uses[d.index()] != iu {
                        escapes = true;
                        break;
                    }
                }
            }
            if escapes {
                break;
            }
        }
        if escapes {
            continue;
        }

        let mut cases: Vec<(u64, BlockId)> = cases_map.into_iter().collect();
        if let Some(d) = default_bb {
            cases.retain(|&(_, b)| b != d);
        }
        cases.sort_unstable_by_key(|&(k, _)| k);
        if cases.len() < 5 || !is_dense_jump_table(root_ty, &cases) {
            continue;
        }
        let default = default_bb.unwrap_or(cases[0].1);

        // Collect all unique exit targets (case targets + default) and verify every Phi on them is 100% consistent
        // when collapsing all edges from `internal` blocks into a single edge from `head_bb`!
        let mut exit_targets: Vec<BlockId> = Vec::with_capacity(cases.len() + 1);
        exit_targets.push(default);
        for &(_, t) in &cases {
            if !exit_targets.contains(&t) {
                exit_targets.push(t);
            }
        }
        // Soundness: no exit target may be an internal block!
        if exit_targets.iter().any(|t| internal.contains(t)) {
            continue;
        }

        let mut phis_ok = true;
        for &exit_bb in &exit_targets {
            for phi in &f.blocks[exit_bb.index()].phis {
                let mut agreed: Option<Val> = None;
                for &(pr, v) in &phi.args {
                    if internal.contains(&pr) {
                        match agreed {
                            None => agreed = Some(v),
                            Some(prev) if prev == v => {}
                            Some(_) => {
                                phis_ok = false;
                                break;
                            }
                        }
                    }
                }
                if agreed.is_none() || !phis_ok {
                    phis_ok = false;
                    break;
                }
            }
            if !phis_ok {
                break;
            }
        }
        if !phis_ok {
            continue;
        }

        // Rewrite Phis on every exit target: collapse all `(pred in internal, v)` -> single `(head_bb, v)`.
        for &exit_bb in &exit_targets {
            for phi in &mut f.blocks[exit_bb.index()].phis {
                let v = phi.args.iter().find(|&&(pr, _)| internal.contains(&pr)).unwrap().1;
                phi.args.retain(|&(pr, _)| !internal.contains(&pr));
                phi.args.push((head_bb, v));
            }
        }

        // Rewrite `head_bb` to `Terminator::Switch` and orphan all swallowed internal blocks!
        f.blocks[hi].term = Terminator::Switch { val: root_val, ty: root_ty, default, cases };
        consumed[hi] = true;
        for &ib in &internal {
            if ib != head_bb {
                consumed[ib.index()] = true;
                f.blocks[ib.index()].phis.clear();
                f.blocks[ib.index()].insts.clear();
                f.blocks[ib.index()].term = Terminator::Unreachable;
            }
        }
        any_changed = true;
    }

    if any_changed {
        crate::sccp::simplify_cfg(f);
    }
    any_changed
}

/// Worklist-based Dead Code Elimination (DCE) for pure instructions and unused `Phi` nodes.
pub(crate) fn dce(f: &mut SsaFn) -> bool {
    let nv = f.val_ty.len();
    let nb = f.blocks.len();
    if nb == 0 || nv == 0 {
        return false;
    }

    #[derive(Clone, Copy)]
    enum DefLoc {
        None,
        Phi(u32, u32),
        Inst(u32, u32),
    }

    let mut def_loc = vec![DefLoc::None; nv];
    let mut live_val = vec![false; nv];
    let mut wl: Vec<Val> = Vec::with_capacity(nv.min(256));

    let mark = |v: Val, live: &mut [bool], wl: &mut Vec<Val>| {
        if v.is_valid() && !live[v.index()] {
            live[v.index()] = true;
            wl.push(v);
        }
    };

    for (bi, b) in f.blocks.iter().enumerate() {
        let b32 = bi as u32;
        for (pi, phi) in b.phis.iter().enumerate() {
            def_loc[phi.dst.index()] = DefLoc::Phi(b32, pi as u32);
        }
        for (ii, inst) in b.insts.iter().enumerate() {
            inst.for_each_def(|d| def_loc[d.index()] = DefLoc::Inst(b32, ii as u32));
            if inst.has_side_effects() {
                inst.for_each_use(|v| mark(v, &mut live_val, &mut wl));
            }
        }
        b.term.for_each_use(|v| mark(v, &mut live_val, &mut wl));
    }

    while let Some(v) = wl.pop() {
        match def_loc[v.index()] {
            DefLoc::None => {}
            DefLoc::Phi(b, pi) => {
                for &(_, a) in &f.blocks[b as usize].phis[pi as usize].args {
                    mark(a, &mut live_val, &mut wl);
                }
            }
            DefLoc::Inst(b, ii) => {
                f.blocks[b as usize].insts[ii as usize].for_each_use(|u| mark(u, &mut live_val, &mut wl));
            }
        }
    }

    let mut changed = false;
    for b in &mut f.blocks {
        let p_before = b.phis.len();
        b.phis.retain(|p| live_val[p.dst.index()]);
        if b.phis.len() != p_before {
            changed = true;
        }
        let i_before = b.insts.len();
        b.insts.retain(|inst| {
            if inst.has_side_effects() {
                return true;
            }
            let mut any_live = false;
            inst.for_each_def(|d| any_live |= live_val[d.index()]);
            any_live
        });
        if b.insts.len() != i_before {
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{AbiReg, Phi};

    #[test]
    fn granlund_montgomery_magic_div_exact_u32_u64_i32_i64() {
        let u32_divs = [3u64, 5, 6, 7, 9, 10, 11, 13, 17, 100, 1000, 1_000_000_007, u32::MAX as u64];
        let u32_vals = [0u32, 1, 2, 3, 6, 7, 9, 10, 99, 100, 101, 1000, 123_456_789, u32::MAX - 1, u32::MAX];
        for &d in &u32_divs {
            let m = compute_umagic(32, d).expect("u32 magic");
            for &n in &u32_vals {
                let t = ((n as u64 * m.mult) >> 32) as u32;
                let q = if m.add { (((n - t) >> 1) + t) >> (m.shift - 1) } else { t >> m.shift };
                assert_eq!(q, n / (d as u32), "u32 {n} / {d}");
            }
        }

        let u64_divs = [3u64, 5, 7, 10, 13, 100, 1000, 1_000_000_007, u64::MAX - 1, u64::MAX];
        let u64_vals = [0u64, 1, 2, 3, 7, 10, 999, 1_000_000_007, (1u64 << 63) - 1, 1u64 << 63, u64::MAX - 1, u64::MAX];
        for &d in &u64_divs {
            let m = compute_umagic(64, d).expect("u64 magic");
            for &n in &u64_vals {
                let t = (((n as u128) * (m.mult as u128)) >> 64) as u64;
                let q = if m.add { (((n - t) >> 1) + t) >> (m.shift - 1) } else { t >> m.shift };
                assert_eq!(q, n / d, "u64 {n} / {d}");
            }
        }

        let i32_divs = [3i64, 5, 6, 7, 9, 10, 11, 13, 100, 1000, i32::MAX as i64];
        let i32_vals = [i32::MIN, i32::MIN + 1, -1001, -100, -10, -7, -3, -2, -1, 0, 1, 2, 3, 7, 10, 100, i32::MAX - 1, i32::MAX];
        for &d in &i32_divs {
            let m = compute_smagic_pos(32, d).expect("i32 magic");
            for &n in &i32_vals {
                let mut q = (((n as i64) * (m.mult as i32 as i64)) >> 32) as i32;
                if m.add_n {
                    q = q.wrapping_add(n);
                }
                if m.shift > 0 {
                    q >>= m.shift;
                }
                q = q.wrapping_add(((q as u32) >> 31) as i32);
                assert_eq!(q, n / (d as i32), "i32 {n} / {d}");
            }
        }

        let i64_divs = [3i64, 5, 7, 10, 13, 100, 1000, 1_000_000_007, i64::MAX];
        let i64_vals = [i64::MIN, i64::MIN + 1, -1000, -10, -7, -3, -1, 0, 1, 3, 7, 10, 1000, i64::MAX - 1, i64::MAX];
        for &d in &i64_divs {
            let m = compute_smagic_pos(64, d).expect("i64 magic");
            for &n in &i64_vals {
                let mut q = (((n as i128) * (m.mult as i128)) >> 64) as i64;
                if m.add_n {
                    q = q.wrapping_add(n);
                }
                if m.shift > 0 {
                    q >>= m.shift;
                }
                q = q.wrapping_add(((q as u64) >> 63) as i64);
                assert_eq!(q, n / d, "i64 {n} / {d}");
            }
        }
    }

    #[test]
    fn gvn_if_converts_diamond_to_select_and_fuses_madd() {
        let mut f = SsaFn::new(0, "diamond_madd".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b2 = f.new_block();
        let b3 = f.new_block();
        let x = f.new_val(Ty::I64);
        let y = f.new_val(Ty::I64);
        let prod = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I64);
        let t_val = f.new_val(Ty::I64);
        let e_val = f.new_val(Ty::I64);
        let res = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, y)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntBin { dst: prod, ty: Ty::I64, op: IntBinOp::Mul, lhs: x, rhs: y },
            Inst::IntBin { dst: acc, ty: Ty::I64, op: IntBinOp::Add, lhs: prod, rhs: x },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::SGt,
            lhs: acc,
            imm: 100,
            then_bb: b1,
            else_bb: b2,
        };
        f.blocks[b1.index()].insts = vec![Inst::Const { dst: t_val, ty: Ty::I64, val: 100 }];
        f.blocks[b1.index()].term = Terminator::Jump(b3);
        f.blocks[b2.index()].insts = vec![Inst::IntBinImm { dst: e_val, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, imm: 1 }];
        f.blocks[b2.index()].term = Terminator::Jump(b3);
        f.blocks[b3.index()].phis = vec![Phi { dst: res, ty: Ty::I64, args: vec![(b1, t_val), (b2, e_val)] }];
        f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);

        assert!(run(&mut f, 2));
        assert!(f.verify().is_ok());
        assert_eq!(f.blocks.len(), 1, "diamond must collapse to 1 branchless block");
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::MAdd { is_sub: false, .. })));
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::Select { .. })));
    }

    #[test]
    fn gvn_rewrites_const_div_mod_and_fuses_indexed_mem() {
        let mut f = SsaFn::new(0, "div_mod_idx".into());
        let b0 = f.new_block();
        let base = f.new_val(Ty::Ptr);
        let idx = f.new_val(Ty::I64);
        let n = f.new_val(Ty::I64);
        let shl = f.new_val(Ty::I64);
        let ptr = f.new_val(Ty::Ptr);
        let ld = f.new_val(Ty::I32);
        let q = f.new_val(Ty::I64);
        let r = f.new_val(Ty::I64);
        let sq = f.new_val(Ty::I32);
        let sum = f.new_val(Ty::I64);
        let ld_ext = f.new_val(Ty::I64);
        let sq_ext = f.new_val(Ty::I64);
        let t1 = f.new_val(Ty::I64);
        let out = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, base),
            (AbiReg::Gpr(1), Ty::I64, idx),
            (AbiReg::Gpr(2), Ty::I64, n),
        ];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::IntBinImm { dst: shl, ty: Ty::I64, op: IntBinOp::Mul, lhs: idx, imm: 4 },
            Inst::IntBin { dst: ptr, ty: Ty::Ptr, op: IntBinOp::Add, lhs: base, rhs: shl },
            Inst::Load { dst: ld, ty: Ty::I32, ptr, off: 0 },
            Inst::IntBinImm { dst: q, ty: Ty::I64, op: IntBinOp::UDiv, lhs: n, imm: 10 },
            Inst::IntBinImm { dst: r, ty: Ty::I64, op: IntBinOp::URem, lhs: n, imm: 10 },
            Inst::IntBinImm { dst: sq, ty: Ty::I32, op: IntBinOp::SDiv, lhs: ld, imm: 7 },
            Inst::Store { ty: Ty::I32, ptr, off: 0, val: sq },
            Inst::ZExt { dst: ld_ext, dst_ty: Ty::I64, src_ty: Ty::I32, src: ld },
            Inst::ZExt { dst: sq_ext, dst_ty: Ty::I64, src_ty: Ty::I32, src: sq },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: q, rhs: r },
            Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: sum, rhs: ld_ext },
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: t1, rhs: sq_ext },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);

        assert!(run(&mut f, 2));
        assert!(f.verify().is_ok());
        // No slow UDiv/URem/SDiv left, and `Load`/`Store` fused to `LoadIdx`/`StoreIdx`!
        assert!(!f.blocks[0].insts.iter().any(|i| matches!(
            i,
            Inst::IntBinImm { op: IntBinOp::UDiv | IntBinOp::URem | IntBinOp::SDiv, .. }
        )));
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntBin { op: IntBinOp::MulHU, .. })));
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntBin { op: IntBinOp::MulHS, .. })));
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::LoadIdx { scale: 2, .. })));
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::StoreIdx { scale: 2, .. })));
    }

    #[test]
    fn gvn_flattens_nested_3way_if_else_if_else_and_preserves_64bit_mul_const() {
        // Exact CFG of `if v < -500 { -500 } else if v > 500 { 500 } else { v }` with 3-pred merge block!
        let mut f = SsaFn::new(0, "clamp_3way".into());
        let b0 = f.new_block();
        let b_lo = f.new_block();
        let b_mid = f.new_block();
        let b_hi = f.new_block();
        let b_else = f.new_block();
        let b_merge = f.new_block();
        let v = f.new_val(Ty::I64);
        let c_lo = f.new_val(Ty::I64);
        let c_hi = f.new_val(Ty::I64);
        let res = f.new_val(Ty::I64);
        let k64 = f.new_val(Ty::I64);
        let prod = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, v)];
        f.blocks[b0.index()].insts = vec![Inst::Param { dst: v, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        f.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::SLt,
            lhs: v,
            imm: (-500i64) as u64,
            then_bb: b_lo,
            else_bb: b_mid,
        };
        f.blocks[b_lo.index()].insts = vec![Inst::Const { dst: c_lo, ty: Ty::I64, val: (-500i64) as u64 }];
        f.blocks[b_lo.index()].term = Terminator::Jump(b_merge);
        f.blocks[b_mid.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::SGt,
            lhs: v,
            imm: 500,
            then_bb: b_hi,
            else_bb: b_else,
        };
        f.blocks[b_hi.index()].insts = vec![Inst::Const { dst: c_hi, ty: Ty::I64, val: 500 }];
        f.blocks[b_hi.index()].term = Terminator::Jump(b_merge);
        f.blocks[b_else.index()].term = Terminator::Jump(b_merge);
        f.blocks[b_merge.index()].phis = vec![Phi {
            dst: res,
            ty: Ty::I64,
            args: vec![(b_lo, c_lo), (b_hi, c_hi), (b_else, v)],
        }];
        f.blocks[b_merge.index()].insts = vec![
            Inst::Const { dst: k64, ty: Ty::I64, val: 0x517C_C1B7_2722_0A95 },
            Inst::IntBin { dst: prod, ty: Ty::I64, op: IntBinOp::Mul, lhs: res, rhs: k64 },
        ];
        f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, prod)]);

        assert!(run(&mut f, 3));
        assert!(f.verify().is_ok());
        assert_eq!(f.blocks.len(), 1, "3-way if/else-if/else must flatten to 1 branchless block");
        assert_eq!(
            f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Select { .. })).count(),
            2,
            "3-way clamp must produce 2 Select instructions"
        );
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(i, Inst::Const { val: 0x517C_C1B7_2722_0A95, .. })),
            "64-bit Mul constant must remain Inst::Const for LICM hoisting"
        );
    }

    #[test]
    fn gvn_folds_if_else_chain_to_switch_jump_table_and_runs_jit() {
        // Part A (SSA): 8-arm `if/else if` chain with non-zero base `10` and a gap at `13`, merging via Phi.
        let keys = [10u64, 11, 12, 14, 15, 16, 17, 18];
        let vals = [101u64, 202, 303, 404, 505, 606, 707, 808];
        let mut f = SsaFn::new(0, "if_chain8".into());
        let x = f.new_val(Ty::I64);
        let y = f.new_val(Ty::I64);
        let res = f.new_val(Ty::I64);
        let out = f.new_val(Ty::I64);
        let test_bbs: Vec<BlockId> = (0..keys.len()).map(|_| f.new_block()).collect();
        let arm_bbs: Vec<BlockId> = (0..keys.len()).map(|_| f.new_block()).collect();
        let def_bb = f.new_block();
        let merge_bb = f.new_block();
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, y)];
        f.blocks[test_bbs[0].index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        ];
        let mut phi_args = Vec::new();
        for i in 0..keys.len() {
            let next_bb = if i + 1 < keys.len() { test_bbs[i + 1] } else { def_bb };
            f.blocks[test_bbs[i].index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: x,
                imm: keys[i],
                then_bb: arm_bbs[i],
                else_bb: next_bb,
            };
            let v = f.new_val(Ty::I64);
            f.blocks[arm_bbs[i].index()].insts = vec![Inst::IntBinImm {
                dst: v,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: y,
                imm: vals[i],
            }];
            f.blocks[arm_bbs[i].index()].term = Terminator::Jump(merge_bb);
            phi_args.push((arm_bbs[i], v));
        }
        let def_v = f.new_val(Ty::I64);
        f.blocks[def_bb.index()].insts = vec![Inst::Const { dst: def_v, ty: Ty::I64, val: 9999 }];
        f.blocks[def_bb.index()].term = Terminator::Jump(merge_bb);
        phi_args.push((def_bb, def_v));
        f.blocks[merge_bb.index()].phis = vec![Phi { dst: res, ty: Ty::I64, args: phi_args }];
        f.blocks[merge_bb.index()].insts =
            vec![Inst::IntBinImm { dst: out, ty: Ty::I64, op: IntBinOp::Xor, lhs: res, imm: 0x55 }];
        f.blocks[merge_bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);

        assert!(run(&mut f, 2));
        assert!(f.verify().is_ok());
        match &f.blocks[0].term {
            Terminator::Switch { cases, .. } => {
                assert_eq!(cases.len(), 8, "all 8 arms must collapse into Terminator::Switch");
            }
            other => panic!("expected Terminator::Switch, got {other:?}"),
        }

        // Part B: End-to-end Apple Silicon `MAP_JIT` compile & live execution verifying ARM64 `br` jump table!
        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::opcodes::*;
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;

            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 2, blocks: 64 }).unwrap();
            let fid = m.declare_func();
            m.entry_func = fid.0;
            m.names = vec!["_w68_if_chain8".into()];
            m.exports = vec![("_w68_if_chain8".into(), fid.0)];
            {
                let mut b = FuncBuilder::new(&mut m, fid, 0);
                let px = b.param(TY_I64, 0);
                let py = b.param(TY_I64, 1);
                let res_slot = b.slot(TY_I64);
                let end_blk = b.new_block();
                let def_blk = b.new_block();
                let arm_blks: Vec<_> = (0..keys.len()).map(|_| b.new_block()).collect();
                for (i, &k) in keys.iter().enumerate() {
                    let ck = b.konst_new(TY_I64, k);
                    b.jmp_cmp(OP_JMP_EQ, TY_I64, px, ck, arm_blks[i]);
                }
                b.br(def_blk);
                for (i, &v) in vals.iter().enumerate() {
                    b.place(arm_blks[i]);
                    let cv = b.konst_new(TY_I64, v);
                    b.bin(OP_ADD, TY_I64, res_slot, py, cv);
                    b.br(end_blk);
                }
                b.place(def_blk);
                b.konst(TY_I64, res_slot, 9999);
                b.br(end_blk);
                b.place(end_blk);
                let cx = b.konst_new(TY_I64, 0x55);
                let o = b.bin_new(OP_XOR, TY_I64, res_slot, cx);
                b.ret_val(TY_I64, o);
                b.finish();
            }

            let stats = crate::optimize_module(&mut m, crate::OptConfig::for_mode(2));
            assert_eq!(stats.native_fns, 1);
            let nf = m.native_fns[0].as_ref().expect("native fn");
            // Verify ARM64 indirect jump table dispatch `br xN` (`0xD61F_0000` mask `0xFFFF_FC1F`)!
            assert!(
                nf.words.iter().any(|&w| (w & 0xFFFF_FC1F) == 0xD61F_0000),
                "8-arm if/else chain MUST lower to an ARM64 `br` jump table! words={:08x?}",
                nf.words
            );

            let jit = JitImage::load(&m, JitConfig::default()).expect("JIT load");
            let addr = jit.fn_addr(sym_hash("_w68_if_chain8")).expect("sym");
            let fptr: extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(addr as *const ()) };
            let expected = |k: u64, yv: u64| -> u64 {
                let r = keys.iter().position(|&kk| kk == k).map_or(9999, |i| yv.wrapping_add(vals[i]));
                r ^ 0x55
            };
            for k in (8u64..=21).chain([0, 9, 13, 19, 1000, u64::MAX]) {
                assert_eq!(fptr(k, 77), expected(k, 77), "mismatch for key {k}");
            }
        }
    }

    #[test]
    fn gvn_folds_bsearch_tree_to_switch_jump_table_and_preserves_sparse_tree() {
        // Part A: Sparse 6-arm bsearch tree (`[0, 1000, 2000, 3000, 4000, 5000]`) MUST stay O(log N) branches
        // (never degraded into an O(N) linear Switch fallback)!
        {
            let mut f = SsaFn::new(0, "sparse_bsearch".into());
            let x = f.new_val(Ty::I64);
            let b0 = f.new_block();
            let b_left = f.new_block();
            let b_eq3 = f.new_block();
            let b_right = f.new_block();
            let b_l1 = f.new_block();
            let b_l2 = f.new_block();
            let b_r1 = f.new_block();
            let b_r2 = f.new_block();
            let arms: Vec<BlockId> = (0..6).map(|_| f.new_block()).collect();
            let def = f.new_block();
            f.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
            f.blocks[b0.index()].insts = vec![Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
            f.blocks[b0.index()].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::ULt, lhs: x, imm: 3000, then_bb: b_left, else_bb: b_eq3 };
            f.blocks[b_eq3.index()].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: x, imm: 3000, then_bb: arms[3], else_bb: b_right };
            f.blocks[b_left.index()].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: x, imm: 0, then_bb: arms[0], else_bb: b_l1 };
            f.blocks[b_l1.index()].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: x, imm: 1000, then_bb: arms[1], else_bb: b_l2 };
            f.blocks[b_l2.index()].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: x, imm: 2000, then_bb: arms[2], else_bb: def };
            f.blocks[b_right.index()].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: x, imm: 4000, then_bb: arms[4], else_bb: b_r1 };
            f.blocks[b_r1.index()].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: x, imm: 5000, then_bb: arms[5], else_bb: b_r2 };
            f.blocks[b_r2.index()].term = Terminator::Jump(def);
            for (i, &ab) in arms.iter().enumerate() {
                let c = f.new_val(Ty::I64);
                f.blocks[ab.index()].insts = vec![Inst::Const { dst: c, ty: Ty::I64, val: (i as u64 + 1) * 11 }];
                f.blocks[ab.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c)]);
            }
            let cd = f.new_val(Ty::I64);
            f.blocks[def.index()].insts = vec![Inst::Const { dst: cd, ty: Ty::I64, val: 0 }];
            f.blocks[def.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cd)]);

            let _ = run(&mut f, 2);
            assert!(f.verify().is_ok());
            assert!(
                !matches!(f.blocks[0].term, Terminator::Switch { .. }),
                "sparse 6-arm bsearch tree must NOT degrade to Switch!"
            );
        }

        // Part B: 10-arm `concorde-lower::emit_bsearch_tree`-exact `(ULt + Eq)` balanced tree with gap at `4`
        // -> collapses to `Terminator::Switch`, emits ARM64 `br` jump table, executes bit-exact on `MAP_JIT`!
        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Block, Caps, ModuleBuf, Slot};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::opcodes::*;
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;

            fn emit_bsearch(b: &mut FuncBuilder<'_>, val: Slot, entries: &[(u64, Block)], def: Block) {
                if entries.len() <= 2 {
                    for &(k, target) in entries {
                        let ck = b.konst_new(TY_I64, k);
                        b.jmp_cmp(OP_JMP_EQ, TY_I64, val, ck, target);
                    }
                    b.br(def);
                    return;
                }
                let mid = entries.len() / 2;
                let (k_mid, target_mid) = entries[mid];
                let left = b.new_block();
                // Exact `concorde-lower/src/stmt.rs:606-609` shape: shared `c_mid` used by BOTH `ULt` and `Eq`!
                let c_mid = b.konst_new(TY_I64, k_mid);
                b.jmp_cmp(OP_JMP_ULT, TY_I64, val, c_mid, left);
                b.jmp_cmp(OP_JMP_EQ, TY_I64, val, c_mid, target_mid);
                emit_bsearch(b, val, &entries[mid + 1..], def);
                b.place(left);
                emit_bsearch(b, val, &entries[..mid], def);
            }

            let keys = [0u64, 1, 2, 3, 5, 6, 7, 8, 9, 10];
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 2, blocks: 64 }).unwrap();
            let fid = m.declare_func();
            m.entry_func = fid.0;
            m.names = vec!["_w68_bsearch10".into()];
            m.exports = vec![("_w68_bsearch10".into(), fid.0)];
            {
                let mut b = FuncBuilder::new(&mut m, fid, 0);
                let px = b.param(TY_I64, 0);
                let py = b.param(TY_I64, 1);
                let def = b.new_block();
                let arms: Vec<(u64, Block)> = keys.iter().map(|&k| (k, b.new_block())).collect();
                emit_bsearch(&mut b, px, &arms, def);
                for (i, &(k, blk)) in arms.iter().enumerate() {
                    b.place(blk);
                    let cm = b.konst_new(TY_I64, (i as u64 + 1) * 17 + k);
                    let r = b.bin_new(OP_ADD, TY_I64, py, cm);
                    b.ret_val(TY_I64, r);
                }
                b.place(def);
                let cd = b.konst_new(TY_I64, 0xDEAD);
                b.ret_val(TY_I64, cd);
                b.finish();
            }

            let stats = crate::optimize_module(&mut m, crate::OptConfig::for_mode(3));
            assert_eq!(stats.native_fns, 1);
            let nf = m.native_fns[0].as_ref().expect("native fn");
            assert!(
                nf.words.iter().any(|&w| (w & 0xFFFF_FC1F) == 0xD61F_0000),
                "10-arm emit_bsearch_tree MUST collapse to Switch + ARM64 `br` jump table! words={:08x?}",
                nf.words
            );

            let jit = JitImage::load(&m, JitConfig::default()).expect("JIT load");
            let addr = jit.fn_addr(sym_hash("_w68_bsearch10")).expect("sym");
            let fptr: extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(addr as *const ()) };
            let expected = |k: u64, yv: u64| -> u64 {
                keys.iter()
                    .position(|&kk| kk == k)
                    .map_or(0xDEAD, |i| yv.wrapping_add((i as u64 + 1) * 17 + k))
            };
            for k in (0u64..=15).chain([100, 999, u64::MAX]) {
                assert_eq!(fptr(k, 1000), expected(k, 1000), "bsearch mismatch for key {k}");
            }
        }
    }

    #[test]
    fn gvn_cses_pure_direct_calls_and_preserves_impure_calls() {
        let mut f = SsaFn::new(0, "pure_cse".into());
        let b0 = f.new_block();
        let x = f.new_val(Ty::I64);
        let p1 = f.new_val(Ty::I64);
        let p2 = f.new_val(Ty::I64);
        let i1 = f.new_val(Ty::I64);
        let i2 = f.new_val(Ty::I64);
        let s1 = f.new_val(Ty::I64);
        let s2 = f.new_val(Ty::I64);
        let out = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, p1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, i1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, p2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, i2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: p1, rhs: p2 },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: i1, rhs: i2 },
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: s2 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);

        let attrs = vec![FnAttrs(0), FnAttrs(FnAttrs::ALL), FnAttrs(FnAttrs::NO_UNWIND)];
        assert!(run_with_attrs(&mut f, 3, Some(&attrs)));
        assert!(f.verify().is_ok());
        let pure_calls = f.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(1)))
            .count();
        let impure_calls = f.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(2)))
            .count();
        assert_eq!(pure_calls, 1, "duplicate PURE direct call must be CSE'd!");
        assert_eq!(impure_calls, 2, "impure calls must NEVER be CSE'd!");
    }

    /// Wave 71 Lane 3 (`#1921` & `#1931`):
    /// 1. Exact `core::slice::IterMut::next` branchless `Option<&mut i64>` niche chain
    ///    (`cmp/zext/ptridx/neg/and/cmp0/zext/br_ne0`) collapses to `BrICmp(Ne, cur, end)` + direct `cur + 8`
    ///    with ZERO `Neg` / `And` / `PtrIdx` / `ZExt` remaining!
    /// 2. `Select(c, nz, 0) != 0`, `Select(c, 0, nz) == 0`, and `((x != 0) as u64) != 0` collapse cleanly.
    /// Both verified structurally AND executed bit-exact LIVE on Apple Silicon `MAP_JIT`!
    #[test]
    fn wave71_iter_mut_branchless_niche_collapse_live_jit() {
        use concorde_codegen::{
            ir::{Caps, ModuleBuf},
            jit::{JitConfig, JitImage},
            patch::sym_hash,
        };
        use concorde_gpu::MetalContext;

        // 1. `_w71_iter_mut_fill(base, len) -> u64`:
        //    null-check `if base == 0 { return 0; }` (just like `Vec`), then `for x in slice.iter_mut()` LCG fill!
        let mut f_iter = SsaFn::new(0, "_w71_iter_mut_fill".into());
        {
            let b_entry = f_iter.new_block();
            let b_pre = f_iter.new_block();
            let b_hdr = f_iter.new_block();
            let b_body = f_iter.new_block();
            let b_exit = f_iter.new_block();

            let base = f_iter.new_val(Ty::Ptr);
            let len = f_iter.new_val(Ty::I64);
            let end = f_iter.new_val(Ty::Ptr);
            let seed0 = f_iter.new_val(Ty::I64);
            let c0 = f_iter.new_val(Ty::I64);
            let cur = f_iter.new_val(Ty::Ptr);
            let state = f_iter.new_val(Ty::I64);
            let has_more = f_iter.new_val(Ty::I8);
            let has64 = f_iter.new_val(Ty::I64);
            let next_p = f_iter.new_val(Ty::Ptr);
            let mask = f_iter.new_val(Ty::I64);
            let opt_ptr = f_iter.new_val(Ty::Ptr);
            let tag_bit = f_iter.new_val(Ty::I8);
            let tag64 = f_iter.new_val(Ty::I64);
            let cmul = f_iter.new_val(Ty::I64);
            let cadd = f_iter.new_val(Ty::I64);
            let s1 = f_iter.new_val(Ty::I64);
            let state_next = f_iter.new_val(Ty::I64);
            let ret_v = f_iter.new_val(Ty::I64);

            f_iter.params = vec![(AbiReg::Gpr(0), Ty::Ptr, base), (AbiReg::Gpr(1), Ty::I64, len)];
            f_iter.blocks[b_entry.index()].insts = vec![
                Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            ];
            f_iter.blocks[b_entry.index()].term = Terminator::BrICmpImm {
                ty: Ty::Ptr,
                op: ICmpOp::Eq,
                lhs: base,
                imm: 0,
                then_bb: b_exit,
                else_bb: b_pre,
            };
            f_iter.blocks[b_pre.index()].insts = vec![
                Inst::PtrIdx { dst: end, base, idx: len, scale: 3 },
                Inst::Const { dst: seed0, ty: Ty::I64, val: 1 },
                Inst::Const { dst: cmul, ty: Ty::I64, val: 6364136223846793005 },
                Inst::Const { dst: cadd, ty: Ty::I64, val: 1 },
            ];
            f_iter.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);

            f_iter.blocks[b_hdr.index()].phis = vec![
                Phi { dst: cur, ty: Ty::Ptr, args: vec![(b_pre, base), (b_body, next_p)] },
                Phi { dst: state, ty: Ty::I64, args: vec![(b_pre, seed0), (b_body, state_next)] },
            ];
            // Exact `slice_iter_next_fast` + `adt::variant_index` branchless niche chain!
            f_iter.blocks[b_hdr.index()].insts = vec![
                Inst::ICmp { dst: has_more, ty: Ty::Ptr, op: ICmpOp::Ne, lhs: cur, rhs: end },
                Inst::ZExt { dst: has64, dst_ty: Ty::I64, src_ty: Ty::I8, src: has_more },
                Inst::PtrIdx { dst: next_p, base: cur, idx: has64, scale: 3 },
                Inst::IntUn { dst: mask, ty: Ty::I64, op: IntUnOp::Neg, src: has64 },
                Inst::IntBin { dst: opt_ptr, ty: Ty::Ptr, op: IntBinOp::And, lhs: cur, rhs: mask },
                Inst::ICmpImm { dst: tag_bit, ty: Ty::Ptr, op: ICmpOp::Ne, lhs: opt_ptr, imm: 0 },
                Inst::ZExt { dst: tag64, dst_ty: Ty::I64, src_ty: Ty::I8, src: tag_bit },
            ];
            f_iter.blocks[b_hdr.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Ne,
                lhs: tag64,
                imm: 0,
                then_bb: b_body,
                else_bb: b_exit,
            };

            f_iter.blocks[b_body.index()].insts = vec![
                Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Mul, lhs: state, rhs: cmul },
                Inst::IntBin { dst: state_next, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: cadd },
                Inst::Store { ty: Ty::I64, ptr: opt_ptr, off: 0, val: state_next },
            ];
            f_iter.blocks[b_body.index()].term = Terminator::Jump(b_hdr);

            f_iter.blocks[b_exit.index()].phis = vec![Phi {
                dst: ret_v,
                ty: Ty::I64,
                args: vec![(b_entry, c0), (b_hdr, state)],
            }];
            f_iter.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret_v)]);
        }

        assert!(run(&mut f_iter, 3));
        f_iter.verify().expect("valid SSA after IterMut::next niche collapse");
        assert!(
            f_iter.blocks[b_hdr_idx(&f_iter)].insts.is_empty(),
            "IterMut::next header niche chain must collapse to 0 insts! got: {:?}",
            f_iter.blocks[b_hdr_idx(&f_iter)].insts
        );
        assert!(
            !f_iter.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(
                i,
                Inst::IntUn { op: IntUnOp::Neg, .. } | Inst::IntBin { op: IntBinOp::And, .. } | Inst::ZExt { .. }
            ))),
            "all Neg/And/ZExt niche instructions must be completely eliminated!"
        );
        // Rotate into 1-block bottom-tested loop (`add #8; cmp end; b.ne`)!
        crate::loop_opt::run(&mut f_iter, &crate::OptConfig::for_mode(3));
        f_iter.verify().expect("valid SSA after loop rotation");

        // 2. `_w71_select_niche(x, y)`: `((Select(x != y, 7, 0) != 0) as u64) != 0` + `Select(x == y, 0, &slot) == 0`.
        let mut f_sel = SsaFn::new(1, "_w71_select_niche".into());
        {
            let b0 = f_sel.new_block();
            let s0 = f_sel.new_slot(8, 8, 0);
            let x = f_sel.new_val(Ty::I64);
            let y = f_sel.new_val(Ty::I64);
            let p = f_sel.new_val(Ty::Ptr);
            let c0 = f_sel.new_val(Ty::I64);
            let c7 = f_sel.new_val(Ty::I64);
            let cmp1 = f_sel.new_val(Ty::I8);
            let sel1 = f_sel.new_val(Ty::I64);
            let nz1 = f_sel.new_val(Ty::I8);
            let z1 = f_sel.new_val(Ty::I64);
            let b1 = f_sel.new_val(Ty::I8);
            let cmp2 = f_sel.new_val(Ty::I8);
            let sel2 = f_sel.new_val(Ty::Ptr);
            let eq0 = f_sel.new_val(Ty::I8);
            let o1 = f_sel.new_val(Ty::I64);
            let o2 = f_sel.new_val(Ty::I64);
            let sh = f_sel.new_val(Ty::I64);
            let out = f_sel.new_val(Ty::I64);
            f_sel.params = vec![(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, y)];
            f_sel.blocks[b0.index()].insts = vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::StackAddr { dst: p, slot: s0, off: 0 },
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
                Inst::Const { dst: c7, ty: Ty::I64, val: 7 },
                Inst::ICmp { dst: cmp1, ty: Ty::I64, op: ICmpOp::Ne, lhs: x, rhs: y },
                Inst::Select { dst: sel1, ty: Ty::I64, cond: cmp1, tval: c7, fval: c0 },
                Inst::ICmpImm { dst: nz1, ty: Ty::I64, op: ICmpOp::Ne, lhs: sel1, imm: 0 },
                Inst::ZExt { dst: z1, dst_ty: Ty::I64, src_ty: Ty::I8, src: nz1 },
                Inst::ICmpImm { dst: b1, ty: Ty::I64, op: ICmpOp::Ne, lhs: z1, imm: 0 },
                Inst::ICmp { dst: cmp2, ty: Ty::I64, op: ICmpOp::Eq, lhs: x, rhs: y },
                Inst::Select { dst: sel2, ty: Ty::Ptr, cond: cmp2, tval: c0, fval: p },
                Inst::ICmpImm { dst: eq0, ty: Ty::Ptr, op: ICmpOp::Eq, lhs: sel2, imm: 0 },
                Inst::ZExt { dst: o1, dst_ty: Ty::I64, src_ty: Ty::I8, src: b1 },
                Inst::ZExt { dst: o2, dst_ty: Ty::I64, src_ty: Ty::I8, src: eq0 },
                Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: o2, imm: 1 },
                Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Or, lhs: o1, rhs: sh },
            ];
            f_sel.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        }

        assert!(run(&mut f_sel, 3));
        f_sel.verify().expect("valid SSA after Select niche collapse");
        assert!(
            !f_sel.blocks[0].insts.iter().any(|i| matches!(i, Inst::Select { .. })),
            "Select niche checks must collapse with zero remaining Select insts: {:?}",
            f_sel.blocks[0].insts
        );

        let nf_iter = crate::emit_a64::compile_fn(&f_iter).expect("compile _w71_iter_mut_fill");
        let nf_sel = crate::emit_a64::compile_fn(&f_sel).expect("compile _w71_select_niche");
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 2, blocks: 2 }).unwrap();
        m.n_funcs = 2;
        m.names = vec!["_w71_iter_mut_fill".into(), "_w71_select_niche".into()];
        m.exports = vec![("_w71_iter_mut_fill".into(), 0), ("_w71_select_niche".into(), 1)];
        m.native_fns = vec![Some(nf_iter), Some(nf_sel)];
        let jit = JitImage::load(&m, JitConfig::default()).expect("JIT load");

        let fill_fn: extern "C" fn(*mut u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w71_iter_mut_fill")).unwrap() as usize) };
        assert_eq!(fill_fn(std::ptr::null_mut(), 10), 0);
        for len in [0usize, 1, 2, 7, 64, 257] {
            let mut buf = vec![0u64; len];
            let got = fill_fn(buf.as_mut_ptr(), len as u64);
            let mut st = 1u64;
            let mut want = vec![0u64; len];
            for slot in &mut want {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                *slot = st;
            }
            assert_eq!(got, st, "iter_mut final state mismatch at len={len}");
            assert_eq!(buf, want, "iter_mut buffer mismatch at len={len}");
        }

        let sel_fn: extern "C" fn(u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w71_select_niche")).unwrap() as usize) };
        assert_eq!(sel_fn(5, 5), 2); // x == y -> b1=0, eq0=1 -> 2
        assert_eq!(sel_fn(5, 6), 1); // x != y -> b1=1, eq0=0 -> 1
        assert_eq!(sel_fn(0, 0), 2);
        assert_eq!(sel_fn(0, 1), 1);
    }

    fn b_hdr_idx(f: &SsaFn) -> usize {
        f.blocks
            .iter()
            .position(|b| matches!(b.term, Terminator::BrICmp { op: ICmpOp::Ne, .. }))
            .expect("expected collapsed BrICmp(Ne, cur, end) header")
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn wave72_atomic_cas_result_u8_collapses_to_zero_shift_or_uxth_live_jit() {
        use crate::ir::AtomicOrd;
        use concorde_codegen::{
            ir::{Caps, ModuleBuf},
            jit::{JitConfig, JitImage},
            patch::sym_hash,
        };
        use concorde_gpu::MetalContext;

        // 1. `_w72_cas_trunc(ptr: *mut u8) -> u64`:
        // Exact `AtomicU8::compare_exchange(0, 1)` returning packed `Result<u8, u8>` widened to `I64` and tested via `Trunc(I8)`.
        let mut f_trunc = SsaFn::new(0, "_w72_cas_trunc".into());
        let ok_trunc;
        {
            let b_entry = f_trunc.new_block();
            let b_ok = f_trunc.new_block();
            let b_err = f_trunc.new_block();
            let ptr = f_trunc.new_val(Ty::Ptr);
            let exp = f_trunc.new_val(Ty::I8);
            let des = f_trunc.new_val(Ty::I8);
            let old = f_trunc.new_val(Ty::I8);
            let ok = f_trunc.new_val(Ty::I8);
            ok_trunc = ok;
            let c0_8 = f_trunc.new_val(Ty::I8);
            let c1_8 = f_trunc.new_val(Ty::I8);
            let tag = f_trunc.new_val(Ty::I8);
            let tag16 = f_trunc.new_val(Ty::I16);
            let old16 = f_trunc.new_val(Ty::I16);
            let old_sh = f_trunc.new_val(Ty::I16);
            let packed16 = f_trunc.new_val(Ty::I16);
            let packed64 = f_trunc.new_val(Ty::I64);
            let tag_out = f_trunc.new_val(Ty::I8);
            let r_ok = f_trunc.new_val(Ty::I64);
            let r_err = f_trunc.new_val(Ty::I64);

            f_trunc.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)];
            f_trunc.blocks[b_entry.index()].insts = vec![
                Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: exp, ty: Ty::I8, val: 0 },
                Inst::Const { dst: des, ty: Ty::I8, val: 1 },
                Inst::AtomicCas {
                    dst_old: old,
                    dst_ok: ok,
                    ty: Ty::I8,
                    ord: AtomicOrd::Acquire,
                    ptr,
                    expected: exp,
                    desired: des,
                },
                Inst::Const { dst: c0_8, ty: Ty::I8, val: 0 },
                Inst::Const { dst: c1_8, ty: Ty::I8, val: 1 },
                Inst::Select { dst: tag, ty: Ty::I8, cond: ok, tval: c0_8, fval: c1_8 },
                Inst::ZExt { dst: tag16, dst_ty: Ty::I16, src_ty: Ty::I8, src: tag },
                Inst::ZExt { dst: old16, dst_ty: Ty::I16, src_ty: Ty::I8, src: old },
                Inst::IntBinImm { dst: old_sh, ty: Ty::I16, op: IntBinOp::Shl, lhs: old16, imm: 8 },
                Inst::IntBin { dst: packed16, ty: Ty::I16, op: IntBinOp::Or, lhs: tag16, rhs: old_sh },
                Inst::ZExt { dst: packed64, dst_ty: Ty::I64, src_ty: Ty::I16, src: packed16 },
                Inst::Trunc { dst: tag_out, dst_ty: Ty::I8, src_ty: Ty::I64, src: packed64 },
            ];
            f_trunc.blocks[b_entry.index()].term = Terminator::BrICmpImm {
                ty: Ty::I8,
                op: ICmpOp::Eq,
                lhs: tag_out,
                imm: 0,
                then_bb: b_ok,
                else_bb: b_err,
            };
            f_trunc.blocks[b_ok.index()].insts = vec![Inst::Const { dst: r_ok, ty: Ty::I64, val: 1 }];
            f_trunc.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_ok)]);
            f_trunc.blocks[b_err.index()].insts = vec![Inst::Const { dst: r_err, ty: Ty::I64, val: 0 }];
            f_trunc.blocks[b_err.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_err)]);
        }

        // 2. `_w72_cas_andmask(ptr: *mut u8) -> u64`:
        // Same packed `Result<u8, u8>` widened to `I64`, tag checked via `AndImm(0xFF) != 0` AND err payload
        // extracted via `Trunc(I8, LShr(packed64, 8))` -> returns `1` on Ok, `100 + old` on Err!
        let mut f_and = SsaFn::new(1, "_w72_cas_andmask".into());
        let ok_and;
        {
            let b_entry = f_and.new_block();
            let b_ok = f_and.new_block();
            let b_err = f_and.new_block();
            let ptr = f_and.new_val(Ty::Ptr);
            let exp = f_and.new_val(Ty::I8);
            let des = f_and.new_val(Ty::I8);
            let old = f_and.new_val(Ty::I8);
            let ok = f_and.new_val(Ty::I8);
            ok_and = ok;
            let c0_8 = f_and.new_val(Ty::I8);
            let c1_8 = f_and.new_val(Ty::I8);
            let tag = f_and.new_val(Ty::I8);
            let tag16 = f_and.new_val(Ty::I16);
            let old16 = f_and.new_val(Ty::I16);
            let old_sh = f_and.new_val(Ty::I16);
            let packed16 = f_and.new_val(Ty::I16);
            let packed64 = f_and.new_val(Ty::I64);
            let tag_m = f_and.new_val(Ty::I64);
            let r_ok = f_and.new_val(Ty::I64);
            let old_hi = f_and.new_val(Ty::I64);
            let old_tr = f_and.new_val(Ty::I8);
            let old64 = f_and.new_val(Ty::I64);
            let r_err = f_and.new_val(Ty::I64);

            f_and.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)];
            f_and.blocks[b_entry.index()].insts = vec![
                Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: exp, ty: Ty::I8, val: 0 },
                Inst::Const { dst: des, ty: Ty::I8, val: 1 },
                Inst::AtomicCas {
                    dst_old: old,
                    dst_ok: ok,
                    ty: Ty::I8,
                    ord: AtomicOrd::Acquire,
                    ptr,
                    expected: exp,
                    desired: des,
                },
                Inst::Const { dst: c0_8, ty: Ty::I8, val: 0 },
                Inst::Const { dst: c1_8, ty: Ty::I8, val: 1 },
                Inst::Select { dst: tag, ty: Ty::I8, cond: ok, tval: c0_8, fval: c1_8 },
                Inst::ZExt { dst: tag16, dst_ty: Ty::I16, src_ty: Ty::I8, src: tag },
                Inst::ZExt { dst: old16, dst_ty: Ty::I16, src_ty: Ty::I8, src: old },
                Inst::IntBinImm { dst: old_sh, ty: Ty::I16, op: IntBinOp::Shl, lhs: old16, imm: 8 },
                Inst::IntBin { dst: packed16, ty: Ty::I16, op: IntBinOp::Or, lhs: old_sh, rhs: tag16 },
                Inst::ZExt { dst: packed64, dst_ty: Ty::I64, src_ty: Ty::I16, src: packed16 },
                Inst::IntBinImm { dst: tag_m, ty: Ty::I64, op: IntBinOp::And, lhs: packed64, imm: 0xFF },
            ];
            f_and.blocks[b_entry.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Ne,
                lhs: tag_m,
                imm: 0,
                then_bb: b_err,
                else_bb: b_ok,
            };
            f_and.blocks[b_ok.index()].insts = vec![Inst::Const { dst: r_ok, ty: Ty::I64, val: 1 }];
            f_and.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_ok)]);
            f_and.blocks[b_err.index()].insts = vec![
                Inst::IntBinImm { dst: old_hi, ty: Ty::I64, op: IntBinOp::LShr, lhs: packed64, imm: 8 },
                Inst::Trunc { dst: old_tr, dst_ty: Ty::I8, src_ty: Ty::I64, src: old_hi },
                Inst::ZExt { dst: old64, dst_ty: Ty::I64, src_ty: Ty::I8, src: old_tr },
                Inst::IntBinImm { dst: r_err, ty: Ty::I64, op: IntBinOp::Add, lhs: old64, imm: 100 },
            ];
            f_and.blocks[b_err.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_err)]);
        }

        assert!(run(&mut f_trunc, 3));
        f_trunc.verify().expect("valid SSA after AtomicCas trunc collapse");
        assert!(run(&mut f_and, 3));
        f_and.verify().expect("valid SSA after AtomicCas and-mask collapse");

        for (name, func, ok_v) in [("f_trunc", &f_trunc, ok_trunc), ("f_and", &f_and, ok_and)] {
            assert!(
                !func.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(
                    i,
                    Inst::Select { .. }
                        | Inst::IntBin { op: IntBinOp::Or, .. }
                        | Inst::IntBinImm { op: IntBinOp::Shl | IntBinOp::LShr | IntBinOp::And, .. }
                        | Inst::Trunc { .. }
                ))),
                "{name} must eliminate ALL Select/Or/Shl/LShr/And/Trunc insts! got: {:?}",
                func.blocks
            );
            assert!(
                matches!(
                    func.blocks[0].term,
                    Terminator::BrICmpImm { ty: Ty::I8, op: ICmpOp::Eq | ICmpOp::Ne, lhs, imm: 0, .. }
                    if lhs == ok_v
                ),
                "{name} entry terminator must collapse directly to BrICmpImm(Eq|Ne, ok, 0)! got: {:?}",
                func.blocks[0].term
            );
        }

        let nf_trunc = crate::emit_a64::compile_fn(&f_trunc).expect("compile _w72_cas_trunc");
        let nf_and = crate::emit_a64::compile_fn(&f_and).expect("compile _w72_cas_andmask");
        for (name, nf) in [("_w72_cas_trunc", &nf_trunc), ("_w72_cas_andmask", &nf_and)] {
            let csel_cnt = nf.words.iter().filter(|&&w| (w & 0x7FE0_0C00) == 0x1A80_0000).count();
            assert_eq!(csel_cnt, 0, "{name} must emit 0 CSEL instructions!");
        }

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 2, blocks: 2 }).unwrap();
        m.n_funcs = 2;
        m.names = vec!["_w72_cas_trunc".into(), "_w72_cas_andmask".into()];
        m.exports = vec![("_w72_cas_trunc".into(), 0), ("_w72_cas_andmask".into(), 1)];
        m.native_fns = vec![Some(nf_trunc), Some(nf_and)];
        let jit = JitImage::load(&m, JitConfig::default()).expect("JIT load");

        let fn_trunc: extern "C" fn(*mut u8) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w72_cas_trunc")).unwrap() as usize) };
        let fn_and: extern "C" fn(*mut u8) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w72_cas_andmask")).unwrap() as usize) };

        let mut lock1 = 0u8;
        assert_eq!(fn_trunc(&mut lock1), 1);
        assert_eq!(lock1, 1);
        assert_eq!(fn_trunc(&mut lock1), 0);
        assert_eq!(lock1, 1);

        let mut lock2 = 0u8;
        assert_eq!(fn_and(&mut lock2), 1);
        assert_eq!(lock2, 1);
        let mut lock3 = 7u8;
        assert_eq!(fn_and(&mut lock3), 107);
        assert_eq!(lock3, 7);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn wave72_bitmask_iter_next_option_web_collapses_in_probe_loop_live_jit() {
        use concorde_codegen::{
            ir::{Caps, ModuleBuf},
            jit::{JitConfig, JitImage},
            patch::sym_hash,
        };
        use concorde_gpu::MetalContext;

        // Exact `hashbrown::raw::BitMaskIter::next` probe loop:
        //   loop_hdr: `is_empty = (mask == 0)`, `bit_idx = ctz(mask) >> 3`, `cleared = mask & (mask - 1)`,
        //             `next_self_mask = Select(is_empty, mask, cleared)`,
        //             `opt_tag = Select(is_empty, 0, 1)`, `opt_val = Select(is_empty, 0, bit_idx)`,
        //             `BrICmpImm(Eq, opt_tag, 1, body_bb, not_found_bb)`
        //   body_bb (preds = [loop_hdr]): load `keys[opt_val]`, if `== target` -> `found_bb`, else -> `body_continue`
        //   body_continue (preds = [body_bb], strictly dominated by `body_bb`!): `Jump(loop_hdr)` with `next_self_mask`!
        let mut f = SsaFn::new(0, "_w72_bitmask_probe".into());
        let b_entry = f.new_block();
        let b_hdr = f.new_block();
        let b_body = f.new_block();
        let b_cont = f.new_block();
        let b_found = f.new_block();
        let b_miss = f.new_block();

        let keys = f.new_val(Ty::Ptr);
        let init_mask = f.new_val(Ty::I64);
        let target = f.new_val(Ty::I64);
        let c0_8 = f.new_val(Ty::I8);
        let c1_8 = f.new_val(Ty::I8);
        let c0_64 = f.new_val(Ty::I64);
        let c_miss = f.new_val(Ty::I64);

        let mask = f.new_val(Ty::I64);
        let is_empty = f.new_val(Ty::I8);
        let rbit = f.new_val(Ty::I64);
        let tz = f.new_val(Ty::I64);
        let bit_idx = f.new_val(Ty::I64);
        let m_sub1 = f.new_val(Ty::I64);
        let cleared = f.new_val(Ty::I64);
        let next_self_mask = f.new_val(Ty::I64);
        let opt_tag = f.new_val(Ty::I8);
        let opt_val = f.new_val(Ty::I64);

        let key_ptr = f.new_val(Ty::Ptr);
        let key_val = f.new_val(Ty::I64);

        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, keys),
            (AbiReg::Gpr(1), Ty::I64, init_mask),
            (AbiReg::Gpr(2), Ty::I64, target),
        ];
        f.blocks[b_entry.index()].insts = vec![
            Inst::Param { dst: keys, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: init_mask, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: target, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: c0_8, ty: Ty::I8, val: 0 },
            Inst::Const { dst: c1_8, ty: Ty::I8, val: 1 },
            Inst::Const { dst: c0_64, ty: Ty::I64, val: 0 },
            Inst::Const { dst: c_miss, ty: Ty::I64, val: u64::MAX },
        ];
        f.blocks[b_entry.index()].term = Terminator::Jump(b_hdr);

        f.blocks[b_hdr.index()].phis = vec![Phi {
            dst: mask,
            ty: Ty::I64,
            args: vec![(b_entry, init_mask), (b_cont, next_self_mask)],
        }];
        f.blocks[b_hdr.index()].insts = vec![
            Inst::ICmpImm { dst: is_empty, ty: Ty::I64, op: ICmpOp::Eq, lhs: mask, imm: 0 },
            Inst::IntUn { dst: rbit, ty: Ty::I64, op: IntUnOp::Rbit, src: mask },
            Inst::IntUn { dst: tz, ty: Ty::I64, op: IntUnOp::Clz, src: rbit },
            Inst::IntBinImm { dst: bit_idx, ty: Ty::I64, op: IntBinOp::LShr, lhs: tz, imm: 3 },
            Inst::IntBinImm { dst: m_sub1, ty: Ty::I64, op: IntBinOp::Sub, lhs: mask, imm: 1 },
            Inst::IntBin { dst: cleared, ty: Ty::I64, op: IntBinOp::And, lhs: mask, rhs: m_sub1 },
            Inst::Select { dst: next_self_mask, ty: Ty::I64, cond: is_empty, tval: mask, fval: cleared },
            Inst::Select { dst: opt_tag, ty: Ty::I8, cond: is_empty, tval: c0_8, fval: c1_8 },
            Inst::Select { dst: opt_val, ty: Ty::I64, cond: is_empty, tval: c0_64, fval: bit_idx },
        ];
        f.blocks[b_hdr.index()].term = Terminator::BrICmpImm {
            ty: Ty::I8,
            op: ICmpOp::Eq,
            lhs: opt_tag,
            imm: 1,
            then_bb: b_body,
            else_bb: b_miss,
        };

        f.blocks[b_body.index()].insts = vec![
            Inst::PtrIdx { dst: key_ptr, base: keys, idx: opt_val, scale: 3 },
            Inst::Load { dst: key_val, ty: Ty::I64, ptr: key_ptr, off: 0 },
        ];
        f.blocks[b_body.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: key_val,
            rhs: target,
            then_bb: b_found,
            else_bb: b_cont,
        };

        f.blocks[b_cont.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_found.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, opt_val)]);
        f.blocks[b_miss.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c_miss)]);

        assert!(run(&mut f, 3));
        f.verify().expect("valid SSA after BitMaskIter::next collapse");

        assert!(
            !f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::Select { .. }))),
            "BitMaskIter::next must eliminate ALL Select instructions! got: {:?}",
            f.blocks
        );
        assert!(
            matches!(
                f.blocks[b_hdr.index()].term,
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs, imm: 0, then_bb, else_bb }
                if lhs == mask && then_bb == b_body && else_bb == b_miss
            ),
            "BitMaskIter::next header branch must collapse directly to `mask != 0`! got: {:?}",
            f.blocks[b_hdr.index()].term
        );
        assert!(
            f.blocks[b_hdr.index()].phis[0].args.iter().any(|&(p, v)| p == b_cont && v == cleared),
            "dominated-child backedge Phi must receive `cleared` directly (not Select)! got: {:?}",
            f.blocks[b_hdr.index()].phis
        );
        assert!(
            f.blocks[b_hdr.index()].insts.len() <= 5,
            "BitMaskIter::next header must have <= 5 ALU insts (rbit, clz, lsr, sub, and)! got: {:?}",
            f.blocks[b_hdr.index()].insts
        );

        let nf = crate::emit_a64::compile_fn(&f).expect("compile _w72_bitmask_probe");
        let csel_cnt = nf.words.iter().filter(|&&w| (w & 0x7FE0_0C00) == 0x1A80_0000).count();
        assert_eq!(csel_cnt, 0, "_w72_bitmask_probe must emit 0 CSEL instructions!");

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 1, blocks: 1 }).unwrap();
        m.n_funcs = 1;
        m.names = vec!["_w72_bitmask_probe".into()];
        m.exports = vec![("_w72_bitmask_probe".into(), 0)];
        m.native_fns = vec![Some(nf)];
        let jit = JitImage::load(&m, JitConfig::default()).expect("JIT load");

        let probe_fn: extern "C" fn(*const u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w72_bitmask_probe")).unwrap() as usize) };

        let table: [u64; 8] = [10, 20, 30, 40, 50, 60, 70, 80];
        // BitMask8x8 layout: bit (8*i + 7) indicates candidate bucket `i`.
        let bit_for = |i: u32| -> u64 { 0x80u64 << (i * 8) };
        assert_eq!(probe_fn(table.as_ptr(), 0, 10), u64::MAX);
        assert_eq!(probe_fn(table.as_ptr(), bit_for(3), 40), 3);
        assert_eq!(probe_fn(table.as_ptr(), bit_for(3), 99), u64::MAX);
        let multi = bit_for(1) | bit_for(4) | bit_for(7);
        assert_eq!(probe_fn(table.as_ptr(), multi, 20), 1);
        assert_eq!(probe_fn(table.as_ptr(), multi, 50), 4);
        assert_eq!(probe_fn(table.as_ptr(), multi, 80), 7);
        assert_eq!(probe_fn(table.as_ptr(), multi, 30), u64::MAX);
    }

    #[test]
    fn wave74_msub7_strength_reduce_late_xor_reassoc_and_add_sub_cancel() {
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        // 1. `fxhash_step(state, i) = (state.rotate_left(5) ^ (((state ^ i) / 13) + ((state ^ i) % 7))) ^ ((state ^ i) * K)`
        //    plus `((state + i) - i)` algebraic cancel check!
        let k_mul: u64 = 0x517c_c1b7_2722_0a95;
        let mut f = SsaFn::new(0, "_w74_fxhash_step".into());
        let b0 = f.new_block();
        let state = f.new_val(Ty::I64);
        let idx = f.new_val(Ty::I64);
        let cancel_add = f.new_val(Ty::I64);
        let cancel_sub = f.new_val(Ty::I64);
        let x = f.new_val(Ty::I64);
        let q = f.new_val(Ty::I64);
        let r = f.new_val(Ty::I64);
        let qr = f.new_val(Ty::I64);
        let rot = f.new_val(Ty::I64);
        let ck = f.new_val(Ty::I64);
        let mul = f.new_val(Ty::I64);
        let t1 = f.new_val(Ty::I64);
        let res = f.new_val(Ty::I64);

        f.params = vec![(AbiReg::Gpr(0), Ty::I64, state), (AbiReg::Gpr(1), Ty::I64, idx)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: state, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntBin { dst: cancel_add, ty: Ty::I64, op: IntBinOp::Add, lhs: state, rhs: idx },
            Inst::IntBin { dst: cancel_sub, ty: Ty::I64, op: IntBinOp::Sub, lhs: cancel_add, rhs: idx },
            Inst::IntBin { dst: x, ty: Ty::I64, op: IntBinOp::Xor, lhs: cancel_sub, rhs: idx },
            Inst::IntBinImm { dst: q, ty: Ty::I64, op: IntBinOp::UDiv, lhs: x, imm: 13 },
            Inst::IntBinImm { dst: r, ty: Ty::I64, op: IntBinOp::URem, lhs: x, imm: 7 },
            Inst::IntBin { dst: qr, ty: Ty::I64, op: IntBinOp::Add, lhs: q, rhs: r },
            Inst::IntBinImm { dst: rot, ty: Ty::I64, op: IntBinOp::Ror, lhs: cancel_sub, imm: 59 },
            Inst::Const { dst: ck, ty: Ty::I64, val: k_mul },
            Inst::IntBin { dst: mul, ty: Ty::I64, op: IntBinOp::Mul, lhs: x, rhs: ck },
            Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Xor, lhs: rot, rhs: qr },
            Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Xor, lhs: t1, rhs: mul },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);

        assert!(run(&mut f, 3));
        f.verify().expect("valid SSA after Wave 74 MSub7 + reassociate + cancel");

        // `x % 7` must NOT emit `MAdd` (`msub`) — it must strength-reduce to `Sub(q, Shl(q, 3))` + `Add(x, neg)`!
        assert!(
            !f.blocks[0].insts.iter().any(|i| matches!(i, Inst::MAdd { .. })),
            "x % 7 must strength-reduce away MAdd/msub: {:?}",
            f.blocks[0].insts
        );
        // Reassociation must combine `rot ^ mul` FIRST so the final `res` XOR combines `(rot ^ mul) ^ qr`!
        let final_xor = f.blocks[0]
            .insts
            .iter()
            .find(|i| matches!(i, Inst::IntBin { dst, op: IntBinOp::Xor, .. } if *dst == res))
            .expect("final res xor");
        assert!(
            matches!(*final_xor, Inst::IntBin { lhs, rhs, .. } if lhs == qr || rhs == qr),
            "late `qr` must be pushed to the outer XOR after `(rot ^ mul)`: {final_xor:?}"
        );

        let nf = crate::emit_a64::compile_fn(&f).expect("compile _w74_fxhash_step");
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 1, blocks: 1 }).unwrap();
        m.n_funcs = 1;
        m.names = vec!["_w74_fxhash_step".into()];
        m.exports = vec![("_w74_fxhash_step".into(), 0)];
        m.native_fns = vec![Some(nf)];
        let jit = JitImage::load(&m, JitConfig::default()).expect("JIT load");
        let step: extern "C" fn(u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w74_fxhash_step")).unwrap() as usize) };
        for (s, i) in [(0u64, 0u64), (1, 7), (42, 13), (0xdead_beef_cafe_babe, 1234567), (u64::MAX, 999_999)] {
            let x = s ^ i;
            let want = s.rotate_left(5) ^ ((x / 13).wrapping_add(x % 7)) ^ x.wrapping_mul(k_mul);
            assert_eq!(step(s, i), want, "mismatch for s={s:#x} i={i}");
        }
    }
}
