//! Dominator-tree GVN/CSE, aggressive InstCombine, Granlund-Montgomery constant div/mod,
//! branchless diamond if-conversion (`Select`), and Dead Code Elimination (DCE).

use crate::attrs::FnAttrs;
use crate::ir::{
    AbiReg, BlockId, CallTarget, DomTree, FCmpOp, FltBinOp, FltUnOp, GlobalKind, ICmpOp, Inst, IntBinOp, IntUnOp,
    OvfOp, SlotId, SsaFn, Terminator, Ty, Val, VecBinOp, VecElem, VecUnOp,
};
use crate::sccp::{apply_val_replacements, fold_fcmp, fold_flt_bin, fold_flt_un, fold_icmp, fold_int_bin, fold_int_un};
use concorde_cpu::{FxMap, FxSet};

const MAX_GVN_INSTS: usize = 131_072;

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
        Inst::IntBinImm { ty, op, lhs, imm, .. } if !op.may_trap_by(ty, imm) => {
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
            let (op, a, b) = if rhs < lhs { (op.swap(), rhs, lhs) } else { (op, lhs, rhs) };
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
    crate::check::pass(f, "gvn", |f| run_with_attrs_pass(f, opt_mode, attrs))
}

fn run_with_attrs_pass(f: &mut SsaFn, opt_mode: u8, attrs: Option<&[FnAttrs]>) -> bool {
    if f.blocks.is_empty() {
        return false;
    }
    if f.inst_count() > MAX_GVN_INSTS {
        // Always run linear O(N) instcombine + DCE even on huge functions so SROA bit-reassembly and dead ops vanish!
        let (dom, preds) = DomTree::compute_with_preds(f);
        let (mut ch, _) = instcombine(f, opt_mode, &dom, &preds);
        ch |= dce(f);
        return ch;
    }
    let mut changed = false;
    let (mut dom, mut preds) = DomTree::compute_with_preds(f);
    if opt_mode >= 2 {
        // Run range/branch-fact BCE BEFORE `instcombine` lowers `URem(x, K)` into Granlund-Montgomery magic-mul!
        let (db0_inst, db0_cfg) = elim_dominated_branches(f, &dom, &preds);
        if db0_inst || db0_cfg {
            changed = true;
            if db0_cfg {
                crate::sccp::simplify_cfg(f);
                (dom, preds) = DomTree::compute_with_preds(f);
            }
        }
    }
    let (ic1, cfg1) = instcombine(f, opt_mode, &dom, &preds);
    changed |= ic1;
    if cfg1 {
        (dom, preds) = DomTree::compute_with_preds(f);
    }
    if opt_mode >= 2 {
        if ic1 || cfg1 {
            let (db_inst, db_cfg) = elim_dominated_branches(f, &dom, &preds);
            if db_inst || db_cfg {
                changed = true;
                if db_cfg {
                    crate::sccp::simplify_cfg(f);
                    (dom, preds) = DomTree::compute_with_preds(f);
                }
            }
        }
        if simplify_branch_implied(f, &dom, &preds) {
            changed = true;
            let (ic2, cfg2) = instcombine(f, opt_mode, &dom, &preds);
            changed |= ic2;
            if cfg2 {
                (dom, preds) = DomTree::compute_with_preds(f);
            }
        }
    }
    let gvn_changed = dom_gvn(f, attrs, &dom, &preds);
    changed |= gvn_changed;
    if opt_mode >= 2 {
        if gvn_changed {
            // Re-run dominated branch/bounds-check CSE after GVN unifies identical index/len computations!
            let (db_inst, db_cfg) = elim_dominated_branches(f, &dom, &preds);
            if db_inst || db_cfg {
                changed = true;
                if db_cfg {
                    crate::sccp::simplify_cfg(f);
                    (dom, preds) = DomTree::compute_with_preds(f);
                }
            }
        }
        let mut cfg_dirty = false;
        if fold_switch_chains_with_preds(f, &preds) {
            changed = true;
            cfg_dirty = true;
        }
        if fold_const_switches(f) {
            crate::sccp::simplify_cfg(f);
            (dom, preds) = DomTree::compute_with_preds(f);
            let (ic_sw, cfg_sw) = instcombine(f, opt_mode, &dom, &preds);
            changed = true;
            if cfg_sw || ic_sw {
                if cfg_sw {
                    crate::sccp::simplify_cfg(f);
                }
                (dom, preds) = DomTree::compute_with_preds(f);
            }
            cfg_dirty = false;
        }
        let ic_changed = if_convert_diamonds(f);
        if ic_changed {
            changed = true;
            (dom, preds) = DomTree::compute_with_preds(f);
            let (ic3, cfg3) = instcombine(f, opt_mode, &dom, &preds);
            changed |= ic3;
            if cfg3 {
                (dom, preds) = DomTree::compute_with_preds(f);
            }
            cfg_dirty = false;
        }
        if gvn_changed || ic_changed {
            if cfg_dirty {
                (dom, preds) = DomTree::compute_with_preds(f);
            }
            if simplify_branch_implied(f, &dom, &preds) {
                changed = true;
                let (ic4, _) = instcombine(f, opt_mode, &dom, &preds);
                changed |= ic4;
            }
        }
        if reassociate_late_operand(f) {
            changed = true;
        }
        if thread_const_phi_jumps(f) {
            crate::sccp::simplify_cfg(f);
            changed = true;
        }
    }
    changed |= dce(f);
    if opt_mode >= 2 && sink_cold_only_pure_defs(f) {
        changed = true;
    }
    changed
}

/// Threads constant-discriminant / constant-condition Phi branches & `Switch`es through merge blocks
/// (`P -> M -> target`), eliminating redundant enum / `Option` / `Result` / `ControlFlow` tag checks
/// (`movz x0, #0; cbnz x0, ...`) across both single-Phi and multi-Phi (`tag` + `payload`) merges!
fn thread_const_phi_jumps(f: &mut SsaFn) -> bool {
    crate::check::pass(f, "gvn.thread_jumps", thread_const_phi_jumps_pass)
}

fn thread_const_phi_jumps_pass(f: &mut SsaFn) -> bool {
    let nb = f.blocks.len();
    if nb <= 2 {
        return false;
    }
    // Zero-allocation fast pre-check: bail immediately if no block is a candidate jump-threading merge.
    let has_cand = (1..nb).any(|bi| {
        let b = &f.blocks[bi];
        !b.phis.is_empty()
            && b.phis.len() <= 4
            && b.insts.len() <= 2
            && matches!(
                b.term,
                Terminator::BrIf { .. } | Terminator::BrICmpImm { .. } | Terminator::Switch { .. }
            )
    });
    if !has_cand {
        return false;
    }

    let nv = f.val_ty.len();
    let mut const_val: Vec<Option<(Ty, u64)>> = vec![None; nv];
    let mut is_lpad = vec![false; nb];
    let mut def_blk = vec![u32::MAX; nv];
    let mut pred_block_cnt = vec![0u32; nb];
    for (bi, b) in f.blocks.iter().enumerate() {
        let bu = bi as u32;
        for phi in &b.phis {
            def_blk[phi.dst.index()] = bu;
        }
        for inst in &b.insts {
            inst.for_each_def(|d| def_blk[d.index()] = bu);
            match *inst {
                Inst::Const { dst, ty, val } => {
                    const_val[dst.index()] = Some((ty, val & ty.mask_u64()));
                }
                Inst::Copy { dst, src, .. } => {
                    if const_val[dst.index()].is_none() {
                        const_val[dst.index()] = const_val[src.index()];
                    }
                }
                Inst::Call(ref ci) => {
                    if let Some(lp) = ci.lpad
                        && lp.index() < nb
                    {
                        is_lpad[lp.index()] = true;
                    }
                }
                _ => {}
            }
        }
        let mut uniq_succs: [u32; 8] = [u32::MAX; 8];
        let mut n_uniq = 0usize;
        let mut extra_succs: Vec<u32> = Vec::new();
        b.for_each_succ(|s| {
            let si = s.0;
            if (si as usize) >= nb {
                return;
            }
            if uniq_succs[..n_uniq].contains(&si) || extra_succs.contains(&si) {
                return;
            }
            if n_uniq < 8 {
                uniq_succs[n_uniq] = si;
                n_uniq += 1;
            } else {
                extra_succs.push(si);
            }
            pred_block_cnt[si as usize] = pred_block_cnt[si as usize].saturating_add(1);
        });
    }

    // Track outside uses of values defined in each block:
    // - `0`: never used outside `def_blk[v]`
    // - `t + 1`: ONLY used as an incoming `(BlockId(def_blk[v]), v)` Phi arg in block `t`
    // - `u32::MAX`: used in an inst/term outside `def_blk[v]` or in multiple/non-direct Phi edges, also in a Phi of
    //   `def_blk[v]` itself when another block brings `v` back (a loop)
    let mut use_outside = vec![0u32; nv];
    for (bi, b) in f.blocks.iter().enumerate() {
        let bu = bi as u32;
        for phi in &b.phis {
            for &(p, v) in &phi.args {
                let db = def_blk[v.index()];
                if db == bu && p.0 != bu {
                    // Around a loop, from the end of `p` into the next round of the block that defines `v`.
                    use_outside[v.index()] = u32::MAX;
                } else if db != u32::MAX && db != bu {
                    let cur = use_outside[v.index()];
                    if p.0 == db && (cur == 0 || cur == bu + 1) {
                        use_outside[v.index()] = bu + 1;
                    } else {
                        use_outside[v.index()] = u32::MAX;
                    }
                }
            }
        }
        for inst in &b.insts {
            inst.for_each_use(|v| {
                let db = def_blk[v.index()];
                if db != u32::MAX && db != bu {
                    use_outside[v.index()] = u32::MAX;
                }
            });
        }
        b.term.for_each_use(|v| {
            let db = def_blk[v.index()];
            if db != u32::MAX && db != bu {
                use_outside[v.index()] = u32::MAX;
            }
        });
    }

    let block_has_succ = |blk: &crate::ir::Block, target: BlockId| -> bool {
        let mut found = false;
        blk.for_each_succ(|s| {
            if s == target {
                found = true;
            }
        });
        found
    };

    let mut changed = false;
    for mi in 1..nb {
        if is_lpad[mi] || f.blocks[mi].phis.is_empty() || f.blocks[mi].phis.len() > 4 || f.blocks[mi].insts.len() > 2 {
            continue;
        }
        if !matches!(
            f.blocks[mi].term,
            Terminator::BrIf { .. } | Terminator::BrICmpImm { .. } | Terminator::Switch { .. }
        ) {
            continue;
        }
        // Require every local instruction in `M` to be pure, unary/imm-alu/imm-cmp, and unused outside `M`.
        let mut local_insts_ok = true;
        for inst in &f.blocks[mi].insts {
            let dst = match *inst {
                Inst::Copy { dst, .. }
                | Inst::Trunc { dst, .. }
                | Inst::ZExt { dst, .. }
                | Inst::SExt { dst, .. }
                | Inst::ICmpImm { dst, .. } => dst,
                Inst::IntBinImm {
                    dst,
                    op:
                        IntBinOp::Add
                        | IntBinOp::Sub
                        | IntBinOp::Mul
                        | IntBinOp::And
                        | IntBinOp::Or
                        | IntBinOp::Xor
                        | IntBinOp::Shl
                        | IntBinOp::LShr
                        | IntBinOp::AShr,
                    ..
                } => dst,
                Inst::Bitcast { dst, dst_ty, src }
                    if dst_ty.is_scalar_gpr()
                        && f.val_ty.get(src.index()).is_some_and(|t| t.bytes() == dst_ty.bytes()) =>
                {
                    dst
                }
                _ => {
                    local_insts_ok = false;
                    break;
                }
            };
            if use_outside[dst.index()] != 0 {
                local_insts_ok = false;
                break;
            }
        }
        if !local_insts_ok {
            continue;
        }

        let m_bb = BlockId(mi as u32);
        // Find which Phi in `M` (if any) uniquely drives `M`'s branch/switch (via 0..=2 local pure insts).
        let term_root_val = match f.blocks[mi].term {
            Terminator::BrIf { cond, .. } => cond,
            Terminator::BrICmpImm { lhs, .. } => lhs,
            Terminator::Switch { val, .. } => val,
            _ => continue,
        };
        let mut root = term_root_val;
        for inst in f.blocks[mi].insts.iter().rev() {
            match *inst {
                Inst::Copy { dst, src, .. }
                | Inst::Bitcast { dst, src, .. }
                | Inst::Trunc { dst, src, .. }
                | Inst::ZExt { dst, src, .. }
                | Inst::SExt { dst, src, .. }
                | Inst::ICmpImm { dst, lhs: src, .. }
                | Inst::IntBinImm { dst, lhs: src, .. }
                    if dst == root =>
                {
                    root = src;
                }
                _ => {}
            }
        }
        let Some(cond_phi_idx) = f.blocks[mi].phis.iter().position(|p| p.dst == root) else {
            continue;
        };
        let cond_phi = f.blocks[mi].phis[cond_phi_idx].dst;
        let cond_phi_ty = f.blocks[mi].phis[cond_phi_idx].ty;

        let eval_target = |cv: u64, insts: &[Inst], term: &Terminator| -> Option<BlockId> {
            let mut vals: [(Val, Ty, u64); 3] = [(cond_phi, cond_phi_ty, cv & cond_phi_ty.mask_u64()); 3];
            let mut nvals = 1usize;
            let lookup = |v: Val, vals: &[(Val, Ty, u64); 3], nvals: usize| -> Option<(Ty, u64)> {
                for &(k, ty, val) in &vals[..nvals] {
                    if k == v {
                        return Some((ty, val));
                    }
                }
                const_val[v.index()]
            };
            for inst in insts {
                let (dst, dty, dval) = match *inst {
                    Inst::Copy { dst, ty, src } => {
                        let (_, sv) = lookup(src, &vals, nvals)?;
                        (dst, ty, sv & ty.mask_u64())
                    }
                    Inst::Bitcast { dst, dst_ty, src } => {
                        let (_, sv) = lookup(src, &vals, nvals)?;
                        (dst, dst_ty, sv & dst_ty.mask_u64())
                    }
                    Inst::Trunc { dst, dst_ty, src, .. } => {
                        let (_, sv) = lookup(src, &vals, nvals)?;
                        (dst, dst_ty, sv & dst_ty.mask_u64())
                    }
                    Inst::ZExt { dst, dst_ty, src_ty, src } => {
                        let (_, sv) = lookup(src, &vals, nvals)?;
                        (dst, dst_ty, sv & src_ty.mask_u64())
                    }
                    Inst::SExt { dst, dst_ty, src_ty, src } => {
                        let (_, sv) = lookup(src, &vals, nvals)?;
                        let bits = src_ty.bytes() * 8;
                        let s = if bits < 64 {
                            let sh = 64 - bits;
                            (((sv << sh) as i64) >> sh) as u64
                        } else {
                            sv
                        };
                        (dst, dst_ty, s & dst_ty.mask_u64())
                    }
                    Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                        let (_, sv) = lookup(lhs, &vals, nvals)?;
                        let r = crate::sccp::fold_icmp(ty, op, sv & ty.mask_u64(), imm & ty.mask_u64())?;
                        (dst, Ty::I8, r)
                    }
                    Inst::IntBinImm { dst, ty, op, lhs, imm } => {
                        let (_, sv) = lookup(lhs, &vals, nvals)?;
                        let r = crate::sccp::fold_int_bin(ty, op, sv & ty.mask_u64(), imm & ty.mask_u64())?;
                        (dst, ty, r & ty.mask_u64())
                    }
                    _ => return None,
                };
                if nvals < 3 {
                    vals[nvals] = (dst, dty, dval);
                    nvals += 1;
                } else {
                    return None;
                }
            }
            match *term {
                Terminator::BrIf { cond, then_bb, else_bb } => {
                    let (_, v) = lookup(cond, &vals, nvals)?;
                    Some(if v != 0 { then_bb } else { else_bb })
                }
                Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                    let (_, v) = lookup(lhs, &vals, nvals)?;
                    let take = crate::sccp::fold_icmp(ty, op, v & ty.mask_u64(), imm & ty.mask_u64())? != 0;
                    Some(if take { then_bb } else { else_bb })
                }
                Terminator::Switch { ty, val, default, ref cases } => {
                    let (_, v) = lookup(val, &vals, nvals)?;
                    let key = v & ty.mask_u64();
                    Some(cases.iter().find(|&&(k, _)| (k & ty.mask_u64()) == key).map_or(default, |&(_, t)| t))
                }
                _ => None,
            }
        };

        let m_insts = f.blocks[mi].insts.clone();
        let m_term = f.blocks[mi].term.clone();
        if eval_target(0, &m_insts, &m_term).is_none() {
            continue;
        }

        // Collect candidate `(p_bb, target, target_phi_new_args)` threads for `M`.
        let mut threaded_preds: Vec<(BlockId, BlockId, Vec<Val>)> = Vec::new();
        let mut seen_p: Vec<BlockId> = Vec::new();
        for &(p_bb, in_v) in &f.blocks[mi].phis[cond_phi_idx].args {
            if p_bb == m_bb || seen_p.contains(&p_bb) {
                continue;
            }
            let Some((_, cv)) = const_val[in_v.index()] else {
                continue;
            };
            let Some(target) = eval_target(cv, &m_insts, &m_term) else {
                continue;
            };
            if target == m_bb || target == BlockId::ENTRY || is_lpad[target.index()] {
                continue;
            }
            let p_term = &f.blocks[p_bb.index()].term;
            if !matches!(
                p_term,
                Terminator::Jump(_)
                    | Terminator::BrIf { .. }
                    | Terminator::BrICmp { .. }
                    | Terminator::BrICmpImm { .. }
                    | Terminator::Switch { .. }
            ) {
                continue;
            }

            // Dominance check for EVERY Phi `q` defined in `M` (including `cond_phi`, enabling niche-encoded
            // `Option<&T>` / `Option<NonNull<T>>` `None -> Ret/Trap` threading even when `Some` uses `cond_phi`!):
            // Threading `p_bb -> target` bypasses `M`, so `q` may be used outside `M` ONLY if:
            //   (a) `q` is unused outside `M` (`use_outside[q] == 0`), OR
            //   (b) `q` is ONLY used as an incoming `(m_bb, q)` Phi arg in `target` (`use_outside[q] == target + 1`), OR
            //   (c) `target` is a terminal exit block (zero successors: `Ret`/`TailCall`/`Trap`/`Unreachable`)
            //       and neither `target.insts`, `target.term`, nor non-`m_bb` `target.phis` edges use `q`!
            let target_is_terminal = matches!(
                f.blocks[target.index()].term,
                Terminator::Ret(_) | Terminator::TailCall { .. } | Terminator::Trap | Terminator::Unreachable
            );
            let mut dom_ok = true;
            for qphi in &f.blocks[mi].phis {
                let uo = use_outside[qphi.dst.index()];
                if uo == 0 || uo == target.0 + 1 {
                    continue;
                }
                if target_is_terminal {
                    let mut used_in_target_body = f.blocks[target.index()]
                        .phis
                        .iter()
                        .any(|tp| tp.args.iter().any(|&(pb, v)| pb != m_bb && v == qphi.dst));
                    for inst in &f.blocks[target.index()].insts {
                        inst.for_each_use(|v| {
                            if v == qphi.dst {
                                used_in_target_body = true;
                            }
                        });
                    }
                    f.blocks[target.index()].term.for_each_use(|v| {
                        if v == qphi.dst {
                            used_in_target_body = true;
                        }
                    });
                    if !used_in_target_body {
                        continue;
                    }
                }
                dom_ok = false;
                break;
            }
            if !dom_ok {
                continue;
            }

            // If `target` has Phis, verify `p_bb` has no existing edge to `target` (no duplicate/conflicting pred)
            // and compute the exact incoming value for each Phi in `target` from `p_bb`.
            let mut new_phi_vals: Vec<Val> = Vec::new();
            let tphis = &f.blocks[target.index()].phis;
            if !tphis.is_empty() {
                if block_has_succ(&f.blocks[p_bb.index()], target)
                    || tphis.iter().any(|tp| tp.args.iter().any(|&(pb, _)| pb == p_bb))
                {
                    continue;
                }
                let mut phis_ok = true;
                new_phi_vals.reserve(tphis.len());
                for tp in tphis {
                    let Some(&(_, mv)) = tp.args.iter().find(|&&(pb, _)| pb == m_bb) else {
                        phis_ok = false;
                        break;
                    };
                    if let Some(mphi) = f.blocks[mi].phis.iter().find(|mp| mp.dst == mv) {
                        let Some(&(_, pv)) = mphi.args.iter().find(|&&(pb, _)| pb == p_bb) else {
                            phis_ok = false;
                            break;
                        };
                        new_phi_vals.push(pv);
                    } else if def_blk[mv.index()] == mi as u32 {
                        phis_ok = false;
                        break;
                    } else {
                        new_phi_vals.push(mv);
                    }
                }
                if !phis_ok {
                    continue;
                }
            }

            seen_p.push(p_bb);
            threaded_preds.push((p_bb, target, new_phi_vals));
        }

        if threaded_preds.is_empty() {
            continue;
        }
        for (p_bb, target, new_phi_vals) in threaded_preds {
            let p_already_had_target = block_has_succ(&f.blocks[p_bb.index()], target);
            let mut hit = false;
            match &mut f.blocks[p_bb.index()].term {
                Terminator::Jump(t) if *t == m_bb => {
                    *t = target;
                    hit = true;
                }
                Terminator::BrIf { then_bb, else_bb, .. }
                | Terminator::BrICmp { then_bb, else_bb, .. }
                | Terminator::BrICmpImm { then_bb, else_bb, .. } => {
                    if *then_bb == m_bb {
                        *then_bb = target;
                        hit = true;
                    }
                    if *else_bb == m_bb {
                        *else_bb = target;
                        hit = true;
                    }
                }
                Terminator::Switch { default, cases, .. } => {
                    if *default == m_bb {
                        *default = target;
                        hit = true;
                    }
                    for (_, t) in cases.iter_mut() {
                        if *t == m_bb {
                            *t = target;
                            hit = true;
                        }
                    }
                }
                _ => {}
            }
            if hit {
                if !new_phi_vals.is_empty() {
                    for (tp, pv) in f.blocks[target.index()].phis.iter_mut().zip(new_phi_vals) {
                        tp.args.push((p_bb, pv));
                        use_outside[pv.index()] = u32::MAX;
                    }
                }
                for mphi in &mut f.blocks[mi].phis {
                    mphi.args.retain(|&(pb, _)| pb != p_bb);
                }
                pred_block_cnt[mi] = pred_block_cnt[mi].saturating_sub(1);
                if !p_already_had_target {
                    pred_block_cnt[target.index()] = pred_block_cnt[target.index()].saturating_add(1);
                }
                changed = true;
            }
        }
        // If every incoming predecessor of `M` was threaded, orphan `M` cleanly and detach `(m_bb, _)` from its
        // successors so downstream `Switch`/`Option` merges can cascade in the very same pass!
        if pred_block_cnt[mi] == 0 {
            let mut m_succs: Vec<BlockId> = Vec::new();
            f.blocks[mi].for_each_succ(|s| {
                if s.index() < nb && !m_succs.contains(&s) {
                    m_succs.push(s);
                }
            });
            for s in m_succs {
                for phi in &mut f.blocks[s.index()].phis {
                    phi.args.retain(|&(pb, _)| pb != m_bb);
                }
                pred_block_cnt[s.index()] = pred_block_cnt[s.index()].saturating_sub(1);
            }
            f.blocks[mi].phis.clear();
            f.blocks[mi].insts.clear();
            f.blocks[mi].term = Terminator::Unreachable;
        }
    }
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
    // (A product is no address: only the sum has type `Ptr`, and it is one if the instruction was, `Inst::address_step`.)
    let sum_ty = ty;
    let ty = if ty == Ty::Ptr { Ty::I64 } else { ty };
    if !matches!(ty, Ty::I32 | Ty::I64) || (sum_ty == Ty::Ptr && acc_opt.is_none_or(|a| a.1)) {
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
                    ty: sum_ty,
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
                    ty: sum_ty,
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
pub(crate) fn reassociate_late_operand(f: &mut SsaFn) -> bool {
    crate::check::pass(f, "gvn.reassociate", reassociate_late_operand_pass)
}

fn reassociate_late_operand_pass(f: &mut SsaFn) -> bool {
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
                        // (The sum of two parts of an address need not be in the object: `Inst::address_step`.)
                        let inner_ty = if ty == Ty::Ptr { Ty::I64 } else { ty };
                        f.val_ty[inner_v.index()] = inner_ty;
                        let new_inner = Inst::IntBin { dst: inner_v, ty: inner_ty, op, lhs: early1, rhs: early2 };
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
    Neg(Ty, Val),
    Clz(Ty, Val),
    Rbit(Ty, Val),
    ZExt(Ty, Val),
    SExt(Ty, Val),
    Trunc(Ty, Val),
    Bitcast(Val),
    PtrIdx(Val, Val, u8),
    ICmp(Ty, ICmpOp, Val, Val),
    ICmpImm(Ty, ICmpOp, Val, u64),
    FCmp,
    Bool01,
    Select(Val, Val, Val),
    VecExtract(VecElem, Val, u8),
    VecDup64,
}

impl DefInfo {
    /// The base of an [`Inst::address_step`].
    fn step_base(self) -> Option<Val> {
        let dst = Val(0);
        let inst = match self {
            DefInfo::BinImm(ty, op, lhs, imm) => Inst::IntBinImm { dst, ty, op, lhs, imm },
            DefInfo::Add(ty, lhs, rhs) => Inst::IntBin { dst, ty, op: IntBinOp::Add, lhs, rhs },
            DefInfo::PtrIdx(base, idx, scale) => Inst::PtrIdx { dst, base, idx, scale },
            _ => return None,
        };
        inst.address_step().map(|s| s.1)
    }
}

fn record_def(inst: &Inst, defs: &mut [DefInfo]) {
    match *inst {
        Inst::Const { dst, ty, val } => defs[dst.index()] = DefInfo::Const(val & ty.mask_u64()),
        // (The address of a weak import is null when the symbol is missing.)
        Inst::GlobalAddr { kind: GlobalKind::ExtDataGot(_), .. } => {}
        Inst::StackAddr { dst, .. } | Inst::GlobalAddr { dst, .. } | Inst::ParamAddr { dst, .. } => {
            defs[dst.index()] = DefInfo::NonZero;
        }
        Inst::IntBinImm { dst, ty, op, lhs, imm } => defs[dst.index()] = DefInfo::BinImm(ty, op, lhs, imm),
        Inst::IntBin { dst, ty, op: IntBinOp::Add, lhs, rhs } => defs[dst.index()] = DefInfo::Add(ty, lhs, rhs),
        Inst::IntBin { dst, ty, op: IntBinOp::Sub, lhs, rhs } => defs[dst.index()] = DefInfo::Sub(ty, lhs, rhs),
        Inst::IntBin { dst, ty, op: IntBinOp::And, lhs, rhs } => defs[dst.index()] = DefInfo::And(ty, lhs, rhs),
        Inst::IntBin { dst, ty, op: IntBinOp::Or, lhs, rhs } => defs[dst.index()] = DefInfo::Or(ty, lhs, rhs),
        Inst::IntBin { dst, ty, op: IntBinOp::Mul, lhs, rhs } => defs[dst.index()] = DefInfo::Mul(ty, lhs, rhs),
        Inst::IntUn { dst, ty, op: IntUnOp::Neg, src } => defs[dst.index()] = DefInfo::Neg(ty, src),
        Inst::IntUn { dst, ty, op: IntUnOp::Clz, src } => defs[dst.index()] = DefInfo::Clz(ty, src),
        Inst::IntUn { dst, ty, op: IntUnOp::Rbit, src } => defs[dst.index()] = DefInfo::Rbit(ty, src),
        Inst::ZExt { dst, src_ty, src, .. } => defs[dst.index()] = DefInfo::ZExt(src_ty, src),
        Inst::SExt { dst, src_ty, src, .. } => defs[dst.index()] = DefInfo::SExt(src_ty, src),
        Inst::Trunc { dst, dst_ty, src, .. } => defs[dst.index()] = DefInfo::Trunc(dst_ty, src),
        Inst::Bitcast { dst, src, .. } => defs[dst.index()] = DefInfo::Bitcast(src),
        Inst::PtrIdx { dst, base, idx, scale } => defs[dst.index()] = DefInfo::PtrIdx(base, idx, scale),
        Inst::ICmp { dst, ty, op, lhs, rhs } => defs[dst.index()] = DefInfo::ICmp(ty, op, lhs, rhs),
        Inst::ICmpImm { dst, ty, op, lhs, imm } => defs[dst.index()] = DefInfo::ICmpImm(ty, op, lhs, imm),
        Inst::FCmp { dst, .. } => defs[dst.index()] = DefInfo::FCmp,
        Inst::AtomicCas { dst_ok, .. } => defs[dst_ok.index()] = DefInfo::Bool01,
        Inst::IntOvf { dst_ovf, .. } => defs[dst_ovf.index()] = DefInfo::Bool01,
        Inst::Select { dst, cond, tval, fval, .. } => defs[dst.index()] = DefInfo::Select(cond, tval, fval),
        Inst::VecExtract { dst, elem, vec, lane, .. } => defs[dst.index()] = DefInfo::VecExtract(elem, vec, lane),
        Inst::VecSplat { dst, .. } => defs[dst.index()] = DefInfo::VecDup64,
        Inst::VecBin { dst, lhs, rhs, .. }
            if matches!(defs.get(lhs.index()), Some(DefInfo::VecDup64))
                && matches!(defs.get(rhs.index()), Some(DefInfo::VecDup64)) =>
        {
            defs[dst.index()] = DefInfo::VecDup64;
        }
        Inst::VecUn { dst, src, .. } if matches!(defs.get(src.index()), Some(DefInfo::VecDup64)) => {
            defs[dst.index()] = DefInfo::VecDup64;
        }
        Inst::VecBsl { dst, mask, tval, fval }
            if matches!(defs.get(mask.index()), Some(DefInfo::VecDup64))
                && matches!(defs.get(tval.index()), Some(DefInfo::VecDup64))
                && matches!(defs.get(fval.index()), Some(DefInfo::VecDup64)) =>
        {
            defs[dst.index()] = DefInfo::VecDup64;
        }
        _ => {}
    }
}

/// Recognizes an SSA expression computing `(base & mask)` for some scalar `base` of the exact same
/// integer type `dst_ty` (e.g. `ZExt(Trunc(LShr(base, s), sub_ty), dst_ty) << s`, `AndImm(base, m)`, or
/// nested `Or` of disjoint slices from the same `base` emitted by `sroa::decompose_mixed_width_slots`).
fn extract_bit_slice(v: Val, dst_ty: Ty, defs: &[DefInfo], val_ty: &[Ty], depth: u8) -> Option<(Val, u64)> {
    if depth >= 8 || !dst_ty.is_scalar_gpr() {
        return None;
    }
    let full = dst_ty.mask_u64();
    let bits = dst_ty.bits() as u64;
    let sh_mask = bits - 1;
    match defs.get(v.index()).copied().unwrap_or(DefInfo::None) {
        DefInfo::Or(oty, a, b) if oty == dst_ty => {
            let (ba, ma) = extract_bit_slice(a, dst_ty, defs, val_ty, depth + 1)?;
            let (bb, mb) = extract_bit_slice(b, dst_ty, defs, val_ty, depth + 1)?;
            if ba == bb { Some((ba, (ma | mb) & full)) } else { None }
        }
        DefInfo::BinImm(bty, IntBinOp::And, src, imm) if bty == dst_ty => {
            if let Some((base, m)) = extract_bit_slice(src, dst_ty, defs, val_ty, depth + 1) {
                Some((base, m & imm & full))
            } else if val_ty.get(src.index()).copied() == Some(dst_ty) {
                Some((src, imm & full))
            } else {
                None
            }
        }
        DefInfo::ZExt(src_ty, src) if src_ty.is_scalar_gpr() && src_ty.bytes() < dst_ty.bytes() => {
            let sm = src_ty.mask_u64();
            match defs.get(src.index()).copied().unwrap_or(DefInfo::None) {
                DefInfo::Trunc(tty, orig) if tty == src_ty && val_ty.get(orig.index()).copied() == Some(dst_ty) => {
                    Some((orig, sm))
                }
                DefInfo::BinImm(bty, IntBinOp::And, inner, imm) if bty == src_ty => {
                    if let DefInfo::Trunc(tty, orig) = defs.get(inner.index()).copied().unwrap_or(DefInfo::None)
                        && tty == src_ty
                        && val_ty.get(orig.index()).copied() == Some(dst_ty)
                    {
                        Some((orig, imm & sm))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
        DefInfo::BinImm(sty, IntBinOp::Shl, inner, sh_raw) if sty == dst_ty => {
            let sh = sh_raw & sh_mask;
            if sh == 0 || sh >= bits {
                return None;
            }
            match defs.get(inner.index()).copied().unwrap_or(DefInfo::None) {
                DefInfo::ZExt(src_ty, t) if src_ty.is_scalar_gpr() && src_ty.bytes() < dst_ty.bytes() => {
                    if let DefInfo::Trunc(tty, lshr_v) = defs.get(t.index()).copied().unwrap_or(DefInfo::None)
                        && tty == src_ty
                        && let DefInfo::BinImm(lty, IntBinOp::LShr, orig, sh2) =
                            defs.get(lshr_v.index()).copied().unwrap_or(DefInfo::None)
                        && lty == dst_ty
                        && (sh2 & sh_mask) == sh
                        && val_ty.get(orig.index()).copied() == Some(dst_ty)
                    {
                        Some((orig, (src_ty.mask_u64().wrapping_shl(sh as u32)) & full))
                    } else {
                        None
                    }
                }
                DefInfo::BinImm(aty, IntBinOp::And, lshr_v, am) if aty == dst_ty => {
                    if let DefInfo::BinImm(lty, IntBinOp::LShr, orig, sh2) =
                        defs.get(lshr_v.index()).copied().unwrap_or(DefInfo::None)
                        && lty == dst_ty
                        && (sh2 & sh_mask) == sh
                        && val_ty.get(orig.index()).copied() == Some(dst_ty)
                    {
                        Some((orig, (am.wrapping_shl(sh as u32)) & full))
                    } else {
                        None
                    }
                }
                DefInfo::BinImm(lty, IntBinOp::LShr, orig, sh2)
                    if lty == dst_ty
                        && (sh2 & sh_mask) == sh
                        && val_ty.get(orig.index()).copied() == Some(dst_ty) =>
                {
                    Some((orig, (full.wrapping_shl(sh as u32)) & full))
                }
                _ => None,
            }
        }
        _ => None,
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

/// True if every set bit in `v` is provably a byte-MSB (`0x80` bit of some byte in `swar_msb`).
fn is_swar_msb_only(v: Val, swar_msb: u64, defs: &[DefInfo], depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    match defs.get(v.index()).copied().unwrap_or(DefInfo::None) {
        DefInfo::Const(k) => (k & !swar_msb) == 0,
        DefInfo::BinImm(_, IntBinOp::And, _, m) => (m & !swar_msb) == 0,
        DefInfo::And(_, x, y) => {
            is_swar_msb_only(x, swar_msb, defs, depth - 1) || is_swar_msb_only(y, swar_msb, defs, depth - 1)
        }
        DefInfo::Or(_, x, y) => {
            is_swar_msb_only(x, swar_msb, defs, depth - 1) && is_swar_msb_only(y, swar_msb, defs, depth - 1)
        }
        _ => false,
    }
}

/// Recognizes SwissTable SWAR byte-mask spread `m = a | (a - (a >> 7))` (either `Or` operand order) where `a` has
/// only byte-MSB bits (`0x80` per byte) possibly set, returning `Some(a)`.
/// Every byte of `a` is `0x00` or `0x80` and the corresponding byte of `m` is `0x00` or `0xFF`, so:
/// - `(m & 0x8080...) == a`
/// - `(m == 0) <=> (a == 0)` and `(m != 0) <=> (a != 0)`
/// - `ctz(m) >> 3 == ctz(a) >> 3` (`8k >> 3 == (8k+7) >> 3 == k`, and for `0`: `64 >> 3 == 8`)
/// - `clz(m) == clz(a)` (highest set bit in highest non-zero byte is `8k + 7` in both).
fn swar_msb_spread_src(v: Val, ty: Ty, defs: &[DefInfo]) -> Option<Val> {
    let swar_msb = match ty {
        Ty::I64 => 0x8080_8080_8080_8080u64,
        Ty::I32 => 0x8080_8080u64,
        _ => return None,
    };
    let Some(DefInfo::Or(oty, oa, ob)) = defs.get(v.index()).copied() else {
        return None;
    };
    if oty != ty {
        return None;
    }
    let sh_mask = ty.bits() as u64 - 1;
    let is_sub_lshr7 = |sub_v: Val, a: Val| -> bool {
        if let Some(DefInfo::Sub(sty, sl, sr)) = defs.get(sub_v.index()).copied()
            && sty == ty
            && sl == a
        {
            return matches!(
                defs.get(sr.index()).copied(),
                Some(DefInfo::BinImm(lty, IntBinOp::LShr, sh_a, sh))
                    if lty == ty && sh_a == a && (sh & sh_mask) == 7
            );
        }
        false
    };
    if is_swar_msb_only(oa, swar_msb, defs, 3) && is_sub_lshr7(ob, oa) {
        Some(oa)
    } else if is_swar_msb_only(ob, swar_msb, defs, 3) && is_sub_lshr7(oa, ob) {
        Some(ob)
    } else {
        None
    }
}

/// Matches `val & (-zext(cond))` (or `(-zext(cond)) & val`, or `val & (-cond)`) where `cond` is a `0/1` boolean,
/// returning `Some((val, cond))`, stripping up to 4 transparent `Bitcast` wrappers (`lift.rs` `I64 <-> Ptr`).
fn match_neg_mask(v: Val, defs: &[DefInfo]) -> Option<(Val, Val)> {
    let mut cur = v;
    for _ in 0..4 {
        match defs.get(cur.index()).copied()? {
            DefInfo::Bitcast(inner) => cur = inner,
            _ => break,
        }
    }
    let DefInfo::And(aty, a, b) = defs.get(cur.index()).copied()? else {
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

/// Unwraps up to 4 `Bitcast` wrappers on `v` looking for a value whose exact `Ty` equals `want_ty`.
#[inline]
fn unwrap_bitcast_to_ty(mut v: Val, want_ty: Ty, val_ty: &[Ty], defs: &[DefInfo]) -> Option<Val> {
    for _ in 0..4 {
        if val_ty.get(v.index()).copied() == Some(want_ty) {
            return Some(v);
        }
        match defs.get(v.index()).copied() {
            Some(DefInfo::Bitcast(inner)) => v = inner,
            _ => break,
        }
    }
    None
}

struct BlockNonZero {
    /// Non-zero wherever they are defined.
    global: Vec<bool>,
    /// The others: where a value was proven non-zero, which holds in all blocks below that one in the dominator tree.
    /// `last[v]` is the value's latest entry in `places`, and each entry names the one before it.
    last: Vec<u32>,
    places: Vec<NonZeroPlace>,
    /// The numbers of a block and of those below it in the dominator tree, from..to. (Empty if it is never reached.)
    below: Vec<(u32, u32)>,
}

struct NonZeroPlace {
    block: u32,
    /// Proven by the edge into the block, not by an instruction of it.
    at_entry: bool,
    before: u32,
}

impl BlockNonZero {
    fn new(global: Vec<bool>, blocks: usize, dom: &DomTree) -> Self {
        let mut size = vec![1u32; blocks];
        let above = |b: &BlockId| (*b != BlockId::ENTRY).then(|| dom.idom[b.index()]).filter(|&d| d != u32::MAX);
        for b in dom.rpo.iter().rev() {
            if let Some(d) = above(b) {
                size[d as usize] += size[b.index()];
            }
        }
        let mut below = vec![(u32::MAX, 0); blocks];
        let mut next = vec![0u32; blocks];
        for b in &dom.rpo {
            let from = above(b).map_or(0, |d| next[d as usize]);
            if let Some(d) = above(b) {
                next[d as usize] += size[b.index()];
            }
            next[b.index()] = from + 1;
            below[b.index()] = (from, from + size[b.index()]);
        }
        BlockNonZero { last: vec![u32::MAX; global.len()], global, places: Vec::new(), below }
    }

    fn places(&self, v: Val) -> impl Iterator<Item = &NonZeroPlace> {
        let first = self.last.get(v.index()).and_then(|&k| self.places.get(k as usize));
        std::iter::successors(first, |p| self.places.get(p.before as usize))
    }

    #[inline]
    fn covers(&self, above: u32, b: usize) -> bool {
        let ((from, to), at) = (self.below[above as usize], self.below[b].0);
        from <= at && at < to
    }

    /// Whether `v` is non-zero at the entry of the block.
    #[inline]
    fn contains(&self, bi: usize, v: Val) -> bool {
        self.global.get(v.index()) == Some(&true)
            || self.places(v).any(|p| (p.at_entry || p.block as usize != bi) && self.covers(p.block, bi))
    }

    /// Whether `v` is non-zero after what is known of the block so far.
    #[inline]
    fn known(&self, bi: usize, v: Val) -> bool {
        self.global[v.index()] || self.places(v).any(|p| self.covers(p.block, bi))
    }

    fn prove(&mut self, bi: usize, at_entry: bool, v: Val) {
        if !self.known(bi, v) {
            let k = self.places.len() as u32;
            self.places.push(NonZeroPlace { block: bi as u32, at_entry, before: self.last[v.index()] });
            self.last[v.index()] = k;
        }
    }
}

fn is_known_nonzero(
    v: Val,
    val_ty: &[Ty],
    defs: &[DefInfo],
    block_nz: &BlockNonZero,
    intra_nz: &[u32],
    bi: usize,
    depth: u8,
) -> bool {
    if depth == 0 || !v.is_valid() {
        return false;
    }
    if block_nz.contains(bi, v) || intra_nz.contains(&v.0) {
        return true;
    }
    let def = defs.get(v.index()).copied().unwrap_or(DefInfo::None);
    match def {
        DefInfo::Const(c) => c != 0,
        DefInfo::NonZero => true,
        DefInfo::Or(_, a, b) => {
            is_known_nonzero(a, val_ty, defs, block_nz, intra_nz, bi, depth - 1)
                || is_known_nonzero(b, val_ty, defs, block_nz, intra_nz, bi, depth - 1)
        }
        DefInfo::BinImm(bty, IntBinOp::Or, _, c) => (c & bty.mask_u64()) != 0,
        DefInfo::ZExt(_, inner) | DefInfo::SExt(_, inner) | DefInfo::Bitcast(inner) => {
            is_known_nonzero(inner, val_ty, defs, block_nz, intra_nz, bi, depth - 1)
        }
        DefInfo::Select(_, a, b) => {
            is_known_nonzero(a, val_ty, defs, block_nz, intra_nz, bi, depth - 1)
                && is_known_nonzero(b, val_ty, defs, block_nz, intra_nz, bi, depth - 1)
        }
        _ => def.step_base().is_some_and(|b| is_known_nonzero(b, val_ty, defs, block_nz, intra_nz, bi, depth - 1)),
    }
}

#[inline]
fn push_uniq_u32(v: &mut Vec<u32>, x: u32) {
    if !v.contains(&x) {
        v.push(x);
    }
}

#[inline]
fn branch_proves_nonzero(
    ty: Ty,
    op: ICmpOp,
    imm: u64,
    then_bb: BlockId,
    else_bb: BlockId,
    target: BlockId,
) -> bool {
    if then_bb == else_bb {
        return false;
    }
    match (op, imm & ty.mask_u64()) {
        (ICmpOp::Ne | ICmpOp::UGt | ICmpOp::SGt | ICmpOp::SLt, 0) | (ICmpOp::UGe, 1) => then_bb == target,
        (ICmpOp::Eq | ICmpOp::ULe | ICmpOp::SLe | ICmpOp::SGe, 0) | (ICmpOp::ULt, 1) => else_bb == target,
        _ => false,
    }
}

/// Computes per-block SSA values provably non-zero at block entry via dominator-tree propagation of:
/// - SSA-global `StackAddr` / `GlobalAddr` / `ParamAddr` / non-zero `Const` / `x | nz` (stored once in `global`),
/// - dominating single-predecessor `BrICmpImm` (`!= 0`, `>u 0`, `>=u 1`, `>s 0`, `<s 0`, etc.) & `BrIf` edges,
/// - dominating dereferenced `Load`/`Store`/`VecLoad`/`VecStore` (`0 <= off < 4096`), `MemCpy` (`len > 0`), `Atomic*`,
/// - the values `f.nonnull` names,
/// - loop Phis of pointers that get proven non-zero pointers, or are stepped inside of their object ([`Inst::address_step`]).
fn compute_block_nonzero(f: &SsaFn, dom: &DomTree, preds: &[Vec<BlockId>]) -> BlockNonZero {
    let nb = f.blocks.len();
    let nv = f.val_ty.len();
    let mut marked = vec![false; nv];
    for v in f.nonnull.iter() {
        marked[v.index()] = true;
    }
    let mut nz = BlockNonZero::new(marked.clone(), nb, dom);
    if dom.rpo.is_empty() {
        return nz;
    }
    let mut is_ptr_step_of: Vec<Option<Val>> = vec![None; nv];
    // Maps a `Ty::Ptr` (or `Bitcast(I64 <-> Ptr)` / `Copy` of one) back to its underlying `Ty::Ptr` origin `Val`.
    let mut ptr_origin: Vec<Option<Val>> = (0..nv)
        .map(|vi| if f.val_ty[vi] == Ty::Ptr { Some(Val(vi as u32)) } else { None })
        .collect();
    // The value each value copies, bit by bit (`Copy`, `Bitcast(I64 <-> Ptr)`), and whether it is used as a pointer.
    let mut root: Vec<Val> = (0..nv as u32).map(Val).collect();
    let mut as_ptr: Vec<bool> = f.val_ty.iter().map(|&t| t == Ty::Ptr).collect();
    for &b in &dom.rpo {
        for inst in &f.blocks[b.index()].insts {
            match *inst {
                Inst::Copy { dst, src, .. } => {
                    root[dst.index()] = root[src.index()];
                    if let Some(p) = ptr_origin[src.index()] {
                        ptr_origin[dst.index()] = Some(p);
                    }
                    if is_ptr_step_of[src.index()].is_some() {
                        is_ptr_step_of[dst.index()] = is_ptr_step_of[src.index()];
                    }
                }
                Inst::Bitcast { dst, dst_ty, src }
                    if matches!(dst_ty, Ty::Ptr | Ty::I64)
                        && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                {
                    root[dst.index()] = root[src.index()];
                    as_ptr[root[src.index()].index()] |= dst_ty == Ty::Ptr;
                    if let Some(p) = ptr_origin[src.index()] {
                        ptr_origin[dst.index()] = Some(p);
                    }
                    if is_ptr_step_of[src.index()].is_some() {
                        is_ptr_step_of[dst.index()] = is_ptr_step_of[src.index()];
                    }
                }
                Inst::Select { dst, ty: Ty::Ptr | Ty::I64, tval, fval, .. } => {
                    if let Some(fp) = ptr_origin[fval.index()]
                        && is_ptr_step_of[tval.index()] == Some(fp)
                    {
                        is_ptr_step_of[dst.index()] = Some(fp);
                    } else if let Some(tp) = ptr_origin[tval.index()]
                        && is_ptr_step_of[fval.index()] == Some(tp)
                    {
                        is_ptr_step_of[dst.index()] = Some(tp);
                    }
                }
                ref i => {
                    if let Some((dst, base)) = i.address_step() {
                        is_ptr_step_of[dst.index()] = ptr_origin[base.index()].or(Some(base));
                    }
                }
            }
        }
    }

    // Whether `v` is non-zero whenever the edge `pr -> b` is taken.
    let edge_nonzero = |nz: &BlockNonZero, pr: BlockId, v: Val, b: BlockId| {
        nz.known(pr.index(), v)
            || matches!(
                f.blocks[pr.index()].term,
                Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb }
                    if lhs == v
                        && f.val_ty(lhs).bytes() == ty.bytes()
                        && branch_proves_nonzero(ty, op, imm, then_bb, else_bb, b)
            )
    };
    // Phis whose value from a back edge turned out not to be proven.
    let mut refused = vec![false; nv];
    let mut round = 0;
    loop {
        nz.global.copy_from_slice(&marked);
        nz.last.fill(u32::MAX);
        nz.places.clear();
        let mut pending: Vec<(BlockId, usize)> = Vec::new();
        let mut visited = vec![false; nb];
        for &b in &dom.rpo {
            let bi = b.index();
            // Single-predecessor branch edge facts (`!= 0`, `>u 0`, `>=u 1`, `>s 0`, `<s 0`, `BrIf`).
            if preds[bi].len() == 1 {
                let p = preds[bi][0];
                match f.blocks[p.index()].term {
                    Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb }
                        if f.val_ty(lhs).bytes() == ty.bytes()
                            && branch_proves_nonzero(ty, op, imm, then_bb, else_bb, b) =>
                    {
                        nz.prove(bi, true, lhs);
                    }
                    Terminator::BrIf { cond, then_bb, else_bb }
                        if then_bb != else_bb && then_bb == b && f.val_ty(cond) == Ty::I8 =>
                    {
                        nz.prove(bi, true, cond);
                    }
                    _ => {}
                }
            }

            // Phis of pointers (both diamond merges like `RawVec::with_capacity` and loop Phis) whose incoming values are
            // all proven non-zero along their edges `pr -> b`. What a back edge brings is not known yet: it is taken for
            // non-zero, and looked at when all blocks are done.
            for (k, phi) in f.blocks[bi].phis.iter().enumerate() {
                if !as_ptr[phi.dst.index()] || phi.ty.bytes() != 8 || phi.args.is_empty() || refused[phi.dst.index()] {
                    continue;
                }
                let (mut saw_outside, mut all_ok, mut open) = (false, true, false);
                for &(pr, v) in &phi.args {
                    if root[v.index()] == phi.dst || is_ptr_step_of[v.index()].is_some_and(|p| root[p.index()] == phi.dst) {
                        continue;
                    }
                    if dom.dominates(b, pr) {
                        open = true;
                        continue;
                    }
                    saw_outside = true;
                    if !(visited[pr.index()] && edge_nonzero(&nz, pr, v, b) || nz.known(bi, v)) {
                        all_ok = false;
                        break;
                    }
                }
                if saw_outside && all_ok {
                    // A proven non-zero SSA Phi is globally non-zero at all dominated uses!
                    nz.global[phi.dst.index()] = true;
                    if open {
                        pending.push((b, k));
                    }
                }
            }

            for inst in &f.blocks[bi].insts {
                match *inst {
                    Inst::GlobalAddr { kind: GlobalKind::ExtDataGot(_), .. } => {}
                    Inst::StackAddr { dst, .. } | Inst::GlobalAddr { dst, .. } | Inst::ParamAddr { dst, .. } => {
                        nz.global[dst.index()] = true;
                    }
                    Inst::Const { dst, ty, val } if (val & ty.mask_u64()) != 0 => {
                        nz.global[dst.index()] = true;
                    }
                    Inst::IntBinImm { dst, ty, op: IntBinOp::Or, imm, .. } if (imm & ty.mask_u64()) != 0 => {
                        nz.global[dst.index()] = true;
                    }
                    Inst::IntBin { dst, op: IntBinOp::Or, lhs, rhs, .. } => {
                        if nz.global[lhs.index()] || nz.global[rhs.index()] {
                            nz.global[dst.index()] = true;
                        } else if nz.known(bi, lhs) || nz.known(bi, rhs) {
                            nz.prove(bi, false, dst);
                        }
                    }
                    Inst::Copy { dst, src, .. } | Inst::Bitcast { dst, src, .. } => {
                        if nz.global[dst.index()] && f.val_ty(dst).bytes() == f.val_ty(src).bytes() {
                            // (One of `f.nonnull`: an argument of an inlined call.)
                            nz.prove(bi, false, src);
                            nz.prove(bi, false, root[src.index()]);
                        } else if nz.global[src.index()] {
                            nz.global[dst.index()] = true;
                        } else if nz.known(bi, src) {
                            nz.prove(bi, false, dst);
                        }
                    }
                    Inst::Select { dst, tval, fval, .. } => {
                        if nz.global[tval.index()] && nz.global[fval.index()] {
                            nz.global[dst.index()] = true;
                        } else if nz.known(bi, tval) && nz.known(bi, fval) {
                            nz.prove(bi, false, dst);
                        }
                    }
                    Inst::Load { ptr, off, .. }
                    | Inst::Store { ptr, off, .. }
                    | Inst::VecLoad { ptr, off, .. }
                    | Inst::VecStore { ptr, off, .. }
                        if (0..4096).contains(&off) =>
                    {
                        nz.prove(bi, false, ptr);
                    }
                    Inst::MemCpy { dst, src, len } if len > 0 => {
                        nz.prove(bi, false, dst);
                        nz.prove(bi, false, src);
                    }
                    Inst::AtomicLoad { ptr, .. }
                    | Inst::AtomicStore { ptr, .. }
                    | Inst::AtomicRmw { ptr, .. }
                    | Inst::AtomicCas { ptr, .. } => {
                        nz.prove(bi, false, ptr);
                    }
                    ref i => {
                        if let Some((dst, _)) = i.address_step()
                            && let Some(base) = is_ptr_step_of[dst.index()]
                        {
                            if nz.global[base.index()] {
                                nz.global[dst.index()] = true;
                            } else if nz.known(bi, base) {
                                nz.prove(bi, false, dst);
                            }
                        }
                    }
                }
            }

            visited[bi] = true;
        }

        // (The proof is by the number of steps the function has run: a value was non-zero in every earlier round of the
        // loop, so what is derived from it is, too.)
        round += 1;
        let failed = |&(b, k): &(BlockId, usize)| {
            let phi = &f.blocks[b.index()].phis[k];
            let ok = phi.args.iter().all(|&(pr, v)| {
                root[v.index()] == phi.dst
                    || is_ptr_step_of[v.index()].is_some_and(|p| root[p.index()] == phi.dst)
                    || edge_nonzero(&nz, pr, v, b)
            });
            (!ok).then_some(phi.dst)
        };
        let failed: Vec<Val> = pending.iter().filter_map(failed).collect();
        if failed.is_empty() {
            return nz;
        }
        if round < 4 {
            failed.iter().for_each(|v| refused[v.index()] = true);
        } else {
            pending.iter().for_each(|&(b, k)| refused[f.blocks[b.index()].phis[k].dst.index()] = true);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MinMaxImm {
    UMin(Val, u64),
    UMax(Val, u64),
    SMin(Val, i64),
    SMax(Val, i64),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MinMaxBin {
    UMin(Val, Val),
    UMax(Val, Val),
    SMin(Val, Val),
    SMax(Val, Val),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MinMaxCmpFold {
    Const(u64),
    Cmp(ICmpOp, Val, u64),
}

fn match_minmax_imm_parts(ty: Ty, cond: Val, tval: Val, fval: Val, defs: &[DefInfo]) -> Option<MinMaxImm> {
    if !ty.is_scalar_gpr() || ty.bits() < 8 {
        return None;
    }
    let Some(DefInfo::ICmpImm(cty, op, x, k)) = defs.get(cond.index()).copied() else {
        return None;
    };
    if cty != ty {
        return None;
    }
    let mask = ty.mask_u64();
    let km = k & mask;
    if tval == x && matches!(defs.get(fval.index()).copied(), Some(DefInfo::Const(ck)) if (ck & mask) == km) {
        return match op {
            ICmpOp::ULt | ICmpOp::ULe => Some(MinMaxImm::UMin(x, km)),
            ICmpOp::UGt | ICmpOp::UGe => Some(MinMaxImm::UMax(x, km)),
            ICmpOp::SLt | ICmpOp::SLe => Some(MinMaxImm::SMin(x, crate::sccp::sext_i64(ty, km))),
            ICmpOp::SGt | ICmpOp::SGe => Some(MinMaxImm::SMax(x, crate::sccp::sext_i64(ty, km))),
            _ => None,
        };
    }
    if fval == x && matches!(defs.get(tval.index()).copied(), Some(DefInfo::Const(ck)) if (ck & mask) == km) {
        return match op {
            ICmpOp::UGt | ICmpOp::UGe => Some(MinMaxImm::UMin(x, km)),
            ICmpOp::ULt | ICmpOp::ULe => Some(MinMaxImm::UMax(x, km)),
            ICmpOp::SGt | ICmpOp::SGe => Some(MinMaxImm::SMin(x, crate::sccp::sext_i64(ty, km))),
            ICmpOp::SLt | ICmpOp::SLe => Some(MinMaxImm::SMax(x, crate::sccp::sext_i64(ty, km))),
            _ => None,
        };
    }
    None
}

fn match_minmax_imm_val(ty: Ty, v: Val, defs: &[DefInfo]) -> Option<MinMaxImm> {
    let Some(DefInfo::Select(cond, tval, fval)) = defs.get(v.index()).copied() else {
        return None;
    };
    match_minmax_imm_parts(ty, cond, tval, fval, defs)
}

fn match_minmax_bin_parts(ty: Ty, cond: Val, tval: Val, fval: Val, defs: &[DefInfo]) -> Option<MinMaxBin> {
    if !ty.is_scalar_gpr() || ty.bits() < 8 {
        return None;
    }
    let Some(DefInfo::ICmp(cty, op, a, b)) = defs.get(cond.index()).copied() else {
        return None;
    };
    if cty != ty {
        return None;
    }
    if tval == a && fval == b {
        return match op {
            ICmpOp::ULt | ICmpOp::ULe => Some(MinMaxBin::UMin(a, b)),
            ICmpOp::UGt | ICmpOp::UGe => Some(MinMaxBin::UMax(a, b)),
            ICmpOp::SLt | ICmpOp::SLe => Some(MinMaxBin::SMin(a, b)),
            ICmpOp::SGt | ICmpOp::SGe => Some(MinMaxBin::SMax(a, b)),
            _ => None,
        };
    }
    if tval == b && fval == a {
        return match op {
            ICmpOp::UGt | ICmpOp::UGe => Some(MinMaxBin::UMin(a, b)),
            ICmpOp::ULt | ICmpOp::ULe => Some(MinMaxBin::UMax(a, b)),
            ICmpOp::SGt | ICmpOp::SGe => Some(MinMaxBin::SMin(a, b)),
            ICmpOp::SLt | ICmpOp::SLe => Some(MinMaxBin::SMax(a, b)),
            _ => None,
        };
    }
    None
}

fn match_minmax_bin_val(ty: Ty, v: Val, defs: &[DefInfo]) -> Option<MinMaxBin> {
    let Some(DefInfo::Select(cond, tval, fval)) = defs.get(v.index()).copied() else {
        return None;
    };
    match_minmax_bin_parts(ty, cond, tval, fval, defs)
}

fn fold_icmp_minmax_imm(ty: Ty, op: ICmpOp, mm: MinMaxImm, k2_raw: u64) -> Option<MinMaxCmpFold> {
    let mask = ty.mask_u64();
    let k2 = k2_raw & mask;
    match mm {
        MinMaxImm::UMin(x, k1) => match op {
            ICmpOp::Eq => Some(if k2 > k1 {
                MinMaxCmpFold::Const(0)
            } else if k2 < k1 {
                MinMaxCmpFold::Cmp(ICmpOp::Eq, x, k2)
            } else {
                MinMaxCmpFold::Cmp(ICmpOp::UGe, x, k1)
            }),
            ICmpOp::Ne => Some(if k2 > k1 {
                MinMaxCmpFold::Const(1)
            } else if k2 < k1 {
                MinMaxCmpFold::Cmp(ICmpOp::Ne, x, k2)
            } else {
                MinMaxCmpFold::Cmp(ICmpOp::ULt, x, k1)
            }),
            ICmpOp::ULt => Some(if k2 > k1 { MinMaxCmpFold::Const(1) } else { MinMaxCmpFold::Cmp(ICmpOp::ULt, x, k2) }),
            ICmpOp::ULe => Some(if k2 >= k1 { MinMaxCmpFold::Const(1) } else { MinMaxCmpFold::Cmp(ICmpOp::ULe, x, k2) }),
            ICmpOp::UGt => Some(if k2 >= k1 { MinMaxCmpFold::Const(0) } else { MinMaxCmpFold::Cmp(ICmpOp::UGt, x, k2) }),
            ICmpOp::UGe => Some(if k2 > k1 { MinMaxCmpFold::Const(0) } else { MinMaxCmpFold::Cmp(ICmpOp::UGe, x, k2) }),
            _ => None,
        },
        MinMaxImm::UMax(x, k1) => match op {
            ICmpOp::Eq => Some(if k2 < k1 {
                MinMaxCmpFold::Const(0)
            } else if k2 > k1 {
                MinMaxCmpFold::Cmp(ICmpOp::Eq, x, k2)
            } else {
                MinMaxCmpFold::Cmp(ICmpOp::ULe, x, k1)
            }),
            ICmpOp::Ne => Some(if k2 < k1 {
                MinMaxCmpFold::Const(1)
            } else if k2 > k1 {
                MinMaxCmpFold::Cmp(ICmpOp::Ne, x, k2)
            } else {
                MinMaxCmpFold::Cmp(ICmpOp::UGt, x, k1)
            }),
            ICmpOp::ULt => Some(if k2 <= k1 { MinMaxCmpFold::Const(0) } else { MinMaxCmpFold::Cmp(ICmpOp::ULt, x, k2) }),
            ICmpOp::ULe => Some(if k2 < k1 { MinMaxCmpFold::Const(0) } else { MinMaxCmpFold::Cmp(ICmpOp::ULe, x, k2) }),
            ICmpOp::UGt => Some(if k2 < k1 { MinMaxCmpFold::Const(1) } else { MinMaxCmpFold::Cmp(ICmpOp::UGt, x, k2) }),
            ICmpOp::UGe => Some(if k2 <= k1 { MinMaxCmpFold::Const(1) } else { MinMaxCmpFold::Cmp(ICmpOp::UGe, x, k2) }),
            _ => None,
        },
        MinMaxImm::SMin(x, s1) => {
            let s2 = crate::sccp::sext_i64(ty, k2);
            let k1 = (s1 as u64) & mask;
            match op {
                ICmpOp::Eq => Some(if s2 > s1 {
                    MinMaxCmpFold::Const(0)
                } else if s2 < s1 {
                    MinMaxCmpFold::Cmp(ICmpOp::Eq, x, k2)
                } else {
                    MinMaxCmpFold::Cmp(ICmpOp::SGe, x, k1)
                }),
                ICmpOp::Ne => Some(if s2 > s1 {
                    MinMaxCmpFold::Const(1)
                } else if s2 < s1 {
                    MinMaxCmpFold::Cmp(ICmpOp::Ne, x, k2)
                } else {
                    MinMaxCmpFold::Cmp(ICmpOp::SLt, x, k1)
                }),
                ICmpOp::SLt => Some(if s2 > s1 { MinMaxCmpFold::Const(1) } else { MinMaxCmpFold::Cmp(ICmpOp::SLt, x, k2) }),
                ICmpOp::SLe => Some(if s2 >= s1 { MinMaxCmpFold::Const(1) } else { MinMaxCmpFold::Cmp(ICmpOp::SLe, x, k2) }),
                ICmpOp::SGt => Some(if s2 >= s1 { MinMaxCmpFold::Const(0) } else { MinMaxCmpFold::Cmp(ICmpOp::SGt, x, k2) }),
                ICmpOp::SGe => Some(if s2 > s1 { MinMaxCmpFold::Const(0) } else { MinMaxCmpFold::Cmp(ICmpOp::SGe, x, k2) }),
                _ => None,
            }
        }
        MinMaxImm::SMax(x, s1) => {
            let s2 = crate::sccp::sext_i64(ty, k2);
            let k1 = (s1 as u64) & mask;
            match op {
                ICmpOp::Eq => Some(if s2 < s1 {
                    MinMaxCmpFold::Const(0)
                } else if s2 > s1 {
                    MinMaxCmpFold::Cmp(ICmpOp::Eq, x, k2)
                } else {
                    MinMaxCmpFold::Cmp(ICmpOp::SLe, x, k1)
                }),
                ICmpOp::Ne => Some(if s2 < s1 {
                    MinMaxCmpFold::Const(1)
                } else if s2 > s1 {
                    MinMaxCmpFold::Cmp(ICmpOp::Ne, x, k2)
                } else {
                    MinMaxCmpFold::Cmp(ICmpOp::SGt, x, k1)
                }),
                ICmpOp::SLt => Some(if s2 <= s1 { MinMaxCmpFold::Const(0) } else { MinMaxCmpFold::Cmp(ICmpOp::SLt, x, k2) }),
                ICmpOp::SLe => Some(if s2 < s1 { MinMaxCmpFold::Const(0) } else { MinMaxCmpFold::Cmp(ICmpOp::SLe, x, k2) }),
                ICmpOp::SGt => Some(if s2 < s1 { MinMaxCmpFold::Const(1) } else { MinMaxCmpFold::Cmp(ICmpOp::SGt, x, k2) }),
                ICmpOp::SGe => Some(if s2 <= s1 { MinMaxCmpFold::Const(1) } else { MinMaxCmpFold::Cmp(ICmpOp::SGe, x, k2) }),
                _ => None,
            }
        }
    }
}

fn fold_icmp_bitwise_imm(ty: Ty, op: ICmpOp, lhs: Val, imm: u64, defs: &[DefInfo]) -> Option<u64> {
    if !ty.is_scalar_gpr() || ty.bits() < 8 {
        return None;
    }
    let Some(DefInfo::BinImm(bty, bop, _, m_raw)) = defs.get(lhs.index()).copied() else {
        return None;
    };
    if bty != ty {
        return None;
    }
    let mask = ty.mask_u64();
    let k = imm & mask;
    match bop {
        IntBinOp::And => {
            let mm = m_raw & mask;
            if matches!(op, ICmpOp::Eq | ICmpOp::Ne) && (k & !mm) != 0 {
                return Some(u64::from(op == ICmpOp::Ne));
            }
            match op {
                ICmpOp::UGt if k >= mm => Some(0),
                ICmpOp::ULe if k >= mm => Some(1),
                ICmpOp::UGe if k > mm => Some(0),
                ICmpOp::ULt if k > mm => Some(1),
                _ => None,
            }
        }
        IntBinOp::Or => {
            let mm = m_raw & mask;
            if matches!(op, ICmpOp::Eq | ICmpOp::Ne) && (k & mm) != mm {
                return Some(u64::from(op == ICmpOp::Ne));
            }
            match op {
                ICmpOp::ULt if k <= mm => Some(0),
                ICmpOp::UGe if k <= mm => Some(1),
                ICmpOp::ULe if k < mm => Some(0),
                ICmpOp::UGt if k < mm => Some(1),
                _ => None,
            }
        }
        IntBinOp::LShr => {
            let sh = m_raw & (ty.bits() as u64 - 1);
            if sh == 0 {
                return None;
            }
            let hi = mask >> sh;
            match op {
                ICmpOp::Eq if k > hi => Some(0),
                ICmpOp::Ne if k > hi => Some(1),
                ICmpOp::UGt if k >= hi => Some(0),
                ICmpOp::ULe if k >= hi => Some(1),
                ICmpOp::UGe if k > hi => Some(0),
                ICmpOp::ULt if k > hi => Some(1),
                _ => None,
            }
        }
        _ => None,
    }
}

fn instcombine(f: &mut SsaFn, opt_mode: u8, dom: &DomTree, preds: &[Vec<BlockId>]) -> (bool, bool) {
    crate::check::pass(f, "gvn.instcombine", |f| instcombine_pass(f, opt_mode, dom, preds))
}

fn instcombine_pass(f: &mut SsaFn, opt_mode: u8, dom: &DomTree, preds: &[Vec<BlockId>]) -> (bool, bool) {
    let rpo = &dom.rpo;
    let nv = f.val_ty.len();
    let mut use_cnt = vec![0u32; nv];
    for &b in rpo {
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

    let block_nz = compute_block_nonzero(f, dom, preds);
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

    let strip_bc64 = |mut v: Val, defs: &[DefInfo], val_ty: &[Ty]| -> Val {
        for _ in 0..4 {
            if let Some(DefInfo::Bitcast(inner)) = defs.get(v.index()).copied()
                && matches!(val_ty.get(v.index()).copied(), Some(Ty::I64 | Ty::Ptr))
                && matches!(val_ty.get(inner.index()).copied(), Some(Ty::I64 | Ty::Ptr))
            {
                v = inner;
            } else {
                break;
            }
        }
        v
    };

    for &b in rpo {
        let bi = b.index();
        let old_insts = std::mem::take(&mut f.blocks[bi].insts);
        let mut out = Vec::with_capacity(old_insts.len());
        let mut intra_nz: Vec<u32> = Vec::new();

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
                if block_nz.global.get(dst.index()) == Some(&true) {
                    push_uniq_u32(&mut intra_nz, src.0);
                    push_uniq_u32(&mut intra_nz, strip_bc64(src, &defs, &f.val_ty).0);
                }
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
                                inst = if ty == Ty::I128 {
                                    Inst::Const128 { dst, lo: 0, hi: 0 }
                                } else {
                                    Inst::Const { dst, ty, val: 0 }
                                };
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
                        && ((sty == ty && a == lhs)
                            || (matches!(ty, Ty::I64 | Ty::Ptr)
                                && matches!(sty, Ty::I64 | Ty::Ptr)
                                && strip_bc64(a, &defs, &f.val_ty) == strip_bc64(lhs, &defs, &f.val_ty)))
                    {
                        if f.val_ty(b) == ty {
                            repl[dst.index()] = b;
                            changed = true;
                            continue;
                        }
                        inst = Inst::Bitcast { dst, dst_ty: ty, src: b };
                        changed = true;
                    } else if op == IntBinOp::Add
                        && let Some(DefInfo::Sub(sty, b, a)) = defs.get(lhs.index()).copied()
                        && ((sty == ty && a == rhs)
                            || (matches!(ty, Ty::I64 | Ty::Ptr)
                                && matches!(sty, Ty::I64 | Ty::Ptr)
                                && strip_bc64(a, &defs, &f.val_ty) == strip_bc64(rhs, &defs, &f.val_ty)))
                    {
                        if f.val_ty(b) == ty {
                            repl[dst.index()] = b;
                            changed = true;
                            continue;
                        }
                        inst = Inst::Bitcast { dst, dst_ty: ty, src: b };
                        changed = true;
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
                    } else if matches!(op, IntBinOp::Add | IntBinOp::Sub)
                        && (matches!(ty, Ty::I32 | Ty::I64) || (ty == Ty::Ptr && op == IntBinOp::Add))
                    {
                        // Fuse `acc +/- (a * b)` into `MAdd { is_sub }` (or 2-cyc shift+add/sub for `2^s +/- 1`)
                        // when multiply is single-use.
                        let is_sub = op == IntBinOp::Sub;
                        let fused_mul = if let Some(DefInfo::Mul(mty, ma, mb)) = defs.get(rhs.index()).copied()
                            && (mty == ty || (ty == Ty::Ptr && mty == Ty::I64))
                            && use_cnt[rhs.index()] == 1
                        {
                            Some((ma, mb, lhs, is_sub))
                        } else if !is_sub
                            && let Some(DefInfo::Mul(mty, ma, mb)) = defs.get(lhs.index()).copied()
                            && (mty == ty || (ty == Ty::Ptr && mty == Ty::I64))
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
                    } else if op == IntBinOp::Or && ty.is_scalar_gpr() {
                        // Bit-slice reassembly identity fold: collapses SROA mixed-width `(1B+1B+2B+4B)`
                        // `(zext(trunc(x)) | (zext(trunc(x>>8))<<8) | ...)` chains back to `x` (0 insns!) or
                        // a single `AndImm(x, mask)` (1 insn!).
                        let full = ty.mask_u64();
                        let l_sl = extract_bit_slice(lhs, ty, &defs, &f.val_ty, 0);
                        let r_sl = extract_bit_slice(rhs, ty, &defs, &f.val_ty, 0);
                        if let (Some((bl, ml)), Some((br, mr))) = (l_sl, r_sl)
                            && bl == br
                        {
                            let comb = (ml | mr) & full;
                            if comb == full {
                                repl[dst.index()] = bl;
                                changed = true;
                                continue;
                            } else if is_cheap_a64_imm(ty, IntBinOp::And, comb) {
                                inst = Inst::IntBinImm { dst, ty, op: IntBinOp::And, lhs: bl, imm: comb };
                                changed = true;
                            }
                        } else if let (Some(DefInfo::Or(oty, a, b)), Some((br, mr))) =
                            (defs.get(lhs.index()).copied(), r_sl)
                            && oty == ty
                        {
                            // Collapse partial-update chain `(other | (x & m1)) | (x & m2)` -> `other | (x & (m1|m2))`!
                            let merged = if let Some((bb, mb)) = extract_bit_slice(b, ty, &defs, &f.val_ty, 0)
                                && bb == br
                            {
                                Some((a, (mb | mr) & full))
                            } else if let Some((ba, ma)) = extract_bit_slice(a, ty, &defs, &f.val_ty, 0)
                                && ba == br
                            {
                                Some((b, (ma | mr) & full))
                            } else {
                                None
                            };
                            if let Some((other, comb)) = merged
                                && comb != full
                                && is_cheap_a64_imm(ty, IntBinOp::And, comb)
                            {
                                let mval = f.new_val(ty);
                                defs.resize(f.val_ty.len(), DefInfo::None);
                                use_cnt.resize(f.val_ty.len(), 1);
                                while repl.len() < f.val_ty.len() {
                                    let idx = repl.len() as u32;
                                    repl.push(Val(idx));
                                }
                                repl[mval.index()] = mval;
                                let mask_inst =
                                    Inst::IntBinImm { dst: mval, ty, op: IntBinOp::And, lhs: br, imm: comb };
                                record_def(&mask_inst, &mut defs);
                                out.push(mask_inst);
                                inst = Inst::IntBin { dst, ty, op: IntBinOp::Or, lhs: other, rhs: mval };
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
                    }
                    // `a * b + c` stays two operations: Rust's floats round after each one, and rustc never contracts
                    // them into a fused multiply-add (only `mul_add` is fused).
                }
                Inst::IntUn { dst, ty, op, src } => {
                    if let Some(DefInfo::Const(a)) = defs.get(src.index()).copied()
                        && let Some(c) = fold_int_un(ty, op, a)
                    {
                        inst = Inst::Const { dst, ty, val: c };
                        changed = true;
                    } else if op == IntUnOp::Clz
                        && let Some(a) = swar_msb_spread_src(src, ty, &defs)
                    {
                        inst = Inst::IntUn { dst, ty, op: IntUnOp::Clz, src: a };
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
                            if let Some(c) = fold_icmp_bitwise_imm(cur_ty, cur_op, cur_lhs, cur_imm, &defs) {
                                folded_const = Some(c);
                                break;
                            }
                            if let Some(mm) = match_minmax_imm_val(cur_ty, cur_lhs, &defs)
                                && let Some(mf) = fold_icmp_minmax_imm(cur_ty, cur_op, mm, cur_imm)
                            {
                                match mf {
                                    MinMaxCmpFold::Const(c) => {
                                        folded_const = Some(c);
                                        break;
                                    }
                                    MinMaxCmpFold::Cmp(nop, nx, nk) => {
                                        cur_op = nop;
                                        cur_lhs = nx;
                                        cur_imm = nk;
                                        simplified = true;
                                        continue;
                                    }
                                }
                            }
                            if cur_ty.bytes() >= f.val_ty(cur_lhs).bytes()
                                && is_known_nonzero(cur_lhs, &f.val_ty, &defs, &block_nz, &intra_nz, bi, 4)
                            {
                                match (cur_op, cur_imm) {
                                    (ICmpOp::Eq | ICmpOp::ULe, 0) | (ICmpOp::ULt, 1) => {
                                        folded_const = Some(0);
                                        break;
                                    }
                                    (ICmpOp::Ne | ICmpOp::UGt, 0) | (ICmpOp::UGe, 1) => {
                                        folded_const = Some(1);
                                        break;
                                    }
                                    _ => {}
                                }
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
                                // (The cast between pointer and integer around an `Option<&T>`.)
                                if let Some(DefInfo::Bitcast(inner)) = defs.get(cur_lhs.index()).copied()
                                    && cur_ty.bytes() == 8
                                    && matches!(f.val_ty(inner), Ty::Ptr | Ty::I64)
                                {
                                    cur_ty = f.val_ty(inner);
                                    cur_lhs = inner;
                                    continue;
                                }
                                if let Some(DefInfo::Select(cond, tval, fval)) = defs.get(cur_lhs.index()).copied() {
                                    let f_zero = matches!(defs.get(fval.index()).copied(), Some(DefInfo::Const(0)));
                                    let t_zero = matches!(defs.get(tval.index()).copied(), Some(DefInfo::Const(0)));
                                    if f_zero && is_known_nonzero(tval, &f.val_ty, &defs, &block_nz, &intra_nz, bi, 4) {
                                        cur_ty = f.val_ty(cond);
                                        cur_lhs = cond;
                                        simplified = true;
                                        continue;
                                    } else if t_zero && is_known_nonzero(fval, &f.val_ty, &defs, &block_nz, &intra_nz, bi, 4) {
                                        cur_ty = f.val_ty(cond);
                                        cur_op = cur_op.invert();
                                        cur_lhs = cond;
                                        simplified = true;
                                        continue;
                                    }
                                }
                                if let Some((val, cond)) = match_neg_mask(cur_lhs, &defs)
                                    && is_known_nonzero(val, &f.val_ty, &defs, &block_nz, &intra_nz, bi, 4)
                                {
                                    cur_ty = f.val_ty(cond);
                                    cur_lhs = cond;
                                    simplified = true;
                                    continue;
                                }
                                if let Some(a) = swar_msb_spread_src(cur_lhs, cur_ty, &defs) {
                                    cur_lhs = a;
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
                        // Eliminate redundant identity selects (`x == K ? K : x` -> `x`, `x != K ? x : K` -> `x`,
                        // `x == y ? y : x` -> `x`, e.g. `#3 TyCtxt::mk_args` `cmp x0, #0; csel x9, xzr, x0, eq`!).
                        match defs.get(cur_cond.index()).copied() {
                            Some(DefInfo::ICmpImm(cty, ICmpOp::Eq, lhs, k))
                                if cty.bytes() == ty.bytes() && cty.bytes() > 0 =>
                            {
                                let lhs_base = match defs.get(lhs.index()).copied() {
                                    Some(DefInfo::Bitcast(s)) if f.val_ty(s).bytes() == cty.bytes() => s,
                                    _ => lhs,
                                };
                                let km = k & cty.mask_u64();
                                if (lhs == cur_fval || lhs_base == cur_fval)
                                    && matches!(
                                        defs.get(cur_tval.index()).copied(),
                                        Some(DefInfo::Const(ck)) if (ck & cty.mask_u64()) == km
                                    )
                                {
                                    repl[dst.index()] = cur_fval;
                                    changed = true;
                                    sel_skip = true;
                                    break;
                                }
                                // `b == 0 ? b : 1` -> `b` when `is_bool01(b)` (kills `cmp b, #0; csinc r, r, wzr, eq`!).
                                if km == 0
                                    && is_bool01(lhs, &defs, 4)
                                    && (lhs == cur_tval || lhs_base == cur_tval)
                                    && matches!(
                                        defs.get(cur_fval.index()).copied(),
                                        Some(DefInfo::Const(ck)) if (ck & cty.mask_u64()) == 1
                                    )
                                {
                                    repl[dst.index()] = cur_tval;
                                    changed = true;
                                    sel_skip = true;
                                    break;
                                }
                            }
                            Some(DefInfo::ICmpImm(cty, ICmpOp::Ne, lhs, k))
                                if cty.bytes() == ty.bytes() && cty.bytes() > 0 =>
                            {
                                let lhs_base = match defs.get(lhs.index()).copied() {
                                    Some(DefInfo::Bitcast(s)) if f.val_ty(s).bytes() == cty.bytes() => s,
                                    _ => lhs,
                                };
                                let km = k & cty.mask_u64();
                                if (lhs == cur_tval || lhs_base == cur_tval)
                                    && matches!(
                                        defs.get(cur_fval.index()).copied(),
                                        Some(DefInfo::Const(ck)) if (ck & cty.mask_u64()) == km
                                    )
                                {
                                    repl[dst.index()] = cur_tval;
                                    changed = true;
                                    sel_skip = true;
                                    break;
                                }
                            }
                            Some(DefInfo::ICmp(cty, ICmpOp::Eq, a, b))
                                if cty.bytes() == ty.bytes() && cty.bytes() > 0 =>
                            {
                                let a_base = match defs.get(a.index()).copied() {
                                    Some(DefInfo::Bitcast(s)) if f.val_ty(s).bytes() == cty.bytes() => s,
                                    _ => a,
                                };
                                let b_base = match defs.get(b.index()).copied() {
                                    Some(DefInfo::Bitcast(s)) if f.val_ty(s).bytes() == cty.bytes() => s,
                                    _ => b,
                                };
                                if ((cur_tval == a || cur_tval == a_base) && (cur_fval == b || cur_fval == b_base))
                                    || ((cur_tval == b || cur_tval == b_base) && (cur_fval == a || cur_fval == a_base))
                                {
                                    repl[dst.index()] = cur_fval;
                                    changed = true;
                                    sel_skip = true;
                                    break;
                                }
                            }
                            Some(DefInfo::ICmp(cty, ICmpOp::Ne, a, b))
                                if cty.bytes() == ty.bytes() && cty.bytes() > 0 =>
                            {
                                let a_base = match defs.get(a.index()).copied() {
                                    Some(DefInfo::Bitcast(s)) if f.val_ty(s).bytes() == cty.bytes() => s,
                                    _ => a,
                                };
                                let b_base = match defs.get(b.index()).copied() {
                                    Some(DefInfo::Bitcast(s)) if f.val_ty(s).bytes() == cty.bytes() => s,
                                    _ => b,
                                };
                                if ((cur_tval == a || cur_tval == a_base) && (cur_fval == b || cur_fval == b_base))
                                    || ((cur_tval == b || cur_tval == b_base) && (cur_fval == a || cur_fval == a_base))
                                {
                                    repl[dst.index()] = cur_tval;
                                    changed = true;
                                    sel_skip = true;
                                    break;
                                }
                            }
                            _ => {}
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
                    // Collapse `0/1` boolean `Select` identities & double-negations (`#2246` §A.3 & §B.1):
                    // - `Select(I8, b, 1, 0) | Select(I8, b, 1, b) | Select(I8, b, b, 0)` -> `b`
                    // - `Select(I16|I32|I64, b, 1, 0)` -> `ZExt(b)`
                    // - `Select(ty, ICmp(op), 0, 1)` -> `ICmp(op.invert())` (+ `ZExt` when wider than `I8`)
                    if is_bool01(cur_cond, &defs, 4)
                        && f.val_ty(cur_cond) == Ty::I8
                        && matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64)
                    {
                        let tmask = ty.mask_u64();
                        let tc = match defs.get(cur_tval.index()).copied() {
                            Some(DefInfo::Const(c)) => Some(c & tmask),
                            _ => None,
                        };
                        let fc = match defs.get(cur_fval.index()).copied() {
                            Some(DefInfo::Const(c)) => Some(c & tmask),
                            _ => None,
                        };
                        if ty == Ty::I8
                            && ((tc == Some(1) && (fc == Some(0) || cur_fval == cur_cond))
                                || (cur_tval == cur_cond && fc == Some(0)))
                        {
                            repl[dst.index()] = cur_cond;
                            changed = true;
                            continue;
                        }
                        if ty != Ty::I8 && tc == Some(1) && fc == Some(0) {
                            inst = Inst::ZExt { dst, dst_ty: ty, src_ty: Ty::I8, src: cur_cond };
                            changed = true;
                            sel_changed = false;
                        } else if tc == Some(0) && fc == Some(1) {
                            match defs.get(cur_cond.index()).copied() {
                                Some(DefInfo::ICmp(cty, cop, a, b)) => {
                                    if ty == Ty::I8 {
                                        inst = Inst::ICmp { dst, ty: cty, op: cop.invert(), lhs: a, rhs: b };
                                    } else {
                                        let inv = f.new_val(Ty::I8);
                                        defs.resize(f.val_ty.len(), DefInfo::None);
                                        use_cnt.resize(f.val_ty.len(), 1);
                                        while repl.len() < f.val_ty.len() {
                                    let idx = repl.len() as u32;
                                    repl.push(Val(idx));
                                }
                                        let inv_inst = Inst::ICmp { dst: inv, ty: cty, op: cop.invert(), lhs: a, rhs: b };
                                        record_def(&inv_inst, &mut defs);
                                        out.push(inv_inst);
                                        inst = Inst::ZExt { dst, dst_ty: ty, src_ty: Ty::I8, src: inv };
                                    }
                                    changed = true;
                                    sel_changed = false;
                                }
                                Some(DefInfo::ICmpImm(cty, cop, a, ci)) => {
                                    if ty == Ty::I8 {
                                        inst = Inst::ICmpImm { dst, ty: cty, op: cop.invert(), lhs: a, imm: ci };
                                    } else {
                                        let inv = f.new_val(Ty::I8);
                                        defs.resize(f.val_ty.len(), DefInfo::None);
                                        use_cnt.resize(f.val_ty.len(), 1);
                                        while repl.len() < f.val_ty.len() {
                                    let idx = repl.len() as u32;
                                    repl.push(Val(idx));
                                }
                                        let inv_inst = Inst::ICmpImm { dst: inv, ty: cty, op: cop.invert(), lhs: a, imm: ci };
                                        record_def(&inv_inst, &mut defs);
                                        out.push(inv_inst);
                                        inst = Inst::ZExt { dst, dst_ty: ty, src_ty: Ty::I8, src: inv };
                                    }
                                    changed = true;
                                    sel_changed = false;
                                }
                                _ => {}
                            }
                        }
                    }
                    // Algebraic `min`/`max`/`clamp` identities & absorption (`min(x, MAX) -> x`, `max(x, 0) -> x`,
                    // `min(min(x, k1), k2) -> min(x, k1)` when `k1 <= k2`, `min(max(a, b), a) -> a`, etc.)!
                    if matches!(inst, Inst::Select { .. })
                        && let Some(mm) = match_minmax_imm_parts(ty, cur_cond, cur_tval, cur_fval, &defs)
                    {
                        let mask = ty.mask_u64();
                        let s_min = if ty.bits() == 64 { i64::MIN } else { -(1i64 << (ty.bits() - 1)) };
                        let s_max = if ty.bits() == 64 { i64::MAX } else { (1i64 << (ty.bits() - 1)) - 1 };
                        let mm_fold: Option<Result<Val, u64>> = match mm {
                            MinMaxImm::UMin(_, 0) => Some(Err(0)),
                            MinMaxImm::UMin(x, k) if k == mask => Some(Ok(x)),
                            MinMaxImm::UMax(x, 0) => Some(Ok(x)),
                            MinMaxImm::UMax(_, k) if k == mask => Some(Err(mask)),
                            MinMaxImm::SMin(_, s) if s == s_min => Some(Err((s_min as u64) & mask)),
                            MinMaxImm::SMin(x, s) if s == s_max => Some(Ok(x)),
                            MinMaxImm::SMax(x, s) if s == s_min => Some(Ok(x)),
                            MinMaxImm::SMax(_, s) if s == s_max => Some(Err((s_max as u64) & mask)),
                            MinMaxImm::UMin(x, k2) => match match_minmax_imm_val(ty, x, &defs) {
                                Some(MinMaxImm::UMin(_, k1)) if k1 <= k2 => Some(Ok(x)),
                                Some(MinMaxImm::UMax(_, lo)) if lo >= k2 => Some(Err(k2)),
                                _ => None,
                            },
                            MinMaxImm::UMax(x, k2) => match match_minmax_imm_val(ty, x, &defs) {
                                Some(MinMaxImm::UMax(_, k1)) if k1 >= k2 => Some(Ok(x)),
                                Some(MinMaxImm::UMin(_, hi)) if hi <= k2 => Some(Err(k2)),
                                _ => None,
                            },
                            MinMaxImm::SMin(x, s2) => match match_minmax_imm_val(ty, x, &defs) {
                                Some(MinMaxImm::SMin(_, s1)) if s1 <= s2 => Some(Ok(x)),
                                Some(MinMaxImm::SMax(_, lo)) if lo >= s2 => Some(Err((s2 as u64) & mask)),
                                _ => None,
                            },
                            MinMaxImm::SMax(x, s2) => match match_minmax_imm_val(ty, x, &defs) {
                                Some(MinMaxImm::SMax(_, s1)) if s1 >= s2 => Some(Ok(x)),
                                Some(MinMaxImm::SMin(_, hi)) if hi <= s2 => Some(Err((s2 as u64) & mask)),
                                _ => None,
                            },
                        };
                        match mm_fold {
                            Some(Ok(v)) => {
                                repl[dst.index()] = v;
                                changed = true;
                                continue;
                            }
                            Some(Err(c)) => {
                                inst = Inst::Const { dst, ty, val: c };
                                changed = true;
                                sel_changed = false;
                            }
                            None => {}
                        }
                    } else if let Some(mb) = match_minmax_bin_parts(ty, cur_cond, cur_tval, cur_fval, &defs) {
                        let fold_val = match mb {
                            MinMaxBin::UMin(x, y) => {
                                if matches!(match_minmax_bin_val(ty, x, &defs), Some(MinMaxBin::UMin(a, b)) if y == a || y == b) {
                                    Some(x)
                                } else if matches!(match_minmax_bin_val(ty, y, &defs), Some(MinMaxBin::UMin(a, b)) if x == a || x == b) {
                                    Some(y)
                                } else if matches!(match_minmax_bin_val(ty, x, &defs), Some(MinMaxBin::UMax(a, b)) if y == a || y == b) {
                                    Some(y)
                                } else if matches!(match_minmax_bin_val(ty, y, &defs), Some(MinMaxBin::UMax(a, b)) if x == a || x == b) {
                                    Some(x)
                                } else {
                                    None
                                }
                            }
                            MinMaxBin::UMax(x, y) => {
                                if matches!(match_minmax_bin_val(ty, x, &defs), Some(MinMaxBin::UMax(a, b)) if y == a || y == b) {
                                    Some(x)
                                } else if matches!(match_minmax_bin_val(ty, y, &defs), Some(MinMaxBin::UMax(a, b)) if x == a || x == b) {
                                    Some(y)
                                } else if matches!(match_minmax_bin_val(ty, x, &defs), Some(MinMaxBin::UMin(a, b)) if y == a || y == b) {
                                    Some(y)
                                } else if matches!(match_minmax_bin_val(ty, y, &defs), Some(MinMaxBin::UMin(a, b)) if x == a || x == b) {
                                    Some(x)
                                } else {
                                    None
                                }
                            }
                            MinMaxBin::SMin(x, y) => {
                                if matches!(match_minmax_bin_val(ty, x, &defs), Some(MinMaxBin::SMin(a, b)) if y == a || y == b) {
                                    Some(x)
                                } else if matches!(match_minmax_bin_val(ty, y, &defs), Some(MinMaxBin::SMin(a, b)) if x == a || x == b) {
                                    Some(y)
                                } else if matches!(match_minmax_bin_val(ty, x, &defs), Some(MinMaxBin::SMax(a, b)) if y == a || y == b) {
                                    Some(y)
                                } else if matches!(match_minmax_bin_val(ty, y, &defs), Some(MinMaxBin::SMax(a, b)) if x == a || x == b) {
                                    Some(x)
                                } else {
                                    None
                                }
                            }
                            MinMaxBin::SMax(x, y) => {
                                if matches!(match_minmax_bin_val(ty, x, &defs), Some(MinMaxBin::SMax(a, b)) if y == a || y == b) {
                                    Some(x)
                                } else if matches!(match_minmax_bin_val(ty, y, &defs), Some(MinMaxBin::SMax(a, b)) if x == a || x == b) {
                                    Some(y)
                                } else if matches!(match_minmax_bin_val(ty, x, &defs), Some(MinMaxBin::SMin(a, b)) if y == a || y == b) {
                                    Some(y)
                                } else if matches!(match_minmax_bin_val(ty, y, &defs), Some(MinMaxBin::SMin(a, b)) if x == a || x == b) {
                                    Some(x)
                                } else {
                                    None
                                }
                            }
                        };
                        if let Some(v) = fold_val {
                            repl[dst.index()] = v;
                            changed = true;
                            continue;
                        }
                    }
                    if matches!(inst, Inst::Select { .. })
                        && ty == Ty::I8
                        && f.val_ty(cur_cond) == Ty::I8
                        && is_bool01(cur_cond, &defs, 4)
                    {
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
                    } else if let Some(DefInfo::Select(cond, tval, fval)) = defs.get(src.index()).copied()
                        && dst_ty.is_scalar_gpr()
                        && src_ty.is_scalar_gpr()
                        && let (Some(DefInfo::Const(a1)), Some(DefInfo::Const(a2))) =
                            (defs.get(tval.index()).copied(), defs.get(fval.index()).copied())
                    {
                        let v1 = (a1 & src_ty.mask_u64()) & dst_ty.mask_u64();
                        let v2 = (a2 & src_ty.mask_u64()) & dst_ty.mask_u64();
                        if v1 == v2 {
                            inst = Inst::Const { dst, ty: dst_ty, val: v1 };
                            changed = true;
                        } else if use_cnt[src.index()] <= 1 || (v1 <= 0xFFFF && v2 <= 0xFFFF) {
                            let k1 = f.new_val(dst_ty);
                            let k2 = f.new_val(dst_ty);
                            defs.resize(f.val_ty.len(), DefInfo::None);
                            use_cnt.resize(f.val_ty.len(), 1);
                            while repl.len() < f.val_ty.len() {
                                    let idx = repl.len() as u32;
                                    repl.push(Val(idx));
                                }
                            repl[k1.index()] = k1;
                            repl[k2.index()] = k2;
                            defs[k1.index()] = DefInfo::Const(v1);
                            defs[k2.index()] = DefInfo::Const(v2);
                            out.push(Inst::Const { dst: k1, ty: dst_ty, val: v1 });
                            out.push(Inst::Const { dst: k2, ty: dst_ty, val: v2 });
                            inst = Inst::Select { dst, ty: dst_ty, cond, tval: k1, fval: k2 };
                            changed = true;
                        }
                    }
                }
                Inst::Bitcast { dst, dst_ty, src } => {
                    if f.val_ty.get(src.index()).copied() == Some(dst_ty) {
                        repl[dst.index()] = src;
                        changed = true;
                        continue;
                    } else if let Some(DefInfo::Bitcast(orig)) = defs.get(src.index()).copied()
                        && f.val_ty.get(orig.index()).copied() == Some(dst_ty)
                    {
                        repl[dst.index()] = orig;
                        changed = true;
                        continue;
                    } else if dst_ty == Ty::Ptr
                        // (Not `Add`: of type `Ptr` that stays inside of an object, `Inst::address_step`.)
                        && let Some(DefInfo::BinImm(Ty::I64, op @ IntBinOp::Sub, lhs, imm)) =
                            defs.get(src.index()).copied()
                        && let Some(ptr_lhs) = unwrap_bitcast_to_ty(lhs, Ty::Ptr, &f.val_ty, &defs)
                    {
                        inst = Inst::IntBinImm { dst, ty: Ty::Ptr, op, lhs: ptr_lhs, imm };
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
                    } else if let Some(DefInfo::Select(cond, tval, fval)) = defs.get(src.index()).copied()
                        && dst_ty.is_scalar_gpr()
                        && src_ty.is_scalar_gpr()
                        && let (Some(DefInfo::Const(a1)), Some(DefInfo::Const(a2))) =
                            (defs.get(tval.index()).copied(), defs.get(fval.index()).copied())
                    {
                        let v1 = (crate::sccp::sext_i64(src_ty, a1) as u64) & dst_ty.mask_u64();
                        let v2 = (crate::sccp::sext_i64(src_ty, a2) as u64) & dst_ty.mask_u64();
                        if v1 == v2 {
                            inst = Inst::Const { dst, ty: dst_ty, val: v1 };
                            changed = true;
                        } else if use_cnt[src.index()] <= 1 || (v1 <= 0xFFFF && v2 <= 0xFFFF) {
                            let k1 = f.new_val(dst_ty);
                            let k2 = f.new_val(dst_ty);
                            defs.resize(f.val_ty.len(), DefInfo::None);
                            use_cnt.resize(f.val_ty.len(), 1);
                            while repl.len() < f.val_ty.len() {
                                    let idx = repl.len() as u32;
                                    repl.push(Val(idx));
                                }
                            repl[k1.index()] = k1;
                            repl[k2.index()] = k2;
                            defs[k1.index()] = DefInfo::Const(v1);
                            defs[k2.index()] = DefInfo::Const(v2);
                            out.push(Inst::Const { dst: k1, ty: dst_ty, val: v1 });
                            out.push(Inst::Const { dst: k2, ty: dst_ty, val: v2 });
                            inst = Inst::Select { dst, ty: dst_ty, cond, tval: k1, fval: k2 };
                            changed = true;
                        }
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
                        if let Some(DefInfo::Select(cond, tval, fval)) = defs.get(cur_src.index()).copied()
                            && dst_ty.is_scalar_gpr()
                            && cur_src_ty.is_scalar_gpr()
                            && let (Some(DefInfo::Const(a1)), Some(DefInfo::Const(a2))) =
                                (defs.get(tval.index()).copied(), defs.get(fval.index()).copied())
                        {
                            let v1 = a1 & dst_ty.mask_u64();
                            let v2 = a2 & dst_ty.mask_u64();
                            if v1 == v2 {
                                inst = Inst::Const { dst, ty: dst_ty, val: v1 };
                                changed = true;
                                rewritten = true;
                                break;
                            } else if use_cnt[cur_src.index()] <= 1 || (v1 <= 0xFFFF && v2 <= 0xFFFF) {
                                let k1 = f.new_val(dst_ty);
                                let k2 = f.new_val(dst_ty);
                                defs.resize(f.val_ty.len(), DefInfo::None);
                                use_cnt.resize(f.val_ty.len(), 1);
                                while repl.len() < f.val_ty.len() {
                                    let idx = repl.len() as u32;
                                    repl.push(Val(idx));
                                }
                                repl[k1.index()] = k1;
                                repl[k2.index()] = k2;
                                defs[k1.index()] = DefInfo::Const(v1);
                                defs[k2.index()] = DefInfo::Const(v2);
                                out.push(Inst::Const { dst: k1, ty: dst_ty, val: v1 });
                                out.push(Inst::Const { dst: k2, ty: dst_ty, val: v2 });
                                inst = Inst::Select { dst, ty: dst_ty, cond, tval: k1, fval: k2 };
                                changed = true;
                                rewritten = true;
                                break;
                            }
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
                Inst::VecSplat { dst, elem: VecElem::I64, src } => {
                    if let Some(DefInfo::VecExtract(VecElem::I64, vec, 0)) = defs.get(src.index()).copied()
                        && matches!(defs.get(vec.index()).copied(), Some(DefInfo::VecDup64))
                    {
                        repl[dst.index()] = vec;
                        changed = true;
                        continue;
                    }
                }
                Inst::PtrIdx { dst, base, idx, scale } => {
                    if let Some(DefInfo::Const(c)) = defs.get(idx.index()).copied() {
                        let byte_off = c.wrapping_shl(scale as u32);
                        if byte_off == 0 {
                            repl[dst.index()] = base;
                            changed = true;
                            continue;
                        }
                        inst = Inst::IntBinImm { dst, ty: Ty::Ptr, op: IntBinOp::Add, lhs: base, imm: byte_off };
                        changed = true;
                    } else if scale == 0
                        && let Some(DefInfo::Sub(sty, b, a)) = defs.get(idx.index()).copied()
                        && matches!(sty, Ty::I64 | Ty::Ptr)
                        && strip_bc64(a, &defs, &f.val_ty) == strip_bc64(base, &defs, &f.val_ty)
                    {
                        // `DroplessArena` bump identity: `ptr.byte_offset((aligned as isize) - (ptr as isize)) == aligned`!
                        if f.val_ty(b) == Ty::Ptr {
                            repl[dst.index()] = b;
                            changed = true;
                            continue;
                        }
                        inst = Inst::Bitcast { dst, dst_ty: Ty::Ptr, src: b };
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
                } else if let Some(DefInfo::Select(cond, tval, fval)) = defs.get(lhs.index()).copied()
                    && let (Some(DefInfo::Const(a1)), Some(DefInfo::Const(a2))) =
                        (defs.get(tval.index()).copied(), defs.get(fval.index()).copied())
                    && let (Some(v1), Some(v2)) = (fold_int_bin(ty, op, a1, c), fold_int_bin(ty, op, a2, c))
                    && (v1 == v2 || use_cnt[lhs.index()] <= 1 || (v1 <= 0xFFFF && v2 <= 0xFFFF))
                {
                    // 1b. Distribute `IntBinImm(op, Select(cond, Const(a1), Const(a2)), c)` -> `Const` or `Select`
                    //     (collapses packed `Option`/`Result` tag extractions like `LShr(Select(c, 0, 1<<32|v), 32)`!).
                    if v1 == v2 {
                        inst = Inst::Const { dst, ty, val: v1 };
                    } else {
                        let k1 = f.new_val(ty);
                        let k2 = f.new_val(ty);
                        defs.resize(f.val_ty.len(), DefInfo::None);
                        use_cnt.resize(f.val_ty.len(), 1);
                        while repl.len() < f.val_ty.len() {
                                    let idx = repl.len() as u32;
                                    repl.push(Val(idx));
                                }
                        repl[k1.index()] = k1;
                        repl[k2.index()] = k2;
                        defs[k1.index()] = DefInfo::Const(v1);
                        defs[k2.index()] = DefInfo::Const(v2);
                        out.push(Inst::Const { dst: k1, ty, val: v1 });
                        out.push(Inst::Const { dst: k2, ty, val: v2 });
                        inst = Inst::Select { dst, ty, cond, tval: k1, fval: k2 };
                    }
                    changed = true;
                } else {
                    // 2. Reassociate `(x op c1) op c2` when same associative op.
                    if let Some(DefInfo::BinImm(bty, bop, x, c1)) = defs.get(lhs.index()).copied()
                        && bty == ty
                    {
                        match (bop, op) {
                            // From inside of an object to somewhere (a `Sub` is no `Inst::address_step`), or back.
                            (IntBinOp::Add, IntBinOp::Sub) if ty == Ty::Ptr && (c > c1 || c1 > i64::MAX as u64) => {
                                inst = Inst::IntBinImm { dst, ty, op, lhs: x, imm: c.wrapping_sub(c1) };
                                changed = true;
                            }
                            (IntBinOp::Sub, IntBinOp::Add) if ty == Ty::Ptr && c == 0 => {
                                inst = Inst::IntBinImm { dst, ty, op: bop, lhs: x, imm: c1 };
                                changed = true;
                            }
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
                                } else if sh == 3 {
                                    // SWAR `ctz(a | (a - (a >> 7))) >> 3 == ctz(a) >> 3` (`ctz(x) = Clz(Rbit(x))`),
                                    // including optional `Trunc`/`ZExt` wrappers from Rust `trailing_zeros() as usize >> 3`.
                                    let ctz_of = |v: Val| -> Option<(Ty, Val)> {
                                        if let Some(DefInfo::Clz(cty, rv)) = defs.get(v.index()).copied()
                                            && let Some(DefInfo::Rbit(rty, m)) = defs.get(rv.index()).copied()
                                            && rty == cty
                                        {
                                            Some((cty, m))
                                        } else {
                                            None
                                        }
                                    };
                                    let ctz_chain = if let Some((cty, m)) = ctz_of(lhs)
                                        && cty == ty
                                    {
                                        swar_msb_spread_src(m, cty, &defs).map(|a| (cty, a, None, None))
                                    } else {
                                        match defs.get(lhs.index()).copied() {
                                            Some(DefInfo::Trunc(tty, inner)) if tty == ty => ctz_of(inner)
                                                .and_then(|(cty, m)| {
                                                    swar_msb_spread_src(m, cty, &defs)
                                                        .map(|a| (cty, a, Some(tty), None))
                                                }),
                                            Some(DefInfo::ZExt(zty, inner)) => {
                                                if let Some((cty, m)) = ctz_of(inner)
                                                    && cty == zty
                                                {
                                                    swar_msb_spread_src(m, cty, &defs)
                                                        .map(|a| (cty, a, None, Some(zty)))
                                                } else if let Some(DefInfo::Trunc(tty, inner2)) =
                                                    defs.get(inner.index()).copied()
                                                    && tty == zty
                                                {
                                                    ctz_of(inner2).and_then(|(cty, m)| {
                                                        swar_msb_spread_src(m, cty, &defs)
                                                            .map(|a| (cty, a, Some(tty), Some(zty)))
                                                    })
                                                } else {
                                                    None
                                                }
                                            }
                                            _ => None,
                                        }
                                    };
                                    if let Some((cty, a, trunc_ty, zext_src_ty)) = ctz_chain {
                                        let rb = f.new_val(cty);
                                        out.push(Inst::IntUn { dst: rb, ty: cty, op: IntUnOp::Rbit, src: a });
                                        let mut cur_v = f.new_val(cty);
                                        out.push(Inst::IntUn { dst: cur_v, ty: cty, op: IntUnOp::Clz, src: rb });
                                        if let Some(tty) = trunc_ty {
                                            let tv = f.new_val(tty);
                                            out.push(Inst::Trunc { dst: tv, dst_ty: tty, src_ty: cty, src: cur_v });
                                            cur_v = tv;
                                        }
                                        if let Some(zty) = zext_src_ty {
                                            let zv = f.new_val(ty);
                                            out.push(Inst::ZExt { dst: zv, dst_ty: ty, src_ty: zty, src: cur_v });
                                            cur_v = zv;
                                        }
                                        out.push(Inst::IntBinImm { dst, ty, op: IntBinOp::LShr, lhs: cur_v, imm: 3 });
                                        changed = true;
                                        emitted_multi = true;
                                    }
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
                                // SwissTable SWAR identity: `((a | (a - (a >> 7))) & M) == a` when `M = 0x8080...80`.
                                let swar_msb = match ty {
                                    Ty::I64 => 0x8080_8080_8080_8080u64,
                                    Ty::I32 => 0x8080_8080u64,
                                    _ => 0,
                                };
                                if swar_msb != 0
                                    && c == swar_msb
                                    && let Some(a) = swar_msb_spread_src(lhs, ty, &defs)
                                {
                                    repl[dst.index()] = a;
                                    changed = true;
                                    skip = true;
                                }
                                if !skip {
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
                            // (`MIN / -1` does not get here: the program tests for it.)
                            IntBinOp::SDiv if c == mask => {
                                inst = Inst::IntUn { dst, ty, op: IntUnOp::Neg, src: lhs };
                                changed = true;
                            }
                            IntBinOp::SRem if c == mask => {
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

            // Record simplified instruction into `defs` for downstream uses, plus intra-block deref non-zero facts.
            record_def(&inst, &mut defs);
            match inst {
                Inst::Load { ptr, off, .. }
                | Inst::Store { ptr, off, .. }
                | Inst::VecLoad { ptr, off, .. }
                | Inst::VecStore { ptr, off, .. }
                    if (0..4096).contains(&off) =>
                {
                    push_uniq_u32(&mut intra_nz, ptr.0);
                }
                Inst::MemCpy { dst, src, len } if len > 0 => {
                    push_uniq_u32(&mut intra_nz, dst.0);
                    push_uniq_u32(&mut intra_nz, src.0);
                }
                Inst::AtomicLoad { ptr, .. }
                | Inst::AtomicStore { ptr, .. }
                | Inst::AtomicRmw { ptr, .. }
                | Inst::AtomicCas { ptr, .. } => {
                    push_uniq_u32(&mut intra_nz, ptr.0);
                }
                Inst::Bitcast { dst, dst_ty, src }
                    if dst_ty.bytes() == f.val_ty(src).bytes() && intra_nz.contains(&src.0) =>
                {
                    push_uniq_u32(&mut intra_nz, dst.0);
                }
                ref i => {
                    if let Some((dst, base)) = i.address_step()
                        && is_known_nonzero(base, &f.val_ty, &defs, &block_nz, &intra_nz, bi, 4)
                    {
                        push_uniq_u32(&mut intra_nz, dst.0);
                    }
                }
            }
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
                if let Some(c) = fold_icmp_bitwise_imm(cur_ty, cur_op, cur_lhs, cur_imm, &defs) {
                    folded_const = Some(c);
                    break;
                }
                if let Some(mm) = match_minmax_imm_val(cur_ty, cur_lhs, &defs)
                    && let Some(mf) = fold_icmp_minmax_imm(cur_ty, cur_op, mm, cur_imm)
                {
                    match mf {
                        MinMaxCmpFold::Const(c) => {
                            folded_const = Some(c);
                            break;
                        }
                        MinMaxCmpFold::Cmp(nop, nx, nk) => {
                            cur_op = nop;
                            cur_lhs = nx;
                            cur_imm = nk;
                            term_changed = true;
                            continue;
                        }
                    }
                }
                if cur_ty.bytes() >= f.val_ty(cur_lhs).bytes()
                    && is_known_nonzero(cur_lhs, &f.val_ty, &defs, &block_nz, &intra_nz, bi, 4)
                {
                    match (cur_op, cur_imm) {
                        (ICmpOp::Eq | ICmpOp::ULe, 0) | (ICmpOp::ULt, 1) => {
                            folded_const = Some(0);
                            break;
                        }
                        (ICmpOp::Ne | ICmpOp::UGt, 0) | (ICmpOp::UGe, 1) => {
                            folded_const = Some(1);
                            break;
                        }
                        _ => {}
                    }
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
                    // (The cast between pointer and integer around an `Option<&T>`.)
                    if let Some(DefInfo::Bitcast(inner)) = defs.get(cur_lhs.index()).copied()
                        && cur_ty.bytes() == 8
                        && matches!(f.val_ty(inner), Ty::Ptr | Ty::I64)
                    {
                        cur_ty = f.val_ty(inner);
                        cur_lhs = inner;
                        continue;
                    }
                    if let Some(DefInfo::Select(cond, tval, fval)) = defs.get(cur_lhs.index()).copied() {
                        let f_zero = matches!(defs.get(fval.index()).copied(), Some(DefInfo::Const(0)));
                        let t_zero = matches!(defs.get(tval.index()).copied(), Some(DefInfo::Const(0)));
                        if f_zero && is_known_nonzero(tval, &f.val_ty, &defs, &block_nz, &intra_nz, bi, 4) {
                            cur_ty = f.val_ty(cond);
                            cur_lhs = cond;
                            term_changed = true;
                            continue;
                        } else if t_zero && is_known_nonzero(fval, &f.val_ty, &defs, &block_nz, &intra_nz, bi, 4) {
                            cur_ty = f.val_ty(cond);
                            cur_op = cur_op.invert();
                            cur_lhs = cond;
                            term_changed = true;
                            continue;
                        }
                    }
                    if let Some((val, cond)) = match_neg_mask(cur_lhs, &defs)
                        && is_known_nonzero(val, &f.val_ty, &defs, &block_nz, &intra_nz, bi, 4)
                    {
                        cur_ty = f.val_ty(cond);
                        cur_lhs = cond;
                        term_changed = true;
                        continue;
                    }
                    if let Some(a) = swar_msb_spread_src(cur_lhs, cur_ty, &defs) {
                        cur_lhs = a;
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
                if f.val_ty(cur_cond) == Ty::I8
                    && is_known_nonzero(cur_cond, &f.val_ty, &defs, &block_nz, &intra_nz, bi, 4)
                {
                    folded_target = Some(cur_then);
                    break;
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
    (changed, cfg_changed)
}

#[derive(Clone, Copy)]
enum DomCmpFact {
    Bin(Ty, ICmpOp, Val, Val),
    Imm(Ty, ICmpOp, Val, u64),
}

#[inline]
fn fact_implies_bin(fact_op: ICmpOp, q_op: ICmpOp) -> Option<bool> {
    if fact_op == q_op {
        return Some(true);
    }
    if fact_op == q_op.invert() {
        return Some(false);
    }
    match fact_op {
        ICmpOp::Eq => match q_op {
            ICmpOp::ULe | ICmpOp::UGe | ICmpOp::SLe | ICmpOp::SGe => Some(true),
            ICmpOp::ULt | ICmpOp::UGt | ICmpOp::SLt | ICmpOp::SGt | ICmpOp::Ne => Some(false),
            _ => None,
        },
        ICmpOp::ULt => match q_op {
            ICmpOp::ULe | ICmpOp::Ne => Some(true),
            ICmpOp::UGe | ICmpOp::UGt | ICmpOp::Eq => Some(false),
            _ => None,
        },
        ICmpOp::UGt => match q_op {
            ICmpOp::UGe | ICmpOp::Ne => Some(true),
            ICmpOp::ULe | ICmpOp::ULt | ICmpOp::Eq => Some(false),
            _ => None,
        },
        ICmpOp::SLt => match q_op {
            ICmpOp::SLe | ICmpOp::Ne => Some(true),
            ICmpOp::SGe | ICmpOp::SGt | ICmpOp::Eq => Some(false),
            _ => None,
        },
        ICmpOp::SGt => match q_op {
            ICmpOp::SGe | ICmpOp::Ne => Some(true),
            ICmpOp::SLe | ICmpOp::SLt | ICmpOp::Eq => Some(false),
            _ => None,
        },
        _ => None,
    }
}

#[inline]
fn fact_implies_imm(ty: Ty, fact_op: ICmpOp, fk: u64, q_op: ICmpOp, qk: u64) -> Option<bool> {
    if fact_op == ICmpOp::Eq {
        return fold_icmp(ty, q_op, fk, qk).map(|r| r != 0);
    }
    if fk == qk
        && let Some(r) = fact_implies_bin(fact_op, q_op)
    {
        return Some(r);
    }
    let mask = ty.mask_u64();
    match fact_op {
        ICmpOp::ULt => match q_op {
            ICmpOp::ULt if qk >= fk => Some(true),
            ICmpOp::UGe | ICmpOp::Eq if qk >= fk => Some(false),
            ICmpOp::Ne if qk >= fk => Some(true),
            ICmpOp::ULe if fk > 0 && qk >= fk - 1 => Some(true),
            ICmpOp::UGt if fk > 0 && qk >= fk - 1 => Some(false),
            _ => None,
        },
        ICmpOp::ULe => match q_op {
            ICmpOp::ULe if qk >= fk => Some(true),
            ICmpOp::UGt if qk >= fk => Some(false),
            ICmpOp::ULt | ICmpOp::Ne if qk > fk => Some(true),
            ICmpOp::UGe | ICmpOp::Eq if qk > fk => Some(false),
            _ => None,
        },
        ICmpOp::UGe => match q_op {
            ICmpOp::UGe if qk <= fk => Some(true),
            ICmpOp::ULt if qk <= fk => Some(false),
            ICmpOp::UGt | ICmpOp::Ne if qk < fk => Some(true),
            ICmpOp::ULe | ICmpOp::Eq if qk < fk => Some(false),
            _ => None,
        },
        ICmpOp::UGt => match q_op {
            ICmpOp::UGt if qk <= fk => Some(true),
            ICmpOp::ULe | ICmpOp::Eq if qk <= fk => Some(false),
            ICmpOp::Ne if qk <= fk => Some(true),
            ICmpOp::UGe if fk < mask && qk <= fk + 1 => Some(true),
            ICmpOp::ULt if fk < mask && qk <= fk + 1 => Some(false),
            _ => None,
        },
        ICmpOp::SLt | ICmpOp::SLe | ICmpOp::SGe | ICmpOp::SGt => {
            let (smin, smax) = signed_ty_bounds(ty);
            let sf = sext_ty_i64(fk, ty);
            let sq = sext_ty_i64(qk, ty);
            match fact_op {
                ICmpOp::SLt => match q_op {
                    ICmpOp::SLt if sq >= sf => Some(true),
                    ICmpOp::SGe | ICmpOp::Eq if sq >= sf => Some(false),
                    ICmpOp::Ne if sq >= sf => Some(true),
                    ICmpOp::SLe if sf > smin && sq >= sf - 1 => Some(true),
                    ICmpOp::SGt if sf > smin && sq >= sf - 1 => Some(false),
                    _ => None,
                },
                ICmpOp::SLe => match q_op {
                    ICmpOp::SLe if sq >= sf => Some(true),
                    ICmpOp::SGt if sq >= sf => Some(false),
                    ICmpOp::SLt | ICmpOp::Ne if sq > sf => Some(true),
                    ICmpOp::SGe | ICmpOp::Eq if sq > sf => Some(false),
                    _ => None,
                },
                ICmpOp::SGe => match q_op {
                    ICmpOp::SGe if sq <= sf => Some(true),
                    ICmpOp::SLt if sq <= sf => Some(false),
                    ICmpOp::SGt | ICmpOp::Ne if sq < sf => Some(true),
                    ICmpOp::SLe | ICmpOp::Eq if sq < sf => Some(false),
                    _ => None,
                },
                ICmpOp::SGt => match q_op {
                    ICmpOp::SGt if sq <= sf => Some(true),
                    ICmpOp::SLe | ICmpOp::Eq if sq <= sf => Some(false),
                    ICmpOp::Ne if sq <= sf => Some(true),
                    ICmpOp::SGe if sf < smax && sq <= sf + 1 => Some(true),
                    ICmpOp::SLt if sf < smax && sq <= sf + 1 => Some(false),
                    _ => None,
                },
                _ => None,
            }
        }
        _ => None,
    }
}

#[inline]
fn eval_bin_direct(facts: &[DomCmpFact], ty: Ty, q_op: ICmpOp, ql: Val, qr: Val) -> Option<bool> {
    for &fact in facts.iter().rev() {
        if let DomCmpFact::Bin(fty, fop, fl, fr) = fact
            && fty == ty
        {
            if fl == ql && fr == qr {
                if let Some(r) = fact_implies_bin(fop, q_op) {
                    return Some(r);
                }
            } else if fl == qr && fr == ql {
                if let Some(r) = fact_implies_bin(fop, q_op.swap()) {
                    return Some(r);
                }
            }
        }
    }
    None
}

#[inline]
fn eval_bin_against_facts(facts: &[DomCmpFact], ty: Ty, q_op: ICmpOp, ql: Val, qr: Val) -> Option<bool> {
    if let Some(r) = eval_bin_direct(facts, ty, q_op, ql, qr) {
        return Some(r);
    }
    // 1-hop equality substitution (`a == b` -> e.g. `assert_eq!(a.len(), b.len())` unlocks `b[i]` after `i < a.len()`)
    // and 1-hop unsigned transitivity (`ql <u mid && mid <=u qr` -> `ql <u qr`).
    for &fact in facts.iter().rev() {
        let DomCmpFact::Bin(fty, fop, fl, fr) = fact else { continue };
        if fty != ty {
            continue;
        }
        if fop == ICmpOp::Eq {
            if fl == ql && fr != ql {
                if let Some(r) = eval_bin_direct(facts, ty, q_op, fr, qr) {
                    return Some(r);
                }
            } else if fr == ql && fl != ql {
                if let Some(r) = eval_bin_direct(facts, ty, q_op, fl, qr) {
                    return Some(r);
                }
            } else if fl == qr && fr != qr {
                if let Some(r) = eval_bin_direct(facts, ty, q_op, ql, fr) {
                    return Some(r);
                }
            } else if fr == qr && fl != qr {
                if let Some(r) = eval_bin_direct(facts, ty, q_op, ql, fl) {
                    return Some(r);
                }
            }
        } else if matches!(q_op, ICmpOp::ULt | ICmpOp::ULe | ICmpOp::UGe | ICmpOp::UGt | ICmpOp::Eq | ICmpOp::Ne) {
            let mid = match fop {
                ICmpOp::ULt if fl == ql => Some(fr),
                ICmpOp::UGt if fr == ql => Some(fl),
                _ => None,
            };
            if let Some(m) = mid
                && eval_bin_direct(facts, ty, ICmpOp::ULe, m, qr) == Some(true)
            {
                return fact_implies_bin(ICmpOp::ULt, q_op);
            }
            let mid_rev = match fop {
                ICmpOp::ULt if fl == qr => Some(fr),
                ICmpOp::UGt if fr == qr => Some(fl),
                _ => None,
            };
            if let Some(m) = mid_rev
                && eval_bin_direct(facts, ty, ICmpOp::ULe, m, ql) == Some(true)
            {
                return fact_implies_bin(ICmpOp::UGt, q_op);
            }
        }
    }
    None
}

#[inline]
fn eval_imm_against_facts(facts: &[DomCmpFact], ty: Ty, q_op: ICmpOp, ql: Val, qk: u64) -> Option<bool> {
    let qk = qk & ty.mask_u64();
    for &fact in facts.iter().rev() {
        if let DomCmpFact::Imm(fty, fop, fl, fk) = fact
            && fty == ty
            && fl == ql
            && let Some(r) = fact_implies_imm(ty, fop, fk, q_op, qk)
        {
            return Some(r);
        }
    }
    None
}

/// Evaluates `ql <q_op> qk` using unsigned known upper bound `max_u[ql]` (sound for all `[0, max_u]` ranges:
/// `AndImm`, `ZExt(I8/I16/I32)`, `Trunc`, `LShrImm`, `URem`, `ICmp`, `Select`, `Const`).
#[inline]
fn eval_imm_against_max_u(max_u: &[u64], ty: Ty, q_op: ICmpOp, ql: Val, qk: u64) -> Option<bool> {
    let mask = ty.mask_u64();
    if mask == 0 {
        return None;
    }
    let umax = max_u.get(ql.index()).copied().unwrap_or(mask) & mask;
    if umax >= mask {
        return None;
    }
    let qk = qk & mask;
    match q_op {
        ICmpOp::ULt if umax < qk => Some(true),
        ICmpOp::UGe if umax < qk => Some(false),
        ICmpOp::ULe if umax <= qk => Some(true),
        ICmpOp::UGt if umax <= qk => Some(false),
        ICmpOp::Eq if umax < qk => Some(false),
        ICmpOp::Ne if umax < qk => Some(true),
        ICmpOp::SLt | ICmpOp::SLe | ICmpOp::SGt | ICmpOp::SGe => {
            let smax = mask >> 1;
            if umax <= smax {
                if qk <= smax {
                    match q_op {
                        ICmpOp::SLt if umax < qk => Some(true),
                        ICmpOp::SGe if umax < qk => Some(false),
                        ICmpOp::SLe if umax <= qk => Some(true),
                        ICmpOp::SGt if umax <= qk => Some(false),
                        _ => None,
                    }
                } else {
                    Some(matches!(q_op, ICmpOp::SGt | ICmpOp::SGe))
                }
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Compact inline symbolic unsigned upper bounds for a single SSA value:
/// - `ubs[..len]`: `(bound_val, strict_lt)` where `strict_lt == true` means `v <u bound_val`, else `v <=u bound_val`.
/// - `sub1_of`: if valid, `v == sub1_of - 1` (so whenever `sub1_of != 0`, `v <u sub1_of`!).
/// - `add1_of`: if valid, `v == add1_of + 1` (so whenever `add1_of <u qr`, `v <=u qr` without wrapping!).
#[derive(Clone, Copy)]
struct SymUb {
    ubs: [(Val, bool); 2],
    len: u8,
    sub1_of: Val,
    add1_of: Val,
}

impl Default for SymUb {
    #[inline]
    fn default() -> Self {
        Self { ubs: [(Val::INVALID, false); 2], len: 0, sub1_of: Val::INVALID, add1_of: Val::INVALID }
    }
}

impl SymUb {
    #[inline]
    fn push(&mut self, bound: Val, strict: bool) {
        if !bound.is_valid() {
            return;
        }
        let n = self.len as usize;
        for i in 0..n {
            if self.ubs[i].0 == bound {
                self.ubs[i].1 |= strict;
                return;
            }
        }
        if n < 2 {
            self.ubs[n] = (bound, strict);
            self.len += 1;
        }
    }
}

#[inline]
fn is_nonzero_in_facts(facts: &[DomCmpFact], const_val: &[Option<u64>], ty: Ty, v: Val) -> bool {
    let mask = ty.mask_u64();
    if mask == 0 {
        return false;
    }
    if const_val.get(v.index()).copied().flatten().is_some_and(|c| (c & mask) != 0) {
        return true;
    }
    if eval_imm_against_facts(facts, ty, ICmpOp::Ne, v, 0) == Some(true) {
        return true;
    }
    for &fact in facts.iter().rev() {
        if let DomCmpFact::Bin(fty, fop, fl, fr) = fact
            && fty == ty
            && ((fop == ICmpOp::ULt && fr == v) || (fop == ICmpOp::UGt && fl == v))
        {
            return true;
        }
    }
    false
}

/// Proves `ql <u qr` (`Some(ULt)`) or `ql <=u qr` (`Some(ULe)`) via symbolic upper bounds (`And`, `URem`,
/// `LShr`, `UDiv`, `Sub 1`, `min`-`Select`) and dominating facts (bounded depth `<= 2`).
fn prove_u_rel(
    facts: &[DomCmpFact],
    const_val: &[Option<u64>],
    defs: &[DefInfo],
    sym_ub: &[SymUb],
    ty: Ty,
    ql: Val,
    qr: Val,
    depth: u8,
) -> Option<ICmpOp> {
    if eval_bin_against_facts(facts, ty, ICmpOp::ULt, ql, qr) == Some(true) {
        return Some(ICmpOp::ULt);
    }
    let ub = sym_ub.get(ql.index()).copied().unwrap_or_default();
    if ub.sub1_of == qr && is_nonzero_in_facts(facts, const_val, ty, qr) {
        return Some(ICmpOp::ULt);
    }
    // Also handle `ql == base - 1` with `base <=u qr` and `base != 0` -> `ql <u base <=u qr`!
    if ub.sub1_of.is_valid()
        && ub.sub1_of != qr
        && is_nonzero_in_facts(facts, const_val, ty, ub.sub1_of)
        && eval_bin_against_facts(facts, ty, ICmpOp::ULe, ub.sub1_of, qr) == Some(true)
    {
        return Some(ICmpOp::ULt);
    }
    // Also handle `ql == base + 1` with `base <u qr` -> `ql <=u qr` without wrapping (kills `&slice[..i + 1]` / `&slice[i + 1..]`!).
    let mut best: Option<ICmpOp> = None;
    if ub.add1_of.is_valid()
        && (eval_bin_against_facts(facts, ty, ICmpOp::ULt, ub.add1_of, qr) == Some(true)
            || (depth < 2
                && prove_u_rel(facts, const_val, defs, sym_ub, ty, ub.add1_of, qr, depth + 1)
                    == Some(ICmpOp::ULt)))
    {
        best = Some(ICmpOp::ULe);
    }
    for i in 0..ub.len as usize {
        let (u, strict) = ub.ubs[i];
        if u == qr {
            if strict {
                return Some(ICmpOp::ULt);
            }
            best = Some(ICmpOp::ULe);
            continue;
        }
        if strict {
            if eval_bin_against_facts(facts, ty, ICmpOp::ULe, u, qr) == Some(true) {
                return Some(ICmpOp::ULt);
            }
            if depth < 2
                && let Some(ICmpOp::ULt | ICmpOp::ULe) =
                    prove_u_rel(facts, const_val, defs, sym_ub, ty, u, qr, depth + 1)
            {
                return Some(ICmpOp::ULt);
            }
        } else {
            if eval_bin_against_facts(facts, ty, ICmpOp::ULt, u, qr) == Some(true) {
                return Some(ICmpOp::ULt);
            }
            if depth < 2 {
                match prove_u_rel(facts, const_val, defs, sym_ub, ty, u, qr, depth + 1) {
                    Some(ICmpOp::ULt) => return Some(ICmpOp::ULt),
                    Some(ICmpOp::ULe) => best = Some(ICmpOp::ULe),
                    _ => {}
                }
            }
        }
    }
    if best.is_none()
        && depth == 0
        && let Some(DefInfo::Select(_, a, b)) = defs.get(ql.index()).copied()
        && let (Some(ra), Some(rb)) = (
            prove_u_rel(facts, const_val, defs, sym_ub, ty, a, qr, 1),
            prove_u_rel(facts, const_val, defs, sym_ub, ty, b, qr, 1),
        )
    {
        return Some(if ra == ICmpOp::ULt && rb == ICmpOp::ULt { ICmpOp::ULt } else { ICmpOp::ULe });
    }
    best
}

/// Evaluates `ql <q_op> qr` using dominating `cmp_facts`, `ZExt` order-preservation, symbolic upper bounds,
/// constant operands, and `max_u`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_bin_with_ranges(
    facts: &[DomCmpFact],
    max_u: &[u64],
    const_val: &[Option<u64>],
    zext_src: &[Option<(Ty, Val)>],
    defs: &[DefInfo],
    sym_ub: &[SymUb],
    ty: Ty,
    q_op: ICmpOp,
    ql: Val,
    qr: Val,
) -> Option<bool> {
    if let Some(r) = eval_bin_against_facts(facts, ty, q_op, ql, qr) {
        return Some(r);
    }
    let is_unsigned_or_eq = matches!(
        q_op,
        ICmpOp::ULt | ICmpOp::ULe | ICmpOp::UGt | ICmpOp::UGe | ICmpOp::Eq | ICmpOp::Ne
    );
    if is_unsigned_or_eq {
        let mask = ty.mask_u64();
        if mask != 0 {
            // `max_u[ql] <u qr` or `max_u[ql] <=u qr` via dominating immediate bounds on `qr` (e.g. `len >= 16` + `h & 15`).
            let umax_l = max_u.get(ql.index()).copied().unwrap_or(mask) & mask;
            if umax_l < mask {
                if eval_imm_against_facts(facts, ty, ICmpOp::UGt, qr, umax_l) == Some(true)
                    && let Some(r) = fact_implies_bin(ICmpOp::ULt, q_op)
                {
                    return Some(r);
                }
                if eval_imm_against_facts(facts, ty, ICmpOp::UGe, qr, umax_l) == Some(true)
                    && let Some(r) = fact_implies_bin(ICmpOp::ULe, q_op)
                {
                    return Some(r);
                }
            }
            let umax_r = max_u.get(qr.index()).copied().unwrap_or(mask) & mask;
            if umax_r < mask {
                if eval_imm_against_facts(facts, ty, ICmpOp::UGt, ql, umax_r) == Some(true)
                    && let Some(r) = fact_implies_bin(ICmpOp::UGt, q_op)
                {
                    return Some(r);
                }
                if eval_imm_against_facts(facts, ty, ICmpOp::UGe, ql, umax_r) == Some(true)
                    && let Some(r) = fact_implies_bin(ICmpOp::UGe, q_op)
                {
                    return Some(r);
                }
            }
        }
        // `ZExt` order preservation (same-width pair OR cross-width transitivity: `a <u b` in `I32` + `ZExt(b) <=u qr` in `I64`).
        let zl = zext_src.get(ql.index()).copied().flatten();
        let zr = zext_src.get(qr.index()).copied().flatten();
        if let (Some((st1, al)), Some((st2, ar))) = (zl, zr)
            && st1 == st2
        {
            if al == ar
                && let Some(r) = fact_implies_bin(ICmpOp::Eq, q_op)
            {
                return Some(r);
            }
            if let Some(r) = eval_bin_against_facts(facts, st1, q_op, al, ar) {
                return Some(r);
            }
        }
        if let Some((st, al)) = zl {
            for &fact in facts.iter().rev() {
                let DomCmpFact::Bin(fty, fop, fl, fr) = fact else { continue };
                if fty != ty {
                    continue;
                }
                let (m, rel_m_qr) = if fr == qr {
                    (fl, fop)
                } else if fl == qr {
                    (fr, fop.swap())
                } else {
                    continue;
                };
                if let Some((stm, am)) = zext_src.get(m.index()).copied().flatten()
                    && stm == st
                {
                    let m_le_qr = fact_implies_bin(rel_m_qr, ICmpOp::ULe) == Some(true);
                    let m_lt_qr = fact_implies_bin(rel_m_qr, ICmpOp::ULt) == Some(true);
                    if (m_le_qr && eval_bin_against_facts(facts, st, ICmpOp::ULt, al, am) == Some(true))
                        || (m_lt_qr
                            && (al == am || eval_bin_against_facts(facts, st, ICmpOp::ULe, al, am) == Some(true)))
                    {
                        if let Some(r) = fact_implies_bin(ICmpOp::ULt, q_op) {
                            return Some(r);
                        }
                    }
                }
            }
        }
        if let Some((st, ar)) = zr {
            for &fact in facts.iter().rev() {
                let DomCmpFact::Bin(fty, fop, fl, fr) = fact else { continue };
                if fty != ty {
                    continue;
                }
                let (m, rel_m_ql) = if fr == ql {
                    (fl, fop)
                } else if fl == ql {
                    (fr, fop.swap())
                } else {
                    continue;
                };
                if let Some((stm, am)) = zext_src.get(m.index()).copied().flatten()
                    && stm == st
                {
                    let m_le_ql = fact_implies_bin(rel_m_ql, ICmpOp::ULe) == Some(true);
                    let m_lt_ql = fact_implies_bin(rel_m_ql, ICmpOp::ULt) == Some(true);
                    if (m_le_ql && eval_bin_against_facts(facts, st, ICmpOp::ULt, ar, am) == Some(true))
                        || (m_lt_ql
                            && (ar == am || eval_bin_against_facts(facts, st, ICmpOp::ULe, ar, am) == Some(true)))
                    {
                        if let Some(r) = fact_implies_bin(ICmpOp::UGt, q_op) {
                            return Some(r);
                        }
                    }
                }
            }
        }
        // Symbolic upper bounds (`x & (len - 1) <u len`, `x % len <u len`, `x & mask <u len`, `x >> k <u len`, `min`).
        if let Some(rel) = prove_u_rel(facts, const_val, defs, sym_ub, ty, ql, qr, 0)
            && let Some(r) = fact_implies_bin(rel, q_op)
        {
            return Some(r);
        }
        if let Some(rel) = prove_u_rel(facts, const_val, defs, sym_ub, ty, qr, ql, 0)
            && let Some(r) = fact_implies_bin(rel.swap(), q_op)
        {
            return Some(r);
        }
    }
    if let Some(qk) = const_val.get(qr.index()).copied().flatten() {
        if let Some(r) = eval_imm_with_ranges(facts, max_u, zext_src, ty, q_op, ql, qk) {
            return Some(r);
        }
    }
    if let Some(qk) = const_val.get(ql.index()).copied().flatten() {
        let sw = q_op.swap();
        if let Some(r) = eval_imm_with_ranges(facts, max_u, zext_src, ty, sw, qr, qk) {
            return Some(r);
        }
    }
    None
}

/// Evaluates `ql <q_op> qk` using dominating `cmp_facts`, `ZExt` order-preservation, and `max_u` known upper bounds.
#[inline]
fn eval_imm_with_ranges(
    facts: &[DomCmpFact],
    max_u: &[u64],
    zext_src: &[Option<(Ty, Val)>],
    ty: Ty,
    q_op: ICmpOp,
    ql: Val,
    qk: u64,
) -> Option<bool> {
    if let Some(r) = eval_imm_against_facts(facts, ty, q_op, ql, qk) {
        return Some(r);
    }
    if let Some(r) = eval_imm_against_max_u(max_u, ty, q_op, ql, qk) {
        return Some(r);
    }
    let is_unsigned_or_eq = matches!(
        q_op,
        ICmpOp::ULt | ICmpOp::ULe | ICmpOp::UGt | ICmpOp::UGe | ICmpOp::Eq | ICmpOp::Ne
    );
    let qkm = qk & ty.mask_u64();
    if is_unsigned_or_eq
        && let Some((st, al)) = zext_src.get(ql.index()).copied().flatten()
        && qkm <= st.mask_u64()
        && let Some(r) = eval_imm_against_facts(facts, st, q_op, al, qkm)
    {
        return Some(r);
    }
    None
}

/// Returns true if `x +u k` (in integer type `ty`) is mathematically guaranteed not to overflow unsigned `ty::MAX`.
#[inline]
fn proven_add_u_no_ovf(facts: &[DomCmpFact], max_u: &[u64], ty: Ty, x: Val, k: u64) -> bool {
    let mask = ty.mask_u64();
    if mask == 0 {
        return false;
    }
    let k = k & mask;
    if k == 0 {
        return true;
    }
    let lim = mask - k;
    if (max_u.get(x.index()).copied().unwrap_or(mask) & mask) <= lim {
        return true;
    }
    if eval_imm_against_facts(facts, ty, ICmpOp::ULe, x, lim) == Some(true) {
        return true;
    }
    // Any unsigned `x <u y` guarantees `x <= mask - 1`, so `x +u 1` can NEVER overflow (`Vec::push`, `0..len`!).
    if k == 1 {
        for &fact in facts.iter().rev() {
            if let DomCmpFact::Bin(fty, fop, fl, fr) = fact
                && fty == ty
                && ((fop == ICmpOp::ULt && fl == x) || (fop == ICmpOp::UGt && fr == x))
            {
                return true;
            }
        }
    }
    false
}

/// Returns true if `x -u k` (in integer type `ty`) is mathematically guaranteed not to underflow `0`.
#[inline]
fn proven_sub_u_no_ovf(facts: &[DomCmpFact], ty: Ty, x: Val, k: u64) -> bool {
    let mask = ty.mask_u64();
    if mask == 0 {
        return false;
    }
    let k = k & mask;
    if k == 0 {
        return true;
    }
    if eval_imm_against_facts(facts, ty, ICmpOp::UGe, x, k) == Some(true) {
        return true;
    }
    if k == 1 {
        for &fact in facts.iter().rev() {
            if let DomCmpFact::Bin(fty, fop, fl, fr) = fact
                && fty == ty
                && ((fop == ICmpOp::UGt && fl == x) || (fop == ICmpOp::ULt && fr == x))
            {
                return true;
            }
        }
    }
    false
}

/// Single-pass `O(B + I)` dominator-tree branch-fact, range-BCE, and unsigned-overflow elimination:
/// - Computes unsigned upper bounds (`max_u`) from `Const`/`ZExt`/`Trunc`/`And`/`LShr`/`URem`/`ICmp`/`Select`
///   to eliminate fixed-table bounds checks (`table[byte as usize]`, `lut[x & 15]`, `arr[x % K]`).
/// - Propagates proven edge comparisons (`BrICmp`, `BrICmpImm`, `BrIf`, unique `Switch` arms) down single-pred
///   dominator subtrees to fold redundant dominated bounds checks, duplicate comparisons, and constant switches.
/// - Folds proven-overflow-free `IntOvf(AddU/SubU, x, k)` (e.g. `len + 1` after `len < cap`, `u32 as usize + 1`,
///   `n - 1` after `n != 0`) into plain `IntBinImm` + `Const(0)` so the overflow panic branch vanishes!
fn elim_dominated_branches(f: &mut SsaFn, dom: &DomTree, preds: &[Vec<BlockId>]) -> (bool, bool) {
    crate::check::pass(f, "gvn.dominated_branches", |f| elim_dominated_branches_pass(f, dom, preds))
}

fn elim_dominated_branches_pass(f: &mut SsaFn, dom: &DomTree, preds: &[Vec<BlockId>]) -> (bool, bool) {
    if f.blocks.is_empty() || dom.rpo.is_empty() {
        return (false, false);
    }
    if f.blocks.len() == 1 {
        let b0 = &f.blocks[0];
        let has_cmp = matches!(
            b0.term,
            Terminator::BrIf { .. } | Terminator::BrICmp { .. } | Terminator::BrICmpImm { .. } | Terminator::Switch { .. }
        ) || b0
            .insts
            .iter()
            .any(|i| matches!(i, Inst::ICmp { .. } | Inst::ICmpImm { .. } | Inst::Select { .. } | Inst::IntOvf { .. }));
        if !has_cmp {
            return (false, false);
        }
    }
    let nv = f.val_ty.len();
    let mut defs = vec![DefInfo::None; nv];
    let mut max_u: Vec<u64> = f.val_ty.iter().map(|t| t.mask_u64()).collect();
    let mut const_val: Vec<Option<u64>> = vec![None; nv];
    let mut zext_src: Vec<Option<(Ty, Val)>> = vec![None; nv];
    let mut sym_ub: Vec<SymUb> = vec![SymUb::default(); nv];
    let mut def_block: Vec<Option<BlockId>> = vec![None; nv];
    let mut is_lpad = vec![false; f.blocks.len()];
    let mut visited_blk = vec![false; f.blocks.len()];
    for &b in &dom.rpo {
        for phi in &f.blocks[b.index()].phis {
            if phi.dst.index() < nv {
                def_block[phi.dst.index()] = Some(b);
                if phi.ty.is_scalar_gpr()
                    && !phi.args.is_empty()
                    && phi.args.iter().all(|&(p, v)| {
                        p.index() < visited_blk.len() && visited_blk[p.index()] && v != phi.dst
                    })
                {
                    let mask = phi.ty.mask_u64();
                    let mut mu = 0u64;
                    for &(_, v) in &phi.args {
                        mu = mu.max(max_u[v.index()] & mask);
                    }
                    max_u[phi.dst.index()] = mu;
                }
            }
        }
        for inst in &f.blocks[b.index()].insts {
            inst.for_each_def(|d| {
                if d.index() < nv {
                    def_block[d.index()] = Some(b);
                }
            });
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
            {
                is_lpad[lp.index()] = true;
            }
            record_def(inst, &mut defs);
            match *inst {
                Inst::Const { dst, ty, val } => {
                    let m = val & ty.mask_u64();
                    max_u[dst.index()] = m;
                    const_val[dst.index()] = Some(m);
                }
                Inst::Copy { dst, src, .. } => {
                    max_u[dst.index()] = max_u[src.index()];
                    const_val[dst.index()] = const_val[src.index()];
                    zext_src[dst.index()] = zext_src[src.index()];
                    sym_ub[dst.index()] = sym_ub[src.index()];
                }
                Inst::Bitcast { dst, dst_ty, src } if dst_ty.bytes() == f.val_ty[src.index()].bytes() => {
                    max_u[dst.index()] = max_u[src.index()];
                    const_val[dst.index()] = const_val[src.index()];
                    zext_src[dst.index()] = zext_src[src.index()];
                    sym_ub[dst.index()] = sym_ub[src.index()];
                }
                Inst::ZExt { dst, src_ty, src, .. } => {
                    max_u[dst.index()] = max_u[src.index()].min(src_ty.mask_u64());
                    zext_src[dst.index()] = Some((src_ty, src));
                }
                Inst::Trunc { dst, dst_ty, src, .. } => {
                    max_u[dst.index()] = max_u[src.index()].min(dst_ty.mask_u64());
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::And, lhs, imm } => {
                    max_u[dst.index()] = max_u[lhs.index()].min(imm & ty.mask_u64());
                    sym_ub[dst.index()].push(lhs, false);
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::LShr, lhs, imm } => {
                    let bits = ty.bits();
                    if bits > 0 {
                        let sh = (imm as u32) & (bits - 1);
                        max_u[dst.index()] = (max_u[lhs.index()] & ty.mask_u64()) >> sh;
                    }
                    sym_ub[dst.index()].push(lhs, false);
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::UDiv, lhs, imm } => {
                    let k = imm & ty.mask_u64();
                    if k >= 1 {
                        max_u[dst.index()] = (max_u[lhs.index()] & ty.mask_u64()) / k;
                        sym_ub[dst.index()].push(lhs, false);
                    }
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::Or, lhs, imm } => {
                    let mask = ty.mask_u64();
                    let hi = ((max_u[lhs.index()] & mask) | (imm & mask)) & mask;
                    max_u[dst.index()] = if hi == 0 { 0 } else { (u64::MAX >> hi.leading_zeros()) & mask };
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::URem, imm, .. } => {
                    let k = imm & ty.mask_u64();
                    if k > 0 {
                        max_u[dst.index()] = k - 1;
                    }
                }
                Inst::IntUn { dst, ty, op: IntUnOp::Clz, .. } => {
                    max_u[dst.index()] = ty.bits() as u64;
                }
                Inst::IntBinImm { dst, op: IntBinOp::Sub, lhs, imm: 1, .. } => {
                    sym_ub[dst.index()].sub1_of = lhs;
                }
                Inst::IntBinImm { dst, op: IntBinOp::Add, lhs, imm: 1, .. } => {
                    sym_ub[dst.index()].add1_of = lhs;
                }
                Inst::IntBin { dst, ty, op: IntBinOp::Sub, lhs, rhs } => {
                    if const_val[rhs.index()].is_some_and(|c| (c & ty.mask_u64()) == 1) {
                        sym_ub[dst.index()].sub1_of = lhs;
                    }
                }
                Inst::IntBin { dst, ty, op: IntBinOp::Add, lhs, rhs } => {
                    if const_val[rhs.index()].is_some_and(|c| (c & ty.mask_u64()) == 1) {
                        sym_ub[dst.index()].add1_of = lhs;
                    } else if const_val[lhs.index()].is_some_and(|c| (c & ty.mask_u64()) == 1) {
                        sym_ub[dst.index()].add1_of = rhs;
                    }
                }
                Inst::IntBin { dst, ty, op: IntBinOp::And, lhs, rhs } => {
                    let mask = ty.mask_u64();
                    max_u[dst.index()] = (max_u[lhs.index()] & mask).min(max_u[rhs.index()] & mask);
                    sym_ub[dst.index()].push(lhs, false);
                    sym_ub[dst.index()].push(rhs, false);
                }
                Inst::IntBin { dst, ty, op: IntBinOp::URem, rhs, .. } => {
                    let rm = max_u[rhs.index()] & ty.mask_u64();
                    if rm > 0 {
                        max_u[dst.index()] = rm - 1;
                    }
                    sym_ub[dst.index()].push(rhs, true);
                }
                Inst::ICmp { dst, .. } | Inst::ICmpImm { dst, .. } | Inst::FCmp { dst, .. } => {
                    max_u[dst.index()] = 1;
                }
                Inst::IntOvf { dst_ovf, .. } => {
                    max_u[dst_ovf.index()] = 1;
                }
                Inst::Select { dst, ty, cond, tval, fval } => {
                    let mask = ty.mask_u64();
                    max_u[dst.index()] = (max_u[tval.index()] & mask).max(max_u[fval.index()] & mask);
                    // Recognize unsigned `min(a, b)` select: `dst <=u a` and `dst <=u b`!
                    match defs.get(cond.index()).copied() {
                        Some(DefInfo::ICmp(cty, ICmpOp::ULt | ICmpOp::ULe, a, b))
                            if cty == ty && tval == a && fval == b =>
                        {
                            sym_ub[dst.index()].push(a, false);
                            sym_ub[dst.index()].push(b, false);
                        }
                        Some(DefInfo::ICmp(cty, ICmpOp::UGt | ICmpOp::UGe, a, b))
                            if cty == ty && tval == b && fval == a =>
                        {
                            sym_ub[dst.index()].push(a, false);
                            sym_ub[dst.index()].push(b, false);
                        }
                        Some(DefInfo::ICmpImm(cty, ICmpOp::ULt | ICmpOp::ULe, a, k))
                            if cty == ty && tval == a && const_val[fval.index()] == Some(k & mask) =>
                        {
                            sym_ub[dst.index()].push(a, false);
                            max_u[dst.index()] = max_u[dst.index()].min(k & mask);
                        }
                        Some(DefInfo::ICmpImm(cty, ICmpOp::UGt | ICmpOp::UGe, a, k))
                            if cty == ty && fval == a && const_val[tval.index()] == Some(k & mask) =>
                        {
                            sym_ub[dst.index()].push(a, false);
                            max_u[dst.index()] = max_u[dst.index()].min(k & mask);
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        visited_blk[b.index()] = true;
    }

    let push_imm = |out_cmp: &mut Vec<DomCmpFact>,
                    out_eq: &mut Option<&mut Vec<(Val, Ty, u64)>>,
                    ty: Ty,
                    eff: ICmpOp,
                    lhs: Val,
                    k: u64| {
        let km = k & ty.mask_u64();
        out_cmp.push(DomCmpFact::Imm(ty, eff, lhs, km));
        if eff == ICmpOp::Eq
            && let Some(eqs) = out_eq.as_deref_mut()
        {
            eqs.push((lhs, ty, km));
        }
        if let Some((src_ty, src)) = zext_src.get(lhs.index()).copied().flatten()
            && matches!(eff, ICmpOp::Eq | ICmpOp::Ne | ICmpOp::ULt | ICmpOp::ULe | ICmpOp::UGt | ICmpOp::UGe)
            && km <= src_ty.mask_u64()
        {
            out_cmp.push(DomCmpFact::Imm(src_ty, eff, src, km));
            if eff == ICmpOp::Eq
                && let Some(eqs) = out_eq.as_deref_mut()
            {
                eqs.push((src, src_ty, km));
            }
        }
    };

    let collect_edge_facts = |blocks: &[crate::ir::Block],
                              pred: BlockId,
                              bb: BlockId,
                              out_cmp: &mut Vec<DomCmpFact>,
                              mut out_bool: Option<&mut Vec<(Val, bool)>>,
                              mut out_eq: Option<&mut Vec<(Val, Ty, u64)>>| {
        match &blocks[pred.index()].term {
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } if then_bb != else_bb => {
                let is_then = *then_bb == bb;
                if is_then || *else_bb == bb {
                    let eff = if is_then { *op } else { op.invert() };
                    out_cmp.push(DomCmpFact::Bin(*ty, eff, *lhs, *rhs));
                    if let Some(k) = const_val.get(rhs.index()).copied().flatten() {
                        push_imm(out_cmp, &mut out_eq, *ty, eff, *lhs, k);
                    } else if let Some(k) = const_val.get(lhs.index()).copied().flatten() {
                        push_imm(out_cmp, &mut out_eq, *ty, eff.swap(), *rhs, k);
                    }
                }
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } if then_bb != else_bb => {
                let is_then = *then_bb == bb;
                if is_then || *else_bb == bb {
                    let eff = if is_then { *op } else { op.invert() };
                    let k = *imm & ty.mask_u64();
                    push_imm(out_cmp, &mut out_eq, *ty, eff, *lhs, k);
                    if k <= 1
                        && let Some(bs) = out_bool.as_deref_mut()
                        && let Some(b_val) = unwrap_bool01(*lhs, &defs)
                    {
                        if (eff == ICmpOp::Ne && k == 0) || (eff == ICmpOp::Eq && k == 1) {
                            bs.push((b_val, true));
                        } else if (eff == ICmpOp::Eq && k == 0) || (eff == ICmpOp::Ne && k == 1) {
                            bs.push((b_val, false));
                        }
                    }
                }
            }
            Terminator::BrIf { cond, then_bb, else_bb } if then_bb != else_bb => {
                let is_then = *then_bb == bb;
                if is_then || *else_bb == bb {
                    let c_val = *cond;
                    if let Some(bs) = out_bool.as_deref_mut() {
                        bs.push((c_val, is_then));
                    }
                    let base_b = unwrap_bool01(c_val, &defs).unwrap_or(c_val);
                    if base_b != c_val
                        && let Some(bs) = out_bool.as_deref_mut()
                    {
                        bs.push((base_b, is_then));
                    }
                    match defs.get(base_b.index()).copied() {
                        Some(DefInfo::ICmp(ty, op, lhs, rhs)) => {
                            let eff = if is_then { op } else { op.invert() };
                            out_cmp.push(DomCmpFact::Bin(ty, eff, lhs, rhs));
                            if let Some(k) = const_val.get(rhs.index()).copied().flatten() {
                                push_imm(out_cmp, &mut out_eq, ty, eff, lhs, k);
                            } else if let Some(k) = const_val.get(lhs.index()).copied().flatten() {
                                push_imm(out_cmp, &mut out_eq, ty, eff.swap(), rhs, k);
                            }
                        }
                        Some(DefInfo::ICmpImm(ty, op, lhs, imm)) => {
                            let eff = if is_then { op } else { op.invert() };
                            push_imm(out_cmp, &mut out_eq, ty, eff, lhs, imm);
                        }
                        _ => {}
                    }
                }
            }
            Terminator::Switch { ty, val, cases, default } => {
                if *default != bb {
                    let mut matched_k: Option<u64> = None;
                    let mut unique = true;
                    for &(k, target) in cases {
                        if target == bb {
                            if matched_k.is_some() {
                                unique = false;
                                break;
                            }
                            matched_k = Some(k);
                        }
                    }
                    if unique && let Some(k) = matched_k {
                        push_imm(out_cmp, &mut out_eq, *ty, ICmpOp::Eq, *val, k);
                    }
                } else if cases.len() <= 8 {
                    let mask = ty.mask_u64();
                    let mut excl_mask = 0u16;
                    for &(k, target) in cases {
                        if target != bb {
                            let km = k & mask;
                            push_imm(out_cmp, &mut out_eq, *ty, ICmpOp::Ne, *val, km);
                            if km < 16 {
                                excl_mask |= 1u16 << km;
                            }
                        }
                    }
                    let hi = max_u[val.index()] & mask;
                    if hi <= 15 {
                        let all_mask = ((1u32 << (hi + 1)) - 1) as u16;
                        let rem = all_mask & !excl_mask;
                        if rem.count_ones() == 1 {
                            push_imm(out_cmp, &mut out_eq, *ty, ICmpOp::Eq, *val, rem.trailing_zeros() as u64);
                        }
                    }
                }
            }
            _ => {}
        }
    };

    enum Step {
        Enter(BlockId),
        Exit(usize, usize, usize),
    }

    let mut cmp_facts: Vec<DomCmpFact> = Vec::with_capacity(32);
    let mut bool_facts: Vec<(Val, bool)> = Vec::with_capacity(16);
    let mut eq_const_facts: Vec<(Val, Ty, u64)> = Vec::with_capacity(16);
    let mut edge_buf: Vec<DomCmpFact> = Vec::with_capacity(8);
    let mut edge_all: Vec<Vec<DomCmpFact>> = Vec::with_capacity(8);
    let mut stack: Vec<Step> = Vec::with_capacity(dom.rpo.len().min(64) * 2);
    stack.push(Step::Enter(BlockId::ENTRY));

    let mut inst_changed = false;
    let mut cfg_changed = false;

    while let Some(step) = stack.pop() {
        match step {
            Step::Exit(cb, bb_len, eb) => {
                cmp_facts.truncate(cb);
                bool_facts.truncate(bb_len);
                eq_const_facts.truncate(eb);
            }
            Step::Enter(bb) => {
                let bi = bb.index();
                let cmp_base = cmp_facts.len();
                let bool_base = bool_facts.len();
                let eq_base = eq_const_facts.len();

                // Record edge facts strictly when `bb` is NOT a landing pad (an unwind edge can enter a
                // landing pad mid-block BEFORE `pred.term` ever executes!).
                if bi != BlockId::ENTRY.index() && !is_lpad[bi] {
                    if preds[bi].len() == 1 {
                        let pred = preds[bi][0];
                        collect_edge_facts(&f.blocks, pred, bb, &mut cmp_facts, Some(&mut bool_facts), Some(&mut eq_const_facts));
                    } else if (2..=8).contains(&preds[bi].len()) {
                        // Multi-predecessor intersection: any fact implied on EVERY incoming edge holds at `bb`!
                        edge_all.clear();
                        let mut any_empty = false;
                        for &pred in &preds[bi] {
                            edge_buf.clear();
                            collect_edge_facts(&f.blocks, pred, bb, &mut edge_buf, None, None);
                            if edge_buf.is_empty() {
                                any_empty = true;
                                break;
                            }
                            edge_all.push(edge_buf.clone());
                        }
                        if !any_empty && !edge_all.is_empty() {
                            for &cand in &edge_all[0] {
                                let implied_all = edge_all[1..].iter().all(|pf| match cand {
                                    DomCmpFact::Bin(ty, op, l, r) => eval_bin_direct(pf, ty, op, l, r) == Some(true),
                                    DomCmpFact::Imm(ty, op, l, k) => eval_imm_against_facts(pf, ty, op, l, k) == Some(true),
                                });
                                if implied_all {
                                    cmp_facts.push(cand);
                                }
                            }
                            // Multi-pred Phi upper-bound guard propagation (rotated loops & guarded diamonds!):
                            // if EVERY incoming edge `(pk, ak) -> bb` implies `ak <u bound` where `bound`
                            // strictly dominates `bb`, then `phi.dst <u bound` holds across `bb`'s subtree!
                            for phi in &f.blocks[bi].phis {
                                if !phi.ty.is_scalar_gpr() || phi.args.len() != preds[bi].len() {
                                    continue;
                                }
                                let pty = phi.ty;
                                // Match each `(pred, edge_facts)` to its corresponding incoming `phi` arg.
                                let first_arg = phi.args.iter().find(|&&(p, _)| p == preds[bi][0]).map(|&(_, a)| a);
                                let Some(a0) = first_arg else { continue };
                                let a0_const = const_val.get(a0.index()).copied().flatten();
                                let mut cands: [Val; 4] = [Val::INVALID; 4];
                                let mut nc = 0usize;
                                for &ef in &edge_all[0] {
                                    let bnd = match ef {
                                        DomCmpFact::Bin(fty, ICmpOp::ULt, l, r) if fty == pty && l == a0 => Some(r),
                                        DomCmpFact::Bin(fty, ICmpOp::UGt, l, r) if fty == pty && r == a0 => Some(l),
                                        DomCmpFact::Imm(fty, ICmpOp::Ne | ICmpOp::UGt, b, 0)
                                            if fty == pty && a0_const == Some(0) =>
                                        {
                                            Some(b)
                                        }
                                        DomCmpFact::Imm(fty, ICmpOp::UGe, b, k)
                                            if fty == pty && a0_const.is_some_and(|c| c < k) =>
                                        {
                                            Some(b)
                                        }
                                        _ => None,
                                    };
                                    if let Some(b) = bnd
                                        && nc < 4
                                        && !cands[..nc].contains(&b)
                                        && def_block
                                            .get(b.index())
                                            .copied()
                                            .flatten()
                                            .is_some_and(|db| db != bb && dom.dominates(db, bb))
                                    {
                                        cands[nc] = b;
                                        nc += 1;
                                    }
                                }
                                for &bound in &cands[..nc] {
                                    let mut all_lt = true;
                                    for (pi, pf) in edge_all[1..].iter().enumerate() {
                                        let pred = preds[bi][pi + 1];
                                        let Some(ak) = phi.args.iter().find(|&&(p, _)| p == pred).map(|&(_, a)| a) else {
                                            all_lt = false;
                                            break;
                                        };
                                        let ok = eval_bin_direct(pf, pty, ICmpOp::ULt, ak, bound) == Some(true)
                                            || const_val.get(ak.index()).copied().flatten().is_some_and(|c| {
                                                eval_imm_against_facts(pf, pty, ICmpOp::UGt, bound, c) == Some(true)
                                            });
                                        if !ok {
                                            all_lt = false;
                                            break;
                                        }
                                    }
                                    if all_lt {
                                        cmp_facts.push(DomCmpFact::Bin(pty, ICmpOp::ULt, phi.dst, bound));
                                    }
                                }
                            }
                        }
                    }
                }

                // Fold dominated/range-proven `ICmp`, `ICmpImm`, and overflow-free `IntOvf` instructions.
                let mut extra_consts: Vec<(usize, Inst)> = Vec::new();
                for (ii, inst) in f.blocks[bi].insts.iter_mut().enumerate() {
                    match *inst {
                        Inst::ICmp { dst, ty, op, lhs, rhs } => {
                            if let Some(truth) = eval_bin_with_ranges(
                                &cmp_facts, &max_u, &const_val, &zext_src, &defs, &sym_ub, ty, op, lhs, rhs,
                            ) {
                                let dty = f.val_ty[dst.index()];
                                *inst = Inst::Const { dst, ty: dty, val: u64::from(truth) };
                                bool_facts.push((dst, truth));
                                inst_changed = true;
                            }
                        }
                        Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                            if let Some(truth) = eval_imm_with_ranges(&cmp_facts, &max_u, &zext_src, ty, op, lhs, imm) {
                                let dty = f.val_ty[dst.index()];
                                *inst = Inst::Const { dst, ty: dty, val: u64::from(truth) };
                                bool_facts.push((dst, truth));
                                inst_changed = true;
                            }
                        }
                        Inst::IntOvf { dst_val, dst_ovf, ty, op, lhs, rhs } => {
                            let folded = match op {
                                OvfOp::AddU => {
                                    if let Some(k) = const_val.get(rhs.index()).copied().flatten()
                                        && proven_add_u_no_ovf(&cmp_facts, &max_u, ty, lhs, k)
                                    {
                                        Some((IntBinOp::Add, lhs, k))
                                    } else if let Some(k) = const_val.get(lhs.index()).copied().flatten()
                                        && proven_add_u_no_ovf(&cmp_facts, &max_u, ty, rhs, k)
                                    {
                                        Some((IntBinOp::Add, rhs, k))
                                    } else {
                                        None
                                    }
                                }
                                OvfOp::SubU => {
                                    if let Some(k) = const_val.get(rhs.index()).copied().flatten()
                                        && proven_sub_u_no_ovf(&cmp_facts, ty, lhs, k)
                                    {
                                        Some((IntBinOp::Sub, lhs, k))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some((bin_op, x, k)) = folded {
                                let ovf_ty = f.val_ty[dst_ovf.index()];
                                *inst = Inst::IntBinImm { dst: dst_val, ty, op: bin_op, lhs: x, imm: k };
                                extra_consts.push((ii, Inst::Const { dst: dst_ovf, ty: ovf_ty, val: 0 }));
                                bool_facts.push((dst_ovf, false));
                                eq_const_facts.push((dst_ovf, ovf_ty, 0));
                                cmp_facts.push(DomCmpFact::Imm(ovf_ty, ICmpOp::Eq, dst_ovf, 0));
                                inst_changed = true;
                            }
                        }
                        _ => {}
                    }
                }
                if !extra_consts.is_empty() {
                    for (ii, c_inst) in extra_consts.into_iter().rev() {
                        f.blocks[bi].insts.insert(ii + 1, c_inst);
                    }
                }

                // Fold dominated / range-proven conditional branches & switches directly to `Terminator::Jump`!
                let folded_target = match &f.blocks[bi].term {
                    Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => eval_bin_with_ranges(
                        &cmp_facts, &max_u, &const_val, &zext_src, &defs, &sym_ub, *ty, *op, *lhs, *rhs,
                    )
                    .map(|t| if t { *then_bb } else { *else_bb }),
                    Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                        eval_imm_with_ranges(&cmp_facts, &max_u, &zext_src, *ty, *op, *lhs, *imm)
                            .map(|t| if t { *then_bb } else { *else_bb })
                    }
                    Terminator::BrIf { cond, then_bb, else_bb } => {
                        let c_val = *cond;
                        let mut truth = bool_facts.iter().rev().find(|&&(v, _)| v == c_val).map(|&(_, t)| t);
                        if truth.is_none()
                            && let Some(b_val) = unwrap_bool01(c_val, &defs)
                        {
                            truth = bool_facts.iter().rev().find(|&&(v, _)| v == b_val).map(|&(_, t)| t);
                            if truth.is_none() {
                                truth = match defs.get(b_val.index()).copied() {
                                    Some(DefInfo::ICmp(ty, op, lhs, rhs)) => eval_bin_with_ranges(
                                        &cmp_facts, &max_u, &const_val, &zext_src, &defs, &sym_ub, ty, op, lhs, rhs,
                                    ),
                                    Some(DefInfo::ICmpImm(ty, op, lhs, imm)) => {
                                        eval_imm_with_ranges(&cmp_facts, &max_u, &zext_src, ty, op, lhs, imm)
                                    }
                                    _ => None,
                                };
                            }
                        }
                        truth.map(|t| if t { *then_bb } else { *else_bb })
                    }
                    Terminator::Switch { ty, val, cases, default } => eq_const_facts
                        .iter()
                        .rev()
                        .find(|&&(v, fty, _)| v == *val && fty == *ty)
                        .map(|&(_, _, k)| {
                            let mask = ty.mask_u64();
                            cases.iter().find(|&&(ck, _)| (ck & mask) == k).map_or(*default, |&(_, tgt)| tgt)
                        }),
                    _ => None,
                };
                if let Some(target) = folded_target {
                    f.blocks[bi].term = Terminator::Jump(target);
                    cfg_changed = true;
                }

                stack.push(Step::Exit(cmp_base, bool_base, eq_base));
                for &ch in dom.children[bi].iter().rev() {
                    stack.push(Step::Enter(ch));
                }
            }
        }
    }

    (inst_changed, cfg_changed)
}

/// Sinks pure hot-path defs (especially panic `Location` `GlobalAddr`/`Const`/`StackAddr` + derived offset ops)
/// whose ONLY uses lie inside a single cold/trap/panic block out of the hot block and into the cold block!
/// Strips `adrp + add + mov` from the hot fast path before every surviving Rust bounds check & assertion.
fn sink_cold_only_pure_defs(f: &mut SsaFn) -> bool {
    crate::check::pass(f, "gvn.sink_cold", sink_cold_only_pure_defs_pass)
}

fn sink_cold_only_pure_defs_pass(f: &mut SsaFn) -> bool {
    let nb = f.blocks.len();
    if nb <= 1 {
        return false;
    }
    let mut blk_cold = vec![false; nb];
    let mut any_cold = false;
    for (bi, b) in f.blocks.iter().enumerate() {
        if bi != BlockId::ENTRY.index()
            && (b.is_cold || matches!(b.term, Terminator::Trap | Terminator::Unreachable))
        {
            blk_cold[bi] = true;
            any_cold = true;
        }
    }
    if !any_cold {
        return false;
    }
    // 1-hop propagation for small panic-prep blocks that unconditionally jump into a cold/trap block.
    for bi in 1..nb {
        if !blk_cold[bi]
            && f.blocks[bi].insts.len() <= 16
            && let Terminator::Jump(tgt) = f.blocks[bi].term
            && blk_cold[tgt.index()]
        {
            blk_cold[bi] = true;
        }
    }

    // Track unique CFG predecessor for each block (`u32::MAX` = none, `u32::MAX - 1` = multiple preds).
    const PRED_NONE: u32 = u32::MAX;
    const PRED_MULTI: u32 = u32::MAX - 1;
    let mut unique_pred = vec![PRED_NONE; nb];
    for (bi, b) in f.blocks.iter().enumerate() {
        let p = bi as u32;
        for inst in &b.insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
            {
                // Landing pads can be entered mid-block on unwind; disallow operand-bearing sinking into them.
                unique_pred[lp.index()] = PRED_MULTI;
            }
        }
        b.term.for_each_succ(|s| {
            let si = s.index();
            let cur = unique_pred[si];
            if cur == PRED_NONE {
                unique_pred[si] = p;
            } else if cur != p {
                unique_pred[si] = PRED_MULTI;
            }
        });
    }

    const USE_NONE: u32 = u32::MAX;
    const USE_MULTI: u32 = u32::MAX - 1;
    let nv = f.val_ty.len();
    let mut use_blk = vec![USE_NONE; nv];
    let mut any_changed = false;

    for _round in 0..2 {
        use_blk.fill(USE_NONE);
        for (bi, b) in f.blocks.iter().enumerate() {
            let bu = bi as u32;
            for phi in &b.phis {
                for &(_, v) in &phi.args {
                    use_blk[v.index()] = USE_MULTI;
                }
            }
            for inst in &b.insts {
                inst.for_each_use(|v| {
                    let cur = use_blk[v.index()];
                    if cur == USE_NONE {
                        use_blk[v.index()] = bu;
                    } else if cur != bu {
                        use_blk[v.index()] = USE_MULTI;
                    }
                });
            }
            b.term.for_each_use(|v| {
                let cur = use_blk[v.index()];
                if cur == USE_NONE {
                    use_blk[v.index()] = bu;
                } else if cur != bu {
                    use_blk[v.index()] = USE_MULTI;
                }
            });
        }

        let mut to_prepend: Vec<Vec<Inst>> = Vec::new();
        let mut round_changed = false;
        for bi in 0..nb {
            if blk_cold[bi] || f.blocks[bi].insts.is_empty() {
                continue;
            }
            let h_depth = f.blocks[bi].loop_depth;
            let mut keep: Vec<Inst> = Vec::new();
            let mut sunk_here = false;
            for idx in 0..f.blocks[bi].insts.len() {
                let inst = &f.blocks[bi].insts[idx];
                let (dst, is_zero_op_pure, is_pure_single_def) = match *inst {
                    Inst::GlobalAddr { dst, .. }
                    | Inst::Const { dst, .. }
                    | Inst::Const128 { dst, .. }
                    | Inst::StackAddr { dst, .. } => (Some(dst), true, true),
                    Inst::Copy { dst, .. }
                    | Inst::Bitcast { dst, .. }
                    | Inst::ZExt { dst, .. }
                    | Inst::SExt { dst, .. }
                    | Inst::Trunc { dst, .. }
                    | Inst::ICmp { dst, .. }
                    | Inst::ICmpImm { dst, .. } => (Some(dst), false, true),
                    Inst::IntBinImm { dst, op, .. }
                        if !matches!(op, IntBinOp::SDiv | IntBinOp::UDiv | IntBinOp::SRem | IntBinOp::URem) =>
                    {
                        (Some(dst), false, true)
                    }
                    _ => (None, false, false),
                };
                let target_cold = if let Some(d) = dst {
                    let ub = use_blk[d.index()];
                    if ub < nb as u32
                        && ub as usize != bi
                        && blk_cold[ub as usize]
                        && f.blocks[ub as usize].loop_depth <= h_depth
                        && (is_zero_op_pure || (is_pure_single_def && unique_pred[ub as usize] == bi as u32))
                    {
                        Some(ub as usize)
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some(ti) = target_cold {
                    if !sunk_here {
                        keep = f.blocks[bi].insts[..idx].to_vec();
                        sunk_here = true;
                    }
                    if to_prepend.is_empty() {
                        to_prepend.resize_with(nb, Vec::new);
                    }
                    to_prepend[ti].push(f.blocks[bi].insts[idx].clone());
                    round_changed = true;
                } else if sunk_here {
                    keep.push(f.blocks[bi].insts[idx].clone());
                }
            }
            if sunk_here {
                f.blocks[bi].insts = keep;
            }
        }

        if !round_changed {
            break;
        }
        for (ti, prep) in to_prepend.into_iter().enumerate() {
            if !prep.is_empty() {
                // Insert strictly AFTER any leading `Inst::Param` (e.g., landing-pad unwind exception pointer `x0`/`rax`),
                // so sunk `StackAddr`/`GlobalAddr`/`Const` defs NEVER clobber the live-in exception register!
                let insert_at = f.blocks[ti].insts.iter().take_while(|i| matches!(i, Inst::Param { .. })).count();
                f.blocks[ti].insts.splice(insert_at..insert_at, prep);
            }
        }
        any_changed = true;
    }

    any_changed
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
fn simplify_branch_implied(f: &mut SsaFn, dom: &DomTree, preds: &[Vec<BlockId>]) -> bool {
    crate::check::pass(f, "gvn.branch_implied", |f| simplify_branch_implied_pass(f, dom, preds))
}

fn simplify_branch_implied_pass(f: &mut SsaFn, dom: &DomTree, preds: &[Vec<BlockId>]) -> bool {
    let nb = f.blocks.len();
    if nb <= 1 || dom.rpo.is_empty() {
        return false;
    }
    let nv = f.val_ty.len();
    let mut defs = vec![DefInfo::None; nv];
    let mut blk_has_cand = vec![false; nb];
    let mut any_cand_in_fn = false;
    for &b in &dom.rpo {
        let bi = b.index();
        for inst in &f.blocks[bi].insts {
            record_def(inst, &mut defs);
            if matches!(
                inst,
                Inst::Select { .. }
                    | Inst::PtrIdx { .. }
                    | Inst::MAdd { .. }
                    | Inst::IntBin { op: IntBinOp::And | IntBinOp::Add | IntBinOp::Sub, .. }
            ) {
                blk_has_cand[bi] = true;
                any_cand_in_fn = true;
            }
        }
    }
    if !any_cand_in_fn {
        return false;
    }
    // Bottom-up `subtree_has_cand`: avoids O(B^2) subtree walks on branches whose subtrees contain no candidates!
    let mut subtree_has_cand = blk_has_cand;
    for &b in dom.rpo.iter().rev() {
        let bi = b.index();
        if !subtree_has_cand[bi] {
            for &ch in &dom.children[bi] {
                if subtree_has_cand[ch.index()] {
                    subtree_has_cand[bi] = true;
                    break;
                }
            }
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

    /// Evaluates pure integer stride expressions under known `true_conds`/`false_conds` (`has64`, `has64 * 40`,
    /// `(has64 << 5) + (has64 << 3)`, `has64 << 3`, constants, etc.) to collapse `slice::Iter::next` non-pow2 steps!
    fn eval_branch_const(
        v: Val,
        defs: &[DefInfo],
        true_conds: &FxSet<u32>,
        false_conds: &FxSet<u32>,
        depth: u8,
    ) -> Option<u64> {
        if depth == 0 || !v.is_valid() {
            return None;
        }
        if true_conds.contains(&v.0) {
            return Some(1);
        }
        if false_conds.contains(&v.0) {
            return Some(0);
        }
        match defs.get(v.index()).copied().unwrap_or(DefInfo::None) {
            DefInfo::Const(c) => Some(c),
            DefInfo::ZExt(_, inner) | DefInfo::Bitcast(inner) => {
                eval_branch_const(inner, defs, true_conds, false_conds, depth - 1)
            }
            DefInfo::BinImm(ty, op, lhs, imm) => {
                let a = eval_branch_const(lhs, defs, true_conds, false_conds, depth - 1)?;
                fold_int_bin(ty, op, a, imm)
            }
            DefInfo::Add(ty, a, b) => {
                let av = eval_branch_const(a, defs, true_conds, false_conds, depth - 1)?;
                let bv = eval_branch_const(b, defs, true_conds, false_conds, depth - 1)?;
                fold_int_bin(ty, IntBinOp::Add, av, bv)
            }
            DefInfo::Sub(ty, a, b) => {
                let av = eval_branch_const(a, defs, true_conds, false_conds, depth - 1)?;
                let bv = eval_branch_const(b, defs, true_conds, false_conds, depth - 1)?;
                fold_int_bin(ty, IntBinOp::Sub, av, bv)
            }
            DefInfo::Mul(ty, a, b) => {
                let av = eval_branch_const(a, defs, true_conds, false_conds, depth - 1)?;
                let bv = eval_branch_const(b, defs, true_conds, false_conds, depth - 1)?;
                fold_int_bin(ty, IntBinOp::Mul, av, bv)
            }
            DefInfo::And(ty, a, b) => {
                let av = eval_branch_const(a, defs, true_conds, false_conds, depth - 1)?;
                let bv = eval_branch_const(b, defs, true_conds, false_conds, depth - 1)?;
                fold_int_bin(ty, IntBinOp::And, av, bv)
            }
            DefInfo::Or(ty, a, b) => {
                let av = eval_branch_const(a, defs, true_conds, false_conds, depth - 1)?;
                let bv = eval_branch_const(b, defs, true_conds, false_conds, depth - 1)?;
                fold_int_bin(ty, IntBinOp::Or, av, bv)
            }
            DefInfo::Neg(ty, src) => {
                let av = eval_branch_const(src, defs, true_conds, false_conds, depth - 1)?;
                Some(0u64.wrapping_sub(av) & ty.mask_u64())
            }
            _ => None,
        }
    }

    let mut changed = false;
    let mut true_conds: FxSet<u32> = FxSet::default();
    let mut false_conds: FxSet<u32> = FxSet::default();
    let mut direct_repl: FxMap<u32, Val> = FxMap::default();
    // (`Add` of type `Ptr` only for what was one: `Inst::address_step`.)
    let mut ptr_step_cands: Vec<(Val, Val, IntBinOp, u64, Ty)> = Vec::new();
    let mut sub_blks: Vec<BlockId> = Vec::new();
    let mut stack: Vec<BlockId> = Vec::new();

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

        for &(succ, is_then) in &[(then_bb, true), (else_bb, false)] {
            let si = succ.index();
            if si == hi || is_lpad[si] || preds[si].len() != 1 || preds[si][0] != h_id || dom.rpo_idx[si] == u32::MAX {
                continue;
            }

            true_conds.clear();
            false_conds.clear();
            direct_repl.clear();
            ptr_step_cands.clear();
            let mut known_cmp: Option<KnownCmp> = None;

            match f.blocks[hi].term {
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
                    // Unconditional niche implication (both `BrICmpImm` and `BrIf(ICmpImm)`!):
                    // - `(val & -zext(c)) != 0` => `val` & `c == 1`.
                    // - `Select(c, val, K) != K` => `val` & `c == 1`; `Select(c, K, val) != K` => `val` & `c == 0`.
                }
                _ => continue,
            }

            if let Some(KnownCmp::Imm(ty, ICmpOp::Ne, lhs, c_imm)) = known_cmp {
                if c_imm == 0
                    && let Some((val, c)) = match_neg_mask(lhs, &defs)
                {
                    if let Some(typed_val) = unwrap_bitcast_to_ty(val, f.val_ty(lhs), &f.val_ty, &defs) {
                        direct_repl.insert(lhs.0, typed_val);
                    }
                    true_conds.insert(c.0);
                } else if let Some(DefInfo::Select(c, tval, fval)) = defs.get(lhs.index()).copied()
                    && let Some(cb) = unwrap_bool01(c, &defs)
                {
                    let mask = ty.mask_u64();
                    if matches!(defs.get(fval.index()).copied(), Some(DefInfo::Const(k)) if (k & mask) == c_imm) {
                        direct_repl.insert(lhs.0, tval);
                        true_conds.insert(cb.0);
                    } else if matches!(defs.get(tval.index()).copied(), Some(DefInfo::Const(k)) if (k & mask) == c_imm) {
                        direct_repl.insert(lhs.0, fval);
                        false_conds.insert(cb.0);
                    }
                }
            }

            {
                let h_insts = &f.blocks[hi].insts;
                if let Some(kc) = known_cmp {
                    for inst in h_insts {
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
                    for inst in h_insts {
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
                                    if f.val_ty(r) == f.val_ty(dst) {
                                        direct_repl.entry(dst.0).or_insert(r);
                                    }
                                }
                            }
                            Inst::Bitcast { dst, dst_ty, src } => {
                                let r = resolve_direct(src, &direct_repl);
                                if r != src
                                    && let Some(typed_r) = unwrap_bitcast_to_ty(r, dst_ty, &f.val_ty, &defs)
                                {
                                    direct_repl.entry(dst.0).or_insert(typed_r);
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

                for inst in h_insts {
                    match *inst {
                        Inst::PtrIdx { dst, base, idx, scale } if scale <= 4 => {
                            if let Some(iv) = eval_branch_const(idx, &defs, &true_conds, &false_conds, 6) {
                                let byte_off = iv.wrapping_shl(scale as u32);
                                if byte_off == 0 {
                                    let r = resolve_direct(base, &direct_repl);
                                    direct_repl.entry(dst.0).or_insert(r);
                                } else if byte_off <= 4095 {
                                    ptr_step_cands.push((dst, base, IntBinOp::Add, byte_off, Ty::Ptr));
                                }
                            }
                        }
                        Inst::MAdd { dst, ty: ty @ (Ty::Ptr | Ty::I64), lhs, rhs, acc, is_sub } => {
                            // `slice::Iter::next` non-pow2 stride (`madd x, has64, #40, cur`) -> `cur +/- 40`!
                            if let (Some(a), Some(b)) = (
                                eval_branch_const(lhs, &defs, &true_conds, &false_conds, 6),
                                eval_branch_const(rhs, &defs, &true_conds, &false_conds, 6),
                            ) {
                                let k = a.wrapping_mul(b);
                                if k == 0 {
                                    let r = resolve_direct(acc, &direct_repl);
                                    direct_repl.entry(dst.0).or_insert(r);
                                } else if k <= 4095 {
                                    ptr_step_cands.push((
                                        dst,
                                        acc,
                                        if is_sub { IntBinOp::Sub } else { IntBinOp::Add },
                                        k,
                                        ty,
                                    ));
                                }
                            }
                        }
                        Inst::IntBin { dst, ty: ty @ (Ty::Ptr | Ty::I64), op: IntBinOp::Add, lhs, rhs } => {
                            // `slice::Iter::next` strength-reduced stride (`cur + ((has64 << 5) + (has64 << 3))`,
                            // `cur + has64 * 40`, `cur + (has64 << 5)`, `cur + has64`) -> `cur + k`!
                            let found = eval_branch_const(rhs, &defs, &true_conds, &false_conds, 6)
                                .map(|k| (lhs, k))
                                .or_else(|| {
                                    eval_branch_const(lhs, &defs, &true_conds, &false_conds, 6).map(|k| (rhs, k))
                                });
                            if let Some((base, k)) = found {
                                if k == 0 {
                                    let r = resolve_direct(base, &direct_repl);
                                    direct_repl.entry(dst.0).or_insert(r);
                                } else if k <= 4095 {
                                    ptr_step_cands.push((dst, base, IntBinOp::Add, k, ty));
                                }
                            }
                        }
                        Inst::IntBin { dst, ty: ty @ (Ty::Ptr | Ty::I64), op: IntBinOp::Sub, lhs: base, rhs: step } => {
                            // `IterMut::next_back`: `end - zext(has_more) * elem_sz` -> `end - elem_sz`!
                            if let Some(k) = eval_branch_const(step, &defs, &true_conds, &false_conds, 6) {
                                if k == 0 {
                                    let r = resolve_direct(base, &direct_repl);
                                    direct_repl.entry(dst.0).or_insert(r);
                                } else if k <= 4095 {
                                    ptr_step_cands.push((dst, base, IntBinOp::Sub, k, ty));
                                }
                            }
                        }
                        Inst::Bitcast { dst, dst_ty: dt @ (Ty::Ptr | Ty::I64), src }
                        | Inst::Copy { dst, ty: dt @ (Ty::Ptr | Ty::I64), src } => {
                            // Propagate `lift.rs` `I64 <-> Ptr` bitcasts over `ptr_step_cands` and `direct_repl`
                            // so `Bitcast(Ptr, Sub(I64, Bitcast(I64, end), 40))` materializes as `end - 40`!
                            if let Some(&(_, base, op, k, ty)) = ptr_step_cands.iter().find(|c| c.0 == src)
                                && (ty == dt || dt == Ty::I64 || op == IntBinOp::Sub)
                                && let Some(eff_base) = unwrap_bitcast_to_ty(base, dt, &f.val_ty, &defs)
                                && !ptr_step_cands.iter().any(|c| c.0 == dst)
                            {
                                ptr_step_cands.push((dst, eff_base, op, k, dt));
                            } else {
                                let r = resolve_direct(src, &direct_repl);
                                if r != src
                                    && let Some(typed_r) = unwrap_bitcast_to_ty(r, dt, &f.val_ty, &defs)
                                {
                                    direct_repl.entry(dst.0).or_insert(typed_r);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }

            // Fast O(1) skip when neither `H` nor `succ`'s dominator subtree has any rewrite candidates!
            if direct_repl.is_empty() && ptr_step_cands.is_empty() && !subtree_has_cand[si] {
                continue;
            }

            // Collect the ENTIRE dominator subtree rooted at `succ` in pre-order (every block here is ONLY
            // reachable through edge `H -> succ`, so all facts implied by `H -> succ` hold throughout!).
            sub_blks.clear();
            stack.clear();
            stack.push(succ);
            while let Some(b) = stack.pop() {
                sub_blks.push(b);
                for &ch in dom.children[b.index()].iter().rev() {
                    stack.push(ch);
                }
            }

            // Also simplify any `Select`/`ICmp`/`ICmpImm`/`ZExt`/`Neg+And` defined INSIDE `succ`'s dominator subtree!
            if subtree_has_cand[si] {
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
                                    if f.val_ty(r) == f.val_ty(dst) {
                                        direct_repl.entry(dst.0).or_insert(r);
                                    }
                                }
                            }
                            Inst::Bitcast { dst, dst_ty, src } => {
                                let r = resolve_direct(src, &direct_repl);
                                if r != src
                                    && let Some(typed_r) = unwrap_bitcast_to_ty(r, dst_ty, &f.val_ty, &defs)
                                {
                                    direct_repl.entry(dst.0).or_insert(typed_r);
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
            for &(dst, base, op, k, ty) in &ptr_step_cands {
                if !used_in_sub.contains(&dst.0) {
                    continue;
                }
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
/// Respects mid-block unwinding `Call::lpad` edges: definitions emitted AFTER an unwinding call in block `B`
/// do NOT dominate `B`'s landing pad(s) or any merge block reachable via unwind, so `table`/`pure_calls` are
/// unwound back to `pre_lpad_mark` before visiting unwind-reachable children!
fn dom_gvn(f: &mut SsaFn, attrs: Option<&[FnAttrs]>, dom: &DomTree, preds: &[Vec<BlockId>]) -> bool {
    crate::check::pass(f, "gvn.dom_gvn", |f| dom_gvn_pass(f, attrs, dom, preds))
}

fn dom_gvn_pass(f: &mut SsaFn, attrs: Option<&[FnAttrs]>, dom: &DomTree, preds: &[Vec<BlockId>]) -> bool {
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

    fn unwind_to(
        table: &mut FxMap<ExprKey, Val>,
        undo: &mut Vec<(ExprKey, Option<Val>)>,
        pure_calls: &mut FxMap<PureCallKey, Vec<Val>>,
        undo_calls: &mut Vec<(PureCallKey, Option<Vec<Val>>)>,
        mark: usize,
        mark_calls: usize,
    ) {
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

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        f: &mut SsaFn,
        dom: &DomTree,
        preds: &[Vec<BlockId>],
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
        let mut pre_lpad_mark: Option<(usize, usize)> = None;
        let mut lpad_targets: Vec<BlockId> = Vec::new();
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
            if let Inst::Call(ref ci) = inst
                && let Some(lp) = ci.lpad
            {
                if pre_lpad_mark.is_none() {
                    pre_lpad_mark = Some((undo.len(), undo_calls.len()));
                }
                lpad_targets.push(lp);
            }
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

        if let Some((lp_undo, lp_calls)) = pre_lpad_mark {
            // Only children whose SOLE predecessor is `b` via `b.term` (not via `lpad`) are guaranteed to run
            // AFTER `b`'s post-call instructions! All `lpad` targets and multi-pred merge children see only
            // the pre-call `table`/`pure_calls` state!
            let mut post_call_children: Vec<BlockId> = Vec::new();
            let mut pre_call_children: Vec<BlockId> = Vec::new();
            for &child in &dom.children[bi] {
                let ci = child.index();
                let normal_only = !lpad_targets.contains(&child)
                    && preds[ci].len() == 1
                    && preds[ci][0] == b;
                if normal_only {
                    post_call_children.push(child);
                } else {
                    pre_call_children.push(child);
                }
            }
            for child in post_call_children {
                dfs(f, dom, preds, attrs, child, repl, table, undo, pure_calls, undo_calls, changed);
            }
            unwind_to(table, undo, pure_calls, undo_calls, lp_undo, lp_calls);
            for child in pre_call_children {
                dfs(f, dom, preds, attrs, child, repl, table, undo, pure_calls, undo_calls, changed);
            }
        } else {
            for &child in &dom.children[bi] {
                dfs(f, dom, preds, attrs, child, repl, table, undo, pure_calls, undo_calls, changed);
            }
        }
        unwind_to(table, undo, pure_calls, undo_calls, mark, mark_calls);
    }

    dfs(
        f,
        dom,
        preds,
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
        Inst::IntBinImm { ty, op, imm, .. } => !op.may_trap_by(ty, imm),
        _ => false,
    }
}

/// Converts small pure diamond (`H -> (T, E) -> M`) and triangle (`H -> T -> M, H -> M`) branches — including nested
/// multi-way `if / else if / else` chains feeding a multi-predecessor merge block `M` — into branchless `Inst::Select`
/// (`csel` on ARM64), unlocking NEON auto-vectorization and eliminating branch mispredicts.
pub(crate) fn if_convert_diamonds(f: &mut SsaFn) -> bool {
    crate::check::pass(f, "gvn.if_convert", |f| {
        let changed = if_convert_diamonds_pass(f);
        if changed {
            // (A header may be nothing but a call and a branch on its result.)
            f.cut_after_unwinding_calls();
        }
        changed
    })
}

fn if_convert_diamonds_pass(f: &mut SsaFn) -> bool {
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

            // Hoist pure arm instructions into `H`, where they run on more paths.
            for (hoist, arm) in [(t_hoist, then_bb), (e_hoist, else_bb)] {
                if hoist {
                    f.forget_nonnull(arm, 0);
                }
            }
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
#[allow(dead_code)]
pub(crate) fn fold_switch_chains(f: &mut SsaFn) -> bool {
    if f.blocks.len() < 6 {
        return false;
    }
    let preds = f.preds();
    fold_switch_chains_with_preds(f, &preds)
}

/// Lightweight single-pass RPO unsigned upper-bound analysis (`max_u[v]`) for switch domain pruning
/// and identity/exhaustive switch collapsing (`and w, #3` -> `max_u = 3`, `lsr #62` -> `max_u = 3`, etc.).
fn compute_val_max_u64(f: &SsaFn) -> Vec<u64> {
    let nv = f.val_ty.len();
    let mut max_u: Vec<u64> = f.val_ty.iter().map(|t| t.mask_u64()).collect();
    let rpo = f.rpo();
    for &b in &rpo {
        for inst in &f.blocks[b.index()].insts {
            match *inst {
                Inst::Const { dst, ty, val } if ty.is_scalar_gpr() => {
                    max_u[dst.index()] = val & ty.mask_u64();
                }
                Inst::Copy { dst, src, .. } => {
                    max_u[dst.index()] = max_u[src.index()];
                }
                Inst::Bitcast { dst, dst_ty, src } if dst_ty.bytes() == f.val_ty[src.index()].bytes() => {
                    max_u[dst.index()] = max_u[src.index()];
                }
                Inst::ZExt { dst, src_ty, src, .. } => {
                    max_u[dst.index()] = max_u[src.index()].min(src_ty.mask_u64());
                }
                Inst::Trunc { dst, dst_ty, src, .. } => {
                    max_u[dst.index()] = max_u[src.index()].min(dst_ty.mask_u64());
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::And, lhs, imm } => {
                    max_u[dst.index()] = max_u[lhs.index()].min(imm & ty.mask_u64());
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::LShr, lhs, imm } => {
                    let bits = ty.bits();
                    if bits > 0 {
                        let sh = (imm as u32) & (bits - 1);
                        max_u[dst.index()] = (max_u[lhs.index()] & ty.mask_u64()) >> sh;
                    }
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::URem, imm, .. } => {
                    let k = imm & ty.mask_u64();
                    if k > 0 {
                        max_u[dst.index()] = k - 1;
                    }
                }
                Inst::IntBin { dst, ty, op: IntBinOp::And, lhs, rhs } => {
                    let mask = ty.mask_u64();
                    max_u[dst.index()] = (max_u[lhs.index()] & mask).min(max_u[rhs.index()] & mask);
                }
                Inst::ICmp { dst, .. } | Inst::ICmpImm { dst, .. } | Inst::FCmp { dst, .. } => {
                    max_u[dst.index()] = 1;
                }
                _ => {}
            }
        }
    }
    let _ = nv;
    max_u
}

fn fold_switch_chains_with_preds(f: &mut SsaFn, preds: &[Vec<BlockId>]) -> bool {
    crate::check::pass(f, "gvn.switch_chains", |f| fold_switch_chains_with_preds_pass(f, preds))
}

fn fold_switch_chains_with_preds_pass(f: &mut SsaFn, preds: &[Vec<BlockId>]) -> bool {
    let nb = f.blocks.len();
    if nb < 4 {
        return false;
    }
    let nv = f.val_ty.len();
    let max_u = compute_val_max_u64(f);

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

        if aborted || internal.len() < 2 || cases_map.len() < 2 {
            continue;
        }
        let root_max = max_u[root_val.index()] & root_ty.mask_u64();
        let small_exhaustive =
            root_max <= 15 && (0..=root_max).all(|k| cases_map.contains_key(&k));
        // For small 2..=4-arm chains (e.g. `SpanData::decode` `match tag & 3 { 0=>0, 1=>1, 2=>2, 3=>3 }`),
        // also convert to `Switch` when either (a) all arms are pure constant trampolines (so `fold_const_switches`
        // immediately collapses them branchlessly / to identity!) OR (b) `small_exhaustive` kills a dead trap default!
        let is_const_tramp_chain = if cases_map.len() < 5 {
            let mut arms_check: Vec<BlockId> = cases_map.values().copied().collect();
            if !small_exhaustive
                && let Some(d) = default_bb
                && !arms_check.contains(&d)
            {
                arms_check.push(d);
            }
            arms_check.sort_unstable_by_key(|b| b.0);
            arms_check.dedup();
            let all_pure_ret = !arms_check.is_empty()
                && arms_check.iter().all(|&ab| {
                    let b = &f.blocks[ab.index()];
                    b.phis.is_empty()
                        && b.insts.iter().all(|i| matches!(i, Inst::Const { .. } | Inst::Copy { .. }))
                        && matches!(b.term, Terminator::Ret(ref r) if r.len() == 1 && r[0].1.is_scalar_gpr())
                });
            let merge_cand = arms_check.iter().copied().find_map(|ab| {
                let b = &f.blocks[ab.index()];
                if b.phis.is_empty() && let Terminator::Jump(t) = b.term && t != head_bb {
                    Some(t)
                } else {
                    None
                }
            });
            let all_pure_merge = merge_cand.is_some_and(|m| {
                !f.blocks[m.index()].phis.is_empty()
                    && arms_check.iter().all(|&ab| {
                        ab == m || {
                            let b = &f.blocks[ab.index()];
                            b.phis.is_empty()
                                && b.term == Terminator::Jump(m)
                                && b.insts.iter().all(|i| matches!(i, Inst::Const { .. } | Inst::Copy { .. }))
                        }
                    })
            });
            all_pure_ret || all_pure_merge
        } else {
            false
        };
        let default_is_dead_trap = small_exhaustive
            && default_bb.is_some_and(|d| {
                !cases_map.values().any(|&b| b == d)
                    && matches!(f.blocks[d.index()].term, Terminator::Unreachable | Terminator::Trap)
                    && f.blocks[d.index()].insts.len() <= 2
            });
        if cases_map.len() < 5 && !is_const_tramp_chain && !default_is_dead_trap {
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
        if cases.is_empty() {
            continue;
        }
        cases.sort_unstable_by_key(|&(k, _)| k);
        let default = if small_exhaustive {
            // `0..=root_max` is 100% exhaustive: drop unreachable `default_bb` and promote last case to `default`!
            let (_, last_tgt) = cases.pop().unwrap();
            cases.retain(|&(_, b)| b != last_tgt);
            last_tgt
        } else if let Some(d) = default_bb {
            cases.retain(|&(_, b)| b != d);
            d
        } else {
            cases[0].1
        };
        if cases.is_empty() {
            continue;
        }
        if !is_const_tramp_chain && !default_is_dead_trap && (cases.len() < 5 || !is_dense_jump_table(root_ty, &cases)) {
            continue;
        }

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

/// Folds constant-returning `Terminator::Switch`es (both direct `Ret(const)` arms and `Jump(M)` single-Phi
/// merges, e.g. `matches!(kind, ...)`, `is_*()`, `bit_width()`, `precedence()`) into branchless contiguous
/// range checks, 64-bit bitmask tests, 4-bit/8-bit packed 64-bit LUTs, or linear/affine expressions!
fn fold_const_switches(f: &mut SsaFn) -> bool {
    crate::check::pass(f, "gvn.const_switches", |f| {
        let changed = fold_const_switches_pass(f);
        if changed {
            // (A header may be nothing but a call and a branch on its result.)
            f.cut_after_unwinding_calls();
        }
        changed
    })
}

fn fold_const_switches_pass(f: &mut SsaFn) -> bool {
    let nb = f.blocks.len();
    if nb == 0 || !f.blocks.iter().any(|b| matches!(b.term, Terminator::Switch { .. })) {
        return false;
    }

    let nv = f.val_ty.len();
    let mut const_val: Vec<Option<u64>> = vec![None; nv];
    let mut copy_src: Vec<Option<Val>> = vec![None; nv];
    let mut val_uses = vec![0u32; nv];
    for blk in &f.blocks {
        for phi in &blk.phis {
            for &(_, v) in &phi.args {
                if v.is_valid() {
                    val_uses[v.index()] = val_uses[v.index()].saturating_add(1);
                }
            }
        }
        for inst in &blk.insts {
            match *inst {
                Inst::Const { dst, ty, val } if ty.is_scalar_gpr() => {
                    const_val[dst.index()] = Some(val & ty.mask_u64());
                }
                Inst::Copy { dst, src, .. } => {
                    copy_src[dst.index()] = Some(src);
                }
                _ => {}
            }
            inst.for_each_use(|v| {
                if v.is_valid() {
                    val_uses[v.index()] = val_uses[v.index()].saturating_add(1);
                }
            });
        }
        blk.term.for_each_use(|v| {
            if v.is_valid() {
                val_uses[v.index()] = val_uses[v.index()].saturating_add(1);
            }
        });
    }
    for vi in 0..nv {
        if const_val[vi].is_none() && copy_src[vi].is_some() {
            let mut cur = Val(vi as u32);
            for _ in 0..8 {
                if let Some(c) = const_val[cur.index()] {
                    const_val[vi] = Some(c);
                    break;
                }
                if let Some(src) = copy_src[cur.index()] {
                    cur = src;
                } else {
                    break;
                }
            }
        }
    }

    #[derive(Clone, Copy)]
    enum ConstSwitchPlan {
        SingleConst(u64),
        Identity,
        Contiguous { lo: u64, span: u64, c_hit: u64, c_def: u64 },
        Bitmask { base: u64, range: u64, mask: u64, c_hit: u64, c_def: u64 },
        PackedLut { base: u64, range: u64, elem_bits: u8, lut: u64, c_def: u64 },
        Affine { lo: u64, span: u64, c0: u64, step: u64, c_def: u64 },
    }

    #[derive(Clone, Copy)]
    enum InvPhiVal {
        Existing(Val),
        MaterializeConst(Ty, u64),
    }

    enum SwitchShape {
        Ret {
            reg: AbiReg,
            r_ty: Ty,
            arm_consts: Vec<(BlockId, u64)>,
        },
        Merge {
            merge_bb: BlockId,
            phi_idx: usize,
            r_ty: Ty,
            arm_consts: Vec<(BlockId, u64)>,
            inv_phis: Vec<(usize, InvPhiVal)>,
        },
        MergeAllInv {
            merge_bb: BlockId,
            inv_phis: Vec<(usize, InvPhiVal)>,
        },
    }

    let max_u = compute_val_max_u64(f);
    let mut preds = f.preds();
    let mut any_changed = false;

    for hi in 0..nb {
        let head_bb = BlockId(hi as u32);
        let (val, ty, mut default, mut cases) = match &f.blocks[hi].term {
            Terminator::Switch { val, ty, default, cases }
                if matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64)
                    && !cases.is_empty()
                    && cases.len() <= 256 =>
            {
                (*val, *ty, *default, cases.clone())
            }
            _ => continue,
        };

        // If `val` has a proven small unsigned upper bound (`0..=domain_max`, e.g. `and w, #3`) and EVERY
        // value in `0..=domain_max` is explicitly handled in `cases`, `default` is mathematically unreachable:
        // drop `default` (killing dead `brk #1` traps!) and promote the last case to `default`!
        let ty_mask_init = ty.mask_u64();
        let domain_max = max_u.get(val.index()).copied().unwrap_or(ty_mask_init) & ty_mask_init;
        if domain_max <= 63 && (0..=domain_max).all(|k| cases.iter().any(|&(ck, _)| (ck & ty_mask_init) == k)) {
            let old_default = default;
            let mut in_dom: Vec<(u64, BlockId)> = cases
                .iter()
                .copied()
                .filter(|&(ck, _)| (ck & ty_mask_init) <= domain_max)
                .collect();
            in_dom.sort_unstable_by_key(|&(ck, _)| ck & ty_mask_init);
            if let Some((_, new_def)) = in_dom.pop() {
                in_dom.retain(|&(_, t)| t != new_def);
                default = new_def;
                cases = in_dom;
                if cases.is_empty() {
                    f.blocks[hi].term = Terminator::Jump(default);
                } else {
                    f.blocks[hi].term = Terminator::Switch { val, ty, default, cases: cases.clone() };
                }
                if old_default != default && !cases.iter().any(|&(_, t)| t == old_default) {
                    preds[old_default.index()].retain(|&p| p != head_bb);
                    for phi in &mut f.blocks[old_default.index()].phis {
                        phi.args.retain(|&(pr, _)| pr != head_bb);
                    }
                }
                any_changed = true;
                if cases.is_empty() {
                    continue;
                }
            }
        }

        let mut arm_blocks: Vec<BlockId> = Vec::with_capacity(cases.len().min(32) + 1);
        arm_blocks.push(default);
        for &(_, tgt) in &cases {
            if !arm_blocks.contains(&tgt) {
                arm_blocks.push(tgt);
            }
        }
        // Soundness: reject self-looping switches or landing-pad targets sharing `head_bb`.
        if arm_blocks.contains(&head_bb)
            || f.blocks[hi]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::Call(ci) if ci.lpad.is_some_and(|lp| arm_blocks.contains(&lp))))
        {
            continue;
        }

        // Shape 1: Every arm is a pure constant `Ret([(reg, r_ty, const)])` with identical `(reg, r_ty)`.
        let mut shape: Option<SwitchShape> = None;
        {
            let mut ret_ok = true;
            let mut ret_sig: Option<(AbiReg, Ty)> = None;
            let mut arm_consts: Vec<(BlockId, u64)> = Vec::with_capacity(arm_blocks.len());
            for &ab in &arm_blocks {
                let b = &f.blocks[ab.index()];
                if !b.phis.is_empty()
                    || !b.insts.iter().all(|i| matches!(i, Inst::Const { .. } | Inst::Copy { .. }))
                {
                    ret_ok = false;
                    break;
                }
                if let Terminator::Ret(ref rets) = b.term
                    && rets.len() == 1
                {
                    let (reg, r_ty, rv) = rets[0];
                    if !r_ty.is_scalar_gpr() {
                        ret_ok = false;
                        break;
                    }
                    let Some(c) = const_val.get(rv.index()).copied().flatten() else {
                        ret_ok = false;
                        break;
                    };
                    match ret_sig {
                        None => ret_sig = Some((reg, r_ty)),
                        Some(sig) if sig == (reg, r_ty) => {}
                        Some(_) => {
                            ret_ok = false;
                            break;
                        }
                    }
                    arm_consts.push((ab, c & r_ty.mask_u64()));
                } else {
                    ret_ok = false;
                    break;
                }
            }
            if ret_ok
                && let Some((reg, r_ty)) = ret_sig
            {
                shape = Some(SwitchShape::Ret { reg, r_ty, arm_consts });
            }
        }

        // Shape 2: Every arm is either a pure trampoline `Jump(M)` or `M` itself, feeding `M`'s Phi(s).
        if shape.is_none()
            && let Some(merge_bb) = arm_blocks.iter().copied().find_map(|ab| {
                let b = &f.blocks[ab.index()];
                if b.phis.is_empty()
                    && let Terminator::Jump(tgt) = b.term
                    && tgt != head_bb
                {
                    Some(tgt)
                } else {
                    None
                }
            })
            && !f.blocks[hi]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::Call(ci) if ci.lpad == Some(merge_bb)))
        {
            let mb = &f.blocks[merge_bb.index()];
            let mut merge_ok = !mb.phis.is_empty();
            if merge_ok {
                for &ab in &arm_blocks {
                    if ab == merge_bb {
                        continue;
                    }
                    let b = &f.blocks[ab.index()];
                    if !b.phis.is_empty()
                        || b.term != Terminator::Jump(merge_bb)
                        || !b.insts.iter().all(|i| matches!(i, Inst::Const { .. } | Inst::Copy { .. }))
                    {
                        merge_ok = false;
                        break;
                    }
                    // If `ab` is single-pred (`[head_bb]`) and will be orphaned, no def in `ab` may escape
                    // outside `ab` and `merge_bb`'s Phi entries `(ab, _)`.
                    if preds[ab.index()].len() == 1 && preds[ab.index()][0] == head_bb {
                        for inst in &b.insts {
                            if let Some(d) = inst.dst() {
                                let mut local_u = 0u32;
                                for inst2 in &b.insts {
                                    inst2.for_each_use(|u| {
                                        if u == d {
                                            local_u += 1;
                                        }
                                    });
                                }
                                for phi in &mb.phis {
                                    for &(pr, v) in &phi.args {
                                        if pr == ab && v == d {
                                            local_u += 1;
                                        }
                                    }
                                }
                                if val_uses.get(d.index()).copied().unwrap_or(u32::MAX) != local_u {
                                    merge_ok = false;
                                    break;
                                }
                            }
                        }
                        if !merge_ok {
                            break;
                        }
                    }
                }
            }
            if merge_ok {
                // Collect every SSA value defined inside any trampoline arm (`ab != merge_bb`): if an invariant Phi
                // value lives in a trampoline arm that will be orphaned/cleared, we MUST materialize a fresh `Const`
                // in `head_bb` (never reference a value whose defining block is about to be cleared!).
                let mut arm_defs: Vec<Val> = Vec::new();
                for &ab in &arm_blocks {
                    if ab == merge_bb {
                        continue;
                    }
                    for inst in &f.blocks[ab.index()].insts {
                        if let Some(d) = inst.dst() {
                            arm_defs.push(d);
                        }
                    }
                }
                let mut target_phi: Option<(usize, Ty, Vec<(BlockId, u64)>)> = None;
                let mut inv_phis: Vec<(usize, InvPhiVal)> = Vec::new();
                for (pi, phi) in mb.phis.iter().enumerate() {
                    let mut edge_vals: Vec<(BlockId, Val)> = Vec::with_capacity(arm_blocks.len());
                    for &ab in &arm_blocks {
                        let edge_pred = if ab == merge_bb { head_bb } else { ab };
                        if let Some(&(_, v)) = phi.args.iter().find(|&&(pr, _)| pr == edge_pred) {
                            edge_vals.push((ab, v));
                        } else {
                            merge_ok = false;
                            break;
                        }
                    }
                    if !merge_ok {
                        break;
                    }
                    let first_v = edge_vals[0].1;
                    if edge_vals.iter().all(|&(_, v)| v == first_v) {
                        if !arm_defs.contains(&first_v) {
                            inv_phis.push((pi, InvPhiVal::Existing(first_v)));
                        } else if phi.ty.is_scalar_gpr()
                            && let Some(c) = const_val.get(first_v.index()).copied().flatten()
                        {
                            inv_phis.push((pi, InvPhiVal::MaterializeConst(phi.ty, c & phi.ty.mask_u64())));
                        } else {
                            merge_ok = false;
                            break;
                        }
                    } else if target_phi.is_none() && phi.ty.is_scalar_gpr() {
                        let r_mask = phi.ty.mask_u64();
                        let mut arm_consts = Vec::with_capacity(arm_blocks.len());
                        let mut all_const = true;
                        for &(ab, v) in &edge_vals {
                            if let Some(c) = const_val.get(v.index()).copied().flatten() {
                                arm_consts.push((ab, c & r_mask));
                            } else {
                                all_const = false;
                                break;
                            }
                        }
                        if all_const {
                            target_phi = Some((pi, phi.ty, arm_consts));
                        } else {
                            merge_ok = false;
                            break;
                        }
                    } else {
                        merge_ok = false;
                        break;
                    }
                }
                if merge_ok {
                    shape = match target_phi {
                        Some((phi_idx, r_ty, arm_consts)) => {
                            Some(SwitchShape::Merge { merge_bb, phi_idx, r_ty, arm_consts, inv_phis })
                        }
                        None => Some(SwitchShape::MergeAllInv { merge_bb, inv_phis }),
                    };
                }
            }
        }

        let Some(shape) = shape else {
            continue;
        };

        // Fast path: all Phi values at `merge_bb` are identical across every arm -> collapse directly to `Jump(M)`!
        if let SwitchShape::MergeAllInv { merge_bb, inv_phis } = shape {
            let dead_arms: Vec<BlockId> = arm_blocks
                .iter()
                .copied()
                .filter(|&ab| ab != merge_bb && preds[ab.index()].len() == 1 && preds[ab.index()][0] == head_bb)
                .collect();
            let mut resolved_inv: Vec<(usize, Val)> = Vec::with_capacity(inv_phis.len());
            for (pi, iv) in inv_phis {
                let v_same = match iv {
                    InvPhiVal::Existing(v) => v,
                    InvPhiVal::MaterializeConst(pty, c) => {
                        let nv = f.new_val(pty);
                        f.blocks[hi].insts.push(Inst::Const { dst: nv, ty: pty, val: c });
                        nv
                    }
                };
                resolved_inv.push((pi, v_same));
            }
            let mb = &mut f.blocks[merge_bb.index()];
            for (pi, v_same) in resolved_inv {
                let phi = &mut mb.phis[pi];
                phi.args.retain(|&(pr, _)| !dead_arms.contains(&pr));
                if let Some(entry) = phi.args.iter_mut().find(|(pr, _)| *pr == head_bb) {
                    entry.1 = v_same;
                } else {
                    phi.args.push((head_bb, v_same));
                }
            }
            f.blocks[hi].term = Terminator::Jump(merge_bb);
            for &ab in &arm_blocks {
                if ab != merge_bb {
                    preds[ab.index()].retain(|&p| p != head_bb);
                }
            }
            if !preds[merge_bb.index()].contains(&head_bb) {
                preds[merge_bb.index()].push(head_bb);
            }
            for da in dead_arms {
                f.blocks[da.index()].insts.clear();
                f.blocks[da.index()].term = Terminator::Unreachable;
            }
            any_changed = true;
            continue;
        }

        let (r_ty, arm_consts) = match &shape {
            SwitchShape::Ret { r_ty, arm_consts, .. }
            | SwitchShape::Merge { r_ty, arm_consts, .. } => (*r_ty, arm_consts.as_slice()),
            SwitchShape::MergeAllInv { .. } => unreachable!(),
        };
        let arm_const_of = |bb: BlockId| -> u64 {
            arm_consts.iter().find(|&&(b, _)| b == bb).unwrap().1
        };
        let c_def = arm_const_of(default);
        let ty_mask = ty.mask_u64();

        let mut key_map: Vec<(u64, u64)> = Vec::with_capacity(cases.len());
        let mut dup_conflict = false;
        for &(k, tgt) in &cases {
            let km = k & ty_mask;
            let ck = arm_const_of(tgt);
            if let Some(&(_, prev)) = key_map.iter().find(|&&(pk, _)| pk == km) {
                if prev != ck {
                    dup_conflict = true;
                    break;
                }
            } else {
                key_map.push((km, ck));
            }
        }
        if dup_conflict {
            continue;
        }
        let mut non_def: Vec<(u64, u64)> = key_map.iter().copied().filter(|&(_, ck)| ck != c_def).collect();
        non_def.sort_unstable_by_key(|&(k, _)| k);

        // Check `Identity` FIRST (`0 => 0, 1 => 1, ..., domain_max => domain_max`, e.g. `SpanData::decode` `tag & 3`!):
        // collapses 4-arm enum-tag reconstruction switches straight to `val` (ZERO instructions, ZERO branches)!
        let is_identity = domain_max <= 63
            && matches!(r_ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64)
            && (0..=domain_max).all(|k| {
                let ck = key_map.iter().find(|&&(pk, _)| pk == k).map_or(c_def, |&(_, c)| c);
                ck == (k & r_ty.mask_u64())
            });

        let plan: Option<ConstSwitchPlan> = if non_def.is_empty() {
            Some(ConstSwitchPlan::SingleConst(c_def))
        } else if is_identity {
            Some(ConstSwitchPlan::Identity)
        } else {
            let lo = non_def[0].0;
            let hi_k = non_def.last().unwrap().0;
            let span = hi_k - lo;
            let contiguous = span < 256 && (non_def.len() as u64) == span + 1;
            let first_c = non_def[0].1;
            let all_same_hit = non_def.iter().all(|&(_, c)| c == first_c);

            if all_same_hit {
                if contiguous && (non_def.len() as u128) == (ty_mask as u128) + 1 {
                    Some(ConstSwitchPlan::SingleConst(first_c))
                } else if contiguous {
                    Some(ConstSwitchPlan::Contiguous { lo, span, c_hit: first_c, c_def })
                } else if span < 64 {
                    let base = if hi_k < 64 { 0 } else { lo };
                    let range = hi_k - base;
                    let mut mask = 0u64;
                    for &(k, _) in &non_def {
                        mask |= 1u64 << (k - base);
                    }
                    Some(ConstSwitchPlan::Bitmask { base, range, mask, c_hit: first_c, c_def })
                } else {
                    None
                }
            } else if matches!(r_ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64) {
                let all_nibble = non_def.iter().all(|&(_, c)| c <= 15);
                let all_byte = non_def.iter().all(|&(_, c)| c <= 255);
                if span < 16 && all_nibble && (contiguous || c_def <= 15) {
                    let base = if hi_k < 16 && ((non_def.len() as u64) == hi_k + 1 || c_def <= 15) {
                        0
                    } else {
                        lo
                    };
                    let range = hi_k - base;
                    let mut lut = 0u64;
                    for i in 0..=range {
                        let lane = non_def
                            .binary_search_by_key(&(base + i), |&(k, _)| k)
                            .map_or(c_def, |idx| non_def[idx].1);
                        lut |= (lane & 0xF) << (4 * i);
                    }
                    Some(ConstSwitchPlan::PackedLut { base, range, elem_bits: 4, lut, c_def })
                } else if span < 8 && all_byte && (contiguous || c_def <= 255) {
                    let base = if hi_k < 8 && ((non_def.len() as u64) == hi_k + 1 || c_def <= 255) {
                        0
                    } else {
                        lo
                    };
                    let range = hi_k - base;
                    let mut lut = 0u64;
                    for i in 0..=range {
                        let lane = non_def
                            .binary_search_by_key(&(base + i), |&(k, _)| k)
                            .map_or(c_def, |idx| non_def[idx].1);
                        lut |= (lane & 0xFF) << (8 * i);
                    }
                    Some(ConstSwitchPlan::PackedLut { base, range, elem_bits: 8, lut, c_def })
                } else if contiguous && non_def.len() >= 3 {
                    let r_mask = r_ty.mask_u64();
                    let c0 = non_def[0].1;
                    let step = non_def[1].1.wrapping_sub(c0) & r_mask;
                    if matches!(step, 1 | 2 | 4 | 8)
                        && non_def
                            .iter()
                            .enumerate()
                            .all(|(i, &(_, ck))| ck == c0.wrapping_add((i as u64).wrapping_mul(step)) & r_mask)
                    {
                        Some(ConstSwitchPlan::Affine { lo, span, c0, step, c_def })
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        };

        let Some(plan) = plan else {
            continue;
        };

        // Materialize the branchless expression in `head_bb`!
        let mut emit: Vec<Inst> = Vec::with_capacity(10);
        let res = match plan {
            ConstSwitchPlan::SingleConst(c) => {
                let d = f.new_val(r_ty);
                emit.push(Inst::Const { dst: d, ty: r_ty, val: c });
                d
            }
            ConstSwitchPlan::Identity => {
                if r_ty == ty {
                    val
                } else if r_ty.bytes() < ty.bytes() {
                    let d = f.new_val(r_ty);
                    emit.push(Inst::Trunc { dst: d, dst_ty: r_ty, src_ty: ty, src: val });
                    d
                } else if r_ty.bytes() > ty.bytes() {
                    let d = f.new_val(r_ty);
                    emit.push(Inst::ZExt { dst: d, dst_ty: r_ty, src_ty: ty, src: val });
                    d
                } else {
                    let d = f.new_val(r_ty);
                    emit.push(Inst::Bitcast { dst: d, dst_ty: r_ty, src: val });
                    d
                }
            }
            ConstSwitchPlan::Contiguous { lo, span, c_hit, c_def } => {
                let (cmp_lhs, cmp_op, cmp_imm) = if span == 0 {
                    (val, ICmpOp::Eq, lo)
                } else if lo == 0 {
                    (val, ICmpOp::ULe, span)
                } else {
                    let diff = f.new_val(ty);
                    emit.push(Inst::IntBinImm { dst: diff, ty, op: IntBinOp::Sub, lhs: val, imm: lo });
                    (diff, ICmpOp::ULe, span)
                };
                if c_hit == 1 && c_def == 0 && r_ty != Ty::Ptr {
                    let hit = f.new_val(Ty::I8);
                    emit.push(Inst::ICmpImm { dst: hit, ty, op: cmp_op, lhs: cmp_lhs, imm: cmp_imm });
                    if r_ty == Ty::I8 {
                        hit
                    } else {
                        let z = f.new_val(r_ty);
                        emit.push(Inst::ZExt { dst: z, dst_ty: r_ty, src_ty: Ty::I8, src: hit });
                        z
                    }
                } else if c_hit == 0 && c_def == 1 && r_ty != Ty::Ptr {
                    let miss = f.new_val(Ty::I8);
                    emit.push(Inst::ICmpImm { dst: miss, ty, op: cmp_op.invert(), lhs: cmp_lhs, imm: cmp_imm });
                    if r_ty == Ty::I8 {
                        miss
                    } else {
                        let z = f.new_val(r_ty);
                        emit.push(Inst::ZExt { dst: z, dst_ty: r_ty, src_ty: Ty::I8, src: miss });
                        z
                    }
                } else {
                    let hit = f.new_val(Ty::I8);
                    emit.push(Inst::ICmpImm { dst: hit, ty, op: cmp_op, lhs: cmp_lhs, imm: cmp_imm });
                    let tv = f.new_val(r_ty);
                    let fv = f.new_val(r_ty);
                    let sel = f.new_val(r_ty);
                    emit.push(Inst::Const { dst: tv, ty: r_ty, val: c_hit });
                    emit.push(Inst::Const { dst: fv, ty: r_ty, val: c_def });
                    emit.push(Inst::Select { dst: sel, ty: r_ty, cond: hit, tval: tv, fval: fv });
                    sel
                }
            }
            ConstSwitchPlan::Bitmask { base, range, mask, c_hit, c_def } => {
                let v64 = if ty == Ty::I64 {
                    val
                } else {
                    let z = f.new_val(Ty::I64);
                    emit.push(Inst::ZExt { dst: z, dst_ty: Ty::I64, src_ty: ty, src: val });
                    z
                };
                let idx64 = if base == 0 {
                    v64
                } else {
                    let s = f.new_val(Ty::I64);
                    emit.push(Inst::IntBinImm { dst: s, ty: Ty::I64, op: IntBinOp::Sub, lhs: v64, imm: base });
                    s
                };
                let in_rng = f.new_val(Ty::I8);
                emit.push(Inst::ICmpImm { dst: in_rng, ty: Ty::I64, op: ICmpOp::ULe, lhs: idx64, imm: range });
                let mask_c = f.new_val(Ty::I64);
                emit.push(Inst::Const { dst: mask_c, ty: Ty::I64, val: mask });
                let shifted = f.new_val(Ty::I64);
                emit.push(Inst::IntBin { dst: shifted, ty: Ty::I64, op: IntBinOp::LShr, lhs: mask_c, rhs: idx64 });
                let bit64 = f.new_val(Ty::I64);
                emit.push(Inst::IntBinImm { dst: bit64, ty: Ty::I64, op: IntBinOp::And, lhs: shifted, imm: 1 });
                let bit8 = f.new_val(Ty::I8);
                emit.push(Inst::Trunc { dst: bit8, dst_ty: Ty::I8, src_ty: Ty::I64, src: bit64 });
                let is_hit = f.new_val(Ty::I8);
                emit.push(Inst::IntBin { dst: is_hit, ty: Ty::I8, op: IntBinOp::And, lhs: in_rng, rhs: bit8 });
                if c_hit == 1 && c_def == 0 && r_ty != Ty::Ptr {
                    if r_ty == Ty::I8 {
                        is_hit
                    } else {
                        let z = f.new_val(r_ty);
                        emit.push(Inst::ZExt { dst: z, dst_ty: r_ty, src_ty: Ty::I8, src: is_hit });
                        z
                    }
                } else if c_hit == 0 && c_def == 1 && r_ty != Ty::Ptr {
                    let inv = f.new_val(Ty::I8);
                    emit.push(Inst::IntBinImm { dst: inv, ty: Ty::I8, op: IntBinOp::Xor, lhs: is_hit, imm: 1 });
                    if r_ty == Ty::I8 {
                        inv
                    } else {
                        let z = f.new_val(r_ty);
                        emit.push(Inst::ZExt { dst: z, dst_ty: r_ty, src_ty: Ty::I8, src: inv });
                        z
                    }
                } else {
                    let tv = f.new_val(r_ty);
                    let fv = f.new_val(r_ty);
                    let sel = f.new_val(r_ty);
                    emit.push(Inst::Const { dst: tv, ty: r_ty, val: c_hit });
                    emit.push(Inst::Const { dst: fv, ty: r_ty, val: c_def });
                    emit.push(Inst::Select { dst: sel, ty: r_ty, cond: is_hit, tval: tv, fval: fv });
                    sel
                }
            }
            ConstSwitchPlan::PackedLut { base, range, elem_bits, lut, c_def } => {
                let v64 = if ty == Ty::I64 {
                    val
                } else {
                    let z = f.new_val(Ty::I64);
                    emit.push(Inst::ZExt { dst: z, dst_ty: Ty::I64, src_ty: ty, src: val });
                    z
                };
                let idx64 = if base == 0 {
                    v64
                } else {
                    let s = f.new_val(Ty::I64);
                    emit.push(Inst::IntBinImm { dst: s, ty: Ty::I64, op: IntBinOp::Sub, lhs: v64, imm: base });
                    s
                };
                let in_rng = f.new_val(Ty::I8);
                emit.push(Inst::ICmpImm { dst: in_rng, ty: Ty::I64, op: ICmpOp::ULe, lhs: idx64, imm: range });
                let sh_amt = if elem_bits == 4 { 2u64 } else { 3u64 };
                let sh = f.new_val(Ty::I64);
                emit.push(Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: idx64, imm: sh_amt });
                let lut_c = f.new_val(Ty::I64);
                emit.push(Inst::Const { dst: lut_c, ty: Ty::I64, val: lut });
                let shifted = f.new_val(Ty::I64);
                emit.push(Inst::IntBin { dst: shifted, ty: Ty::I64, op: IntBinOp::LShr, lhs: lut_c, rhs: sh });
                let extracted = if elem_bits == 8 && r_ty == Ty::I8 {
                    let t = f.new_val(Ty::I8);
                    emit.push(Inst::Trunc { dst: t, dst_ty: Ty::I8, src_ty: Ty::I64, src: shifted });
                    t
                } else {
                    let emask = if elem_bits == 4 { 0xFu64 } else { 0xFFu64 };
                    let masked = f.new_val(Ty::I64);
                    emit.push(Inst::IntBinImm { dst: masked, ty: Ty::I64, op: IntBinOp::And, lhs: shifted, imm: emask });
                    if r_ty == Ty::I64 {
                        masked
                    } else {
                        let t = f.new_val(r_ty);
                        emit.push(Inst::Trunc { dst: t, dst_ty: r_ty, src_ty: Ty::I64, src: masked });
                        t
                    }
                };
                let def_c = f.new_val(r_ty);
                emit.push(Inst::Const { dst: def_c, ty: r_ty, val: c_def });
                let sel = f.new_val(r_ty);
                emit.push(Inst::Select { dst: sel, ty: r_ty, cond: in_rng, tval: extracted, fval: def_c });
                sel
            }
            ConstSwitchPlan::Affine { lo, span, c0, step, c_def } => {
                let diff_ty = if lo == 0 {
                    val
                } else {
                    let s = f.new_val(ty);
                    emit.push(Inst::IntBinImm { dst: s, ty, op: IntBinOp::Sub, lhs: val, imm: lo });
                    s
                };
                let in_rng = f.new_val(Ty::I8);
                emit.push(Inst::ICmpImm { dst: in_rng, ty, op: ICmpOp::ULe, lhs: diff_ty, imm: span });
                let diff_r = if ty == r_ty {
                    diff_ty
                } else if r_ty.bytes() > ty.bytes() {
                    let z = f.new_val(r_ty);
                    emit.push(Inst::ZExt { dst: z, dst_ty: r_ty, src_ty: ty, src: diff_ty });
                    z
                } else {
                    let t = f.new_val(r_ty);
                    emit.push(Inst::Trunc { dst: t, dst_ty: r_ty, src_ty: ty, src: diff_ty });
                    t
                };
                let scaled = if step == 1 {
                    diff_r
                } else {
                    let sh = f.new_val(r_ty);
                    emit.push(Inst::IntBinImm {
                        dst: sh,
                        ty: r_ty,
                        op: IntBinOp::Shl,
                        lhs: diff_r,
                        imm: step.trailing_zeros() as u64,
                    });
                    sh
                };
                let lin = if c0 == 0 {
                    scaled
                } else {
                    let a = f.new_val(r_ty);
                    emit.push(Inst::IntBinImm { dst: a, ty: r_ty, op: IntBinOp::Add, lhs: scaled, imm: c0 });
                    a
                };
                let def_c = f.new_val(r_ty);
                emit.push(Inst::Const { dst: def_c, ty: r_ty, val: c_def });
                let sel = f.new_val(r_ty);
                emit.push(Inst::Select { dst: sel, ty: r_ty, cond: in_rng, tval: lin, fval: def_c });
                sel
            }
        };

        f.blocks[hi].insts.extend(emit);
        match shape {
            SwitchShape::Ret { reg, r_ty, .. } => {
                f.blocks[hi].term = Terminator::Ret(vec![(reg, r_ty, res)]);
                for &ab in &arm_blocks {
                    preds[ab.index()].retain(|&p| p != head_bb);
                }
            }
            SwitchShape::Merge { merge_bb, phi_idx, inv_phis, .. } => {
                let dead_arms: Vec<BlockId> = arm_blocks
                    .iter()
                    .copied()
                    .filter(|&ab| ab != merge_bb && preds[ab.index()].len() == 1 && preds[ab.index()][0] == head_bb)
                    .collect();
                let mut resolved_inv: Vec<(usize, Val)> = Vec::with_capacity(inv_phis.len());
                for (pi, iv) in inv_phis {
                    let v_same = match iv {
                        InvPhiVal::Existing(v) => v,
                        InvPhiVal::MaterializeConst(pty, c) => {
                            let nv = f.new_val(pty);
                            f.blocks[hi].insts.push(Inst::Const { dst: nv, ty: pty, val: c });
                            nv
                        }
                    };
                    resolved_inv.push((pi, v_same));
                }
                let mb = &mut f.blocks[merge_bb.index()];
                {
                    let phi = &mut mb.phis[phi_idx];
                    phi.args.retain(|&(pr, _)| !dead_arms.contains(&pr));
                    if let Some(entry) = phi.args.iter_mut().find(|(pr, _)| *pr == head_bb) {
                        entry.1 = res;
                    } else {
                        phi.args.push((head_bb, res));
                    }
                }
                for (pi, v_same) in resolved_inv {
                    let phi = &mut mb.phis[pi];
                    phi.args.retain(|&(pr, _)| !dead_arms.contains(&pr));
                    if let Some(entry) = phi.args.iter_mut().find(|(pr, _)| *pr == head_bb) {
                        entry.1 = v_same;
                    } else {
                        phi.args.push((head_bb, v_same));
                    }
                }
                f.blocks[hi].term = Terminator::Jump(merge_bb);
                for &ab in &arm_blocks {
                    if ab != merge_bb {
                        preds[ab.index()].retain(|&p| p != head_bb);
                    }
                }
                if !preds[merge_bb.index()].contains(&head_bb) {
                    preds[merge_bb.index()].push(head_bb);
                }
                for da in dead_arms {
                    f.blocks[da.index()].insts.clear();
                    f.blocks[da.index()].term = Terminator::Unreachable;
                }
            }
            SwitchShape::MergeAllInv { .. } => unreachable!(),
        }
        any_changed = true;
    }

    any_changed
}

/// Worklist-based Dead Code Elimination (DCE) for pure instructions and unused `Phi` nodes.
pub(crate) fn dce(f: &mut SsaFn) -> bool {
    crate::check::pass(f, "gvn.dce", dce_pass)
}

fn dce_pass(f: &mut SsaFn) -> bool {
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

    /// `x.checked_div(d).unwrap_or(y)`: a division by -1 stays behind the test for `MIN`, as x86-64 traps on `MIN / -1`.
    /// (optfuzz seed 200026) Divisions by other constants may run early.
    #[test]
    fn a_division_by_minus_one_does_not_run_early() {
        for ty in [Ty::I32, Ty::I64] {
            let (min, all) = (1u64 << (ty.bits() - 1), ty.mask_u64());
            for (op, d) in [IntBinOp::SDiv, IntBinOp::SRem].into_iter().flat_map(|o| [(o, all), (o, u64::MAX), (o, 7)]) {
                // Block 0 tests for `MIN`, block 1 divides, block 2 returns the quotient or the second parameter.
                let mut f = SsaFn::new(0, "test".into());
                let [entry, divide, end] = [f.new_block(), f.new_block(), f.new_block()];
                let [p, y, wide, out] = [(); 4].map(|_| f.new_val(Ty::I64));
                let [x, q] = [(); 2].map(|_| f.new_val(ty));
                let is_wide = ty == Ty::I64;
                f.blocks[0].insts = vec![
                    Inst::Param { dst: p, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                    Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                    if is_wide { Inst::Copy { dst: x, ty, src: p } } else { Inst::Trunc { dst: x, dst_ty: ty, src_ty: Ty::I64, src: p } },
                ];
                f.blocks[0].term = Terminator::BrICmpImm { ty, op: ICmpOp::Eq, lhs: x, imm: min, then_bb: end, else_bb: divide };
                f.blocks[1].insts = vec![
                    Inst::IntBinImm { dst: q, ty, op, lhs: x, imm: d },
                    if is_wide { Inst::Copy { dst: wide, ty, src: q } } else { Inst::ZExt { dst: wide, dst_ty: Ty::I64, src_ty: ty, src: q } },
                ];
                f.blocks[1].term = Terminator::Jump(end);
                f.blocks[2].phis = vec![Phi { dst: out, ty: Ty::I64, args: vec![(entry, y), (divide, wide)] }];
                f.blocks[2].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
                let before = f;
                before.verify().unwrap();
                let mut f = before.clone();
                assert_eq!(if_convert_diamonds(&mut f), d == 7, "{ty:?} {op:?} {d}");
                // The whole pass makes a negation or a 0 of it, which may.
                let mut f = before.clone();
                run(&mut f, 3);
                let divides = |i: &Inst| matches!(i, Inst::IntBinImm { op: IntBinOp::SDiv | IntBinOp::SRem, .. });
                assert!(!f.blocks.iter().flat_map(|b| &b.insts).any(divides), "{:?}", f.blocks);
                let world = crate::runcheck::World::default();
                assert_eq!(crate::runcheck::differs(&world, &before, &f, 0..60, &mut Default::default()), None);
            }
        }
    }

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

        let attrs = vec![FnAttrs::from_bits(0), FnAttrs::from_bits(FnAttrs::ALL), FnAttrs::from_bits(FnAttrs::NO_UNWIND)];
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

    #[test]
    fn wave76_bit_slice_reassembly_folds_4way_sroa_chain_and_partial_update() {
        // 1. Full 4-way SROA `(1B + 1B + 2B + 4B)` bit-slice reassembly of `Ptr -> I64 -> Ptr` collapses to 0 ops!
        let mut f = SsaFn::new(0, "_w76_reassemble_id".into());
        let b0 = f.new_block();
        let p = f.new_val(Ty::Ptr);
        let bc = f.new_val(Ty::I64);
        let t0 = f.new_val(Ty::I8);
        let z0 = f.new_val(Ty::I64);
        let s1 = f.new_val(Ty::I64);
        let t1 = f.new_val(Ty::I8);
        let z1 = f.new_val(Ty::I64);
        let h1 = f.new_val(Ty::I64);
        let o1 = f.new_val(Ty::I64);
        let s2 = f.new_val(Ty::I64);
        let t2 = f.new_val(Ty::I16);
        let z2 = f.new_val(Ty::I64);
        let h2 = f.new_val(Ty::I64);
        let o2 = f.new_val(Ty::I64);
        let s3 = f.new_val(Ty::I64);
        let t3 = f.new_val(Ty::I32);
        let z3 = f.new_val(Ty::I64);
        let h3 = f.new_val(Ty::I64);
        let o3 = f.new_val(Ty::I64);
        let p_out = f.new_val(Ty::Ptr);
        f.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Bitcast { dst: bc, dst_ty: Ty::I64, src: p },
            Inst::Trunc { dst: t0, dst_ty: Ty::I8, src_ty: Ty::I64, src: bc },
            Inst::ZExt { dst: z0, dst_ty: Ty::I64, src_ty: Ty::I8, src: t0 },
            Inst::IntBinImm { dst: s1, ty: Ty::I64, op: IntBinOp::LShr, lhs: bc, imm: 8 },
            Inst::Trunc { dst: t1, dst_ty: Ty::I8, src_ty: Ty::I64, src: s1 },
            Inst::ZExt { dst: z1, dst_ty: Ty::I64, src_ty: Ty::I8, src: t1 },
            Inst::IntBinImm { dst: h1, ty: Ty::I64, op: IntBinOp::Shl, lhs: z1, imm: 8 },
            Inst::IntBin { dst: o1, ty: Ty::I64, op: IntBinOp::Or, lhs: z0, rhs: h1 },
            Inst::IntBinImm { dst: s2, ty: Ty::I64, op: IntBinOp::LShr, lhs: bc, imm: 16 },
            Inst::Trunc { dst: t2, dst_ty: Ty::I16, src_ty: Ty::I64, src: s2 },
            Inst::ZExt { dst: z2, dst_ty: Ty::I64, src_ty: Ty::I16, src: t2 },
            Inst::IntBinImm { dst: h2, ty: Ty::I64, op: IntBinOp::Shl, lhs: z2, imm: 16 },
            Inst::IntBin { dst: o2, ty: Ty::I64, op: IntBinOp::Or, lhs: o1, rhs: h2 },
            Inst::IntBinImm { dst: s3, ty: Ty::I64, op: IntBinOp::LShr, lhs: bc, imm: 32 },
            Inst::Trunc { dst: t3, dst_ty: Ty::I32, src_ty: Ty::I64, src: s3 },
            Inst::ZExt { dst: z3, dst_ty: Ty::I64, src_ty: Ty::I32, src: t3 },
            Inst::IntBinImm { dst: h3, ty: Ty::I64, op: IntBinOp::Shl, lhs: z3, imm: 32 },
            Inst::IntBin { dst: o3, ty: Ty::I64, op: IntBinOp::Or, lhs: o2, rhs: h3 },
            Inst::Bitcast { dst: p_out, dst_ty: Ty::Ptr, src: o3 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, p_out)]);

        assert!(run(&mut f, 3));
        f.verify().expect("valid SSA");
        assert_eq!(f.blocks[0].insts.len(), 1, "entire 19-op SROA bit-reassembly must collapse to 0 ops: {:?}", f.blocks[0].insts);
        assert_eq!(f.blocks[0].term, Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, p)]));

        // 2. Partial byte-0 update `((new_tag | h1) | h2) | h3` collapses to `new_tag | (x & ~0xFF)` (2 ops)!
        let mut f2 = SsaFn::new(1, "_w76_reassemble_partial".into());
        let b = f2.new_block();
        let x = f2.new_val(Ty::I64);
        let tag = f2.new_val(Ty::I64);
        let s1 = f2.new_val(Ty::I64);
        let t1 = f2.new_val(Ty::I8);
        let z1 = f2.new_val(Ty::I64);
        let h1 = f2.new_val(Ty::I64);
        let o1 = f2.new_val(Ty::I64);
        let s2 = f2.new_val(Ty::I64);
        let t2 = f2.new_val(Ty::I16);
        let z2 = f2.new_val(Ty::I64);
        let h2 = f2.new_val(Ty::I64);
        let o2 = f2.new_val(Ty::I64);
        let s3 = f2.new_val(Ty::I64);
        let t3 = f2.new_val(Ty::I32);
        let z3 = f2.new_val(Ty::I64);
        let h3 = f2.new_val(Ty::I64);
        let o3 = f2.new_val(Ty::I64);
        f2.params.push((AbiReg::Gpr(0), Ty::I64, x));
        f2.params.push((AbiReg::Gpr(1), Ty::I64, tag));
        f2.blocks[b.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: tag, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: s1, ty: Ty::I64, op: IntBinOp::LShr, lhs: x, imm: 8 },
            Inst::Trunc { dst: t1, dst_ty: Ty::I8, src_ty: Ty::I64, src: s1 },
            Inst::ZExt { dst: z1, dst_ty: Ty::I64, src_ty: Ty::I8, src: t1 },
            Inst::IntBinImm { dst: h1, ty: Ty::I64, op: IntBinOp::Shl, lhs: z1, imm: 8 },
            Inst::IntBin { dst: o1, ty: Ty::I64, op: IntBinOp::Or, lhs: tag, rhs: h1 },
            Inst::IntBinImm { dst: s2, ty: Ty::I64, op: IntBinOp::LShr, lhs: x, imm: 16 },
            Inst::Trunc { dst: t2, dst_ty: Ty::I16, src_ty: Ty::I64, src: s2 },
            Inst::ZExt { dst: z2, dst_ty: Ty::I64, src_ty: Ty::I16, src: t2 },
            Inst::IntBinImm { dst: h2, ty: Ty::I64, op: IntBinOp::Shl, lhs: z2, imm: 16 },
            Inst::IntBin { dst: o2, ty: Ty::I64, op: IntBinOp::Or, lhs: o1, rhs: h2 },
            Inst::IntBinImm { dst: s3, ty: Ty::I64, op: IntBinOp::LShr, lhs: x, imm: 32 },
            Inst::Trunc { dst: t3, dst_ty: Ty::I32, src_ty: Ty::I64, src: s3 },
            Inst::ZExt { dst: z3, dst_ty: Ty::I64, src_ty: Ty::I32, src: t3 },
            Inst::IntBinImm { dst: h3, ty: Ty::I64, op: IntBinOp::Shl, lhs: z3, imm: 32 },
            Inst::IntBin { dst: o3, ty: Ty::I64, op: IntBinOp::Or, lhs: o2, rhs: h3 },
        ];
        f2.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, o3)]);

        assert!(run(&mut f2, 3));
        f2.verify().expect("valid SSA");
        // Only 2 Param + 1 AndImm(x, !0xFF) + 1 Or(tag, masked) = 4 insts!
        assert!(f2.blocks[0].insts.len() <= 4, "partial update must collapse to AndImm + Or: {:?}", f2.blocks[0].insts);
        assert!(f2.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::And, imm: 0xFFFF_FFFF_FFFF_FF00, .. })));
    }

    #[test]
    fn wave78_elim_dominated_branches_collapses_4x_bounds_check_tightening_and_switch() {
        // Reproduces `concorde_cpu::alloc::small_alloc`'s 4 consecutive `c < 36` bounds checks plus
        // constant-bound tightening (`c < 36` implies `c < 64` and `c != 40`) and unique `Switch` arm fold.
        let mut f = SsaFn::new(0, "_wave78_bchk".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b2 = f.new_block();
        let b3 = f.new_block();
        let b4 = f.new_block();
        let b_oob0 = f.new_block();
        let b_oob1 = f.new_block();
        let b_oob2 = f.new_block();
        let b_oob3 = f.new_block();
        let c = f.new_val(Ty::I64);
        let p = f.new_val(Ty::Ptr);
        let v1 = f.new_val(Ty::I64);
        let v2 = f.new_val(Ty::I64);
        let sum = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
        f.params.push((AbiReg::Gpr(1), Ty::I64, c));
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: c, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        ];
        // Check 1: c < 36 (genuine check — MUST survive!)
        f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::ULt, lhs: c, imm: 36, then_bb: b1, else_bb: b_oob0 };
        // Check 2: c < 36 (duplicate — MUST fold!)
        f.blocks[b1.index()].insts = vec![Inst::LoadIdx { dst: v1, ty: Ty::I64, base: p, idx: c, scale: 3 }];
        f.blocks[b1.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::ULt, lhs: c, imm: 36, then_bb: b2, else_bb: b_oob1 };
        // Check 3: c < 64 (strictly weaker than `c < 36` — MUST fold!)
        f.blocks[b2.index()].insts = vec![Inst::LoadIdx { dst: v2, ty: Ty::I64, base: p, idx: c, scale: 3 }];
        f.blocks[b2.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::ULt, lhs: c, imm: 64, then_bb: b3, else_bb: b_oob2 };
        // Check 4: c == 40 (impossible when `c < 36` — MUST fold to `b4`!)
        f.blocks[b3.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: c, imm: 40, then_bb: b_oob3, else_bb: b4 };
        f.blocks[b4.index()].insts = vec![Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: v1, rhs: v2 }];
        f.blocks[b4.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        for oob in [b_oob0, b_oob1, b_oob2, b_oob3] {
            f.blocks[oob.index()].term = Terminator::Trap;
        }

        assert!(run(&mut f, 3));
        f.verify().expect("valid SSA");
        let traps = f.blocks.iter().filter(|b| matches!(b.term, Terminator::Trap)).count();
        assert_eq!(traps, 1, "4 dominated bounds checks must collapse to exactly 1 Trap: {:?}", f.blocks);
        let cond_brs = f
            .blocks
            .iter()
            .filter(|b| matches!(b.term, Terminator::BrICmp { .. } | Terminator::BrICmpImm { .. } | Terminator::BrIf { .. }))
            .count();
        assert_eq!(cond_brs, 1, "only the first `c < 36` branch must remain: {:?}", f.blocks);
    }

    #[test]
    fn wave79_range_bce_vec_push_ovf_elim_and_cold_location_sinking() {
        use crate::ir::CallInfo;

        // 1. Unsigned `max_u` range BCE (`ZExt(I8)`, `AndImm`, `LShrImm`, `URem`):
        let mut f = SsaFn::new(0, "_w79_range_bce".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b2 = f.new_block();
        let b3 = f.new_block();
        let b4 = f.new_block();
        let b_trap0 = f.new_block();
        let b_trap1 = f.new_block();
        let b_trap2 = f.new_block();
        let b_trap3 = f.new_block();
        let byte_p = f.new_val(Ty::I8);
        let x_p = f.new_val(Ty::I64);
        let z_byte = f.new_val(Ty::I64);
        let nib = f.new_val(Ty::I64);
        let masked = f.new_val(Ty::I64);
        let rem7 = f.new_val(Ty::I64);
        let s1 = f.new_val(Ty::I64);
        let s2 = f.new_val(Ty::I64);
        let s3 = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I8, byte_p));
        f.params.push((AbiReg::Gpr(1), Ty::I64, x_p));
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: byte_p, ty: Ty::I8, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x_p, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::ZExt { dst: z_byte, dst_ty: Ty::I64, src_ty: Ty::I8, src: byte_p },
            Inst::IntBinImm { dst: nib, ty: Ty::I64, op: IntBinOp::LShr, lhs: z_byte, imm: 4 },
            Inst::IntBinImm { dst: masked, ty: Ty::I64, op: IntBinOp::And, lhs: x_p, imm: 15 },
            Inst::IntBinImm { dst: rem7, ty: Ty::I64, op: IntBinOp::URem, lhs: x_p, imm: 7 },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::ULt, lhs: z_byte, imm: 256, then_bb: b1, else_bb: b_trap0 };
        f.blocks[b1.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::ULt, lhs: nib, imm: 16, then_bb: b2, else_bb: b_trap1 };
        f.blocks[b2.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::ULt, lhs: masked, imm: 16, then_bb: b3, else_bb: b_trap2 };
        f.blocks[b3.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::ULt, lhs: rem7, imm: 7, then_bb: b4, else_bb: b_trap3 };
        f.blocks[b4.index()].insts = vec![
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: z_byte, rhs: nib },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: masked, rhs: rem7 },
            Inst::IntBin { dst: s3, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: s2 },
        ];
        f.blocks[b4.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s3)]);
        for t in [b_trap0, b_trap1, b_trap2, b_trap3] {
            f.blocks[t.index()].term = Terminator::Trap;
        }
        assert!(run(&mut f, 3));
        f.verify().expect("valid SSA");
        assert!(
            !f.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "all 4 range-proven bounds checks must vanish: {:?}",
            f.blocks
        );

        // 2. `Vec::push` `IntOvf(AddU, len, 1)` after `len < cap` + `IntOvf(SubU, n, 1)` after `n != 0`:
        let mut f2 = SsaFn::new(1, "_w79_ovf_elim".into());
        let e0 = f2.new_block();
        let e1 = f2.new_block();
        let e2 = f2.new_block();
        let e_grow = f2.new_block();
        let e_ovf1 = f2.new_block();
        let e_ovf2 = f2.new_block();
        let len = f2.new_val(Ty::I64);
        let cap = f2.new_val(Ty::I64);
        let c1 = f2.new_val(Ty::I64);
        let next_len = f2.new_val(Ty::I64);
        let ovf1 = f2.new_val(Ty::I8);
        let prev_cap = f2.new_val(Ty::I64);
        let ovf2 = f2.new_val(Ty::I8);
        let out = f2.new_val(Ty::I64);
        f2.params.push((AbiReg::Gpr(0), Ty::I64, len));
        f2.params.push((AbiReg::Gpr(1), Ty::I64, cap));
        f2.blocks[e0.index()].insts = vec![
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: cap, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
        ];
        f2.blocks[e0.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: len, rhs: cap, then_bb: e1, else_bb: e_grow };
        f2.blocks[e1.index()].insts = vec![
            Inst::IntOvf { dst_val: next_len, dst_ovf: ovf1, ty: Ty::I64, op: OvfOp::AddU, lhs: len, rhs: c1 },
        ];
        f2.blocks[e1.index()].term = Terminator::BrIf { cond: ovf1, then_bb: e_ovf1, else_bb: e2 };
        // `cap > len` also proves `cap >= 1`, so `cap - 1` cannot underflow either!
        f2.blocks[e2.index()].insts = vec![
            Inst::IntOvf { dst_val: prev_cap, dst_ovf: ovf2, ty: Ty::I64, op: OvfOp::SubU, lhs: cap, rhs: c1 },
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: next_len, rhs: prev_cap },
        ];
        f2.blocks[e2.index()].term = Terminator::BrIf { cond: ovf2, then_bb: e_ovf2, else_bb: e_grow };
        f2.blocks[e_grow.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, len)]);
        f2.blocks[e_ovf1.index()].term = Terminator::Trap;
        f2.blocks[e_ovf2.index()].term = Terminator::Trap;
        assert!(run(&mut f2, 3));
        f2.verify().expect("valid SSA");
        assert!(
            !f2.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::IntOvf { .. })),
            "both len+1 and cap-1 IntOvf checks after len <u cap must vanish: {:?}",
            f2.blocks
        );
        assert!(
            !f2.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "both overflow panic traps must vanish: {:?}",
            f2.blocks
        );

        // 3. Cold panic `Location` (`GlobalAddr` + `AddImm`) sinks out of hot block into panic block!
        let mut f3 = SsaFn::new(2, "_w79_cold_sink".into());
        let h0 = f3.new_block();
        let h_ok = f3.new_block();
        let h_panic = f3.new_block();
        let idx = f3.new_val(Ty::I64);
        let n = f3.new_val(Ty::I64);
        let loc_base = f3.new_val(Ty::Ptr);
        let loc_ptr = f3.new_val(Ty::Ptr);
        let hot_tbl = f3.new_val(Ty::Ptr);
        let loaded = f3.new_val(Ty::I64);
        f3.params.push((AbiReg::Gpr(0), Ty::I64, idx));
        f3.params.push((AbiReg::Gpr(1), Ty::I64, n));
        f3.blocks[h0.index()].insts = vec![
            Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::GlobalAddr { dst: loc_base, kind: GlobalKind::Rodata(0x100) },
            Inst::IntBinImm { dst: loc_ptr, ty: Ty::Ptr, op: IntBinOp::Add, lhs: loc_base, imm: 16 },
            Inst::GlobalAddr { dst: hot_tbl, kind: GlobalKind::Rodata(0x200) },
        ];
        f3.blocks[h0.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: idx, rhs: n, then_bb: h_ok, else_bb: h_panic };
        f3.blocks[h_ok.index()].insts = vec![Inst::LoadIdx { dst: loaded, ty: Ty::I64, base: hot_tbl, idx, scale: 3 }];
        f3.blocks[h_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, loaded)]);
        f3.blocks[h_panic.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(99),
            args: vec![
                (AbiReg::Gpr(0), Ty::I64, idx),
                (AbiReg::Gpr(1), Ty::I64, n),
                (AbiReg::Gpr(2), Ty::Ptr, loc_ptr),
            ],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        }))];
        f3.blocks[h_panic.index()].term = Terminator::Trap;

        assert!(run(&mut f3, 3));
        f3.verify().expect("valid SSA");
        assert!(
            !f3.blocks[h0.index()]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::GlobalAddr { kind: GlobalKind::Rodata(0x100), .. })),
            "panic Location GlobalAddr must sink OUT of hot block h0: {:?}",
            f3.blocks[h0.index()].insts
        );
        assert!(
            f3.blocks[h_panic.index()]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::GlobalAddr { kind: GlobalKind::Rodata(0x100), .. })),
            "panic Location GlobalAddr must land inside cold panic block h_panic: {:?}",
            f3.blocks[h_panic.index()].insts
        );
        assert!(
            f3.blocks[h0.index()]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::GlobalAddr { kind: GlobalKind::Rodata(0x200), .. })),
            "hot table GlobalAddr used in non-cold h_ok must stay in h0: {:?}",
            f3.blocks[h0.index()].insts
        );
    }

    #[test]
    fn wave80_dom_gvn_never_replaces_lpad_def_with_post_call_def() {
        use crate::ir::CallInfo;

        // Models `#2060` §4 (`Fx::drop_ent`): `b0` defines `p_pre = StackAddr(s, 0x10)` BEFORE an unwinding `Call`
        // (`lpad = Some(b_lp)`), and `p_post = StackAddr(s, 0x50)` AFTER the unwinding `Call`.
        // `b_lp` computes BOTH `StackAddr(s, 0x10)` (safe to CSE to `p_pre`) and `StackAddr(s, 0x50)` (MUST NOT CSE
        // to `p_post`, which has NEVER executed on unwind!). `b_merge` (dominated by `b0`, reachable from `b_lp`)
        // also computes `StackAddr(s, 0x50)` and MUST NOT CSE to `p_post` either!
        let mut f = SsaFn::new(0, "_w80_dom_gvn_lpad".into());
        let b0 = f.new_block();
        let b_lp = f.new_block();
        let b_merge = f.new_block();
        let s = f.new_slot(128, 16, 0);
        f.slots[s.index()].escaped = true;

        let p_pre = f.new_val(Ty::Ptr);
        let p_post = f.new_val(Ty::Ptr);
        let lp_pre = f.new_val(Ty::Ptr);
        let lp_post = f.new_val(Ty::Ptr);
        let m_post = f.new_val(Ty::Ptr);

        f.blocks[b0.index()].insts = vec![
            Inst::StackAddr { dst: p_pre, slot: s, off: 0x10 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_pre)],
                rets: vec![],
                lpad: Some(b_lp),
                lpad_catch: false,
            })),
            Inst::StackAddr { dst: p_post, slot: s, off: 0x50 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_post)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f.blocks[b0.index()].term = Terminator::Jump(b_merge);

        f.blocks[b_lp.index()].insts = vec![
            Inst::StackAddr { dst: lp_pre, slot: s, off: 0x10 },
            Inst::StackAddr { dst: lp_post, slot: s, off: 0x50 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, lp_pre), (AbiReg::Gpr(1), Ty::Ptr, lp_post)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f.blocks[b_lp.index()].term = Terminator::Jump(b_merge);

        f.blocks[b_merge.index()].insts = vec![
            Inst::StackAddr { dst: m_post, slot: s, off: 0x50 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(4),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, m_post)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f.blocks[b_merge.index()].term = Terminator::Ret(vec![]);

        let (dom, preds) = DomTree::compute_with_preds(&f);
        dom_gvn(&mut f, None, &dom, &preds);
        f.verify_step().expect("valid SSA after dom_gvn");

        // `b_lp`'s call arg 1 MUST NOT be `p_post` (defined after `Call` in `b0`)!
        let lp_call = f.blocks[b_lp.index()]
            .insts
            .iter()
            .find_map(|i| match i {
                Inst::Call(ci) => Some(ci),
                _ => None,
            })
            .expect("lp call");
        assert_eq!(lp_call.args[0].2, p_pre, "pre-call StackAddr(0x10) dominates lpad and may CSE");
        assert_eq!(
            lp_call.args[1].2, lp_post,
            "post-call StackAddr(0x50) does NOT dominate lpad and MUST NEVER replace lp_post!"
        );

        let m_call = f.blocks[b_merge.index()]
            .insts
            .iter()
            .find_map(|i| match i {
                Inst::Call(ci) => Some(ci),
                _ => None,
            })
            .expect("merge call");
        assert_eq!(
            m_call.args[0].2, m_post,
            "post-call StackAddr(0x50) does NOT dominate merge block reachable via lpad!"
        );
    }

    #[test]
    fn wave80_zext_equality_and_transitive_bce() {
        // Tests all 3 Wave 80 BCE extensions:
        // 1. `ZExt(u32 -> u64)`: `i32 <u32 len32` -> `zext(i32) <u64 zext(len32)` vanishes!
        // 2. `Eq` substitution: `len1 == len2` + `idx <u len1` -> `idx <u len2` vanishes!
        // 3. 1-hop transitivity: `len2 <=u cap` + `idx <u len2` -> `idx <u cap` vanishes!
        let mut f = SsaFn::new(1, "_w80_bce".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b2 = f.new_block();
        let b3 = f.new_block();
        let b4 = f.new_block();
        let b5 = f.new_block();
        let b6 = f.new_block();
        let b_done = f.new_block();
        let b_trap = f.new_block();

        let i32_v = f.new_val(Ty::I32);
        let len32_v = f.new_val(Ty::I32);
        let len2 = f.new_val(Ty::I64);
        let cap = f.new_val(Ty::I64);
        let zi = f.new_val(Ty::I64);
        let zlen1 = f.new_val(Ty::I64);
        let c0 = f.new_val(Ty::I64);

        f.params.extend([
            (AbiReg::Gpr(0), Ty::I32, i32_v),
            (AbiReg::Gpr(1), Ty::I32, len32_v),
            (AbiReg::Gpr(2), Ty::I64, len2),
            (AbiReg::Gpr(3), Ty::I64, cap),
        ]);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: i32_v, ty: Ty::I32, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len32_v, ty: Ty::I32, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: len2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: cap, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::ZExt { dst: zi, dst_ty: Ty::I64, src_ty: Ty::I32, src: i32_v },
            Inst::ZExt { dst: zlen1, dst_ty: Ty::I64, src_ty: Ty::I32, src: len32_v },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
        ];
        // Guard 1: `i32_v <u32 len32_v`
        f.blocks[b0.index()].term = Terminator::BrICmp { ty: Ty::I32, op: ICmpOp::ULt, lhs: i32_v, rhs: len32_v, then_bb: b1, else_bb: b_done };
        // Redundant check 1 (`ZExt`): `zi <u64 zlen1` -> MUST fold to `b6` (ZERO `Trap`!)
        f.blocks[b1.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: zi, rhs: zlen1, then_bb: b6, else_bb: b_trap };
        f.blocks[b2.index()].term = Terminator::Trap;
        f.blocks[b3.index()].term = Terminator::Trap;
        f.blocks[b4.index()].term = Terminator::Trap;
        f.blocks[b5.index()].term = Terminator::Trap;
        f.blocks[b6.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, zi)]);
        f.blocks[b_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c0)]);
        f.blocks[b_trap.index()].term = Terminator::Trap;

        assert!(run(&mut f, 3));
        f.verify().expect("valid SSA");
        assert!(
            !f.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "ZExt order-preservation `i32 <u32 len32 -> zext(i32) <u64 zext(len32)` must eliminate trap: {:?}",
            f.blocks
        );

        // 2. 1-hop `Eq` substitution: `idx <u l1 && l1 == l2 -> idx <u l2` (ZERO `Trap`!).
        let mut f2 = SsaFn::new(2, "_w80_eq_bce".into());
        let e0 = f2.new_block();
        let e1 = f2.new_block();
        let e2 = f2.new_block();
        let e_done = f2.new_block();
        let e_trap = f2.new_block();
        let idx = f2.new_val(Ty::I64);
        let l1 = f2.new_val(Ty::I64);
        let l2 = f2.new_val(Ty::I64);
        f2.params.extend([
            (AbiReg::Gpr(0), Ty::I64, idx),
            (AbiReg::Gpr(1), Ty::I64, l1),
            (AbiReg::Gpr(2), Ty::I64, l2),
        ]);
        f2.blocks[e0.index()].insts = vec![
            Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: l1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: l2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        ];
        f2.blocks[e0.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: idx, rhs: l1, then_bb: e1, else_bb: e_done };
        f2.blocks[e1.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: l1, rhs: l2, then_bb: e2, else_bb: e_done };
        f2.blocks[e2.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: idx, rhs: l2, then_bb: e_done, else_bb: e_trap };
        f2.blocks[e_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, idx)]);
        f2.blocks[e_trap.index()].term = Terminator::Trap;

        // 3. Direct 1-hop transitivity: `ti <u tn && tn <=u tc -> ti <u tc` (ZERO `Trap`!).
        let mut f3 = SsaFn::new(3, "_w80_trans_bce".into());
        let t0 = f3.new_block();
        let t1 = f3.new_block();
        let t2 = f3.new_block();
        let t_done = f3.new_block();
        let t_trap = f3.new_block();
        let ti = f3.new_val(Ty::I64);
        let tn = f3.new_val(Ty::I64);
        let tc = f3.new_val(Ty::I64);
        f3.params.extend([(AbiReg::Gpr(0), Ty::I64, ti), (AbiReg::Gpr(1), Ty::I64, tn), (AbiReg::Gpr(2), Ty::I64, tc)]);
        f3.blocks[t0.index()].insts = vec![
            Inst::Param { dst: ti, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: tn, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: tc, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        ];
        f3.blocks[t0.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: ti, rhs: tn, then_bb: t1, else_bb: t_done };
        f3.blocks[t1.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULe, lhs: tn, rhs: tc, then_bb: t2, else_bb: t_done };
        f3.blocks[t2.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: ti, rhs: tc, then_bb: t_done, else_bb: t_trap };
        f3.blocks[t_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ti)]);
        f3.blocks[t_trap.index()].term = Terminator::Trap;

        assert!(run(&mut f2, 3));
        f2.verify().expect("valid SSA");
        assert!(
            !f2.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "1-hop Eq substitution `idx <u l1 && l1 == l2 -> idx <u l2` must eliminate trap: {:?}",
            f2.blocks
        );
        assert!(run(&mut f3, 3));
        f3.verify().expect("valid SSA");
        assert!(
            !f3.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "transitive `i <u n && n <=u cap -> i <u cap` must eliminate trap: {:?}",
            f3.blocks
        );
    }

    #[test]
    fn wave81_lpad_cold_sink_never_clobbers_live_in_exc_ptr_arm64_and_x64() {
        // Reproduces `#2071` §4 (`Fx::result_dst` Stage-2 landing-pad clobber):
        // A hot block defines `StackAddr(s0)` whose ONLY use is inside a cold landing pad
        // (`drop_glue(&s0); _Unwind_Resume(exc)`). `sink_cold_only_pure_defs` MUST sink `StackAddr`
        // strictly AFTER `Inst::Param(Gpr(0))`, and BOTH ARM64 (`isel -> regalloc -> peep_a64 -> sched_a64`)
        // AND x86_64 (`x64::isel -> x64::regalloc -> x64::peep`) MUST save live-in `x0`/`RAX` before
        // any instruction writes `x0`/`RAX`!
        let mut f = SsaFn::new(0, "_w81_lpad_sink_exc".into());
        let s0 = f.new_slot(8, 8, 0);
        let b0 = f.new_block();
        let b_lp = f.new_block();
        f.blocks[b_lp.index()].is_cold = true;

        let x = f.new_val(Ty::I64);
        let addr_s0 = f.new_val(Ty::Ptr);
        let exc = f.new_val(Ty::Ptr);
        f.params.push((AbiReg::Gpr(0), Ty::I64, x));

        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::SlotStore { slot: s0, off: 0, ty: Ty::I64, val: x },
            // Only used in cold landing pad `b_lp` -> `sink_cold_only_pure_defs` sinks it into `b_lp`!
            Inst::StackAddr { dst: addr_s0, slot: s0, off: 0 },
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(1), // may unwind to `b_lp`
                args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
                rets: vec![],
                lpad: Some(b_lp),
                lpad_catch: false,
            })),
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, x)]);

        f.blocks[b_lp.index()].insts = vec![
            Inst::Param { dst: exc, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(2), // drop_glue(&s0)
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, addr_s0)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Ext(0), // _Unwind_Resume(exc)
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, exc)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f.blocks[b_lp.index()].term = Terminator::Trap;

        assert!(run(&mut f, 3));
        f.verify().expect("valid SSA");
        assert!(
            matches!(f.blocks[b_lp.index()].insts.first(), Some(Inst::Param { dst, reg: AbiReg::Gpr(0), .. }) if *dst == exc),
            "landing pad MUST keep `Inst::Param(Gpr(0))` at index 0 after cold sinking: {:?}",
            f.blocks[b_lp.index()].insts
        );

        // 1. ARM64 full backend (`isel -> regalloc -> peep_a64 -> sched_a64`):
        let mut mf = crate::isel::select_fn(&f).expect("arm64 isel");
        crate::regalloc::allocate(&mut mf);
        crate::peep_a64::run(&mut mf);
        crate::sched_a64::schedule_func(&mut mf);
        let lp_a64 = &mf.blocks[b_lp.index()].insts;
        let first_a64 = lp_a64.first().expect("non-empty ARM64 lpad");
        assert!(
            matches!(*first_a64, crate::isel::MInst::Mov { dst, src, class: crate::isel::RegClass::Gpr }
                if src == crate::isel::VReg::phys(0) && dst != crate::isel::VReg::phys(0)),
            "ARM64 landing pad MUST save live-in x0 before clobbering x0 (e.g. with SlotAddr): {lp_a64:?}"
        );

        // 2. x86_64 full backend (`x64::isel -> x64::regalloc -> x64::peep`):
        let mut xf = crate::x64::isel::select_fn(&f, &crate::x64::X64Target::LINUX).expect("x64 isel");
        crate::x64::regalloc::allocate(&mut xf);
        crate::x64::peep::run(&mut xf);
        let lp_x64 = &xf.blocks[b_lp.index()].insts;
        let first_x64 = lp_x64.first().expect("non-empty x64 lpad");
        assert!(
            matches!(*first_x64, crate::x64::mir::X64Inst::Mov { dst, src, class: crate::x64::mir::X64RegClass::Gpr }
                if src == crate::x64::mir::X64Reg::phys(crate::x64::mir::RAX)
                    && dst != crate::x64::mir::X64Reg::phys(crate::x64::mir::RAX)),
            "x86_64 landing pad MUST save live-in RAX before clobbering RAX: {lp_x64:?}"
        );
    }

    #[test]
    fn wave81_dropless_arena_ptridx_add_sub_cancel_and_const_phi_thread() {
        // 1. DroplessArena bump identity: `ptr.byte_offset((aligned as isize) - (ptr as isize)) == aligned`!
        let mut f = SsaFn::new(0, "_w81_arena_bump".into());
        let b0 = f.new_block();
        let ptr = f.new_val(Ty::Ptr);
        let p_int = f.new_val(Ty::I64);
        let sub56 = f.new_val(Ty::I64);
        let aligned = f.new_val(Ty::I64);
        let diff = f.new_val(Ty::I64);
        let out_ptr = f.new_val(Ty::Ptr);
        f.params.push((AbiReg::Gpr(0), Ty::Ptr, ptr));
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Bitcast { dst: p_int, dst_ty: Ty::I64, src: ptr },
            Inst::IntBinImm { dst: sub56, ty: Ty::I64, op: IntBinOp::Sub, lhs: p_int, imm: 56 },
            Inst::IntBinImm { dst: aligned, ty: Ty::I64, op: IntBinOp::And, lhs: sub56, imm: !7u64 },
            Inst::IntBin { dst: diff, ty: Ty::I64, op: IntBinOp::Sub, lhs: aligned, rhs: p_int },
            Inst::PtrIdx { dst: out_ptr, base: ptr, idx: diff, scale: 0 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, out_ptr)]);

        assert!(run(&mut f, 3));
        f.verify().expect("valid SSA");
        assert!(
            !f.blocks[0].insts.iter().any(|i| matches!(i, Inst::PtrIdx { .. } | Inst::IntBin { op: IntBinOp::Sub, .. })),
            "DroplessArena `ptr + (aligned - ptr)` MUST collapse directly to `aligned` with 0 Sub/PtrIdx: {:?}",
            f.blocks[0].insts
        );

        // 2. Constant-Phi jump threading: `P0 -> M(phi=0) -> ok` threads straight past `M`'s `BrIf(phi, cold, ok)`!
        let mut f2 = SsaFn::new(1, "_w81_const_phi_thread".into());
        let e0 = f2.new_block();
        let e_fast = f2.new_block();
        let e_slow = f2.new_block();
        let e_m = f2.new_block();
        let e_ok = f2.new_block();
        let e_cold = f2.new_block();
        let x = f2.new_val(Ty::I64);
        let c0 = f2.new_val(Ty::I8);
        let flag = f2.new_val(Ty::I8);
        let tag_phi = f2.new_val(Ty::I8);
        f2.params.push((AbiReg::Gpr(0), Ty::I64, x));
        f2.blocks[e0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c0, ty: Ty::I8, val: 0 },
        ];
        f2.blocks[e0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: x, imm: 0, then_bb: e_fast, else_bb: e_slow };
        f2.blocks[e_fast.index()].term = Terminator::Jump(e_m);
        f2.blocks[e_slow.index()].insts = vec![Inst::Trunc { dst: flag, dst_ty: Ty::I8, src_ty: Ty::I64, src: x }];
        f2.blocks[e_slow.index()].term = Terminator::Jump(e_m);
        f2.blocks[e_m.index()].phis = vec![crate::ir::Phi { dst: tag_phi, ty: Ty::I8, args: vec![(e_fast, c0), (e_slow, flag)] }];
        f2.blocks[e_m.index()].term = Terminator::BrIf { cond: tag_phi, then_bb: e_cold, else_bb: e_ok };
        f2.blocks[e_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, x)]);
        f2.blocks[e_cold.index()].term = Terminator::Trap;

        assert!(run(&mut f2, 3));
        f2.verify().expect("valid SSA");
        assert!(
            f2.blocks.iter().all(|b| b.phis.is_empty()),
            "constant-0 incoming Phi edge must thread straight to `e_ok`, collapsing `e_m`'s Phi: {:?}",
            f2.blocks
        );
    }

    #[test]
    fn wave83_symbolic_bce_swisstable_swar_identity_select_and_multipred_phi_guard() {
        // 1. SwissTable SWAR `((a | (a - (a >> 7))) & 0x8080..) == a` + `Select(p == 0, 0, p) == p` (`#3 mk_args`).
        let mut f1 = SsaFn::new(0, "_w83_swar_and_sel".into());
        let b0 = f1.new_block();
        let x = f1.new_val(Ty::I64);
        let p = f1.new_val(Ty::Ptr);
        let m = 0x8080_8080_8080_8080u64;
        let a = f1.new_val(Ty::I64);
        let sh = f1.new_val(Ty::I64);
        let sub = f1.new_val(Ty::I64);
        let orv = f1.new_val(Ty::I64);
        let swar_out = f1.new_val(Ty::I64);
        let c0p = f1.new_val(Ty::Ptr);
        let cmp0 = f1.new_val(Ty::I8);
        let sel = f1.new_val(Ty::Ptr);
        let sel_i = f1.new_val(Ty::I64);
        let res = f1.new_val(Ty::I64);
        f1.params = vec![(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::Ptr, p)];
        f1.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: a, ty: Ty::I64, op: IntBinOp::And, lhs: x, imm: m },
            Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::LShr, lhs: a, imm: 7 },
            Inst::IntBin { dst: sub, ty: Ty::I64, op: IntBinOp::Sub, lhs: a, rhs: sh },
            Inst::IntBin { dst: orv, ty: Ty::I64, op: IntBinOp::Or, lhs: a, rhs: sub },
            Inst::IntBinImm { dst: swar_out, ty: Ty::I64, op: IntBinOp::And, lhs: orv, imm: m },
            Inst::Const { dst: c0p, ty: Ty::Ptr, val: 0 },
            Inst::ICmpImm { dst: cmp0, ty: Ty::Ptr, op: ICmpOp::Eq, lhs: p, imm: 0 },
            Inst::Select { dst: sel, ty: Ty::Ptr, cond: cmp0, tval: c0p, fval: p },
            Inst::Bitcast { dst: sel_i, dst_ty: Ty::I64, src: sel },
            Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Add, lhs: swar_out, rhs: sel_i },
        ];
        f1.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        assert!(run(&mut f1, 3));
        f1.verify().expect("valid SSA");
        assert!(
            !f1.blocks[0].insts.iter().any(|i| matches!(
                i,
                Inst::IntBinImm { op: IntBinOp::LShr, .. }
                    | Inst::IntBin { op: IntBinOp::Sub | IntBinOp::Or, .. }
                    | Inst::Select { .. }
            )),
            "SwissTable SWAR tail + identity Select must collapse completely: {:?}",
            f1.blocks[0].insts
        );

        // 2. Symbolic BCE: `h & (len - 1) <u len` (guarded by `len != 0`), `h % len <u len`,
        //    `len >= 16` + `(h & 15) <u len`, and cross-width `ZExt` (`a_u32 <u b_u32` + `ZExt(b_u32) <=u len`).
        let mut f2 = SsaFn::new(1, "_w83_symbolic_bce".into());
        let s0 = f2.new_block();
        let s1 = f2.new_block();
        let s2 = f2.new_block();
        let s3 = f2.new_block();
        let s4 = f2.new_block();
        let s5 = f2.new_block();
        let s6 = f2.new_block();
        let s_ok = f2.new_block();
        let s_trap = f2.new_block();
        let h = f2.new_val(Ty::I64);
        let len = f2.new_val(Ty::I64);
        let au32 = f2.new_val(Ty::I32);
        let bu32 = f2.new_val(Ty::I32);
        let mask = f2.new_val(Ty::I64);
        let idx_pow2 = f2.new_val(Ty::I64);
        let idx_rem = f2.new_val(Ty::I64);
        let idx_15 = f2.new_val(Ty::I64);
        let za = f2.new_val(Ty::I64);
        let zb = f2.new_val(Ty::I64);
        f2.params = vec![
            (AbiReg::Gpr(0), Ty::I64, h),
            (AbiReg::Gpr(1), Ty::I64, len),
            (AbiReg::Gpr(2), Ty::I32, au32),
            (AbiReg::Gpr(3), Ty::I32, bu32),
        ];
        f2.blocks[s0.index()].insts = vec![
            Inst::Param { dst: h, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: au32, ty: Ty::I32, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: bu32, ty: Ty::I32, reg: AbiReg::Gpr(3) },
        ];
        // Guard: `len >= 16` (also proves `len != 0`!).
        f2.blocks[s0.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::UGe, lhs: len, imm: 16, then_bb: s1, else_bb: s_ok };
        // Check 1: `(h & (len - 1)) <u len`
        f2.blocks[s1.index()].insts = vec![
            Inst::IntBinImm { dst: mask, ty: Ty::I64, op: IntBinOp::Sub, lhs: len, imm: 1 },
            Inst::IntBin { dst: idx_pow2, ty: Ty::I64, op: IntBinOp::And, lhs: h, rhs: mask },
        ];
        f2.blocks[s1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: idx_pow2, rhs: len, then_bb: s2, else_bb: s_trap };
        // Check 2: `(h % len) <u len`
        f2.blocks[s2.index()].insts = vec![
            Inst::IntBin { dst: idx_rem, ty: Ty::I64, op: IntBinOp::URem, lhs: h, rhs: len },
        ];
        f2.blocks[s2.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: idx_rem, rhs: len, then_bb: s3, else_bb: s_trap };
        // Check 3: `(h & 15) <u len` via `max_u[idx_15] == 15 <u 16 <=u len`
        f2.blocks[s3.index()].insts = vec![
            Inst::IntBinImm { dst: idx_15, ty: Ty::I64, op: IntBinOp::And, lhs: h, imm: 15 },
        ];
        f2.blocks[s3.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: idx_15, rhs: len, then_bb: s4, else_bb: s_trap };
        // Guard `au32 <u bu32`, then `ZExt(bu32) <=u len`, then Check 4: `ZExt(au32) <u len`!
        f2.blocks[s4.index()].term =
            Terminator::BrICmp { ty: Ty::I32, op: ICmpOp::ULt, lhs: au32, rhs: bu32, then_bb: s5, else_bb: s_ok };
        f2.blocks[s5.index()].insts = vec![
            Inst::ZExt { dst: zb, dst_ty: Ty::I64, src_ty: Ty::I32, src: bu32 },
        ];
        f2.blocks[s5.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULe, lhs: zb, rhs: len, then_bb: s6, else_bb: s_ok };
        f2.blocks[s6.index()].insts = vec![
            Inst::ZExt { dst: za, dst_ty: Ty::I64, src_ty: Ty::I32, src: au32 },
        ];
        f2.blocks[s6.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: za, rhs: len, then_bb: s_ok, else_bb: s_trap };
        f2.blocks[s_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, h)]);
        f2.blocks[s_trap.index()].term = Terminator::Trap;

        assert!(run(&mut f2, 3));
        f2.verify().expect("valid SSA");
        assert!(
            !f2.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "all 4 symbolic/masked/URem/max_u/ZExt bounds checks must collapse cleanly: {:?}",
            f2.blocks
        );

        // 3. Multi-pred rotated-loop Phi guard: `pre` checks `n != 0 -> body`, `latch` checks `next <u n -> body`,
        //    `body` has `iv = Phi(pre: 0, latch: next)` -> `iv <u n` bounds check inside `body` vanishes!
        let mut f3 = SsaFn::new(2, "_w83_rotated_phi_guard".into());
        let r_pre = f3.new_block();
        let r_body = f3.new_block();
        let r_ok = f3.new_block();
        let r_trap = f3.new_block();
        let r_exit = f3.new_block();
        let rn = f3.new_val(Ty::I64);
        let rc0 = f3.new_val(Ty::I64);
        let riv = f3.new_val(Ty::I64);
        let rnext = f3.new_val(Ty::I64);
        f3.params.push((AbiReg::Gpr(0), Ty::I64, rn));
        f3.blocks[r_pre.index()].insts = vec![
            Inst::Param { dst: rn, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: rc0, ty: Ty::I64, val: 0 },
        ];
        f3.blocks[r_pre.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: rn, imm: 0, then_bb: r_body, else_bb: r_exit };
        f3.blocks[r_body.index()].phis = vec![
            crate::ir::Phi { dst: riv, ty: Ty::I64, args: vec![(r_pre, rc0), (r_ok, rnext)] },
        ];
        f3.blocks[r_body.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: riv, rhs: rn, then_bb: r_ok, else_bb: r_trap };
        f3.blocks[r_ok.index()].insts = vec![
            Inst::IntBinImm { dst: rnext, ty: Ty::I64, op: IntBinOp::Add, lhs: riv, imm: 1 },
        ];
        f3.blocks[r_ok.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: rnext, rhs: rn, then_bb: r_body, else_bb: r_exit };
        f3.blocks[r_trap.index()].term = Terminator::Trap;
        f3.blocks[r_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rn)]);

        assert!(run(&mut f3, 3));
        f3.verify().expect("valid SSA");
        assert!(
            !f3.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "rotated-loop multi-pred Phi guard must eliminate `iv <u n` bounds check: {:?}",
            f3.blocks
        );
    }

    #[test]
    fn wave84_swar_msb_spread_collapses_cbz_ctz_shift3_and_clz() {
        // SwissTable SWAR spread `m = a | (a - (a >> 7))` where `a = x & 0x8080...80` feeds:
        // 1. `BrICmpImm(Eq, m, 0)` (probe loop empty check),
        // 2. `LShr(ZExt(I64, Trunc(I32, Clz(Rbit(m)))), 3)` (`BitMask::lowest_set_bit`),
        // 3. `Clz(m)`!
        // All 3 must rewrite directly to `a`, and DCE must eliminate `LShr(_, 7)`, `Sub`, and `Or` completely!
        let mut f = SsaFn::new(0, "_w84_swar_spread".into());
        let b0 = f.new_block();
        let b_nz = f.new_block();
        let b_z = f.new_block();
        let x = f.new_val(Ty::I64);
        let a = f.new_val(Ty::I64);
        let sh7 = f.new_val(Ty::I64);
        let diff = f.new_val(Ty::I64);
        let m = f.new_val(Ty::I64);
        let rb = f.new_val(Ty::I64);
        let ctz = f.new_val(Ty::I64);
        let ctz32 = f.new_val(Ty::I32);
        let ctz64 = f.new_val(Ty::I64);
        let lane = f.new_val(Ty::I64);
        let hi = f.new_val(Ty::I64);
        let sum = f.new_val(Ty::I64);
        let c0 = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, x));
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: a, ty: Ty::I64, op: IntBinOp::And, lhs: x, imm: 0x8080_8080_8080_8080 },
            Inst::IntBinImm { dst: sh7, ty: Ty::I64, op: IntBinOp::LShr, lhs: a, imm: 7 },
            Inst::IntBin { dst: diff, ty: Ty::I64, op: IntBinOp::Sub, lhs: a, rhs: sh7 },
            Inst::IntBin { dst: m, ty: Ty::I64, op: IntBinOp::Or, lhs: a, rhs: diff },
        ];
        f.blocks[b0.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: m, imm: 0, then_bb: b_z, else_bb: b_nz };
        f.blocks[b_nz.index()].insts = vec![
            Inst::IntUn { dst: rb, ty: Ty::I64, op: IntUnOp::Rbit, src: m },
            Inst::IntUn { dst: ctz, ty: Ty::I64, op: IntUnOp::Clz, src: rb },
            Inst::Trunc { dst: ctz32, dst_ty: Ty::I32, src_ty: Ty::I64, src: ctz },
            Inst::ZExt { dst: ctz64, dst_ty: Ty::I64, src_ty: Ty::I32, src: ctz32 },
            Inst::IntBinImm { dst: lane, ty: Ty::I64, op: IntBinOp::LShr, lhs: ctz64, imm: 3 },
            Inst::IntUn { dst: hi, ty: Ty::I64, op: IntUnOp::Clz, src: m },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: lane, rhs: hi },
        ];
        f.blocks[b_nz.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        f.blocks[b_z.index()].insts = vec![Inst::Const { dst: c0, ty: Ty::I64, val: 0 }];
        f.blocks[b_z.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c0)]);

        assert!(run(&mut f, 3));
        f.verify().expect("valid SSA");
        assert!(
            !f.blocks[b0.index()].insts.iter().any(|i| matches!(
                i,
                Inst::IntBinImm { op: IntBinOp::LShr, imm: 7, .. }
                    | Inst::IntBin { op: IntBinOp::Sub | IntBinOp::Or, .. }
            )),
            "SWAR `a | (a - (a >> 7))` must vanish completely from b0: {:?}",
            f.blocks[b0.index()].insts
        );
        assert!(
            matches!(f.blocks[b0.index()].term, Terminator::BrICmpImm { lhs, .. } if lhs == a),
            "BrICmpImm must test `a` directly: {:?}",
            f.blocks[b0.index()].term
        );
    }

    #[test]
    fn wave87_discriminant_jump_threading_switch_option_result_and_phi_target() {
        // 1. `Terminator::Switch` discriminant jump-threading:
        //    `p0` passes tag=0 -> threads straight to `arm0`; `p1` passes tag=2 -> threads straight to `arm2`;
        //    `p2` passes dynamic `dyn_tag` -> stays going to `m`!
        let mut f = SsaFn::new(0, "_w87_switch_thread".into());
        let entry = f.new_block();
        let p0 = f.new_block();
        let p1 = f.new_block();
        let p2 = f.new_block();
        let m = f.new_block();
        let arm0 = f.new_block();
        let arm1 = f.new_block();
        let arm2 = f.new_block();
        let sel = f.new_val(Ty::I64);
        let dyn_tag = f.new_val(Ty::I64);
        let c0 = f.new_val(Ty::I64);
        let c2 = f.new_val(Ty::I64);
        let tag_phi = f.new_val(Ty::I64);
        let r0 = f.new_val(Ty::I64);
        let r1 = f.new_val(Ty::I64);
        let r2 = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, sel));
        f.params.push((AbiReg::Gpr(1), Ty::I64, dyn_tag));
        f.blocks[entry.index()].insts = vec![
            Inst::Param { dst: sel, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: dyn_tag, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        ];
        f.blocks[entry.index()].term = Terminator::Switch {
            ty: Ty::I64,
            val: sel,
            default: p2,
            cases: vec![(0, p0), (1, p1)],
        };
        f.blocks[p0.index()].insts = vec![Inst::Const { dst: c0, ty: Ty::I64, val: 0 }];
        f.blocks[p0.index()].term = Terminator::Jump(m);
        f.blocks[p1.index()].insts = vec![Inst::Const { dst: c2, ty: Ty::I64, val: 2 }];
        f.blocks[p1.index()].term = Terminator::Jump(m);
        f.blocks[p2.index()].term = Terminator::Jump(m);
        f.blocks[m.index()].phis = vec![Phi {
            dst: tag_phi,
            ty: Ty::I64,
            args: vec![(p0, c0), (p1, c2), (p2, dyn_tag)],
        }];
        f.blocks[m.index()].term = Terminator::Switch {
            ty: Ty::I64,
            val: tag_phi,
            default: arm1,
            cases: vec![(0, arm0), (2, arm2)],
        };
        f.blocks[arm0.index()].insts = vec![Inst::Const { dst: r0, ty: Ty::I64, val: 100 }];
        f.blocks[arm0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);
        f.blocks[arm1.index()].insts = vec![Inst::Const { dst: r1, ty: Ty::I64, val: 200 }];
        f.blocks[arm1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r1)]);
        f.blocks[arm2.index()].insts = vec![Inst::Const { dst: r2, ty: Ty::I64, val: 300 }];
        f.blocks[arm2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r2)]);

        assert!(thread_const_phi_jumps(&mut f));
        f.verify().expect("valid SSA after Switch threading");
        assert_eq!(f.blocks[p0.index()].term, Terminator::Jump(arm0));
        assert_eq!(f.blocks[p1.index()].term, Terminator::Jump(arm2));
        assert_eq!(f.blocks[p2.index()].term, Terminator::Jump(m));
        assert_eq!(f.blocks[m.index()].phis[0].args, vec![(p2, dyn_tag)]);

        // 2. 2-Phi `Option<i64>` merge (`tag_phi` + `payload_phi`) with local `ICmpImm` + `BrIf`:
        //    `p_none` (tag=0) threads straight to terminal `b_none` (`Ret(0)`), while `p_some` (tag=1, val=x)
        //    stays on `m` -> `simplify_cfg` collapses `m` completely so ZERO runtime tag check survives!
        let mut f2 = SsaFn::new(1, "_w87_option_2phi_thread".into());
        let e0 = f2.new_block();
        let p_some = f2.new_block();
        let p_none = f2.new_block();
        let m2 = f2.new_block();
        let b_some = f2.new_block();
        let b_none = f2.new_block();
        let cond = f2.new_val(Ty::I64);
        let x = f2.new_val(Ty::I64);
        let t1 = f2.new_val(Ty::I8);
        let t0 = f2.new_val(Ty::I8);
        let z64 = f2.new_val(Ty::I64);
        let tag2 = f2.new_val(Ty::I8);
        let pay2 = f2.new_val(Ty::I64);
        let is_some = f2.new_val(Ty::I8);
        let doubled = f2.new_val(Ty::I64);
        let ret0 = f2.new_val(Ty::I64);
        f2.params.push((AbiReg::Gpr(0), Ty::I64, cond));
        f2.params.push((AbiReg::Gpr(1), Ty::I64, x));
        f2.blocks[e0.index()].insts = vec![
            Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        ];
        f2.blocks[e0.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: cond, imm: 0, then_bb: p_some, else_bb: p_none };
        f2.blocks[p_some.index()].insts = vec![Inst::Const { dst: t1, ty: Ty::I8, val: 1 }];
        f2.blocks[p_some.index()].term = Terminator::Jump(m2);
        f2.blocks[p_none.index()].insts = vec![
            Inst::Const { dst: t0, ty: Ty::I8, val: 0 },
            Inst::Const { dst: z64, ty: Ty::I64, val: 0 },
        ];
        f2.blocks[p_none.index()].term = Terminator::Jump(m2);
        f2.blocks[m2.index()].phis = vec![
            Phi { dst: tag2, ty: Ty::I8, args: vec![(p_some, t1), (p_none, t0)] },
            Phi { dst: pay2, ty: Ty::I64, args: vec![(p_some, x), (p_none, z64)] },
        ];
        f2.blocks[m2.index()].insts =
            vec![Inst::ICmpImm { dst: is_some, ty: Ty::I8, op: ICmpOp::Ne, lhs: tag2, imm: 0 }];
        f2.blocks[m2.index()].term = Terminator::BrIf { cond: is_some, then_bb: b_some, else_bb: b_none };
        // `b_some` directly uses `pay2` in its body (not via a Phi) -> must preserve SSA dominance!
        f2.blocks[b_some.index()].insts =
            vec![Inst::IntBin { dst: doubled, ty: Ty::I64, op: IntBinOp::Add, lhs: pay2, rhs: pay2 }];
        f2.blocks[b_some.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, doubled)]);
        f2.blocks[b_none.index()].insts = vec![Inst::Const { dst: ret0, ty: Ty::I64, val: 0 }];
        f2.blocks[b_none.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret0)]);

        assert!(run(&mut f2, 2));
        f2.verify().expect("valid SSA after 2-Phi Option jump threading");
        // After `p_none -> b_none` threads and `simplify_cfg` + `gvn` collapse the remaining 1-pred `m2`,
        // ONLY the entry branch `cond != 0` may remain (zero `ICmpImm` / `BrIf` on `tag2`)!
        let n_branches = f2
            .blocks
            .iter()
            .filter(|b| matches!(b.term, Terminator::BrIf { .. } | Terminator::BrICmp { .. } | Terminator::BrICmpImm { .. }))
            .count();
        assert_eq!(n_branches, 1, "redundant Option tag branch must completely vanish: {:?}", f2.blocks);
    }

    #[test]
    fn wave88_dom_branch_zext_switch_default_ctz_and_phi_max_u_bounds() {
        // 1. `tag8 = x & 3`, `tag64 = ZExt(I8 -> I64, tag8)`, `Switch(I64, tag64, [(0, a0), (1, a1), (2, a2)], default: a3)`:
        //    - Inside `a0`: ZExt narrowing proves `tag8 == 0`, folding dominated `BrICmpImm(I8, Eq, tag8, 0)`!
        //    - Inside `a3` (default): `max_u[tag64] <= 3` with `{0, 1, 2}` excluded proves `tag64 == 3` AND `tag8 == 3`,
        //      folding dominated `BrICmpImm(I8, Eq, tag8, 3)`!
        let mut f = SsaFn::new(0, "_w88_zext_switch_default".into());
        let b0 = f.new_block();
        let a0 = f.new_block();
        let a0_ok = f.new_block();
        let a1 = f.new_block();
        let a2 = f.new_block();
        let a3 = f.new_block();
        let a3_ok = f.new_block();
        let btrap = f.new_block();
        let x = f.new_val(Ty::I8);
        let tag8 = f.new_val(Ty::I8);
        let tag64 = f.new_val(Ty::I64);
        let r0 = f.new_val(Ty::I64);
        let r1 = f.new_val(Ty::I64);
        let r2 = f.new_val(Ty::I64);
        let r3 = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I8, x));
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I8, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: tag8, ty: Ty::I8, op: IntBinOp::And, lhs: x, imm: 3 },
            Inst::ZExt { dst: tag64, dst_ty: Ty::I64, src_ty: Ty::I8, src: tag8 },
        ];
        f.blocks[b0.index()].term = Terminator::Switch {
            ty: Ty::I64,
            val: tag64,
            default: a3,
            cases: vec![(0, a0), (1, a1), (2, a2)],
        };
        f.blocks[a0.index()].term =
            Terminator::BrICmpImm { ty: Ty::I8, op: ICmpOp::Eq, lhs: tag8, imm: 0, then_bb: a0_ok, else_bb: btrap };
        f.blocks[a0_ok.index()].insts = vec![Inst::Const { dst: r0, ty: Ty::I64, val: 10 }];
        f.blocks[a0_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);
        f.blocks[a1.index()].insts = vec![Inst::Const { dst: r1, ty: Ty::I64, val: 20 }];
        f.blocks[a1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r1)]);
        f.blocks[a2.index()].insts = vec![Inst::Const { dst: r2, ty: Ty::I64, val: 30 }];
        f.blocks[a2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r2)]);
        f.blocks[a3.index()].term =
            Terminator::BrICmpImm { ty: Ty::I8, op: ICmpOp::Eq, lhs: tag8, imm: 3, then_bb: a3_ok, else_bb: btrap };
        f.blocks[a3_ok.index()].insts = vec![Inst::Const { dst: r3, ty: Ty::I64, val: 40 }];
        f.blocks[a3_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r3)]);
        f.blocks[btrap.index()].term = Terminator::Trap;

        assert!(run(&mut f, 2));
        f.verify().expect("valid SSA");
        assert!(
            !f.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "both ZExt arm0 check and Switch default tag8==3 check must eliminate Trap: {:?}",
            f.blocks
        );

        // 2. `Ctz(I64)` + `LShr(_, 3)` + acyclic diamond `Phi` `max_u` propagation (`<= 8` -> `phi <u 9` folds!):
        let mut f2 = SsaFn::new(1, "_w88_ctz_phi_max_u".into());
        let e0 = f2.new_block();
        let e1 = f2.new_block();
        let e2 = f2.new_block();
        let em = f2.new_block();
        let eok = f2.new_block();
        let etrap = f2.new_block();
        let cond = f2.new_val(Ty::I64);
        let v = f2.new_val(Ty::I64);
        let ctz = f2.new_val(Ty::I64);
        let lane = f2.new_val(Ty::I64);
        let c0 = f2.new_val(Ty::I64);
        let phi_l = f2.new_val(Ty::I64);
        f2.params = vec![(AbiReg::Gpr(0), Ty::I64, cond), (AbiReg::Gpr(1), Ty::I64, v)];
        f2.blocks[e0.index()].insts = vec![
            Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: v, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        ];
        f2.blocks[e0.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: cond, imm: 0, then_bb: e1, else_bb: e2 };
        f2.blocks[e1.index()].insts = vec![
            Inst::IntUn { dst: ctz, ty: Ty::I64, op: IntUnOp::Clz, src: v },
            Inst::IntBinImm { dst: lane, ty: Ty::I64, op: IntBinOp::LShr, lhs: ctz, imm: 3 },
        ];
        f2.blocks[e1.index()].term = Terminator::Jump(em);
        f2.blocks[e2.index()].insts = vec![Inst::Const { dst: c0, ty: Ty::I64, val: 0 }];
        f2.blocks[e2.index()].term = Terminator::Jump(em);
        f2.blocks[em.index()].phis = vec![Phi { dst: phi_l, ty: Ty::I64, args: vec![(e1, lane), (e2, c0)] }];
        f2.blocks[em.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::ULt, lhs: phi_l, imm: 9, then_bb: eok, else_bb: etrap };
        f2.blocks[eok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, phi_l)]);
        f2.blocks[etrap.index()].term = Terminator::Trap;

        assert!(run(&mut f2, 2));
        f2.verify().expect("valid SSA");
        assert!(
            !f2.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "Ctz>>3 + acyclic Phi max_u <= 8 must eliminate `phi <u 9` Trap: {:?}",
            f2.blocks
        );
    }

    #[test]
    fn wave89_gvn_canonicalizes_swapped_ordered_icmp() {
        let mut f = SsaFn::new(0, "_w89_swapped_icmp".into());
        let b0 = f.new_block();
        let a = f.new_val(Ty::I64);
        let b = f.new_val(Ty::I64);
        let c1 = f.new_val(Ty::I8);
        let c2 = f.new_val(Ty::I8);
        let xr = f.new_val(Ty::I8);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::ICmp { dst: c1, ty: Ty::I64, op: ICmpOp::ULt, lhs: a, rhs: b },
            Inst::ICmp { dst: c2, ty: Ty::I64, op: ICmpOp::UGt, lhs: b, rhs: a },
            Inst::IntBin { dst: xr, ty: Ty::I8, op: IntBinOp::Xor, lhs: c1, rhs: c2 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, xr)]);

        assert!(run(&mut f, 2));
        f.verify().expect("valid SSA");
        let n_icmps = f.blocks[b0.index()].insts.iter().filter(|i| matches!(i, Inst::ICmp { .. })).count();
        assert_eq!(n_icmps, 1, "swapped ULt(a,b)/UGt(b,a) must CSE to a single ICmp: {:?}", f.blocks[b0.index()].insts);
        // Second pass folds `c1 ^ c1 -> 0` and DCEs the now-unused ICmp!
        assert!(run(&mut f, 2));
        f.verify().expect("valid SSA");
        let n_icmps_after = f.blocks[b0.index()].insts.iter().filter(|i| matches!(i, Inst::ICmp { .. })).count();
        assert_eq!(n_icmps_after, 0, "c1 ^ c1 must fold to 0 and DCE ICmp: {:?}", f.blocks[b0.index()].insts);
    }

    #[test]
    fn wave90_thread_const_phi_packed_tag_and_niche_option_none() {
        // 1a. Pure diamond packed 64-bit Option/Result with `LShr(Select(c, 0, (1<<32)|42), 32)`:
        //     `if_convert_diamonds` + `IntBinImm(Select)` distribution must collapse `LShr` & `Select` completely!
        // 1b. Non-speculable arms (with `Store`) packed 64-bit Option/Result with `LShr(phi_pk, 32)`:
        //     `thread_const_phi_jumps` must thread both `p_none` and `p_some` straight past `M`!
        for has_arm_store in [false, true] {
            let mut f = SsaFn::new(0, format!("_w90_packed_tag_store_{has_arm_store}"));
            let b0 = f.new_block();
            let p_none = f.new_block();
            let p_some = f.new_block();
            let bm = f.new_block();
            let b_none = f.new_block();
            let b_some = f.new_block();
            let cond = f.new_val(Ty::I64);
            let out_p = f.new_val(Ty::Ptr);
            let c_none = f.new_val(Ty::I64);
            let c_some = f.new_val(Ty::I64);
            let phi_pk = f.new_val(Ty::I64);
            let tag = f.new_val(Ty::I64);
            let r0 = f.new_val(Ty::I64);
            let r1 = f.new_val(Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::I64, cond), (AbiReg::Gpr(1), Ty::Ptr, out_p)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: out_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            ];
            f.blocks[b0.index()].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: cond, imm: 0, then_bb: p_none, else_bb: p_some };
            let mut none_insts = vec![Inst::Const { dst: c_none, ty: Ty::I64, val: 0 }];
            let mut some_insts = vec![Inst::Const { dst: c_some, ty: Ty::I64, val: (1u64 << 32) | 42 }];
            if has_arm_store {
                none_insts.push(Inst::Store { ty: Ty::I64, ptr: out_p, off: 0, val: c_none });
                some_insts.push(Inst::Store { ty: Ty::I64, ptr: out_p, off: 0, val: c_some });
            }
            f.blocks[p_none.index()].insts = none_insts;
            f.blocks[p_none.index()].term = Terminator::Jump(bm);
            f.blocks[p_some.index()].insts = some_insts;
            f.blocks[p_some.index()].term = Terminator::Jump(bm);
            f.blocks[bm.index()].phis = vec![Phi { dst: phi_pk, ty: Ty::I64, args: vec![(p_none, c_none), (p_some, c_some)] }];
            f.blocks[bm.index()].insts =
                vec![Inst::IntBinImm { dst: tag, ty: Ty::I64, op: IntBinOp::LShr, lhs: phi_pk, imm: 32 }];
            f.blocks[bm.index()].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: tag, imm: 0, then_bb: b_none, else_bb: b_some };
            f.blocks[b_none.index()].insts = vec![Inst::Const { dst: r0, ty: Ty::I64, val: 100 }];
            f.blocks[b_none.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);
            f.blocks[b_some.index()].insts = vec![Inst::Const { dst: r1, ty: Ty::I64, val: 200 }];
            f.blocks[b_some.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r1)]);

            assert!(run(&mut f, 2));
            f.verify().expect("valid SSA");
            assert!(
                !f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::LShr, .. }))),
                "has_arm_store={has_arm_store}: packed tag LShr merge must collapse completely: {:?}",
                f.blocks
            );
            assert!(
                !f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::Select { .. }))),
                "has_arm_store={has_arm_store}: Select(c, 0, 1) must fold straight into BrICmpImm: {:?}",
                f.blocks
            );
        }

        // 2. Niche-encoded `Option<&u64>` (`phi_ptr`): `b_some` uses `phi_ptr` (Load), while `b_none` is terminal `Ret(0)`.
        //    `p_none` (`Const(0)`) MUST thread straight to `b_none` while `p_some` still validly loads `*p`!
        {
            let mut f = SsaFn::new(1, "_w90_niche_option_thread".into());
            let b0 = f.new_block();
            let p_none = f.new_block();
            let p_some = f.new_block();
            let bm = f.new_block();
            let b_none = f.new_block();
            let b_some = f.new_block();
            let cond = f.new_val(Ty::I64);
            let ptr_in = f.new_val(Ty::Ptr);
            let c_null = f.new_val(Ty::Ptr);
            let phi_ptr = f.new_val(Ty::Ptr);
            let r0 = f.new_val(Ty::I64);
            let ld = f.new_val(Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::I64, cond), (AbiReg::Gpr(1), Ty::Ptr, ptr_in)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: ptr_in, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            ];
            f.blocks[b0.index()].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: cond, imm: 0, then_bb: p_none, else_bb: p_some };
            f.blocks[p_none.index()].insts = vec![Inst::Const { dst: c_null, ty: Ty::Ptr, val: 0 }];
            f.blocks[p_none.index()].term = Terminator::Jump(bm);
            f.blocks[p_some.index()].term = Terminator::Jump(bm);
            f.blocks[bm.index()].phis =
                vec![Phi { dst: phi_ptr, ty: Ty::Ptr, args: vec![(p_none, c_null), (p_some, ptr_in)] }];
            f.blocks[bm.index()].term =
                Terminator::BrICmpImm { ty: Ty::Ptr, op: ICmpOp::Eq, lhs: phi_ptr, imm: 0, then_bb: b_none, else_bb: b_some };
            f.blocks[b_none.index()].insts = vec![Inst::Const { dst: r0, ty: Ty::I64, val: 0 }];
            f.blocks[b_none.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);
            f.blocks[b_some.index()].insts = vec![Inst::Load { dst: ld, ty: Ty::I64, ptr: phi_ptr, off: 0 }];
            f.blocks[b_some.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ld)]);

            assert!(run(&mut f, 2));
            f.verify().expect("valid SSA");
            // `phi_ptr` is simplified away (`p_none` threaded straight to `b_none`, leaving `bm` with 1 pred `p_some`!).
            assert!(
                f.blocks.iter().all(|b| b.phis.is_empty()),
                "niche Option None edge must thread straight to Ret(0), eliminating phi_ptr: {:?}",
                f.blocks
            );
        }
    }

    #[test]
    fn wave91_minmax_clamp_icmp_and_bitwise_impossible_bound_folding() {
        // 1. `cap = max_u(x, 4); if cap == 0 { trap }` + `m = min_u(min_u(x, 8), 16); z = (m <=u 8)` +
        //    `b = (x & 7) == 9` -> Trap eliminated, outer min_u(.., 16) eliminated, `z -> 1`, `b -> 0`!
        let mut f = SsaFn::new(0, "_w91_minmax_clamp_bit".into());
        let b0 = f.new_block();
        let b_trap = f.new_block();
        let b_ok = f.new_block();
        let x = f.new_val(Ty::I64);
        let c4 = f.new_val(Ty::I64);
        let c8 = f.new_val(Ty::I64);
        let c16 = f.new_val(Ty::I64);
        let cmp_max = f.new_val(Ty::I8);
        let cap = f.new_val(Ty::I64);
        let cmp_m1 = f.new_val(Ty::I8);
        let m1 = f.new_val(Ty::I64);
        let cmp_m2 = f.new_val(Ty::I8);
        let m2 = f.new_val(Ty::I64);
        let z_le = f.new_val(Ty::I8);
        let masked = f.new_val(Ty::I64);
        let imp_eq = f.new_val(Ty::I8);
        let z64 = f.new_val(Ty::I64);
        let e64 = f.new_val(Ty::I64);
        let r1 = f.new_val(Ty::I64);
        let r2 = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c4, ty: Ty::I64, val: 4 },
            Inst::Const { dst: c8, ty: Ty::I64, val: 8 },
            Inst::Const { dst: c16, ty: Ty::I64, val: 16 },
            Inst::ICmpImm { dst: cmp_max, ty: Ty::I64, op: ICmpOp::UGt, lhs: x, imm: 4 },
            Inst::Select { dst: cap, ty: Ty::I64, cond: cmp_max, tval: x, fval: c4 },
            Inst::ICmpImm { dst: cmp_m1, ty: Ty::I64, op: ICmpOp::ULt, lhs: x, imm: 8 },
            Inst::Select { dst: m1, ty: Ty::I64, cond: cmp_m1, tval: x, fval: c8 },
            Inst::ICmpImm { dst: cmp_m2, ty: Ty::I64, op: ICmpOp::ULt, lhs: m1, imm: 16 },
            Inst::Select { dst: m2, ty: Ty::I64, cond: cmp_m2, tval: m1, fval: c16 },
            Inst::ICmpImm { dst: z_le, ty: Ty::I64, op: ICmpOp::ULe, lhs: m2, imm: 8 },
            Inst::IntBinImm { dst: masked, ty: Ty::I64, op: IntBinOp::And, lhs: x, imm: 7 },
            Inst::ICmpImm { dst: imp_eq, ty: Ty::I64, op: ICmpOp::Eq, lhs: masked, imm: 9 },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: cap,
            imm: 0,
            then_bb: b_trap,
            else_bb: b_ok,
        };
        f.blocks[b_trap.index()].term = Terminator::Trap;
        f.blocks[b_ok.index()].insts = vec![
            Inst::ZExt { dst: z64, dst_ty: Ty::I64, src_ty: Ty::I8, src: z_le },
            Inst::ZExt { dst: e64, dst_ty: Ty::I64, src_ty: Ty::I8, src: imp_eq },
            Inst::IntBin { dst: r1, ty: Ty::I64, op: IntBinOp::Add, lhs: m2, rhs: z64 },
            Inst::IntBin { dst: r2, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: e64 },
        ];
        f.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r2)]);

        assert!(run(&mut f, 2));
        crate::sccp::simplify_cfg(&mut f);
        f.verify().expect("valid SSA");
        assert!(
            !f.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "max_u(x, 4) == 0 must fold to false and eliminate Trap: {:?}",
            f.blocks
        );
        let n_selects: usize = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::Select { .. })).count();
        assert_eq!(n_selects, 1, "cap and redundant min_u(min_u(x,8),16) must fold, leaving only min_u(x,8): {:?}", f.blocks);

        // 2. Absorption law: `min_u(max_u(a, b), a) == a`!
        let mut f2 = SsaFn::new(1, "_w91_minmax_absorb".into());
        let e0 = f2.new_block();
        let a = f2.new_val(Ty::I64);
        let b = f2.new_val(Ty::I64);
        let c_gt = f2.new_val(Ty::I8);
        let mx = f2.new_val(Ty::I64);
        let c_lt = f2.new_val(Ty::I8);
        let mn = f2.new_val(Ty::I64);
        f2.params = vec![(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)];
        f2.blocks[e0.index()].insts = vec![
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::ICmp { dst: c_gt, ty: Ty::I64, op: ICmpOp::UGt, lhs: a, rhs: b },
            Inst::Select { dst: mx, ty: Ty::I64, cond: c_gt, tval: a, fval: b },
            Inst::ICmp { dst: c_lt, ty: Ty::I64, op: ICmpOp::ULt, lhs: mx, rhs: a },
            Inst::Select { dst: mn, ty: Ty::I64, cond: c_lt, tval: mx, fval: a },
        ];
        f2.blocks[e0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, mn)]);

        assert!(run(&mut f2, 2));
        f2.verify().expect("valid SSA");
        assert_eq!(
            f2.blocks[e0.index()].term,
            Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, a)]),
            "min_u(max_u(a, b), a) must fold directly to a!"
        );
    }

    #[test]
    fn wave92_fold_const_switches_bitmask_lut_affine_and_shared_merge_live_jit() {
        // Helper to build a `Ret`-arm constant `Switch`.
        let make_ret_switch = |name: &str, ty: Ty, r_ty: Ty, cases: &[(u64, u64)], def_c: u64| -> SsaFn {
            let mut f = SsaFn::new(0, name.into());
            let b0 = f.new_block();
            let b_def = f.new_block();
            let x = f.new_val(ty);
            let cd = f.new_val(r_ty);
            f.params = vec![(AbiReg::Gpr(0), ty, x)];
            f.blocks[b0.index()].insts = vec![Inst::Param { dst: x, ty, reg: AbiReg::Gpr(0) }];
            f.blocks[b_def.index()].insts = vec![Inst::Const { dst: cd, ty: r_ty, val: def_c }];
            f.blocks[b_def.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), r_ty, cd)]);
            let mut sw_cases = Vec::with_capacity(cases.len());
            for &(k, c) in cases {
                let bb = f.new_block();
                let cv = f.new_val(r_ty);
                f.blocks[bb.index()].insts = vec![Inst::Const { dst: cv, ty: r_ty, val: c }];
                f.blocks[bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), r_ty, cv)]);
                sw_cases.push((k, bb));
            }
            f.blocks[b0.index()].term = Terminator::Switch { val: x, ty, default: b_def, cases: sw_cases };
            f
        };

        // 1. 64-bit Bitmask (`Ret` arms): `matches!(x, 1 | 3 | 7 | 12 | 60)` (`I64 -> I8`).
        let mut f_bm = make_ret_switch("_w92_sw_bitmask", Ty::I64, Ty::I8, &[(1, 1), (3, 1), (7, 1), (12, 1), (60, 1)], 0);
        assert!(run(&mut f_bm, 2));
        f_bm.verify().expect("valid SSA (bitmask)");
        assert!(!f_bm.blocks.iter().any(|b| matches!(b.term, Terminator::Switch { .. })), "bitmask Switch must fold");

        // 2. 4-bit Nibble LUT (`Jump(M)` single-Phi merge with gaps filled by `c_def = 7` + shared external edge!).
        let mut f_lut4 = SsaFn::new(1, "_w92_sw_lut4_merge".into());
        let b_entry = f_lut4.new_block();
        let b_sw = f_lut4.new_block();
        let b_merge = f_lut4.new_block();
        let b_def = f_lut4.new_block();
        let b_c0 = f_lut4.new_block();
        let b_c1 = f_lut4.new_block();
        let b_c3 = f_lut4.new_block();
        let b_c5 = f_lut4.new_block();
        let x32 = f_lut4.new_val(Ty::I32);
        let flag = f_lut4.new_val(Ty::I64);
        let c_def = f_lut4.new_val(Ty::I32);
        let c0 = f_lut4.new_val(Ty::I32);
        let c1 = f_lut4.new_val(Ty::I32);
        let c3 = f_lut4.new_val(Ty::I32);
        let c5 = f_lut4.new_val(Ty::I32);
        let phi_res = f_lut4.new_val(Ty::I32);
        f_lut4.params = vec![(AbiReg::Gpr(0), Ty::I32, x32), (AbiReg::Gpr(1), Ty::I64, flag)];
        f_lut4.blocks[b_entry.index()].insts = vec![
            Inst::Param { dst: x32, ty: Ty::I32, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: flag, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        ];
        // When `flag != 0`, jump directly to shared arm `b_c1` (returns 9), exercising multi-pred arm preservation!
        f_lut4.blocks[b_entry.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: flag,
            imm: 0,
            then_bb: b_c1,
            else_bb: b_sw,
        };
        f_lut4.blocks[b_sw.index()].term = Terminator::Switch {
            val: x32,
            ty: Ty::I32,
            default: b_def,
            cases: vec![(0, b_c0), (1, b_c1), (3, b_c3), (5, b_c5)],
        };
        for (bb, v, k) in [(b_def, c_def, 7u64), (b_c0, c0, 5), (b_c1, c1, 9), (b_c3, c3, 14), (b_c5, c5, 2)] {
            f_lut4.blocks[bb.index()].insts = vec![Inst::Const { dst: v, ty: Ty::I32, val: k }];
            f_lut4.blocks[bb.index()].term = Terminator::Jump(b_merge);
        }
        f_lut4.blocks[b_merge.index()].phis = vec![Phi {
            dst: phi_res,
            ty: Ty::I32,
            args: vec![(b_def, c_def), (b_c0, c0), (b_c1, c1), (b_c3, c3), (b_c5, c5)],
        }];
        f_lut4.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, phi_res)]);
        assert!(run(&mut f_lut4, 2));
        f_lut4.verify().expect("valid SSA (lut4 merge)");
        assert!(!f_lut4.blocks.iter().any(|b| matches!(b.term, Terminator::Switch { .. })), "4-bit LUT Switch must fold");

        // 3. 8-bit Byte LUT (`Ret` arms, `I8 -> I32`).
        let mut f_lut8 = make_ret_switch("_w92_sw_lut8", Ty::I8, Ty::I32, &[(2, 10), (3, 200), (5, 42)], 255);
        assert!(run(&mut f_lut8, 2));
        f_lut8.verify().expect("valid SSA (lut8)");
        assert!(!f_lut8.blocks.iter().any(|b| matches!(b.term, Terminator::Switch { .. })), "8-bit LUT Switch must fold");

        // 4. Affine (`Ret` arms, `I64 -> I64`, `10..=14 => 100 + 4*(x-10), _ => 999`).
        let mut f_aff = make_ret_switch(
            "_w92_sw_affine",
            Ty::I64,
            Ty::I64,
            &[(10, 100), (11, 104), (12, 108), (13, 112), (14, 116)],
            999,
        );
        assert!(run(&mut f_aff, 2));
        f_aff.verify().expect("valid SSA (affine)");
        assert!(!f_aff.blocks.iter().any(|b| matches!(b.term, Terminator::Switch { .. })), "affine Switch must fold");

        // Live Apple Silicon `MAP_JIT` bit-exact execution + zero ARM64 `br` jump table verification!
        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::opcodes::*;
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;

            let nf_bm = crate::emit_a64::compile_fn(&f_bm).expect("compile bitmask");
            let nf_lut4 = crate::emit_a64::compile_fn(&f_lut4).expect("compile lut4");
            let nf_lut8 = crate::emit_a64::compile_fn(&f_lut8).expect("compile lut8");
            let nf_aff = crate::emit_a64::compile_fn(&f_aff).expect("compile affine");
            for (name, nf) in [("bm", &nf_bm), ("lut4", &nf_lut4), ("lut8", &nf_lut8), ("aff", &nf_aff)] {
                assert!(
                    !nf.words.iter().any(|&w| (w & 0xFFFF_FC1F) == 0xD61F_0000),
                    "{name}: folded const Switch must emit ZERO ARM64 `br` jump-table branches!"
                );
            }

            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 4, blocks: 8 }).unwrap();
            let fns = vec![
                ("_w92_sw_bitmask", nf_bm),
                ("_w92_sw_lut4_merge", nf_lut4),
                ("_w92_sw_lut8", nf_lut8),
                ("_w92_sw_affine", nf_aff),
            ];
            let mut names = Vec::new();
            let mut native_fns = Vec::new();
            for (name, nf) in fns {
                let fid = m.declare_func();
                let mut fb = FuncBuilder::new(&mut m, fid, 0);
                fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
                fb.finish();
                names.push(name.into());
                native_fns.push(Some(nf));
            }
            m.names = names;
            m.native_fns = native_fns;
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();

            for x in [0u64, 1, 2, 3, 4, 7, 12, 59, 60, 61, 63, 64, 65, 128, u64::MAX] {
                let want = i64::from(matches!(x, 1 | 3 | 7 | 12 | 60));
                let got = jit.call_i64(sym_hash("_w92_sw_bitmask"), x as i64, 0).unwrap() & 0xFF;
                assert_eq!(got, want, "bitmask mismatch for x={x}");
            }
            for x in [0u32, 1, 2, 3, 4, 5, 6, 15, 16, 100, u32::MAX] {
                let want = match x {
                    0 => 5,
                    1 => 9,
                    3 => 14,
                    5 => 2,
                    _ => 7,
                };
                let got = (jit.call_i64(sym_hash("_w92_sw_lut4_merge"), x as i64, 0).unwrap() as u32) as i64;
                assert_eq!(got, want, "lut4 mismatch for x={x}, flag=0");
                let got_shared = (jit.call_i64(sym_hash("_w92_sw_lut4_merge"), x as i64, 1).unwrap() as u32) as i64;
                assert_eq!(got_shared, 9, "lut4 shared external arm mismatch for x={x}, flag=1");
            }
            for x in [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 255] {
                let want = match x {
                    2 => 10,
                    3 => 200,
                    5 => 42,
                    _ => 255,
                };
                let got = (jit.call_i64(sym_hash("_w92_sw_lut8"), x as i64, 0).unwrap() as u32) as i64;
                assert_eq!(got, want, "lut8 mismatch for x={x}");
            }
            for x in [0u64, 9, 10, 11, 12, 13, 14, 15, 100, u64::MAX] {
                let want = match x {
                    10..=14 => 100 + 4 * (x - 10) as i64,
                    _ => 999,
                };
                let got = jit.call_i64(sym_hash("_w92_sw_affine"), x as i64, 0).unwrap();
                assert_eq!(got, want, "affine mismatch for x={x}");
            }
        }
    }

    #[test]
    fn wave92_nonzero_deref_and_slice_len_eliminates_null_and_empty_checks() {
        // 1. Positive: intra-block `Load(p, 8)` proves `p != 0`; `MemCpy(dst, src, 16)` proves `dst != 0`;
        //    `BrICmpImm(UGe, len, 1)` proves `len != 0` in `b_body`; `x | 1` proves `nz != 0`!
        let mut f = SsaFn::new(0, "_w92_nonzero_elim".into());
        let b0 = f.new_block();
        let b_check = f.new_block();
        let b_body = f.new_block();
        let b_ok = f.new_block();
        let b_trap = f.new_block();
        let p = f.new_val(Ty::Ptr);
        let dst = f.new_val(Ty::Ptr);
        let len = f.new_val(Ty::I64);
        let x = f.new_val(Ty::I64);
        let ld = f.new_val(Ty::I64);
        let dst_nz = f.new_val(Ty::I8);
        let nz_or = f.new_val(Ty::I64);
        let nz_chk = f.new_val(Ty::I8);
        let z1 = f.new_val(Ty::I64);
        let z2 = f.new_val(Ty::I64);
        let s1 = f.new_val(Ty::I64);
        let s2 = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p),
            (AbiReg::Gpr(1), Ty::Ptr, dst),
            (AbiReg::Gpr(2), Ty::I64, len),
            (AbiReg::Gpr(3), Ty::I64, x),
        ];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: dst, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Load { dst: ld, ty: Ty::I64, ptr: p, off: 8 },
            Inst::MemCpy { dst, src: p, len: 16 },
        ];
        // Intra-block `p == 0` after `Load(p, 8)` MUST fold to `Jump(b_check)`!
        f.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::Ptr,
            op: ICmpOp::Eq,
            lhs: p,
            imm: 0,
            then_bb: b_trap,
            else_bb: b_check,
        };
        f.blocks[b_check.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::UGe,
            lhs: len,
            imm: 1,
            then_bb: b_body,
            else_bb: b_trap,
        };
        f.blocks[b_body.index()].insts = vec![
            Inst::ICmpImm { dst: dst_nz, ty: Ty::Ptr, op: ICmpOp::Ne, lhs: dst, imm: 0 },
            Inst::IntBinImm { dst: nz_or, ty: Ty::I64, op: IntBinOp::Or, lhs: x, imm: 1 },
            Inst::ICmpImm { dst: nz_chk, ty: Ty::I64, op: ICmpOp::ULe, lhs: nz_or, imm: 0 },
        ];
        // Dominated `len == 0` after `UGe len, 1` MUST fold to `Jump(b_ok)`!
        f.blocks[b_body.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: len,
            imm: 0,
            then_bb: b_trap,
            else_bb: b_ok,
        };
        f.blocks[b_ok.index()].insts = vec![
            Inst::ZExt { dst: z1, dst_ty: Ty::I64, src_ty: Ty::I8, src: dst_nz },
            Inst::ZExt { dst: z2, dst_ty: Ty::I64, src_ty: Ty::I8, src: nz_chk },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: ld, rhs: z1 },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: z2 },
        ];
        f.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s2)]);
        f.blocks[b_trap.index()].term = Terminator::Trap;

        assert!(run(&mut f, 2));
        crate::sccp::simplify_cfg(&mut f);
        f.verify().expect("valid SSA");
        // Only the genuine `len >=u 1` branch may remain; both `p == 0` and `len == 0` and `dst != 0` / `(x|1) <= 0` must fold!
        let n_br_icmp: usize =
            f.blocks.iter().filter(|b| matches!(b.term, Terminator::BrICmpImm { .. })).count();
        assert_eq!(n_br_icmp, 1, "only the initial `len >=u 1` check may remain: {:?}", f.blocks);
        assert!(
            !f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::ICmpImm { .. }))),
            "both `dst != 0` and `(x | 1) <=u 0` must fold to constants: {:?}",
            f.blocks
        );

        // 2. Negative soundness: `if p == 0 { return 0 } else { return *p }` MUST preserve the pre-deref null check!
        let mut f_neg = SsaFn::new(1, "_w92_pre_deref_null_keep".into());
        let n0 = f_neg.new_block();
        let n_null = f_neg.new_block();
        let n_deref = f_neg.new_block();
        let np = f_neg.new_val(Ty::Ptr);
        let c0 = f_neg.new_val(Ty::I64);
        let nld = f_neg.new_val(Ty::I64);
        f_neg.params = vec![(AbiReg::Gpr(0), Ty::Ptr, np)];
        f_neg.blocks[n0.index()].insts = vec![Inst::Param { dst: np, ty: Ty::Ptr, reg: AbiReg::Gpr(0) }];
        f_neg.blocks[n0.index()].term = Terminator::BrICmpImm {
            ty: Ty::Ptr,
            op: ICmpOp::Eq,
            lhs: np,
            imm: 0,
            then_bb: n_null,
            else_bb: n_deref,
        };
        f_neg.blocks[n_null.index()].insts = vec![Inst::Const { dst: c0, ty: Ty::I64, val: 0 }];
        f_neg.blocks[n_null.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c0)]);
        f_neg.blocks[n_deref.index()].insts = vec![Inst::Load { dst: nld, ty: Ty::I64, ptr: np, off: 0 }];
        f_neg.blocks[n_deref.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, nld)]);

        run(&mut f_neg, 2);
        f_neg.verify().expect("valid SSA");
        assert!(
            f_neg.blocks.iter().any(|b| matches!(b.term, Terminator::BrICmpImm { .. })),
            "pre-deref null check `if p == 0 {{ 0 }} else {{ *p }}` MUST NEVER be folded away!"
        );
    }

    #[test]
    fn wave93_slice_iter_stride40_madd_and_select_niche_loop_collapse_live_jit() {
        // Exact `resolve_type_vars_in_body` stride-40 `slice::Iter::next` loop (`MAdd(cur, has64, 40)` +
        // `cur & (-has64)` + `cbz`), even with an UNCHECKED `Param` `base` pointer!
        // After `gvn(3) -> loop_opt(3) -> gvn(3)`, `MAdd`, `Neg`, and `And` MUST vanish completely from the loop,
        // leaving a tight rotated `Load + AddImm(40) + BrICmp(Ne, cur_next, end)` loop!
        let mut f = SsaFn::new(0, "_w93_iter_stride40".into());
        let b_entry = f.new_block();
        let b_hdr = f.new_block();
        let b_body = f.new_block();
        let b_exit = f.new_block();

        let base = f.new_val(Ty::Ptr);
        let len = f.new_val(Ty::I64);
        let c40 = f.new_val(Ty::I64);
        let c0 = f.new_val(Ty::I64);
        let end = f.new_val(Ty::Ptr);
        let cur = f.new_val(Ty::Ptr);
        let acc = f.new_val(Ty::I64);
        let has_more = f.new_val(Ty::I8);
        let has64 = f.new_val(Ty::I64);
        let next_p = f.new_val(Ty::Ptr);
        let mask = f.new_val(Ty::I64);
        let opt_ptr = f.new_val(Ty::Ptr);
        let byte = f.new_val(Ty::I8);
        let byte64 = f.new_val(Ty::I64);
        let acc_next = f.new_val(Ty::I64);

        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, base), (AbiReg::Gpr(1), Ty::I64, len)];
        f.blocks[b_entry.index()].insts = vec![
            Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c40, ty: Ty::I64, val: 40 },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::MAdd { dst: end, ty: Ty::Ptr, lhs: len, rhs: c40, acc: base, is_sub: false },
        ];
        f.blocks[b_entry.index()].term = Terminator::Jump(b_hdr);

        f.blocks[b_hdr.index()].phis = vec![
            Phi { dst: cur, ty: Ty::Ptr, args: vec![(b_entry, base), (b_body, next_p)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b_entry, c0), (b_body, acc_next)] },
        ];
        f.blocks[b_hdr.index()].insts = vec![
            Inst::ICmp { dst: has_more, ty: Ty::Ptr, op: ICmpOp::Ne, lhs: cur, rhs: end },
            Inst::ZExt { dst: has64, dst_ty: Ty::I64, src_ty: Ty::I8, src: has_more },
            Inst::MAdd { dst: next_p, ty: Ty::Ptr, lhs: has64, rhs: c40, acc: cur, is_sub: false },
            Inst::IntUn { dst: mask, ty: Ty::I64, op: IntUnOp::Neg, src: has64 },
            Inst::IntBin { dst: opt_ptr, ty: Ty::Ptr, op: IntBinOp::And, lhs: cur, rhs: mask },
        ];
        f.blocks[b_hdr.index()].term = Terminator::BrICmpImm {
            ty: Ty::Ptr,
            op: ICmpOp::Eq,
            lhs: opt_ptr,
            imm: 0,
            then_bb: b_exit,
            else_bb: b_body,
        };

        f.blocks[b_body.index()].insts = vec![
            Inst::Load { dst: byte, ty: Ty::I8, ptr: opt_ptr, off: 0 },
            Inst::ZExt { dst: byte64, dst_ty: Ty::I64, src_ty: Ty::I8, src: byte },
            Inst::IntBin { dst: acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: byte64 },
        ];
        f.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        let cfg = crate::OptConfig::for_mode(3);
        run(&mut f, 3);
        crate::loop_opt::run(&mut f, &cfg);
        run(&mut f, 3);
        f.verify().expect("valid SSA");

        // The rotated loop body block (`loop_depth > 0` or self-looping block) MUST have ZERO `MAdd` and ZERO `Neg`!
        let loop_blks: Vec<_> = f
            .blocks
            .iter()
            .enumerate()
            .filter(|&(bi, b)| {
                let mut self_loop = false;
                b.term.for_each_succ(|s| {
                    if s.index() == bi {
                        self_loop = true;
                    }
                });
                self_loop
            })
            .collect();
        assert!(!loop_blks.is_empty(), "stride-40 Iter::next loop must rotate into a single-block bottom-tested loop: {:?}", f.blocks);
        for &(_, blk) in &loop_blks {
            assert!(
                !blk.insts.iter().any(|i| matches!(i, Inst::MAdd { .. } | Inst::IntUn { op: IntUnOp::Neg, .. })),
                "rotated stride-40 loop MUST have ZERO MAdd and ZERO Neg: {:?}",
                blk.insts
            );
            assert!(
                matches!(blk.term, Terminator::BrICmp { op: ICmpOp::Ne, .. }),
                "rotated stride-40 loop latch MUST fold to direct `BrICmp(Ne, cur_next, end)`: {:?}",
                blk.term
            );
        }

        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::opcodes::*;
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;

            let nf = crate::emit_a64::compile_fn(&f).expect("compile stride40");
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 1, blocks: 8 }).unwrap();
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
            m.names = vec!["_w93_iter_stride40".into()];
            m.native_fns = vec![Some(nf)];
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();

            let mut buf = [[0u8; 40]; 17];
            let mut want = 0i64;
            for (i, slot) in buf.iter_mut().enumerate() {
                let v = ((i * 13 + 7) & 0xFF) as u8;
                slot[0] = v;
                want += v as i64;
            }
            assert_eq!(jit.call_i64(sym_hash("_w93_iter_stride40"), buf.as_ptr() as i64, 17).unwrap(), want);
            assert_eq!(jit.call_i64(sym_hash("_w93_iter_stride40"), buf.as_ptr() as i64, 0).unwrap(), 0);
            assert_eq!(jit.call_i64(sym_hash("_w93_iter_stride40"), 0, 0).unwrap(), 0);
        }
    }

    #[test]
    fn wave93_fold_const_switches_all_arms_single_trampoline_preserves_const_def_live_jit() {
        // Exact `sched_a64::is_barrier` regression (`#2229`): Switch #2 where ALL arms target a single
        // trampoline block `bb_true` defining `v1 = Const(1); Jump(bb_ret)` feeding `bb_ret`'s Phi!
        // Clearing `bb_true` MUST NOT delete `v1`'s definition; `fold_const_switches` must materialize a fresh
        // `Const(1)` in `head_bb`, pass `f.verify()`, and execute returning `1` for all barrier tags on `MAP_JIT`!
        let mut f = SsaFn::new(0, "_w93_is_barrier_repro".into());
        let b_entry = f.new_block();
        let b_sw = f.new_block();
        let b_false = f.new_block();
        let b_true = f.new_block();
        let b_ret = f.new_block();
        let tag = f.new_val(Ty::I8);
        let c0 = f.new_val(Ty::I8);
        let c1 = f.new_val(Ty::I8);
        let phi_res = f.new_val(Ty::I8);
        f.params = vec![(AbiReg::Gpr(0), Ty::I8, tag)];
        f.blocks[b_entry.index()].insts = vec![Inst::Param { dst: tag, ty: Ty::I8, reg: AbiReg::Gpr(0) }];
        f.blocks[b_entry.index()].term = Terminator::BrICmpImm {
            ty: Ty::I8,
            op: ICmpOp::Eq,
            lhs: tag,
            imm: 0,
            then_bb: b_false,
            else_bb: b_sw,
        };
        f.blocks[b_sw.index()].term = Terminator::Switch {
            val: tag,
            ty: Ty::I8,
            default: b_true,
            cases: vec![(0x20, b_true), (0x33, b_true), (0x37, b_true), (0x38, b_true)],
        };
        f.blocks[b_false.index()].insts = vec![Inst::Const { dst: c0, ty: Ty::I8, val: 0 }];
        f.blocks[b_false.index()].term = Terminator::Jump(b_ret);
        f.blocks[b_true.index()].insts = vec![Inst::Const { dst: c1, ty: Ty::I8, val: 1 }];
        f.blocks[b_true.index()].term = Terminator::Jump(b_ret);
        f.blocks[b_ret.index()].phis = vec![Phi {
            dst: phi_res,
            ty: Ty::I8,
            args: vec![(b_false, c0), (b_true, c1)],
        }];
        f.blocks[b_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, phi_res)]);

        assert!(run(&mut f, 3));
        f.verify().expect("folded MergeAllInv Switch MUST keep valid SSA with defined Const(1)!");
        assert!(!f.blocks.iter().any(|b| matches!(b.term, Terminator::Switch { .. })));

        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::opcodes::*;
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;

            let nf = crate::emit_a64::compile_fn(&f).expect("compile is_barrier repro");
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 1, blocks: 8 }).unwrap();
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
            m.names = vec!["_w93_is_barrier_repro".into()];
            m.native_fns = vec![Some(nf)];
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();

            assert_eq!(jit.call_i64(sym_hash("_w93_is_barrier_repro"), 0, 0).unwrap() & 0xFF, 0);
            for t in [0x20i64, 0x33, 0x37, 0x38, 0x3d, 0x7f] {
                assert_eq!(
                    jit.call_i64(sym_hash("_w93_is_barrier_repro"), t, 0).unwrap() & 0xFF,
                    1,
                    "MergeAllInv const def lost for tag={t:#x}!"
                );
            }
        }
    }

    #[test]
    fn wave94_slice_iter_stride40_with_i64_ptr_bitcasts_collapses_live_jit() {
        // Exact `lift.rs` `Bitcast(I64 <-> Ptr)` IR for `slice::Iter::next` stride 40 (matching
        // `#1 resolve_type_vars_in_body` `+0x58..+0x6c`), where `mask_ptr_by_bit64` emits `TY_I64` `Neg`/`And` wrapped in
        // `Bitcast(I64 <-> Ptr)`, and `scaled_ptr` an addition of type `Ptr` (`Inst::address_step`: with an `I64` one, a
        // `wrapping_add`, the test for null has to stay)!
        let mut f = SsaFn::new(0, "_w94_slice_iter_stride40".into());
        let b_entry = f.new_block();
        let b_hdr = f.new_block();
        let b_body = f.new_block();
        let b_exit = f.new_block();

        let base = f.new_val(Ty::Ptr);
        let end = f.new_val(Ty::Ptr);
        let c0 = f.new_val(Ty::I64);
        let cur = f.new_val(Ty::Ptr);
        let acc = f.new_val(Ty::I64);
        let has = f.new_val(Ty::I8);
        let has64 = f.new_val(Ty::I64);
        let cur_i64 = f.new_val(Ty::I64);
        let c40 = f.new_val(Ty::I64);
        let next_p = f.new_val(Ty::Ptr);
        let neg = f.new_val(Ty::I64);
        let opt_i64 = f.new_val(Ty::I64);
        let opt_p = f.new_val(Ty::Ptr);
        let elem = f.new_val(Ty::I64);
        let acc_next = f.new_val(Ty::I64);

        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, base),
            (AbiReg::Gpr(1), Ty::Ptr, end),
        ];
        f.blocks[b_entry.index()].insts = vec![
            Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: end, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
        ];
        // Guard `base != null` (like `NonNull<T>` / slice ptr in Rust).
        f.blocks[b_entry.index()].term = Terminator::BrICmpImm {
            ty: Ty::Ptr,
            op: ICmpOp::Ne,
            lhs: base,
            imm: 0,
            then_bb: b_hdr,
            else_bb: b_exit,
        };
        f.blocks[b_hdr.index()].phis = vec![
            Phi { dst: cur, ty: Ty::Ptr, args: vec![(b_entry, base), (b_body, next_p)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b_entry, c0), (b_body, acc_next)] },
        ];
        f.blocks[b_hdr.index()].insts = vec![
            Inst::ICmp { dst: has, ty: Ty::Ptr, op: ICmpOp::Ne, lhs: cur, rhs: end },
            Inst::ZExt { dst: has64, dst_ty: Ty::I64, src_ty: Ty::I8, src: has },
            Inst::Bitcast { dst: cur_i64, dst_ty: Ty::I64, src: cur },
            Inst::Const { dst: c40, ty: Ty::I64, val: 40 },
            Inst::MAdd { dst: next_p, ty: Ty::Ptr, lhs: has64, rhs: c40, acc: cur, is_sub: false },
            Inst::IntUn { dst: neg, ty: Ty::I64, op: IntUnOp::Neg, src: has64 },
            Inst::IntBin { dst: opt_i64, ty: Ty::I64, op: IntBinOp::And, lhs: cur_i64, rhs: neg },
            Inst::Bitcast { dst: opt_p, dst_ty: Ty::Ptr, src: opt_i64 },
        ];
        f.blocks[b_hdr.index()].term = Terminator::BrICmpImm {
            ty: Ty::Ptr,
            op: ICmpOp::Ne,
            lhs: opt_p,
            imm: 0,
            then_bb: b_body,
            else_bb: b_exit,
        };
        f.blocks[b_body.index()].insts = vec![
            Inst::Load { dst: elem, ty: Ty::I64, ptr: opt_p, off: 0 },
            Inst::IntBin { dst: acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: elem },
        ];
        f.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
        let res_phi = f.new_val(Ty::I64);
        f.blocks[b_exit.index()].phis = vec![Phi {
            dst: res_phi,
            ty: Ty::I64,
            args: vec![(b_entry, c0), (b_hdr, acc)],
        }];
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res_phi)]);

        f.verify().expect("initial SSA valid");
        run(&mut f, 3);
        let mut lcfg = crate::OptConfig::for_mode(3);
        lcfg.vectorize = false;
        crate::loop_opt::run(&mut f, &lcfg);
        run(&mut f, 3);
        f.verify().expect("post-opt SSA valid");

        // ALL branchless `MAdd`, `Neg`, and `And` must be completely eliminated!
        for b in &f.blocks {
            for inst in &b.insts {
                assert!(
                    !matches!(
                        inst,
                        Inst::MAdd { .. }
                            | Inst::IntUn { op: IntUnOp::Neg, .. }
                            | Inst::IntBin { op: IntBinOp::And, .. }
                    ),
                    "stride-40 Bitcast(I64<->Ptr) loop must eliminate MAdd/Neg/And, found {:?} in {:?}",
                    inst,
                    f.blocks
                );
            }
        }
        assert!(
            f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(
                i,
                Inst::IntBinImm { ty: Ty::Ptr, op: IntBinOp::Add, imm: 40, .. }
            ))),
            "collapsed loop must step pointer with `IntBinImm(Ptr, Add, 40)`: {:?}",
            f.blocks
        );

        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::opcodes::*;
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;

            let nf = crate::emit_a64::compile_fn(&f).expect("compile stride-40 loop");
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 1, blocks: 8 }).unwrap();
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I64, 0, 0, 0, 0);
            fb.finish();
            m.names = vec!["_w94_slice_iter_stride40".into()];
            m.native_fns = vec![Some(nf)];
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();

            let items: [[u64; 5]; 7] = [
                [10, 1, 2, 3, 4],
                [20, 5, 6, 7, 8],
                [30, 9, 10, 11, 12],
                [40, 13, 14, 15, 16],
                [50, 17, 18, 19, 20],
                [60, 21, 22, 23, 24],
                [70, 25, 26, 27, 28],
            ];
            let base_p = items.as_ptr() as i64;
            for n in [0usize, 1, 2, 5, 7] {
                let end_p = base_p + (n * 40) as i64;
                let expected: i64 = (1..=n as i64).map(|k| k * 10).sum();
                let got = jit.call_i64(sym_hash("_w94_slice_iter_stride40"), base_p, end_p).unwrap();
                assert_eq!(got, expected, "live JIT stride-40 mismatch for n={n}");
            }
            assert_eq!(jit.call_i64(sym_hash("_w94_slice_iter_stride40"), 0, 0).unwrap(), 0);
        }
    }

    #[test]
    fn wave95_span_decode_identity_switch_and_bool_select_collapse_live_jit() {
        // 1. `#2246` §B.1 `SpanData::decode` pattern:
        //    `t = x & 3` -> 4-arm branch chain (`0=>0, 1=>1, 2=>2, 3=>3, else Unreachable`) ->
        //    `cmp = (res == 2)` -> `sel = Select(I8, cmp, 1, cmp)` -> return `sel`!
        //    Must collapse ALL 4 arms + trap + Select straight to `(x & 3) == 2` (0 Switch, 0 Select, 1 block)!
        let mut f = SsaFn::new(0, "_w95_span_decode_tag_eq2".into());
        let b0 = f.new_block();
        let b_c1 = f.new_block();
        let b_c2 = f.new_block();
        let b_c3 = f.new_block();
        let b_a0 = f.new_block();
        let b_a1 = f.new_block();
        let b_a2 = f.new_block();
        let b_a3 = f.new_block();
        let b_trap = f.new_block();
        let b_merge = f.new_block();

        let x = f.new_val(Ty::I32);
        let t = f.new_val(Ty::I32);
        let k0 = f.new_val(Ty::I8);
        let k1 = f.new_val(Ty::I8);
        let k2 = f.new_val(Ty::I8);
        let k3 = f.new_val(Ty::I8);
        let tag_phi = f.new_val(Ty::I8);
        let eq2 = f.new_val(Ty::I8);
        let c1_8 = f.new_val(Ty::I8);
        let sel = f.new_val(Ty::I8);
        let res64 = f.new_val(Ty::I64);

        f.params = vec![(AbiReg::Gpr(0), Ty::I32, x)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I32, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: t, ty: Ty::I32, op: IntBinOp::And, lhs: x, imm: 3 },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I32, op: ICmpOp::Eq, lhs: t, imm: 0, then_bb: b_a0, else_bb: b_c1 };
        f.blocks[b_c1.index()].term = Terminator::BrICmpImm { ty: Ty::I32, op: ICmpOp::Eq, lhs: t, imm: 1, then_bb: b_a1, else_bb: b_c2 };
        f.blocks[b_c2.index()].term = Terminator::BrICmpImm { ty: Ty::I32, op: ICmpOp::Eq, lhs: t, imm: 2, then_bb: b_a2, else_bb: b_c3 };
        f.blocks[b_c3.index()].term = Terminator::BrICmpImm { ty: Ty::I32, op: ICmpOp::Eq, lhs: t, imm: 3, then_bb: b_a3, else_bb: b_trap };
        f.blocks[b_a0.index()].insts = vec![Inst::Const { dst: k0, ty: Ty::I8, val: 0 }];
        f.blocks[b_a0.index()].term = Terminator::Jump(b_merge);
        f.blocks[b_a1.index()].insts = vec![Inst::Const { dst: k1, ty: Ty::I8, val: 1 }];
        f.blocks[b_a1.index()].term = Terminator::Jump(b_merge);
        f.blocks[b_a2.index()].insts = vec![Inst::Const { dst: k2, ty: Ty::I8, val: 2 }];
        f.blocks[b_a2.index()].term = Terminator::Jump(b_merge);
        f.blocks[b_a3.index()].insts = vec![Inst::Const { dst: k3, ty: Ty::I8, val: 3 }];
        f.blocks[b_a3.index()].term = Terminator::Jump(b_merge);
        f.blocks[b_trap.index()].term = Terminator::Unreachable;
        f.blocks[b_merge.index()].phis = vec![Phi {
            dst: tag_phi,
            ty: Ty::I8,
            args: vec![(b_a0, k0), (b_a1, k1), (b_a2, k2), (b_a3, k3)],
        }];
        f.blocks[b_merge.index()].insts = vec![
            Inst::ICmpImm { dst: eq2, ty: Ty::I8, op: ICmpOp::Eq, lhs: tag_phi, imm: 2 },
            Inst::Const { dst: c1_8, ty: Ty::I8, val: 1 },
            Inst::Select { dst: sel, ty: Ty::I8, cond: eq2, tval: c1_8, fval: eq2 },
            Inst::ZExt { dst: res64, dst_ty: Ty::I64, src_ty: Ty::I8, src: sel },
        ];
        f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res64)]);

        assert!(run(&mut f, 3));
        f.verify().expect("valid SSA after SpanData::decode identity switch + bool Select collapse");
        assert!(
            !f.blocks.iter().any(|b| matches!(b.term, Terminator::Switch { .. })),
            "4-arm identity switch must collapse completely: {:?}",
            f.blocks
        );
        assert!(
            !f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::Select { .. }))),
            "Select(I8, eq2, 1, eq2) must collapse to eq2: {:?}",
            f.blocks
        );
        let live_blks = f.blocks.iter().filter(|b| !matches!(b.term, Terminator::Unreachable)).count();
        assert_eq!(live_blks, 1, "entire 10-block enum-tag chain must collapse to 1 single block: {:?}", f.blocks);

        // 2. `#2246` §A.3 double-negated `Select(I64, ICmpImm(Eq, x, 0), 0, 1)` -> `ZExt(ICmpImm(Ne, x, 0))` (0 Select)!
        let mut f2 = SsaFn::new(1, "_w95_double_neg_select_i64".into());
        let b2 = f2.new_block();
        let x2 = f2.new_val(Ty::I64);
        let is_z = f2.new_val(Ty::I8);
        let z0 = f2.new_val(Ty::I64);
        let z1 = f2.new_val(Ty::I64);
        let out2 = f2.new_val(Ty::I64);
        f2.params = vec![(AbiReg::Gpr(0), Ty::I64, x2)];
        f2.blocks[b2.index()].insts = vec![
            Inst::Param { dst: x2, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::ICmpImm { dst: is_z, ty: Ty::I64, op: ICmpOp::Eq, lhs: x2, imm: 0 },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: z1, ty: Ty::I64, val: 1 },
            Inst::Select { dst: out2, ty: Ty::I64, cond: is_z, tval: z0, fval: z1 },
        ];
        f2.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out2)]);
        assert!(run(&mut f2, 3));
        f2.verify().expect("valid SSA after double-neg Select fold");
        assert!(
            !f2.blocks[b2.index()].insts.iter().any(|i| matches!(i, Inst::Select { .. })),
            "Select(I64, x == 0, 0, 1) must fold to ZExt(x != 0): {:?}",
            f2.blocks[b2.index()].insts
        );

        // 3. Regression for `#2253`: 2-arm chain where every case target equals `default_bb` must NOT panic
        //    on eager `default_bb.unwrap_or(cases[0].1)` after `cases.retain(|&(_, b)| b != d)` empties `cases`!
        {
            let mut f3 = SsaFn::new(2, "_w95_all_arms_same_default".into());
            let b0 = f3.new_block();
            let b1 = f3.new_block();
            let b_def = f3.new_block();
            let b_pad = f3.new_block();
            let x = f3.new_val(Ty::I32);
            let k7 = f3.new_val(Ty::I64);
            f3.params = vec![(AbiReg::Gpr(0), Ty::I32, x)];
            f3.blocks[b0.index()].insts = vec![Inst::Param { dst: x, ty: Ty::I32, reg: AbiReg::Gpr(0) }];
            f3.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I32, op: ICmpOp::Eq, lhs: x, imm: 0, then_bb: b_def, else_bb: b1 };
            f3.blocks[b1.index()].term = Terminator::BrICmpImm { ty: Ty::I32, op: ICmpOp::Eq, lhs: x, imm: 1, then_bb: b_def, else_bb: b_def };
            f3.blocks[b_def.index()].insts = vec![Inst::Const { dst: k7, ty: Ty::I64, val: 7 }];
            f3.blocks[b_def.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, k7)]);
            f3.blocks[b_pad.index()].term = Terminator::Unreachable;
            run(&mut f3, 2);
            f3.verify().expect("valid SSA for all-arms-equal-default chain");
        }

        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::opcodes::*;
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;

            let nf1 = crate::emit_a64::compile_fn(&f).expect("compile SpanData tag eq2");
            let nf2 = crate::emit_a64::compile_fn(&f2).expect("compile double-neg select");
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 2, blocks: 8 }).unwrap();
            for _ in 0..2 {
                let fid = m.declare_func();
                let mut fb = FuncBuilder::new(&mut m, fid, 0);
                fb.op(OP_RET, TY_I64, 0, 0, 0, 0);
                fb.finish();
            }
            m.names = vec!["_w95_span_decode_tag_eq2".into(), "_w95_double_neg_select_i64".into()];
            m.native_fns = vec![Some(nf1), Some(nf2)];
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();

            for x_in in 0..16i64 {
                assert_eq!(
                    jit.call_i64(sym_hash("_w95_span_decode_tag_eq2"), x_in, 0).unwrap(),
                    i64::from((x_in & 3) == 2),
                    "SpanData tag mismatch for x={x_in}"
                );
            }
            assert_eq!(jit.call_i64(sym_hash("_w95_double_neg_select_i64"), 0, 0).unwrap(), 0);
            for nz in [1i64, 7, -1, i64::MIN] {
                assert_eq!(jit.call_i64(sym_hash("_w95_double_neg_select_i64"), nz, 0).unwrap(), 1);
            }
        }
    }

    #[test]
    fn wave96_gvn_add1_of_proves_subrange_ule_and_rejects_ule_guard() {
        let build = |guard_op: ICmpOp| -> SsaFn {
            let mut f = SsaFn::new(0, "_w96_add1_ule".into());
            let b0 = f.new_block();
            let b_in = f.new_block();
            let b_ok = f.new_block();
            let b_trap = f.new_block();
            let b_out = f.new_block();

            let x = f.new_val(Ty::I64);
            let len = f.new_val(Ty::I64);
            let x1 = f.new_val(Ty::I64);
            let c0 = f.new_val(Ty::I64);

            f.params = vec![(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, len)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            ];
            f.blocks[b0.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: guard_op, lhs: x, rhs: len, then_bb: b_in, else_bb: b_out };
            f.blocks[b_in.index()].insts =
                vec![Inst::IntBinImm { dst: x1, ty: Ty::I64, op: IntBinOp::Add, lhs: x, imm: 1 }];
            f.blocks[b_in.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::UGt, lhs: x1, rhs: len, then_bb: b_trap, else_bb: b_ok };
            f.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, x1)]);
            f.blocks[b_trap.index()].term = Terminator::Trap;
            f.blocks[b_out.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c0)]);
            f
        };

        // Positive: `x <u len` guarantees `(x + 1) <=u len` without wrapping -> trap eliminated!
        let mut f_pos = build(ICmpOp::ULt);
        run(&mut f_pos, 2);
        f_pos.verify().expect("valid SSA");
        assert!(
            !f_pos.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "x <u len must eliminate (x + 1) >u len trap!"
        );

        // Negative: `x <=u len` does NOT prove `(x + 1) <=u len` -> trap MUST remain!
        let mut f_neg = build(ICmpOp::ULe);
        run(&mut f_neg, 2);
        f_neg.verify().expect("valid SSA");
        assert!(
            f_neg.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "x <=u len must NOT eliminate (x + 1) >u len trap!"
        );
    }

    /// `n = 3; while n != 0 { .. }`, where the jump into the loop could go straight to the body. Not if a phi of the
    /// header reads what the header itself defines (its own result, or another phi) when the body jumps back: the first
    /// round would not have it. A value the body defines is fine.
    #[test]
    fn a_loop_entry_goes_past_the_header_only_if_the_next_round_needs_nothing_of_it() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Next {
            OwnResult,
            OtherPhi,
            BodyValue,
        }
        for next in [Next::OwnResult, Next::OtherPhi, Next::BodyValue] {
            let mut f = SsaFn::new(0, "count_down".into());
            let [entry, header, body, exit] = std::array::from_fn(|_| f.new_block());
            let p = f.new_val(Ty::Ptr);
            let [three, n, less, loaded, other, r] = std::array::from_fn(|_| f.new_val(Ty::I64));
            f.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
            f.blocks[entry.index()].insts = vec![
                Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: three, ty: Ty::I64, val: 3 },
            ];
            f.blocks[entry.index()].term = Terminator::Jump(header);
            let back = if next == Next::OwnResult { less } else { loaded };
            let h = &mut f.blocks[header.index()];
            h.phis = vec![Phi { dst: n, ty: Ty::I64, args: vec![(entry, three), (body, back)] }];
            match next {
                Next::OwnResult => {
                    h.insts = vec![Inst::IntBinImm { dst: less, ty: Ty::I64, op: IntBinOp::Sub, lhs: n, imm: 1 }];
                }
                Next::OtherPhi => {
                    h.phis.push(Phi { dst: other, ty: Ty::I64, args: vec![(entry, three), (body, n)] });
                }
                Next::BodyValue => {}
            }
            h.term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Ne,
                lhs: n,
                imm: 0,
                then_bb: body,
                else_bb: exit,
            };
            f.blocks[body.index()].insts = vec![Inst::Load { dst: loaded, ty: Ty::I64, ptr: p, off: 0 }];
            f.blocks[body.index()].term = Terminator::Jump(header);
            f.blocks[exit.index()].insts = vec![Inst::Const { dst: r, ty: Ty::I64, val: 7 }];
            f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
            f.verify().unwrap_or_else(|e| panic!("{next:?} before: {e}"));
            let threaded = thread_const_phi_jumps(&mut f);
            f.verify().unwrap_or_else(|e| panic!("{next:?} after: {e}"));
            assert_eq!(threaded, next == Next::BodyValue, "{next:?}");
            let to = if threaded { body } else { header };
            assert_eq!(f.blocks[entry.index()].term, Terminator::Jump(to), "{next:?}");
        }
    }

    #[test]
    fn a_wide_value_xor_itself_is_a_wide_zero() {
        let mut f = SsaFn::new(0, "wide_zero".into());
        let entry = f.new_block();
        let p = f.new_val(Ty::Ptr);
        let x = f.new_val(Ty::I128);
        let z = f.new_val(Ty::I128);
        f.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
        f.blocks[entry.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: x, ty: Ty::I128, ptr: p, off: 0 },
            Inst::IntBin { dst: z, ty: Ty::I128, op: IntBinOp::Xor, lhs: x, rhs: x },
            Inst::Store { ty: Ty::I128, ptr: p, off: 16, val: z },
        ];
        f.blocks[entry.index()].term = Terminator::Ret(vec![]);
        f.verify().expect("valid before");
        run(&mut f, 2);
        f.verify().expect("valid SSA");
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::Const128 { lo: 0, hi: 0, .. })), "{:?}", f.blocks[0]);
    }
}
