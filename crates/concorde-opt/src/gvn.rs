//! Dominator-tree GVN/CSE, aggressive InstCombine, Granlund-Montgomery constant div/mod,
//! branchless diamond if-conversion (`Select`), and Dead Code Elimination (DCE).

use crate::attrs::FnAttrs;
use crate::check;
use crate::ir::{
    AbiReg, BlockId, CallTarget, DomTree, FCmpOp, FltBinOp, FltUnOp, GlobalKind, ICmpOp, Inst, IntBinOp, IntUnOp,
    SlotId, SsaFn, Terminator, Ty, Val, VecBinOp, VecElem, VecUnOp,
};
use crate::sccp::{apply_val_replacements, fold_fcmp, fold_flt_bin, fold_flt_un, fold_icmp, fold_int_bin, fold_int_un};
use concorde_cpu::{FxMap, FxSet};

const MAX_GVN_INSTS: usize = 131_072;
const MAX_GVN_SCRATCH_CAP: usize = 16_384;

#[derive(Clone, Copy)]
enum DceDefLoc {
    None,
    Phi(u32, u32),
    Inst(u32, u32),
}

#[derive(Default)]
struct GvnScratch {
    ic_use_cnt: Vec<u32>,
    ic_pre_const_one: Vec<bool>,
    ic_mask_defs: Vec<MaskDef>,
    ic_defs: Vec<DefInfo>,
    ic_repl: Vec<Val>,
    gvn_repl: Vec<Val>,
    gvn_table: FxMap<ExprKey, Val>,
    gvn_undo: Vec<(ExprKey, Option<Val>)>,
    gvn_pure_calls: FxMap<PureCallKey, Vec<Val>>,
    gvn_undo_calls: Vec<(PureCallKey, Option<Vec<Val>>)>,
    kb_defs: Vec<DefInfo>,
    kb_is_lpad: Vec<bool>,
    kb_kz: Vec<u64>,
    kb_ko: Vec<u64>,
    dce_def_loc: Vec<DceDefLoc>,
    dce_live_val: Vec<bool>,
    dce_wl: Vec<Val>,
    fct_const_val: Vec<Option<(Ty, u64)>>,
}

#[inline]
fn trim_vec<T>(v: &mut Vec<T>) {
    v.clear();
    if v.capacity() > MAX_GVN_SCRATCH_CAP {
        v.shrink_to(0);
    }
}

thread_local! {
    static GVN_SCRATCH: std::cell::RefCell<GvnScratch> = std::cell::RefCell::new(GvnScratch::default());
}

#[inline]
fn with_gvn_scratch<R>(f: impl FnOnce(&mut GvnScratch) -> R) -> R {
    GVN_SCRATCH.with(|cell| {
        if let Ok(mut s) = cell.try_borrow_mut() {
            f(&mut s)
        } else {
            let mut local = GvnScratch::default();
            f(&mut local)
        }
    })
}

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
    VecConst(u64, u64),
    VecBin(VecElem, VecBinOp, Val, Val),
    VecUn(VecElem, VecUnOp, Val),
    VecBsl(Val, Val, Val),
    VecTbl(Val, Val),
    VecExtract(VecElem, Ty, Val, u8),
    VecExt(Val, Val, u8),
    /// Dominator-scoped load from immutable memory (`GlobalKind::Rodata` or Rust freeze `&T` `PARAM_READONLY`).
    RoLoad(crate::mem_opt::MemBase, i64, Ty),
    /// Dominator-scoped indexed load from immutable memory (`Rodata` or `PARAM_READONLY`).
    RoLoadIdx(crate::mem_opt::MemBase, i64, Val, u8, Ty),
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
fn is_commutative_vec(op: VecBinOp) -> bool {
    matches!(
        op,
        VecBinOp::Add
            | VecBinOp::Mul
            | VecBinOp::And
            | VecBinOp::Or
            | VecBinOp::Xor
            | VecBinOp::MinS
            | VecBinOp::MaxS
            | VecBinOp::MinU
            | VecBinOp::MaxU
            | VecBinOp::CmEq
            | VecBinOp::AbsDiffU
            | VecBinOp::AbsDiffS
            | VecBinOp::AddSatS
            | VecBinOp::AddSatU
            | VecBinOp::AvgU
    )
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
        Inst::VecConst { lo, hi, .. } => ExprKey::VecConst(lo, hi),
        Inst::VecBin { elem, op, lhs, rhs, .. } => {
            let (a, b) = if is_commutative_vec(op) && rhs < lhs { (rhs, lhs) } else { (lhs, rhs) };
            ExprKey::VecBin(elem, op, a, b)
        }
        Inst::VecUn { elem, op, src, .. } => ExprKey::VecUn(elem, op, src),
        Inst::VecBsl { mask, tval, fval, .. } => ExprKey::VecBsl(mask, tval, fval),
        Inst::VecTbl { table, idx, .. } => ExprKey::VecTbl(table, idx),
        Inst::VecExtract { dst_ty, elem, vec, lane, .. } => ExprKey::VecExtract(elem, dst_ty, vec, lane),
        Inst::VecExt { lo, hi, amt, .. } => ExprKey::VecExt(lo, hi, amt),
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
    let mut cfg_cache = None;
    run_with_attrs_cached(f, opt_mode, attrs, &mut cfg_cache)
}

pub(crate) fn run_with_attrs_cached(
    f: &mut SsaFn,
    opt_mode: u8,
    attrs: Option<&[FnAttrs]>,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> bool {
    crate::check::pass(f, "gvn", |f| run_with_attrs_pass(f, opt_mode, attrs, cfg_cache))
}

fn run_with_attrs_pass(
    f: &mut SsaFn,
    opt_mode: u8,
    attrs: Option<&[FnAttrs]>,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> bool {
    if f.blocks.is_empty() {
        *cfg_cache = None;
        return false;
    }
    // Wave 124 (`#3036` §1): Stamp `FnAttrs::RET_NONNULL` direct-call return values into `f.nonnull` so
    // `ranges`, `compute_block_nonzero`, `instcombine`, and `sccp` all eliminate redundant `ptr == 0` checks!
    if let Some(a) = attrs {
        for b in &f.blocks {
            for inst in &b.insts {
                if let Inst::Call(ci) = inst
                    && let CallTarget::Direct(cid) = ci.target
                    && a.get(cid as usize).is_some_and(|ca| ca.returns_nonnull())
                {
                    for &(reg, rty, rv) in &ci.rets {
                        if reg == AbiReg::Gpr(0) && matches!(rty, Ty::Ptr | Ty::I64) {
                            f.nonnull.insert(rv);
                        }
                    }
                }
            }
        }
    }
    if f.inst_count() > MAX_GVN_INSTS {
        // Always run linear O(N) instcombine + DCE even on huge functions so SROA bit-reassembly and dead ops vanish!
        let (dom, preds) = cfg_cache
            .take()
            .filter(|(d, _)| d.idom.len() == f.blocks.len())
            .unwrap_or_else(|| DomTree::compute_with_preds(f));
        let (mut ch, cfg_ic) = instcombine(f, opt_mode, &dom, &preds);
        ch |= dce(f);
        if !cfg_ic {
            *cfg_cache = Some((dom, preds));
        }
        return ch;
    }
    let mut changed = false;
    let (mut dom, mut preds) = cfg_cache
        .take()
        .filter(|(d, _)| d.idom.len() == f.blocks.len())
        .unwrap_or_else(|| DomTree::compute_with_preds(f));
    let mut dom_valid = true;
    if opt_mode >= 2 {
        changed |= check::pass(f, "gvn.cond", crate::cond::values);
        if f.blocks.len() > 1 && check::pass(f, "gvn.cond_branches", |f| crate::cond::branches(f, &mut preds)) {
            changed = true;
            crate::sccp::simplify_cfg(f);
            (dom, preds) = DomTree::compute_with_preds(f);
        }
        // Run range/branch-fact BCE BEFORE `instcombine` lowers `URem(x, K)` into Granlund-Montgomery magic-mul!
        // Wave 126: Skip `gvn.ranges` on 1-block functions that have zero comparisons/overflows/selects/div-rems.
        let need_ranges = f.blocks.len() > 1
            || f.blocks[0].insts.iter().any(|i| {
                matches!(
                    i,
                    Inst::ICmp { .. }
                        | Inst::ICmpImm { .. }
                        | Inst::IntOvf { .. }
                        | Inst::Select { .. }
                        | Inst::IntBin { op: IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem, .. }
                        | Inst::IntBinImm { op: IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem, .. }
                )
            });
        if need_ranges {
            let decided = check::pass(f, "gvn.ranges", |f| crate::ranges::run(f, &dom, &preds));
            changed |= decided != Default::default();
            if decided.branches > 0 {
                crate::sccp::simplify_cfg(f);
                (dom, preds) = DomTree::compute_with_preds(f);
            }
        }
        // Wave 102 (`#2402`/`#2404`): Fuse split-word Phi re-packing (`Or(Phi(lo), Shl(Phi(hi), 32))` where an
        // incoming edge splits an existing `I64` like `Span::with_parent -> x0`) into ONE `I64` Phi BEFORE
        // `instcombine` + `dom_gvn` + `dce`!
        if f.blocks.len() > 1 && fold_split_word_phi_repack(f, &dom) {
            changed = true;
        }
        if f.blocks.len() > 1 && fold_select_on_const_phi(f, &dom) {
            changed = true;
        }
        if f.blocks.len() > 2 && split_packed_i64_phi(f, &dom) {
            changed = true;
        }
    }
    let (ic1, cfg1) = instcombine(f, opt_mode, &dom, &preds);
    changed |= ic1;
    if cfg1 {
        (dom, preds) = DomTree::compute_with_preds(f);
    }
    if opt_mode >= 2 && f.blocks.len() > 1 {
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
    if opt_mode >= 2 && f.blocks.len() >= 3 && f.blocks.len() <= 512 {
        if gvn_pre(f, &dom, &preds) {
            changed = true;
        }
    }
    if opt_mode >= 2 {
        let (kb_ch, kb_cfg) = prune_dom_known_bits(f, &dom, &preds);
        changed |= kb_ch;
        if kb_cfg {
            crate::sccp::simplify_cfg(f);
            (dom, preds) = DomTree::compute_with_preds(f);
        }
    }
    if opt_mode >= 2
        && (gvn_changed || ic1)
        && (3..=512).contains(&f.blocks.len())
        && f.blocks.iter().any(|b| {
            matches!(
                b.term,
                Terminator::BrICmp { .. } | Terminator::BrICmpImm { .. } | Terminator::BrIf { .. }
            )
        })
    {
        let decided = check::pass(f, "gvn.ranges_post", |f| crate::ranges::run(f, &dom, &preds));
        changed |= decided != Default::default();
        if decided.branches > 0 {
            crate::sccp::simplify_cfg(f);
            (dom, preds) = DomTree::compute_with_preds(f);
        }
    }
    if opt_mode >= 2 && f.blocks.len() > 1 {
        let mut cfg_dirty = false;
        if fold_switch_chains_with_cfg(f, &dom.rpo, &preds) {
            changed = true;
            cfg_dirty = true;
        }
        if fold_const_switches_with_cfg(f, (!cfg_dirty).then_some(dom.rpo.as_slice()), (!cfg_dirty).then_some(preds.as_slice())) {
            crate::sccp::simplify_cfg(f);
            (dom, preds) = DomTree::compute_with_preds(f);
            let (_ic_sw, cfg_sw) = instcombine(f, opt_mode, &dom, &preds);
            changed = true;
            if cfg_sw {
                crate::sccp::simplify_cfg(f);
                (dom, preds) = DomTree::compute_with_preds(f);
            }
            cfg_dirty = false;
        }
        let mut threaded_pre = false;
        for _ in 0..6 {
            let mut loop_ch = false;
            if thread_const_phi_jumps(f) {
                crate::sccp::simplify_cfg(f);
                loop_ch = true;
                threaded_pre = true;
                cfg_dirty = true;
            }
            if fold_const_terminators_with_rpo(f, (!cfg_dirty).then_some(dom.rpo.as_slice())) {
                loop_ch = true;
                threaded_pre = true;
                cfg_dirty = true;
            }
            if !loop_ch {
                break;
            }
            changed = true;
        }
        if threaded_pre {
            (dom, preds) = DomTree::compute_with_preds(f);
            let (ic_t, cfg_t) = instcombine(f, opt_mode, &dom, &preds);
            changed |= ic_t;
            let mut need_recompute = false;
            if cfg_t {
                crate::sccp::simplify_cfg(f);
                changed = true;
                need_recompute = true;
            }
            if fold_const_terminators_with_rpo(f, (!need_recompute).then_some(dom.rpo.as_slice())) {
                changed = true;
                need_recompute = true;
            }
            if need_recompute {
                (dom, preds) = DomTree::compute_with_preds(f);
            }
            cfg_dirty = false;
        }
        if cfg_dirty {
            (dom, preds) = DomTree::compute_with_preds(f);
            cfg_dirty = false;
        }
        let mut post_pre_changed = false;
        if fold_range_check_branches(f, &preds) {
            crate::sccp::simplify_cfg(f);
            (dom, preds) = DomTree::compute_with_preds(f);
            changed = true;
            post_pre_changed = true;
            cfg_dirty = false;
        }
        if fold_eq_chains_to_xor_or_with_rpo(f, &preds, Some(&dom.rpo)) {
            crate::sccp::simplify_cfg(f);
            (dom, preds) = DomTree::compute_with_preds(f);
            changed = true;
            post_pre_changed = true;
            cfg_dirty = false;
        }
        if vectorize_eq_xor_or_to_v128_with_rpo(f, Some(&dom.rpo)) {
            changed = true;
            post_pre_changed = true;
        }
        let ic_changed = if_convert_diamonds_with_preds(f, Some(&preds));
        if ic_changed {
            changed = true;
            post_pre_changed = true;
            (dom, preds) = DomTree::compute_with_preds(f);
            let (ic3, cfg3) = instcombine(f, opt_mode, &dom, &preds);
            changed |= ic3;
            if cfg3 {
                (dom, preds) = DomTree::compute_with_preds(f);
            }
            cfg_dirty = false;
        }
        let mut sbi_changed = false;
        if gvn_changed || ic_changed || threaded_pre {
            if cfg_dirty {
                (dom, preds) = DomTree::compute_with_preds(f);
                cfg_dirty = false;
            }
            if simplify_branch_implied(f, &dom, &preds) {
                changed = true;
                post_pre_changed = true;
                sbi_changed = true;
                let (ic4, cfg4) = instcombine(f, opt_mode, &dom, &preds);
                changed |= ic4;
                if cfg4 {
                    dom_valid = false;
                }
            }
        }
        if cfg_dirty {
            dom_valid = false;
        }
        if reassociate_late_operand(f) {
            changed = true;
            post_pre_changed = true;
        }
        if post_pre_changed && fold_const_terminators_with_rpo(f, dom_valid.then_some(dom.rpo.as_slice())) {
            changed = true;
            dom_valid = false;
        }
        if sbi_changed || ic_changed {
            let mut threaded_any = false;
            for _ in 0..3 {
                let mut loop_ch = false;
                if thread_const_phi_jumps(f) {
                    crate::sccp::simplify_cfg(f);
                    loop_ch = true;
                    threaded_any = true;
                    dom_valid = false;
                }
                if fold_const_terminators_with_rpo(f, dom_valid.then_some(dom.rpo.as_slice())) {
                    loop_ch = true;
                    dom_valid = false;
                }
                if !loop_ch {
                    break;
                }
                changed = true;
            }
            if threaded_any {
                (dom, preds) = DomTree::compute_with_preds(f);
                dom_valid = true;
                let (ic5, cfg5) = instcombine(f, opt_mode, &dom, &preds);
                changed |= ic5;
                if cfg5 {
                    crate::sccp::simplify_cfg(f);
                    changed = true;
                    dom_valid = false;
                }
                if fold_const_terminators_with_rpo(f, dom_valid.then_some(dom.rpo.as_slice())) {
                    changed = true;
                    dom_valid = false;
                }
            }
        }
        if merge_identical_cold_tails(f) {
            changed = true;
            dom_valid = false;
        }
    } else if opt_mode >= 2 {
        if vectorize_eq_xor_or_to_v128_with_rpo(f, dom_valid.then_some(dom.rpo.as_slice())) {
            changed = true;
        }
        if reassociate_late_operand(f) {
            changed = true;
        }
        if fold_const_terminators_with_rpo(f, dom_valid.then_some(dom.rpo.as_slice())) {
            changed = true;
            dom_valid = false;
        }
    } else if fold_const_terminators_with_rpo(f, dom_valid.then_some(dom.rpo.as_slice())) {
        changed = true;
        dom_valid = false;
    }
    changed |= dce(f);
    if opt_mode >= 2 && f.blocks.len() > 1 && sink_cold_only_pure_defs(f) {
        changed = true;
    }
    if dom_valid {
        *cfg_cache = Some((dom, preds));
    }
    changed
}

/// Wave 99 (`#2327` §2.1): Fast `O(N)` fixed-point terminator constant folder + CFG cleanup.
/// Kills every constant branch (`mov w14, #1; cbz w14`, `BrICmpImm(Const, k)`, `BrICmp(Const, Const)`,
/// `BrICmp(x, x)`, `Switch(Const)`, or `then_bb == else_bb`) exposed by `instcombine`, `dom_gvn`,
/// `simplify_branch_implied`, `thread_const_phi_jumps`, `mem_opt`, or `classes::finish`, pruning dead
/// subtrees and collapsing newly single-pred Phis via `sccp::simplify_cfg`.
pub(crate) fn fold_const_terminators(f: &mut SsaFn) -> bool {
    fold_const_terminators_with_rpo(f, None)
}

fn fold_const_terminators_with_rpo(f: &mut SsaFn, rpo_hint: Option<&[BlockId]>) -> bool {
    if f.blocks.is_empty()
        || !f.blocks.iter().any(|b| {
            matches!(
                b.term,
                Terminator::BrIf { .. }
                    | Terminator::BrICmp { .. }
                    | Terminator::BrICmpImm { .. }
                    | Terminator::Switch { .. }
            )
        })
    {
        return false;
    }
    crate::check::pass(f, "gvn.fold_const_terms", |f| {
        fold_const_terminators_pass(f, rpo_hint)
    })
}

fn fold_const_terminators_pass(f: &mut SsaFn, rpo_hint: Option<&[BlockId]>) -> bool {
    with_gvn_scratch(|scratch| {
        let mut any_changed = false;
        for iter in 0..4 {
            let nb = f.blocks.len();
            if nb == 0 {
                break;
            }
            if iter > 0 {
                let has_branch = f.blocks.iter().any(|b| {
                    matches!(
                        b.term,
                        Terminator::BrIf { .. }
                            | Terminator::BrICmp { .. }
                            | Terminator::BrICmpImm { .. }
                            | Terminator::Switch { .. }
                    )
                });
                if !has_branch {
                    break;
                }
            }
            let owned_rpo;
            let rpo: &[BlockId] = if iter == 0
                && let Some(h) = rpo_hint
            {
                h
            } else {
                owned_rpo = f.rpo();
                &owned_rpo
            };
            let nv = f.val_ty.len();
            scratch.fct_const_val.clear();
            scratch.fct_const_val.resize(nv, None);
            let const_val = &mut scratch.fct_const_val;
            for &bb in rpo {
            let blk = &f.blocks[bb.index()];
            for phi in &blk.phis {
                if phi.ty.is_scalar_gpr()
                    && let Some(&(_, first_v)) = phi.args.first()
                    && first_v.is_valid()
                    && let Some(cv) = const_val[first_v.index()]
                    && phi.args[1..].iter().all(|&(_, a)| a.is_valid() && const_val[a.index()] == Some(cv))
                {
                    const_val[phi.dst.index()] = Some((phi.ty, cv.1 & phi.ty.mask_u64()));
                }
            }
            for inst in &blk.insts {
                match *inst {
                    Inst::Const { dst, ty, val } if ty.is_scalar_gpr() => {
                        const_val[dst.index()] = Some((ty, val & ty.mask_u64()));
                    }
                    Inst::Copy { dst, ty, src } if ty.is_scalar_gpr() => {
                        if let Some((_, c)) = const_val[src.index()] {
                            const_val[dst.index()] = Some((ty, c & ty.mask_u64()));
                        }
                    }
                    Inst::Bitcast { dst, dst_ty, src }
                        if dst_ty.is_scalar_gpr() && f.val_ty[src.index()].bytes() == dst_ty.bytes() =>
                    {
                        if let Some((_, c)) = const_val[src.index()] {
                            const_val[dst.index()] = Some((dst_ty, c & dst_ty.mask_u64()));
                        }
                    }
                    Inst::Trunc { dst, dst_ty, src_ty, src }
                        if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() =>
                    {
                        if let Some((_, c)) = const_val[src.index()] {
                            const_val[dst.index()] = Some((dst_ty, c & dst_ty.mask_u64()));
                        }
                    }
                    Inst::ZExt { dst, dst_ty, src_ty, src }
                        if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() =>
                    {
                        if let Some((_, c)) = const_val[src.index()] {
                            const_val[dst.index()] = Some((dst_ty, c & src_ty.mask_u64()));
                        }
                    }
                    Inst::SExt { dst, dst_ty, src_ty, src }
                        if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() =>
                    {
                        if let Some((_, c)) = const_val[src.index()] {
                            let bits = src_ty.bytes() * 8;
                            let s = if bits < 64 {
                                let sh = 64 - bits;
                                (((c << sh) as i64) >> sh) as u64
                            } else {
                                c
                            };
                            const_val[dst.index()] = Some((dst_ty, s & dst_ty.mask_u64()));
                        }
                    }
                    Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                        if let Some((_, c)) = const_val[lhs.index()]
                            && let Some(r) = fold_icmp(ty, op, c & ty.mask_u64(), imm & ty.mask_u64())
                        {
                            const_val[dst.index()] = Some((Ty::I8, r));
                        }
                    }
                    Inst::ICmp { dst, ty, op, lhs, rhs } => {
                        if lhs == rhs {
                            let r = u64::from(matches!(
                                op,
                                ICmpOp::Eq | ICmpOp::ULe | ICmpOp::UGe | ICmpOp::SLe | ICmpOp::SGe
                            ));
                            const_val[dst.index()] = Some((Ty::I8, r));
                        } else if let (Some((_, l)), Some((_, r))) =
                            (const_val[lhs.index()], const_val[rhs.index()])
                            && let Some(res) = fold_icmp(ty, op, l & ty.mask_u64(), r & ty.mask_u64())
                        {
                            const_val[dst.index()] = Some((Ty::I8, res));
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut folded = false;
        for &bb in rpo {
            let bi = bb.index();
            let new_term = match f.blocks[bi].term {
                Terminator::BrIf { cond, then_bb, else_bb } => {
                    if then_bb == else_bb {
                        Some(Terminator::Jump(then_bb))
                    } else if let Some((_, c)) = const_val[cond.index()] {
                        Some(Terminator::Jump(if c != 0 { then_bb } else { else_bb }))
                    } else {
                        None
                    }
                }
                Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                    if then_bb == else_bb {
                        Some(Terminator::Jump(then_bb))
                    } else if let Some((_, c)) = const_val[lhs.index()]
                        && let Some(r) = fold_icmp(ty, op, c & ty.mask_u64(), imm & ty.mask_u64())
                    {
                        Some(Terminator::Jump(if r != 0 { then_bb } else { else_bb }))
                    } else {
                        None
                    }
                }
                Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                    if then_bb == else_bb {
                        Some(Terminator::Jump(then_bb))
                    } else if lhs == rhs {
                        let take = matches!(
                            op,
                            ICmpOp::Eq | ICmpOp::ULe | ICmpOp::UGe | ICmpOp::SLe | ICmpOp::SGe
                        );
                        Some(Terminator::Jump(if take { then_bb } else { else_bb }))
                    } else if let (Some((_, l)), Some((_, r))) =
                        (const_val[lhs.index()], const_val[rhs.index()])
                        && let Some(res) = fold_icmp(ty, op, l & ty.mask_u64(), r & ty.mask_u64())
                    {
                        Some(Terminator::Jump(if res != 0 { then_bb } else { else_bb }))
                    } else {
                        None
                    }
                }
                Terminator::Switch { ty, val, default, ref cases } => {
                    if let Some((_, c)) = const_val[val.index()] {
                        let key = c & ty.mask_u64();
                        let tgt = cases
                            .iter()
                            .find(|&&(k, _)| (k & ty.mask_u64()) == key)
                            .map_or(default, |&(_, t)| t);
                        Some(Terminator::Jump(tgt))
                    } else if cases.iter().all(|&(_, t)| t == default) {
                        Some(Terminator::Jump(default))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(nt) = new_term {
                f.blocks[bi].term = nt;
                folded = true;
            }
        }
        if !folded {
            break;
        }
        any_changed = true;
        crate::sccp::simplify_cfg(f);
    }
    trim_vec(&mut scratch.fct_const_val);
    any_changed
    })
}

/// Wave 101: Deduplicates structurally identical cold `Trap`/`Unreachable`-terminated tail blocks
/// (duplicate `decoder_exhausted`, `unwrap_failed`, `panic`, `panic_bounds_check`, `panic_in_cleanup`, and
/// identical cleanup landing pads calling `_Unwind_Resume`), shrinking hot functions and `__text` globally.
fn merge_identical_cold_tails(f: &mut SsaFn) -> bool {
    crate::check::pass(f, "gvn.merge_cold_tails", merge_identical_cold_tails_pass)
}

fn merge_identical_cold_tails_pass(f: &mut SsaFn) -> bool {
    let nb = f.blocks.len();
    if nb < 4 {
        return false;
    }
    let n_trap = (1..nb)
        .filter(|&bi| {
            let b = &f.blocks[bi];
            b.phis.is_empty() && b.insts.len() <= 24 && matches!(b.term, Terminator::Trap | Terminator::Unreachable)
        })
        .count();
    if n_trap < 2 {
        return false;
    }

    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    enum ColdVal {
        Local(u32),
        Entry(u32),
    }
    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    enum ColdTarget {
        Direct(u32),
        Ext(u32),
        Indirect(ColdVal),
    }
    #[derive(Clone, PartialEq, Eq, Hash)]
    enum ColdInst {
        Param(Ty, AbiReg),
        Const(Ty, u64),
        GlobalAddr(GlobalKind),
        StackAddr(SlotId, i32),
        Copy(Ty, ColdVal),
        Bitcast(Ty, ColdVal),
        ZExt(Ty, Ty, ColdVal),
        SExt(Ty, Ty, ColdVal),
        Trunc(Ty, Ty, ColdVal),
        IntBinImm(Ty, IntBinOp, ColdVal, u64),
        IntBin(Ty, IntBinOp, ColdVal, ColdVal),
        SlotLoad(Ty, SlotId, u32),
        SlotStore(Ty, SlotId, u32, ColdVal),
        Load(Ty, ColdVal, i32),
        Store(Ty, ColdVal, i32, ColdVal),
        Call {
            target: ColdTarget,
            args: Vec<(AbiReg, Ty, ColdVal)>,
            rets: Vec<(AbiReg, Ty)>,
        },
    }

    // Classify landing-pad roles so normal cold blocks never merge with landing pads and catch pads never merge.
    // `0` = normal block only, `1` = pure cleanup lpad (never normal-branched), `2` = catch lpad / mixed (do not merge).
    let mut lpad_kind = vec![0u8; nb];
    let mut term_target = vec![false; nb];
    let mut def_blk = vec![u32::MAX; f.val_ty.len()];
    for (bi, b) in f.blocks.iter().enumerate() {
        for phi in &b.phis {
            def_blk[phi.dst.index()] = bi as u32;
        }
        for inst in &b.insts {
            inst.for_each_def(|v| def_blk[v.index()] = bi as u32);
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
                && lp.index() < nb
            {
                let lpi = lp.index();
                if ci.lpad_catch {
                    lpad_kind[lpi] = 2;
                } else if lpad_kind[lpi] == 0 {
                    lpad_kind[lpi] = 1;
                }
            }
        }
        b.term.for_each_succ(|s| {
            if s.index() < nb {
                term_target[s.index()] = true;
            }
        });
    }
    for bi in 0..nb {
        if lpad_kind[bi] == 1 && term_target[bi] {
            lpad_kind[bi] = 2;
        }
    }

    let mut seen: FxMap<(u8, u8, Vec<ColdInst>), BlockId> = FxMap::default();
    let mut remap: Vec<Option<BlockId>> = vec![None; nb];
    let mut any_merged = false;

    for bi in 1..nb {
        let b = &f.blocks[bi];
        if !b.phis.is_empty() || b.insts.len() > 24 || lpad_kind[bi] > 1 {
            continue;
        }
        let term_tag = match b.term {
            Terminator::Trap => 0u8,
            Terminator::Unreachable => 1u8,
            _ => continue,
        };
        let mut local_map: FxMap<u32, u32> = FxMap::default();
        let mut key_insts: Vec<ColdInst> = Vec::with_capacity(b.insts.len());
        let mut ok = true;

        let enc_val = |v: Val, local_map: &FxMap<u32, u32>| -> Option<ColdVal> {
            if let Some(&lid) = local_map.get(&v.0) {
                Some(ColdVal::Local(lid))
            } else if def_blk.get(v.index()).copied() == Some(0) {
                Some(ColdVal::Entry(v.0))
            } else {
                None
            }
        };

        for (ii, inst) in b.insts.iter().enumerate() {
            let encoded = match *inst {
                Inst::Param { ty, reg, .. } if lpad_kind[bi] == 1 && ii == 0 => Some(ColdInst::Param(ty, reg)),
                Inst::Const { ty, val, .. } => Some(ColdInst::Const(ty, val)),
                Inst::GlobalAddr { kind, .. } => Some(ColdInst::GlobalAddr(kind)),
                Inst::StackAddr { slot, off, .. } => Some(ColdInst::StackAddr(slot, off)),
                Inst::Copy { ty, src, .. } => enc_val(src, &local_map).map(|s| ColdInst::Copy(ty, s)),
                Inst::Bitcast { dst_ty, src, .. } => enc_val(src, &local_map).map(|s| ColdInst::Bitcast(dst_ty, s)),
                Inst::ZExt { dst_ty, src_ty, src, .. } => {
                    enc_val(src, &local_map).map(|s| ColdInst::ZExt(dst_ty, src_ty, s))
                }
                Inst::SExt { dst_ty, src_ty, src, .. } => {
                    enc_val(src, &local_map).map(|s| ColdInst::SExt(dst_ty, src_ty, s))
                }
                Inst::Trunc { dst_ty, src_ty, src, .. } => {
                    enc_val(src, &local_map).map(|s| ColdInst::Trunc(dst_ty, src_ty, s))
                }
                Inst::IntBinImm { ty, op, lhs, imm, .. } => {
                    enc_val(lhs, &local_map).map(|l| ColdInst::IntBinImm(ty, op, l, imm))
                }
                Inst::IntBin { ty, op, lhs, rhs, .. } => enc_val(lhs, &local_map)
                    .and_then(|l| enc_val(rhs, &local_map).map(|r| ColdInst::IntBin(ty, op, l, r))),
                Inst::SlotLoad { ty, slot, off, .. } => Some(ColdInst::SlotLoad(ty, slot, off)),
                Inst::SlotStore { ty, slot, off, val } => {
                    enc_val(val, &local_map).map(|v| ColdInst::SlotStore(ty, slot, off, v))
                }
                Inst::Load { ty, ptr, off, .. } => enc_val(ptr, &local_map).map(|p| ColdInst::Load(ty, p, off)),
                Inst::Store { ty, ptr, off, val } => enc_val(ptr, &local_map)
                    .and_then(|p| enc_val(val, &local_map).map(|v| ColdInst::Store(ty, p, off, v))),
                Inst::Call(ref ci) if ci.lpad.is_none() => {
                    let target = match ci.target {
                        CallTarget::Direct(id) => Some(ColdTarget::Direct(id)),
                        CallTarget::Ext(id) => Some(ColdTarget::Ext(id)),
                        CallTarget::Indirect(fp) => enc_val(fp, &local_map).map(ColdTarget::Indirect),
                    };
                    if let Some(target) = target {
                        let mut args = Vec::with_capacity(ci.args.len());
                        let mut args_ok = true;
                        for &(reg, ty, v) in &ci.args {
                            if let Some(cv) = enc_val(v, &local_map) {
                                args.push((reg, ty, cv));
                            } else {
                                args_ok = false;
                                break;
                            }
                        }
                        if args_ok {
                            let rets: Vec<(AbiReg, Ty)> = ci.rets.iter().map(|&(reg, ty, _)| (reg, ty)).collect();
                            Some(ColdInst::Call { target, args, rets })
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(ci) = encoded {
                inst.for_each_def(|dst| {
                    let lid = local_map.len() as u32;
                    local_map.insert(dst.0, lid);
                });
                key_insts.push(ci);
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let key = (lpad_kind[bi], term_tag, key_insts);
        if let Some(&canon) = seen.get(&key) {
            remap[bi] = Some(canon);
            any_merged = true;
        } else {
            seen.insert(key, BlockId(bi as u32));
        }
    }

    if !any_merged {
        return false;
    }
    let map_bb = |bb: BlockId| -> BlockId { remap.get(bb.index()).copied().flatten().unwrap_or(bb) };
    for b in &mut f.blocks {
        for inst in &mut b.insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
            {
                let nlp = map_bb(lp);
                if nlp != lp {
                    ci.lpad = Some(nlp);
                }
            }
        }
        match &mut b.term {
            Terminator::Jump(t) => *t = map_bb(*t),
            Terminator::BrIf { then_bb, else_bb, .. }
            | Terminator::BrICmp { then_bb, else_bb, .. }
            | Terminator::BrICmpImm { then_bb, else_bb, .. } => {
                *then_bb = map_bb(*then_bb);
                *else_bb = map_bb(*else_bb);
            }
            Terminator::Switch { cases, default, .. } => {
                for (_, t) in cases.iter_mut() {
                    *t = map_bb(*t);
                }
                *default = map_bb(*default);
            }
            Terminator::Ret(_) | Terminator::TailCall { .. } | Terminator::Trap | Terminator::Unreachable => {}
        }
    }
    crate::sccp::simplify_cfg(f);
    true
}

/// Wave 102 (`#2402`/`#2404`): Fuses split-word 32+32->64 Phi re-packing emitted by `sroa::decompose_mixed_width_slots`
/// on packed 64-bit structs (`Span`/`Ident`/`Option<u32>`):
/// ```text
///   bb:
///     phi_lo = Phi(p1: lo1, p2: Trunc32(x0))
///     phi_hi = Phi(p1: hi1, p2: LShr(x0, 32))
///     packed = Or(ZExt(phi_lo), Shl(ZExt(phi_hi), 32))
/// ```
/// -> ONE `I64` `Phi(p1: Or(lo1, hi1<<32), p2: x0)`, deleting `mov w25, w0; lsr x26, x0, #32; orr` AND freeing a
/// callee-saved register across calls (while `dom_gvn` CSEs `p1`'s pack with any call arg like `Span::with_parent`)!
/// True iff `b`'s last instruction is an unwinding `Call` (`lpad.is_some()`), after which NO instruction
/// may be appended (SSA invariant: an unwinding call must be the final instruction in its block).
#[inline]
fn ends_with_unwinding_call(b: &crate::ir::Block) -> bool {
    b.insts.last().is_some_and(|i| matches!(i, Inst::Call(ci) if ci.lpad.is_some()))
}

fn fold_split_word_phi_repack(f: &mut SsaFn, dom: &DomTree) -> bool {
    crate::check::pass(f, "gvn.fold_split_phi", |f| fold_split_word_phi_repack_pass(f, dom))
}

/// Wave 133: Collapses `Select(cond, tval, fval)` driven by a same-block constant-armed `Phi`
/// (e.g. `slice.get(i).copied().unwrap_or(0x7fff)` lowering to `tag = Phi(1, 0); val = Phi(loaded, undef);
/// c = ICmpImm(Eq, tag, 0); res = Select(c, 0x7fff, val)`) directly into `res = Phi(loaded, 0x7fff)`!
fn fold_select_on_const_phi(f: &mut SsaFn, dom: &DomTree) -> bool {
    crate::check::pass(f, "gvn.fold_select_const_phi", |f| fold_select_on_const_phi_pass(f, dom))
}

fn fold_select_on_const_phi_pass(f: &mut SsaFn, dom: &DomTree) -> bool {
    let has_cand = f
        .blocks
        .iter()
        .any(|b| !b.phis.is_empty() && b.insts.iter().any(|i| matches!(i, Inst::Select { .. })));
    if !has_cand {
        return false;
    }
    let nv = f.val_ty.len();
    let mut const_val: Vec<Option<u64>> = vec![None; nv];
    for b in &f.blocks {
        for inst in &b.insts {
            if let Inst::Const { dst, ty, val } = *inst
                && ty.is_scalar_gpr()
            {
                const_val[dst.index()] = Some(val & ty.mask_u64());
            }
        }
    }

    let mut changed = false;
    for &bid in &dom.rpo {
        let bi = bid.index();
        if f.blocks[bi].phis.is_empty()
            || !f.blocks[bi].insts.iter().any(|i| matches!(i, Inst::Select { .. }))
        {
            continue;
        }
        let mut phi_idx: FxMap<u32, usize> = FxMap::default();
        for (pi, phi) in f.blocks[bi].phis.iter().enumerate() {
            phi_idx.insert(phi.dst.0, pi);
        }
        let mut in_blk_def: FxSet<u32> = FxSet::default();
        let mut local_icmp: FxMap<u32, (Ty, ICmpOp, Val, u64)> = FxMap::default();
        for inst in &f.blocks[bi].insts {
            inst.for_each_def(|d| {
                in_blk_def.insert(d.0);
            });
            match *inst {
                Inst::ICmpImm { dst, ty, op, lhs, imm } if ty.is_scalar_gpr() => {
                    local_icmp.insert(dst.0, (ty, op, lhs, imm & ty.mask_u64()));
                }
                Inst::ICmp { dst, ty, op, lhs, rhs } if ty.is_scalar_gpr() => {
                    if let Some(rc) = const_val.get(rhs.index()).copied().flatten() {
                        local_icmp.insert(dst.0, (ty, op, lhs, rc & ty.mask_u64()));
                    } else if let Some(lc) = const_val.get(lhs.index()).copied().flatten() {
                        local_icmp.insert(dst.0, (ty, op.swap(), rhs, lc & ty.mask_u64()));
                    }
                }
                _ => {}
            }
        }

        let old_insts = std::mem::take(&mut f.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len());
        for inst in old_insts {
            if let Inst::Select { dst, ty, cond, tval, fval } = inst
                && !in_blk_def.contains(&tval.0)
                && !in_blk_def.contains(&fval.0)
            {
                let cond_spec = if let Some(&pi) = phi_idx.get(&cond.0) {
                    Some((pi, None))
                } else if let Some(&(cty, op, lhs, imm)) = local_icmp.get(&cond.0)
                    && let Some(&pi) = phi_idx.get(&lhs.0)
                {
                    Some((pi, Some((cty, op, imm))))
                } else {
                    None
                };

                if let Some((cond_pi, cmp_opt)) = cond_spec {
                    let cond_phi = &f.blocks[bi].phis[cond_pi];
                    let cond_ty = cond_phi.ty;
                    if !cond_phi.args.is_empty() && cond_ty.is_scalar_gpr() {
                        let mut new_args: Vec<(BlockId, Val)> = Vec::with_capacity(cond_phi.args.len());
                        let mut ok = true;
                        for (ai, &(pred_bb, cond_arg)) in cond_phi.args.iter().enumerate() {
                            let Some(cv) = const_val.get(cond_arg.index()).copied().flatten() else {
                                ok = false;
                                break;
                            };
                            let take_true = match cmp_opt {
                                None => (cv & cond_ty.mask_u64()) != 0,
                                Some((cty, op, imm)) => {
                                    let Some(r) = crate::sccp::fold_icmp(
                                        cty,
                                        op,
                                        cv & cty.mask_u64(),
                                        imm & cty.mask_u64(),
                                    ) else {
                                        ok = false;
                                        break;
                                    };
                                    r != 0
                                }
                            };
                            let chosen = if take_true { tval } else { fval };
                            let arm_v = if let Some(&spi) = phi_idx.get(&chosen.0) {
                                let sp = &f.blocks[bi].phis[spi];
                                if sp.args.get(ai).is_some_and(|&(pb, _)| pb == pred_bb) {
                                    sp.args[ai].1
                                } else {
                                    let mut found = None;
                                    let mut count = 0usize;
                                    for &(pb, pv) in &sp.args {
                                        if pb == pred_bb {
                                            found = Some(pv);
                                            count += 1;
                                        }
                                    }
                                    if count == 1 {
                                        found.unwrap()
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                }
                            } else {
                                chosen
                            };
                            new_args.push((pred_bb, arm_v));
                        }
                        if ok && !new_args.is_empty() {
                            let first = new_args[0].1;
                            if new_args.iter().all(|&(_, v)| v == first) {
                                new_insts.push(Inst::Copy { dst, ty, src: first });
                            } else {
                                let new_pi = f.blocks[bi].phis.len();
                                f.blocks[bi].phis.push(crate::ir::Phi { dst, ty, args: new_args });
                                phi_idx.insert(dst.0, new_pi);
                                in_blk_def.remove(&dst.0);
                            }
                            changed = true;
                            continue;
                        }
                    }
                }
            }
            new_insts.push(inst);
        }
        f.blocks[bi].insts = new_insts;
    }
    changed
}

fn fold_split_word_phi_repack_pass(f: &mut SsaFn, dom: &DomTree) -> bool {
    let nb = f.blocks.len();
    if nb < 3 || !f.blocks.iter().any(|b| b.phis.len() >= 2) {
        return false;
    }
    let nv = f.val_ty.len();
    let mut use_cnt = vec![0u32; nv];
    let mut defs = vec![DefInfo::None; nv];
    let mut is_lpad = vec![false; nb];
    let mut phi_loc: FxMap<u32, (usize, usize)> = FxMap::default();
    for (bi, b) in f.blocks.iter().enumerate() {
        for (pi, phi) in b.phis.iter().enumerate() {
            phi_loc.insert(phi.dst.0, (bi, pi));
            for &(_, v) in &phi.args {
                use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1);
            }
        }
        for inst in &b.insts {
            record_def(inst, &mut defs);
            inst.for_each_use(|v| use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1));
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
                && lp.index() < nb
            {
                is_lpad[lp.index()] = true;
            }
        }
        b.term.for_each_use(|v| use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1));
    }

    let fits_u32 = |v: Val, f: &SsaFn, defs: &[DefInfo]| -> bool {
        if f.val_ty.get(v.index()).copied() == Some(Ty::I32) {
            return true;
        }
        match defs.get(v.index()).copied().unwrap_or(DefInfo::None) {
            DefInfo::ZExt(st, _) => st.bits() <= 32,
            DefInfo::BinImm(Ty::I64, IntBinOp::And, _, m) => m <= 0xFFFF_FFFF,
            DefInfo::BinImm(Ty::I64, IntBinOp::LShr, _, s) => (s & 63) >= 32,
            DefInfo::Const(k) => k <= 0xFFFF_FFFF,
            _ => false,
        }
    };

    // Unwrap low-32 operand of `Or(Ty::I64, ..)` to `(phi_idx, needs_u32_mask_on_i64_args)`.
    let unwrap_lo_phi = |v: Val, bi: usize, f: &SsaFn, defs: &[DefInfo]| -> Option<(usize, bool)> {
        if let Some(&(pbi, pi)) = phi_loc.get(&v.0)
            && pbi == bi
            && f.blocks[bi].phis[pi].ty == Ty::I64
            && use_cnt[v.index()] == 1
            && f.blocks[bi].phis[pi].args.iter().all(|&(_, a)| fits_u32(a, f, defs))
        {
            return Some((pi, false));
        }
        match defs.get(v.index()).copied().unwrap_or(DefInfo::None) {
            DefInfo::ZExt(Ty::I32, p) => {
                if let Some(&(pbi, pi)) = phi_loc.get(&p.0)
                    && pbi == bi
                    && use_cnt[p.index()] == 1
                    && use_cnt[v.index()] == 1
                {
                    return Some((pi, false));
                }
            }
            DefInfo::BinImm(Ty::I64, IntBinOp::And, p, m) if m == 0xFFFF_FFFF => {
                if let Some(&(pbi, pi)) = phi_loc.get(&p.0)
                    && pbi == bi
                    && use_cnt[p.index()] == 1
                    && use_cnt[v.index()] == 1
                {
                    return Some((pi, true));
                }
            }
            _ => {}
        }
        None
    };

    // Unwrap high-32 operand `Shl(I64, hi_phi_or_zext, 32)` to `phi_idx`.
    let unwrap_hi_phi = |v: Val, bi: usize, defs: &[DefInfo]| -> Option<usize> {
        let DefInfo::BinImm(Ty::I64, IntBinOp::Shl, inner, sh) = defs.get(v.index()).copied().unwrap_or(DefInfo::None)
        else {
            return None;
        };
        if (sh & 63) != 32 || use_cnt[v.index()] != 1 {
            return None;
        }
        if let Some(&(pbi, pi)) = phi_loc.get(&inner.0)
            && pbi == bi
            && use_cnt[inner.index()] == 1
        {
            return Some(pi);
        }
        if let DefInfo::ZExt(Ty::I32, p) = defs.get(inner.index()).copied().unwrap_or(DefInfo::None)
            && let Some(&(pbi, pi)) = phi_loc.get(&p.0)
            && pbi == bi
            && use_cnt[p.index()] == 1
            && use_cnt[inner.index()] == 1
        {
            return Some(pi);
        }
        None
    };

    // Recognizes `(lo32(orig), hi32(orig))` split from the exact same `Ty::I64` SSA value `orig`.
    let reconstruct_i64 = |a_lo: Val, a_hi: Val, f: &SsaFn, defs: &[DefInfo]| -> Option<Val> {
        let lo_orig = match defs.get(a_lo.index()).copied().unwrap_or(DefInfo::None) {
            DefInfo::Trunc(Ty::I32, x) if f.val_ty.get(x.index()).copied() == Some(Ty::I64) => Some(x),
            DefInfo::BinImm(Ty::I64, IntBinOp::And, x, 0xFFFF_FFFF)
                if f.val_ty.get(x.index()).copied() == Some(Ty::I64) =>
            {
                Some(x)
            }
            DefInfo::ZExt(Ty::I32, t) => match defs.get(t.index()).copied().unwrap_or(DefInfo::None) {
                DefInfo::Trunc(Ty::I32, x) if f.val_ty.get(x.index()).copied() == Some(Ty::I64) => Some(x),
                _ => None,
            },
            _ => None,
        }?;
        let hi_orig = match defs.get(a_hi.index()).copied().unwrap_or(DefInfo::None) {
            DefInfo::BinImm(Ty::I64, IntBinOp::LShr, x, s)
                if (s & 63) == 32 && f.val_ty.get(x.index()).copied() == Some(Ty::I64) =>
            {
                Some(x)
            }
            DefInfo::Trunc(Ty::I32, inner) => match defs.get(inner.index()).copied().unwrap_or(DefInfo::None) {
                DefInfo::BinImm(Ty::I64, IntBinOp::LShr, x, s)
                    if (s & 63) == 32 && f.val_ty.get(x.index()).copied() == Some(Ty::I64) =>
                {
                    Some(x)
                }
                _ => None,
            },
            DefInfo::ZExt(Ty::I32, t) => match defs.get(t.index()).copied().unwrap_or(DefInfo::None) {
                DefInfo::Trunc(Ty::I32, inner) => match defs.get(inner.index()).copied().unwrap_or(DefInfo::None) {
                    DefInfo::BinImm(Ty::I64, IntBinOp::LShr, x, s)
                        if (s & 63) == 32 && f.val_ty.get(x.index()).copied() == Some(Ty::I64) =>
                    {
                        Some(x)
                    }
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        }?;
        if lo_orig == hi_orig { Some(lo_orig) } else { None }
    };

    // Collect valid candidates `(bi, ii, packed_dst, lo_pi, hi_pi, mask_lo)` before mutating `f`.
    let mut cands: Vec<(usize, usize, Val, usize, usize, bool)> = Vec::new();
    let mut claimed_phis: FxSet<(usize, usize)> = FxSet::default();
    for bi in 0..nb {
        if is_lpad[bi] || f.blocks[bi].phis.len() < 2 {
            continue;
        }
        for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
            let Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Or, lhs, rhs } = *inst else {
                continue;
            };
            let pair = unwrap_lo_phi(lhs, bi, f, &defs)
                .and_then(|(lo_pi, mlo)| unwrap_hi_phi(rhs, bi, &defs).map(|hi_pi| (lo_pi, hi_pi, mlo)))
                .or_else(|| {
                    unwrap_lo_phi(rhs, bi, f, &defs)
                        .and_then(|(lo_pi, mlo)| unwrap_hi_phi(lhs, bi, &defs).map(|hi_pi| (lo_pi, hi_pi, mlo)))
                });
            let Some((lo_pi, hi_pi, mask_lo)) = pair else { continue };
            if lo_pi == hi_pi
                || claimed_phis.contains(&(bi, lo_pi))
                || claimed_phis.contains(&(bi, hi_pi))
            {
                continue;
            }
            let lo_args = &f.blocks[bi].phis[lo_pi].args;
            let hi_args = &f.blocks[bi].phis[hi_pi].args;
            if lo_args.len() < 2 || lo_args.len() != hi_args.len() {
                continue;
            }
            // Reject loop back-edges, unreachable/duplicate preds, or mismatched pred sets; require >= 1 identity collapse!
            let mut ok = true;
            let mut any_collapse = false;
            for (idx_a, &(pb, a_lo)) in lo_args.iter().enumerate() {
                if !dom.is_reachable(pb)
                    || dom.dominates(BlockId(bi as u32), pb)
                    || lo_args[..idx_a].iter().any(|&(p2, _)| p2 == pb)
                {
                    ok = false;
                    break;
                }
                let Some(&(_, a_hi)) = hi_args.iter().find(|&&(p2, _)| p2 == pb) else {
                    ok = false;
                    break;
                };
                if reconstruct_i64(a_lo, a_hi, f, &defs).is_some() {
                    any_collapse = true;
                } else if ends_with_unwinding_call(&f.blocks[pb.index()]) {
                    // Pushing repack instructions (`Const`/`ZExt`/`Shl`/`Or`) onto `pb` would place an instruction
                    // after an unwinding `Call(lpad: Some(..))`, violating SSA block-end unwind invariants!
                    ok = false;
                    break;
                }
            }
            if ok && any_collapse {
                claimed_phis.insert((bi, lo_pi));
                claimed_phis.insert((bi, hi_pi));
                cands.push((bi, ii, dst, lo_pi, hi_pi, mask_lo));
            }
        }
    }
    if cands.is_empty() {
        return false;
    }

    for (bi, ii, packed_dst, lo_pi, hi_pi, mask_lo) in cands {
        let lo_args = f.blocks[bi].phis[lo_pi].args.clone();
        let hi_args = f.blocks[bi].phis[hi_pi].args.clone();
        let mut new_args: Vec<(BlockId, Val)> = Vec::with_capacity(lo_args.len());
        for &(pb, a_lo) in &lo_args {
            let a_hi = hi_args.iter().find(|&&(p2, _)| p2 == pb).unwrap().1;
            if let Some(orig) = reconstruct_i64(a_lo, a_hi, f, &defs) {
                new_args.push((pb, orig));
            } else if let (Some(DefInfo::Const(kl)), Some(DefInfo::Const(kh))) =
                (defs.get(a_lo.index()).copied(), defs.get(a_hi.index()).copied())
            {
                let kv = f.new_val(Ty::I64);
                let packed_k = (kl & 0xFFFF_FFFF) | ((kh & 0xFFFF_FFFF) << 32);
                f.blocks[pb.index()].insts.push(Inst::Const { dst: kv, ty: Ty::I64, val: packed_k });
                new_args.push((pb, kv));
            } else {
                let lo64 = match f.val_ty.get(a_lo.index()).copied() {
                    Some(Ty::I32) => {
                        let z = f.new_val(Ty::I64);
                        f.blocks[pb.index()].insts.push(Inst::ZExt {
                            dst: z,
                            dst_ty: Ty::I64,
                            src_ty: Ty::I32,
                            src: a_lo,
                        });
                        z
                    }
                    _ if mask_lo && !fits_u32(a_lo, f, &defs) => {
                        let m = f.new_val(Ty::I64);
                        f.blocks[pb.index()].insts.push(Inst::IntBinImm {
                            dst: m,
                            ty: Ty::I64,
                            op: IntBinOp::And,
                            lhs: a_lo,
                            imm: 0xFFFF_FFFF,
                        });
                        m
                    }
                    _ => a_lo,
                };
                let hi64 = match f.val_ty.get(a_hi.index()).copied() {
                    Some(Ty::I32) => {
                        let z = f.new_val(Ty::I64);
                        f.blocks[pb.index()].insts.push(Inst::ZExt {
                            dst: z,
                            dst_ty: Ty::I64,
                            src_ty: Ty::I32,
                            src: a_hi,
                        });
                        z
                    }
                    _ => a_hi,
                };
                let sh = f.new_val(Ty::I64);
                let pk = f.new_val(Ty::I64);
                f.blocks[pb.index()].insts.push(Inst::IntBinImm {
                    dst: sh,
                    ty: Ty::I64,
                    op: IntBinOp::Shl,
                    lhs: hi64,
                    imm: 32,
                });
                f.blocks[pb.index()].insts.push(Inst::IntBin {
                    dst: pk,
                    ty: Ty::I64,
                    op: IntBinOp::Or,
                    lhs: lo64,
                    rhs: sh,
                });
                new_args.push((pb, pk));
            }
        }
        let new_phi = f.new_val(Ty::I64);
        f.blocks[bi].phis.push(crate::ir::Phi { dst: new_phi, ty: Ty::I64, args: new_args });
        f.blocks[bi].insts[ii] = Inst::Copy { dst: packed_dst, ty: Ty::I64, src: new_phi };
    }
    true
}

/// Wave 130: Splits a packed 2x32-bit `Ty::I64` `Phi` (e.g. inlined `(i32, u32)` / `Option<u32>`
/// return like `miniz_oxide::HuffmanTable::lookup`) when every use only extracts the low-32 or
/// high-32 half and at least one incoming arm packs via `Or(lo32, Shl(hi32, 32))`.
fn split_packed_i64_phi(f: &mut SsaFn, dom: &DomTree) -> bool {
    crate::check::pass(f, "gvn.split_packed_phi", |f| split_packed_i64_phi_pass(f, dom))
}

fn split_packed_i64_phi_pass(f: &mut SsaFn, dom: &DomTree) -> bool {
    let nb = f.blocks.len();
    if nb < 3 || !f.blocks.iter().any(|b| b.phis.iter().any(|p| p.ty == Ty::I64)) {
        return false;
    }
    let nv = f.val_ty.len();
    let mut defs = vec![DefInfo::None; nv];
    let mut is_lpad = vec![false; nb];
    let mut is_cand_phi = vec![false; nv];
    for b in &f.blocks {
        for inst in &b.insts {
            record_def(inst, &mut defs);
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
                && lp.index() < nb
            {
                is_lpad[lp.index()] = true;
            }
        }
    }
    for (bi, b) in f.blocks.iter().enumerate() {
        if is_lpad[bi] {
            continue;
        }
        for phi in &b.phis {
            if phi.ty == Ty::I64 && phi.args.len() >= 2 {
                is_cand_phi[phi.dst.index()] = true;
            }
        }
    }

    let mut bad_use = vec![false; nv];
    let mut uses_lo = vec![false; nv];
    let mut uses_hi = vec![false; nv];
    for b in &f.blocks {
        for phi in &b.phis {
            for &(_, v) in &phi.args {
                if v.is_valid() && is_cand_phi[v.index()] {
                    bad_use[v.index()] = true;
                }
            }
        }
        b.term.for_each_use(|v| {
            if v.is_valid() && is_cand_phi[v.index()] {
                bad_use[v.index()] = true;
            }
        });
        for inst in &b.insts {
            match *inst {
                Inst::Trunc { dst_ty: Ty::I8 | Ty::I16 | Ty::I32, src_ty: Ty::I64, src, .. }
                    if is_cand_phi[src.index()] =>
                {
                    uses_lo[src.index()] = true;
                }
                Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::And, lhs, imm, .. }
                    if imm <= 0xFFFF_FFFF && is_cand_phi[lhs.index()] =>
                {
                    uses_lo[lhs.index()] = true;
                }
                Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::LShr, lhs, imm, .. }
                    if (imm & 63) >= 32 && is_cand_phi[lhs.index()] =>
                {
                    uses_hi[lhs.index()] = true;
                }
                _ => inst.for_each_use(|v| {
                    if v.is_valid() && is_cand_phi[v.index()] {
                        bad_use[v.index()] = true;
                    }
                }),
            }
        }
    }

    #[derive(Clone, Copy)]
    enum ArmSrc {
        Val32(Val),
        Val64Trunc(Val),
        Val64Hi(Val),
        Const32(u64),
    }

    let unwrap_lo32 = |v: Val, defs: &[DefInfo]| -> Option<ArmSrc> {
        match defs.get(v.index()).copied().unwrap_or(DefInfo::None) {
            DefInfo::ZExt(Ty::I32, x) => Some(ArmSrc::Val32(x)),
            DefInfo::ZExt(Ty::I8 | Ty::I16, _) => Some(ArmSrc::Val64Trunc(v)),
            DefInfo::BinImm(Ty::I64, IntBinOp::And, x, 0xFFFF_FFFF) => Some(ArmSrc::Val64Trunc(x)),
            DefInfo::BinImm(Ty::I64, IntBinOp::And, _, m) if m <= 0xFFFF_FFFF => {
                Some(ArmSrc::Val64Trunc(v))
            }
            DefInfo::Const(k) if k <= 0xFFFF_FFFF => Some(ArmSrc::Const32(k)),
            _ => None,
        }
    };
    let unwrap_hi32 = |v: Val, defs: &[DefInfo]| -> Option<ArmSrc> {
        let DefInfo::BinImm(Ty::I64, IntBinOp::Shl, inner, sh) =
            defs.get(v.index()).copied().unwrap_or(DefInfo::None)
        else {
            return None;
        };
        if (sh & 63) != 32 {
            return None;
        }
        match defs.get(inner.index()).copied().unwrap_or(DefInfo::None) {
            DefInfo::ZExt(Ty::I32, x) => Some(ArmSrc::Val32(x)),
            DefInfo::Const(k) => Some(ArmSrc::Const32(k & 0xFFFF_FFFF)),
            _ => Some(ArmSrc::Val64Trunc(inner)),
        }
    };
    let decompose_pack = |v: Val, defs: &[DefInfo]| -> Option<(ArmSrc, ArmSrc)> {
        let DefInfo::Or(Ty::I64, a, b) = defs.get(v.index()).copied().unwrap_or(DefInfo::None)
        else {
            return None;
        };
        unwrap_lo32(a, defs)
            .and_then(|lo| unwrap_hi32(b, defs).map(|hi| (lo, hi)))
            .or_else(|| unwrap_lo32(b, defs).and_then(|lo| unwrap_hi32(a, defs).map(|hi| (lo, hi))))
    };
    let ends_with_lpad = |pbi: usize, f: &SsaFn| {
        matches!(f.blocks[pbi].insts.last(), Some(Inst::Call(ci)) if ci.lpad.is_some())
    };

    struct SplitCand {
        bi: usize,
        pi: usize,
        orig: Val,
        want_lo: bool,
        want_hi: bool,
        arms: Vec<(BlockId, ArmSrc, ArmSrc)>,
    }
    let mut cands: Vec<SplitCand> = Vec::new();
    for bi in 0..nb {
        if is_lpad[bi] {
            continue;
        }
        for (pi, phi) in f.blocks[bi].phis.iter().enumerate() {
            let d = phi.dst;
            if !is_cand_phi[d.index()]
                || bad_use[d.index()]
                || (!uses_lo[d.index()] && !uses_hi[d.index()])
            {
                continue;
            }
            let want_lo = uses_lo[d.index()];
            let want_hi = uses_hi[d.index()];
            let mut arms = Vec::with_capacity(phi.args.len());
            let mut any_pack = false;
            let mut ok = true;
            for (idx_a, &(pb, v)) in phi.args.iter().enumerate() {
                if !dom.is_reachable(pb)
                    || dom.dominates(BlockId(bi as u32), pb)
                    || phi.args[..idx_a].iter().any(|&(p2, _)| p2 == pb)
                {
                    ok = false;
                    break;
                }
                let (lo_s, hi_s) = if let Some(pair) = decompose_pack(v, &defs) {
                    any_pack = true;
                    pair
                } else if let Some(DefInfo::Const(k)) = defs.get(v.index()).copied() {
                    (ArmSrc::Const32(k & 0xFFFF_FFFF), ArmSrc::Const32(k >> 32))
                } else {
                    (ArmSrc::Val64Trunc(v), ArmSrc::Val64Hi(v))
                };
                let needs_emit = (want_lo && !matches!(lo_s, ArmSrc::Val32(_)))
                    || (want_hi && !matches!(hi_s, ArmSrc::Val32(_)));
                if needs_emit && ends_with_lpad(pb.index(), f) {
                    ok = false;
                    break;
                }
                arms.push((pb, lo_s, hi_s));
            }
            if ok && any_pack {
                cands.push(SplitCand { bi, pi, orig: d, want_lo, want_hi, arms });
            }
        }
    }
    if cands.is_empty() {
        return false;
    }

    let materialize = |f: &mut SsaFn, pb: BlockId, src: ArmSrc| -> Val {
        let pbi = pb.index();
        match src {
            ArmSrc::Val32(x) => x,
            ArmSrc::Const32(k) => {
                let v = f.new_val(Ty::I32);
                f.blocks[pbi].insts.push(Inst::Const { dst: v, ty: Ty::I32, val: k & 0xFFFF_FFFF });
                v
            }
            ArmSrc::Val64Trunc(x) => {
                let v = f.new_val(Ty::I32);
                f.blocks[pbi].insts.push(Inst::Trunc {
                    dst: v,
                    dst_ty: Ty::I32,
                    src_ty: Ty::I64,
                    src: x,
                });
                v
            }
            ArmSrc::Val64Hi(x) => {
                let sh = f.new_val(Ty::I64);
                let v = f.new_val(Ty::I32);
                f.blocks[pbi].insts.push(Inst::IntBinImm {
                    dst: sh,
                    ty: Ty::I64,
                    op: IntBinOp::LShr,
                    lhs: x,
                    imm: 32,
                });
                f.blocks[pbi].insts.push(Inst::Trunc {
                    dst: v,
                    dst_ty: Ty::I32,
                    src_ty: Ty::I64,
                    src: sh,
                });
                v
            }
        }
    };

    let mut map: FxMap<u32, (Option<Val>, Option<Val>)> = FxMap::default();
    let mut remove_phis: Vec<(usize, usize)> = Vec::new();
    for c in cands {
        let p_lo = c.want_lo.then(|| {
            let args = c.arms.iter().map(|&(pb, lo_s, _)| (pb, materialize(f, pb, lo_s))).collect();
            let dst = f.new_val(Ty::I32);
            f.blocks[c.bi].phis.push(crate::ir::Phi { dst, ty: Ty::I32, args });
            dst
        });
        let p_hi = c.want_hi.then(|| {
            let args = c.arms.iter().map(|&(pb, _, hi_s)| (pb, materialize(f, pb, hi_s))).collect();
            let dst = f.new_val(Ty::I32);
            f.blocks[c.bi].phis.push(crate::ir::Phi { dst, ty: Ty::I32, args });
            dst
        });
        map.insert(c.orig.0, (p_lo, p_hi));
        remove_phis.push((c.bi, c.pi));
    }
    remove_phis.sort_unstable_by(|a, b| b.cmp(a));
    for (bi, pi) in remove_phis {
        f.blocks[bi].phis.remove(pi);
    }

    for bi in 0..nb {
        let has_hit = f.blocks[bi].insts.iter().any(|inst| match *inst {
            Inst::Trunc { src, .. } | Inst::IntBinImm { lhs: src, .. } => map.contains_key(&src.0),
            _ => false,
        });
        if !has_hit {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[bi].insts);
        let mut out = Vec::with_capacity(old.len() + 2);
        for inst in old {
            match inst {
                Inst::Trunc { dst, dst_ty: Ty::I32, src_ty: Ty::I64, src }
                    if let Some(&(Some(p_lo), _)) = map.get(&src.0) =>
                {
                    out.push(Inst::Copy { dst, ty: Ty::I32, src: p_lo });
                }
                Inst::Trunc { dst, dst_ty: dst_ty @ (Ty::I8 | Ty::I16), src_ty: Ty::I64, src }
                    if let Some(&(Some(p_lo), _)) = map.get(&src.0) =>
                {
                    out.push(Inst::Trunc { dst, dst_ty, src_ty: Ty::I32, src: p_lo });
                }
                Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::And, lhs, imm }
                    if imm <= 0xFFFF_FFFF && let Some(&(Some(p_lo), _)) = map.get(&lhs.0) =>
                {
                    if imm == 0xFFFF_FFFF {
                        out.push(Inst::ZExt { dst, dst_ty: Ty::I64, src_ty: Ty::I32, src: p_lo });
                    } else {
                        let z = f.new_val(Ty::I64);
                        out.push(Inst::ZExt { dst: z, dst_ty: Ty::I64, src_ty: Ty::I32, src: p_lo });
                        out.push(Inst::IntBinImm {
                            dst,
                            ty: Ty::I64,
                            op: IntBinOp::And,
                            lhs: z,
                            imm,
                        });
                    }
                }
                Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::LShr, lhs, imm }
                    if (imm & 63) >= 32 && let Some(&(_, Some(p_hi))) = map.get(&lhs.0) =>
                {
                    let rem = imm & 63;
                    if rem == 32 {
                        out.push(Inst::ZExt { dst, dst_ty: Ty::I64, src_ty: Ty::I32, src: p_hi });
                    } else {
                        let sh = f.new_val(Ty::I32);
                        out.push(Inst::IntBinImm {
                            dst: sh,
                            ty: Ty::I32,
                            op: IntBinOp::LShr,
                            lhs: p_hi,
                            imm: rem - 32,
                        });
                        out.push(Inst::ZExt { dst, dst_ty: Ty::I64, src_ty: Ty::I32, src: sh });
                    }
                }
                other => out.push(other),
            }
        }
        f.blocks[bi].insts = out;
    }
    true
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
            && b.phis.len() <= 16
            && b.insts.len() <= 4
            && matches!(
                b.term,
                Terminator::BrIf { .. } | Terminator::BrICmpImm { .. } | Terminator::Switch { .. }
            )
            && b.insts.iter().all(|inst| {
                matches!(
                    *inst,
                    Inst::Const { ty, .. } if ty.is_scalar_gpr()
                ) || matches!(
                    *inst,
                    Inst::Copy { .. }
                        | Inst::Trunc { .. }
                        | Inst::ZExt { .. }
                        | Inst::SExt { .. }
                        | Inst::ICmpImm { .. }
                        | Inst::IntBinImm { .. }
                )
            })
    });
    if !has_cand {
        return false;
    }

    #[derive(Clone, Copy)]
    enum ThreadCmpDef {
        ICmp(Ty, ICmpOp, Val, Val),
        ICmpImm(Ty, ICmpOp, Val, u64),
    }

    let nv = f.val_ty.len();
    let mut const_val: Vec<Option<(Ty, u64)>> = vec![None; nv];
    let mut icmp_def: Vec<Option<ThreadCmpDef>> = vec![None; nv];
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
                Inst::Const { dst, ty, val } if ty.is_scalar_gpr() => {
                    const_val[dst.index()] = Some((ty, val & ty.mask_u64()));
                }
                Inst::Copy { dst, ty, src } => {
                    if ty.is_scalar_gpr() && const_val[dst.index()].is_none() {
                        const_val[dst.index()] = const_val[src.index()];
                    }
                    if icmp_def[dst.index()].is_none() {
                        icmp_def[dst.index()] = icmp_def[src.index()];
                    }
                }
                Inst::ICmp { dst, ty, op, lhs, rhs } => {
                    icmp_def[dst.index()] = Some(ThreadCmpDef::ICmp(ty, op, lhs, rhs));
                }
                Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                    icmp_def[dst.index()] = Some(ThreadCmpDef::ICmpImm(ty, op, lhs, imm & ty.mask_u64()));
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
    let mut dom_cache: Option<DomTree> = None;
    let mut dom_stale = false;
    for mi in 1..nb {
        if is_lpad[mi] || f.blocks[mi].phis.is_empty() || f.blocks[mi].phis.len() > 16 || f.blocks[mi].insts.len() > 4 {
            continue;
        }
        if !matches!(
            f.blocks[mi].term,
            Terminator::BrIf { .. } | Terminator::BrICmpImm { .. } | Terminator::Switch { .. }
        ) {
            continue;
        }
        // Require every local instruction in `M` to be pure, unary/imm-alu/imm-cmp/const, and unused outside `M`.
        let mut local_insts_ok = true;
        for inst in &f.blocks[mi].insts {
            let dst = match *inst {
                Inst::Const { dst, ty, .. } if ty.is_scalar_gpr() => dst,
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
        if !cond_phi_ty.is_scalar_gpr() {
            continue;
        }

        let eval_target = |cv: u64, insts: &[Inst], term: &Terminator| -> Option<BlockId> {
            let mut vals: [(Val, Ty, u64); 6] = [(cond_phi, cond_phi_ty, cv & cond_phi_ty.mask_u64()); 6];
            let mut nvals = 1usize;
            let lookup = |v: Val, vals: &[(Val, Ty, u64); 6], nvals: usize| -> Option<(Ty, u64)> {
                for &(k, ty, val) in &vals[..nvals] {
                    if k == v {
                        return Some((ty, val));
                    }
                }
                const_val[v.index()]
            };
            for inst in insts {
                let (dst, dty, dval) = match *inst {
                    Inst::Const { dst, ty, val } if ty.is_scalar_gpr() => (dst, ty, val & ty.mask_u64()),
                    Inst::Copy { dst, ty, src } if ty.is_scalar_gpr() => {
                        let (_, sv) = lookup(src, &vals, nvals)?;
                        (dst, ty, sv & ty.mask_u64())
                    }
                    Inst::Bitcast { dst, dst_ty, src }
                        if dst_ty.is_scalar_gpr() && f.val_ty[src.index()].bytes() == dst_ty.bytes() =>
                    {
                        let (_, sv) = lookup(src, &vals, nvals)?;
                        (dst, dst_ty, sv & dst_ty.mask_u64())
                    }
                    Inst::Trunc { dst, dst_ty, src_ty, src }
                        if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() =>
                    {
                        let (_, sv) = lookup(src, &vals, nvals)?;
                        (dst, dst_ty, sv & dst_ty.mask_u64())
                    }
                    Inst::ZExt { dst, dst_ty, src_ty, src }
                        if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() =>
                    {
                        let (_, sv) = lookup(src, &vals, nvals)?;
                        (dst, dst_ty, sv & src_ty.mask_u64())
                    }
                    Inst::SExt { dst, dst_ty, src_ty, src }
                        if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() =>
                    {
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
                    Inst::ICmpImm { dst, ty, op, lhs, imm } if ty.is_scalar_gpr() => {
                        let (_, sv) = lookup(lhs, &vals, nvals)?;
                        let r = crate::sccp::fold_icmp(ty, op, sv & ty.mask_u64(), imm & ty.mask_u64())?;
                        (dst, Ty::I8, r)
                    }
                    Inst::IntBinImm { dst, ty, op, lhs, imm } if ty.is_scalar_gpr() => {
                        let (_, sv) = lookup(lhs, &vals, nvals)?;
                        let r = crate::sccp::fold_int_bin(ty, op, sv & ty.mask_u64(), imm & ty.mask_u64())?;
                        (dst, ty, r & ty.mask_u64())
                    }
                    _ => return None,
                };
                if nvals < 6 {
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

        let nz_only_cond = m_insts.is_empty()
            && matches!(
                m_term,
                Terminator::BrIf { cond, .. } if cond == cond_phi
            )
            || (m_insts.is_empty()
                && matches!(
                    m_term,
                    Terminator::BrICmpImm { op: ICmpOp::Eq | ICmpOp::Ne, lhs, imm: 0, .. } if lhs == cond_phi
                ));

        // Collect candidate `(p_bb, target, target_phi_new_args)` threads for `M`.
        let mut threaded_preds: Vec<(BlockId, BlockId, Vec<Val>)> = Vec::new();
        let mut seen_p: Vec<BlockId> = Vec::new();
        for &(p_bb, in_v) in &f.blocks[mi].phis[cond_phi_idx].args {
            if p_bb == m_bb || seen_p.contains(&p_bb) {
                continue;
            }
            let p_term = &f.blocks[p_bb.index()].term;
            // Constant incoming arg OR exact edge-implied constant along `p_bb -> m_bb`
            // (eliminates short-circuit `&&`/`||` Phi-merge chains like `struct32_eq_scan`!).
            let cv = if let Some((_, c)) = const_val[in_v.index()] {
                c
            } else {
                let implied = match *p_term {
                    Terminator::BrIf { cond, then_bb, else_bb } if then_bb != else_bb => {
                        if cond == in_v {
                            if m_bb == else_bb {
                                Some(0)
                            } else if m_bb == then_bb && nz_only_cond {
                                Some(1)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } if then_bb != else_bb => {
                        let im = imm & ty.mask_u64();
                        if lhs == in_v {
                            if (op == ICmpOp::Eq && m_bb == then_bb) || (op == ICmpOp::Ne && m_bb == else_bb) {
                                Some(im)
                            } else if im == 0
                                && nz_only_cond
                                && ((op == ICmpOp::Ne && m_bb == then_bb) || (op == ICmpOp::Eq && m_bb == else_bb))
                            {
                                Some(1)
                            } else {
                                None
                            }
                        } else if let Some(ThreadCmpDef::ICmpImm(ity, iop, ilhs, iimm)) = icmp_def[in_v.index()]
                            && ity == ty
                            && ilhs == lhs
                            && iimm == im
                        {
                            if iop == op {
                                Some(u64::from(m_bb == then_bb))
                            } else if iop == op.invert() {
                                Some(u64::from(m_bb == else_bb))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } if then_bb != else_bb => {
                        if let Some(ThreadCmpDef::ICmp(ity, iop, ilhs, irhs)) = icmp_def[in_v.index()]
                            && ity == ty
                        {
                            if ilhs == lhs && irhs == rhs {
                                if iop == op {
                                    Some(u64::from(m_bb == then_bb))
                                } else if iop == op.invert() {
                                    Some(u64::from(m_bb == else_bb))
                                } else {
                                    None
                                }
                            } else if ilhs == rhs && irhs == lhs {
                                let sop = op.swap();
                                if iop == sop {
                                    Some(u64::from(m_bb == then_bb))
                                } else if iop == sop.invert() {
                                    Some(u64::from(m_bb == else_bb))
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    Terminator::Switch { ty, val, default, ref cases }
                        if val == in_v && m_bb != default =>
                    {
                        let mut found: Option<u64> = None;
                        let mut uniq = true;
                        for &(k, t) in cases {
                            if t == m_bb {
                                let km = k & ty.mask_u64();
                                if let Some(prev) = found {
                                    if prev != km {
                                        uniq = false;
                                        break;
                                    }
                                } else {
                                    found = Some(km);
                                }
                            }
                        }
                        if uniq { found } else { None }
                    }
                    _ => None,
                };
                let Some(c) = implied else {
                    continue;
                };
                c
            };
            let Some(target) = eval_target(cv, &m_insts, &m_term) else {
                continue;
            };
            if target == m_bb || target == BlockId::ENTRY || is_lpad[target.index()] {
                continue;
            }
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

            // Exact SSA Dominance check for EVERY Phi `q` defined in `M` (unlocking `Option<T>` / `Result<T, E>`
            // `None -> bb_none` and `tracing` `0 -> disabled` threading even when `bb_some` uses payload Phis!):
            // Threading `p_bb -> target` bypasses `M`, so `q` may be used outside `M` ONLY if:
            //   (a) `q` is unused outside `M` (`use_outside[q] == 0`), OR
            //   (b) `q` is ONLY used as an incoming `(m_bb, q)` Phi arg in `target` (`use_outside[q] == target + 1`), OR
            //   (c) EVERY use of `q` outside `M` (other than `(m_bb, q)` in `target.phis`) is dominated by a
            //       DIFFERENT successor `S != target` of `M` whose ONLY predecessor in `f` is `M`
            //       (`pred_block_cnt[S] == 1`) — since `S` has no other entry, bypassing `M` to `target`
            //       cannot create any path to `S` (or any block dominated by `S`) that avoids `M`! OR
            //   (d) `target` is a terminal exit block (`Ret`/`TailCall`/`Trap`/`Unreachable`) and `target`
            //       doesn't reference `q` in its body/term or non-`m_bb` Phi edges.
            let target_is_terminal = matches!(
                f.blocks[target.index()].term,
                Terminator::Ret(_) | Terminator::TailCall { .. } | Terminator::Trap | Terminator::Unreachable
            );
            let mut other_unique_succs: [BlockId; 4] = [BlockId::ENTRY; 4];
            let mut n_other_uniq = 0usize;
            f.blocks[mi].for_each_succ(|s| {
                if s != target
                    && s != m_bb
                    && s.index() < nb
                    && pred_block_cnt[s.index()] == 1
                    && !other_unique_succs[..n_other_uniq].contains(&s)
                    && !threaded_preds.iter().any(|&(_, t, _)| t == s)
                    && n_other_uniq < 4
                {
                    other_unique_succs[n_other_uniq] = s;
                    n_other_uniq += 1;
                }
            });
            let mut dom_ok = true;
            for qphi in &f.blocks[mi].phis {
                let uo = use_outside[qphi.dst.index()];
                if uo == 0 || uo == target.0 + 1 {
                    continue;
                }
                if n_other_uniq > 0 {
                    if dom_cache.is_none() || dom_stale {
                        dom_cache = Some(DomTree::compute(f));
                        dom_stale = false;
                    }
                    let dom = dom_cache.as_ref().unwrap();
                    let dom_by_other = |blk_id: BlockId| -> bool {
                        other_unique_succs[..n_other_uniq].iter().any(|&s| dom.dominates(s, blk_id))
                    };
                    let qv = qphi.dst;
                    let mut all_in_other = true;
                    'check_uses: for (ubi, ub) in f.blocks.iter().enumerate() {
                        let ubb = BlockId(ubi as u32);
                        for phi in &ub.phis {
                            for &(pb, v) in &phi.args {
                                if v == qv {
                                    if ubb == target && pb == m_bb {
                                        continue;
                                    }
                                    if !dom_by_other(pb) {
                                        all_in_other = false;
                                        break 'check_uses;
                                    }
                                }
                            }
                        }
                        if ubi == mi {
                            continue;
                        }
                        let mut used_in_ub = false;
                        for inst in &ub.insts {
                            inst.for_each_use(|v| {
                                if v == qv {
                                    used_in_ub = true;
                                }
                            });
                        }
                        ub.term.for_each_use(|v| {
                            if v == qv {
                                used_in_ub = true;
                            }
                        });
                        if used_in_ub && !dom_by_other(ubb) {
                            all_in_other = false;
                            break 'check_uses;
                        }
                    }
                    if all_in_other {
                        continue;
                    }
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
                dom_stale = true;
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
    let has_cand = f.blocks.iter().any(|b| {
        if b.insts.len() < 3 {
            return false;
        }
        let mut cnt = 0u32;
        for inst in &b.insts {
            if let Inst::IntBin { ty, op, lhs, rhs, .. } = *inst
                && matches!(op, IntBinOp::Add | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor)
                && ty.is_scalar_gpr()
                && lhs != rhs
            {
                cnt += 1;
                if cnt >= 2 {
                    return true;
                }
            }
        }
        false
    });
    if !has_cand {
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
    Xor(Ty, Val, Val),
    Mul(Ty, Val, Val),
    Neg(Ty, Val),
    Not(Ty, Val),
    Bswap(Ty, Val),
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
    VecInsert(VecElem, Val, u8, Val),
    VecSplat(VecElem, Val),
    VecConst(u64, u64),
    VecNot(Val),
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

#[inline]
fn is_vec_dup64(defs: &[DefInfo], v: Val) -> bool {
    match defs.get(v.index()).copied() {
        Some(DefInfo::VecDup64 | DefInfo::VecSplat(..)) => true,
        Some(DefInfo::VecConst(lo, hi)) => lo == hi,
        _ => false,
    }
}

#[inline]
fn splat_int_const_u64(elem: VecElem, val: u64) -> Option<u64> {
    match elem {
        VecElem::I8 => Some(u64::from_le_bytes([val as u8; 8])),
        VecElem::I16 => {
            let w = val & 0xFFFF;
            Some(w | (w << 16) | (w << 32) | (w << 48))
        }
        VecElem::I32 => {
            let w = val & 0xFFFF_FFFF;
            Some(w | (w << 32))
        }
        VecElem::I64 => Some(val),
        VecElem::F32 | VecElem::F64 => None,
    }
}

fn fold_vec_bin_const(
    elem: VecElem,
    op: VecBinOp,
    al: u64,
    ah: u64,
    bl: u64,
    bh: u64,
) -> Option<(u64, u64)> {
    match op {
        VecBinOp::And => Some((al & bl, ah & bh)),
        VecBinOp::Or => Some((al | bl, ah | bh)),
        VecBinOp::Xor => Some((al ^ bl, ah ^ bh)),
        VecBinOp::Add | VecBinOp::Sub => {
            let is_add = op == VecBinOp::Add;
            let fold64 = |a: u64, b: u64| -> Option<u64> {
                match elem {
                    VecElem::I8 => {
                        let ab = a.to_le_bytes();
                        let bb = b.to_le_bytes();
                        let mut out = [0u8; 8];
                        for i in 0..8 {
                            out[i] = if is_add { ab[i].wrapping_add(bb[i]) } else { ab[i].wrapping_sub(bb[i]) };
                        }
                        Some(u64::from_le_bytes(out))
                    }
                    VecElem::I16 => {
                        let mut out = 0u64;
                        for i in 0..4 {
                            let sh = i * 16;
                            let x = ((a >> sh) & 0xFFFF) as u16;
                            let y = ((b >> sh) & 0xFFFF) as u16;
                            let r = if is_add { x.wrapping_add(y) } else { x.wrapping_sub(y) };
                            out |= (r as u64) << sh;
                        }
                        Some(out)
                    }
                    VecElem::I32 => {
                        let lo = if is_add {
                            (a as u32).wrapping_add(b as u32)
                        } else {
                            (a as u32).wrapping_sub(b as u32)
                        };
                        let hi = if is_add {
                            ((a >> 32) as u32).wrapping_add((b >> 32) as u32)
                        } else {
                            ((a >> 32) as u32).wrapping_sub((b >> 32) as u32)
                        };
                        Some((lo as u64) | ((hi as u64) << 32))
                    }
                    VecElem::I64 => Some(if is_add { a.wrapping_add(b) } else { a.wrapping_sub(b) }),
                    VecElem::F32 | VecElem::F64 => None,
                }
            };
            Some((fold64(al, bl)?, fold64(ah, bh)?))
        }
        _ => None,
    }
}

fn record_def(inst: &Inst, defs: &mut [DefInfo]) {
    match *inst {
        Inst::Const { dst, ty, val } => defs[dst.index()] = DefInfo::Const(val & ty.mask_u64()),
        // (The address of a weak import is null when the symbol is missing; match all `GlobalKind` variants explicitly.)
        Inst::GlobalAddr { kind: GlobalKind::ExtDataGot(_), .. } => {}
        Inst::StackAddr { dst, .. }
        | Inst::GlobalAddr { dst, kind: GlobalKind::Data(_) | GlobalKind::Rodata(_) | GlobalKind::Func(_) | GlobalKind::Tls(_) }
        | Inst::ParamAddr { dst, .. } => {
            defs[dst.index()] = DefInfo::NonZero;
        }
        Inst::IntBinImm { dst, ty, op, lhs, imm } => defs[dst.index()] = DefInfo::BinImm(ty, op, lhs, imm),
        Inst::IntBin { dst, ty, op: IntBinOp::Add, lhs, rhs } => defs[dst.index()] = DefInfo::Add(ty, lhs, rhs),
        Inst::IntBin { dst, ty, op: IntBinOp::Sub, lhs, rhs } => defs[dst.index()] = DefInfo::Sub(ty, lhs, rhs),
        Inst::IntBin { dst, ty, op: IntBinOp::And, lhs, rhs } => defs[dst.index()] = DefInfo::And(ty, lhs, rhs),
        Inst::IntBin { dst, ty, op: IntBinOp::Or, lhs, rhs } => defs[dst.index()] = DefInfo::Or(ty, lhs, rhs),
        Inst::IntBin { dst, ty, op: IntBinOp::Xor, lhs, rhs } => defs[dst.index()] = DefInfo::Xor(ty, lhs, rhs),
        Inst::IntBin { dst, ty, op: IntBinOp::Mul, lhs, rhs } => defs[dst.index()] = DefInfo::Mul(ty, lhs, rhs),
        Inst::IntUn { dst, ty, op: IntUnOp::Neg, src } => defs[dst.index()] = DefInfo::Neg(ty, src),
        Inst::IntUn { dst, ty, op: IntUnOp::Not, src } => defs[dst.index()] = DefInfo::Not(ty, src),
        Inst::IntUn { dst, ty, op: IntUnOp::Bswap, src } => defs[dst.index()] = DefInfo::Bswap(ty, src),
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
        Inst::VecInsert { dst, elem, vec, lane, val } => {
            defs[dst.index()] = DefInfo::VecInsert(elem, vec, lane, val);
        }
        Inst::VecSplat { dst, elem, src } => defs[dst.index()] = DefInfo::VecSplat(elem, src),
        Inst::VecConst { dst, lo, hi } => defs[dst.index()] = DefInfo::VecConst(lo, hi),
        Inst::VecUn { dst, op: VecUnOp::Not, src, .. } => defs[dst.index()] = DefInfo::VecNot(src),
        Inst::VecBin { dst, lhs, rhs, .. } if is_vec_dup64(defs, lhs) && is_vec_dup64(defs, rhs) => {
            defs[dst.index()] = DefInfo::VecDup64;
        }
        Inst::VecUn { dst, src, .. } if is_vec_dup64(defs, src) => {
            defs[dst.index()] = DefInfo::VecDup64;
        }
        Inst::VecBsl { dst, mask, tval, fval }
            if is_vec_dup64(defs, mask) && is_vec_dup64(defs, tval) && is_vec_dup64(defs, fval) =>
        {
            defs[dst.index()] = DefInfo::VecDup64;
        }
        _ => {}
    }
}

/// Wave 101: Generalized bit-slice extractor recognizing `(base >> rshift) & dst_mask` (`rshift >= 0`) or
/// `(base << (-rshift)) & dst_mask` (`rshift < 0`) for some scalar `base` of the exact same integer type `dst_ty`.
/// Collapses both aligned (`rshift == 0`) SROA mixed-width `(1B+1B+2B+4B)` chains AND unaligned shifted extractions
/// (`((x >> 8) & 0xFFFF_FFFF) | (((x >> 40) & 0xFFFF) << 32) | (((x >> 56) & 0xFF) << 48)` -> `x >> 8`)!
fn extract_shifted_bit_slice(v: Val, dst_ty: Ty, defs: &[DefInfo], val_ty: &[Ty], depth: u8) -> Option<(Val, i8, u64)> {
    if depth >= 8 || !dst_ty.is_scalar_gpr() {
        return None;
    }
    let full = dst_ty.mask_u64();
    let bits = dst_ty.bits() as u64;
    let sh_mask = bits - 1;
    match defs.get(v.index()).copied().unwrap_or(DefInfo::None) {
        DefInfo::Or(oty, a, b) if oty == dst_ty => {
            let (ba, ra, ma) = extract_shifted_bit_slice(a, dst_ty, defs, val_ty, depth + 1)?;
            let (bb, rb, mb) = extract_shifted_bit_slice(b, dst_ty, defs, val_ty, depth + 1)?;
            if ba == bb && ra == rb { Some((ba, ra, (ma | mb) & full)) } else { None }
        }
        DefInfo::BinImm(bty, IntBinOp::And, src, imm) if bty == dst_ty => {
            if let Some((base, r, m)) = extract_shifted_bit_slice(src, dst_ty, defs, val_ty, depth + 1) {
                let nm = m & imm & full;
                if nm != 0 { Some((base, r, nm)) } else { None }
            } else if val_ty.get(src.index()).copied() == Some(dst_ty) {
                let nm = imm & full;
                if nm != 0 { Some((src, 0, nm)) } else { None }
            } else {
                None
            }
        }
        DefInfo::BinImm(lty, IntBinOp::LShr, orig, sh_raw) if lty == dst_ty => {
            let sh = (sh_raw & sh_mask) as u32;
            if sh > 0 && (sh as u64) < bits && val_ty.get(orig.index()).copied() == Some(dst_ty) {
                Some((orig, sh as i8, full >> sh))
            } else {
                None
            }
        }
        DefInfo::ZExt(src_ty, src) if src_ty.is_scalar_gpr() && src_ty.bytes() < dst_ty.bytes() => {
            let sm = src_ty.mask_u64();
            match defs.get(src.index()).copied().unwrap_or(DefInfo::None) {
                DefInfo::Trunc(tty, orig) if tty == src_ty => {
                    if let Some((base, r, m)) = extract_shifted_bit_slice(orig, dst_ty, defs, val_ty, depth + 1) {
                        let nm = m & sm;
                        if nm != 0 { Some((base, r, nm)) } else { None }
                    } else if val_ty.get(orig.index()).copied() == Some(dst_ty) {
                        Some((orig, 0, sm))
                    } else {
                        None
                    }
                }
                DefInfo::BinImm(bty, IntBinOp::And, inner, imm) if bty == src_ty => {
                    if let DefInfo::Trunc(tty, orig) = defs.get(inner.index()).copied().unwrap_or(DefInfo::None)
                        && tty == src_ty
                    {
                        let am = imm & sm;
                        if am == 0 {
                            return None;
                        }
                        if let Some((base, r, m)) = extract_shifted_bit_slice(orig, dst_ty, defs, val_ty, depth + 1) {
                            let nm = m & am;
                            if nm != 0 { Some((base, r, nm)) } else { None }
                        } else if val_ty.get(orig.index()).copied() == Some(dst_ty) {
                            Some((orig, 0, am))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
        DefInfo::BinImm(sty, IntBinOp::Shl, inner, sh_raw) if sty == dst_ty => {
            let sh = (sh_raw & sh_mask) as u32;
            if sh == 0 || (sh as u64) >= bits {
                return None;
            }
            if let Some((base, r, m)) = extract_shifted_bit_slice(inner, dst_ty, defs, val_ty, depth + 1) {
                let nr = (r as i32) - (sh as i32);
                let nm = (m.wrapping_shl(sh)) & full;
                if nr > -(bits as i32) && nr < (bits as i32) && nm != 0 {
                    Some((base, nr as i8, nm))
                } else {
                    None
                }
            } else if val_ty.get(inner.index()).copied() == Some(dst_ty) {
                Some((inner, -(sh as i8), (full.wrapping_shl(sh)) & full))
            } else {
                None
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
        DefInfo::And(_, a, b) => is_bool01(a, defs, depth - 1) || is_bool01(b, defs, depth - 1),
        DefInfo::Or(_, a, b) | DefInfo::Xor(_, a, b) => {
            is_bool01(a, defs, depth - 1) && is_bool01(b, defs, depth - 1)
        }
        DefInfo::ZExt(_, inner) => is_bool01(inner, defs, depth - 1),
        DefInfo::Select(_, tv, fv) => is_bool01(tv, defs, depth - 1) && is_bool01(fv, defs, depth - 1),
        _ => false,
    }
}

/// Wave 103 / Wave 128: Simplifies `ICmpImm`/`BrICmpImm` comparing a range-guarded `Select` against `imm`:
/// 1. `Select(ULe(orig, max_k), orig, Const(k_else)) == imm` -> `orig == imm` when `k_else != imm && imm <= max_k`
///    (and symmetrically for `ULt`, `UGe`, `UGt` / swapped arms).
/// 2. `Select(ULe(orig, max_k), orig, Const(k_else)) != k_else` -> `orig <=u max_k` (and `== k_else` -> `orig >u max_k`)
///    whenever `k_else` lies outside the `orig` range (e.g. `tracing::LevelFilter`: `Select(x <= 4, x, -1) != -1` -> `x <= 4`!).
/// 3. `Select(ULe(orig, max_k), orig, Const(k_else)) <=u imm` -> `orig <=u min(max_k, imm)` when `!(k_else <=u imm)`
///    (and `>u` when `k_else >u imm`, `<u`/`>=u` symmetrically — collapsing `tracing::debug!` 8-insn chain to `cmp x, #1; b.ls`!).
fn simplify_range_guarded_select_cmp(
    op: ICmpOp,
    lhs: Val,
    imm: u64,
    ty: Ty,
    defs: &[DefInfo],
) -> Option<(ICmpOp, Val, u64)> {
    if !ty.is_scalar_gpr() {
        return None;
    }
    let mask = ty.mask_u64();
    let im = imm & mask;
    let DefInfo::Select(cond, tval, fval) = defs.get(lhs.index()).copied()? else {
        return None;
    };
    let Some(DefInfo::ICmpImm(cty, cop, orig, max_k)) = defs.get(cond.index()).copied() else {
        return None;
    };
    if cty != ty {
        return None;
    }
    let mk = max_k & mask;
    let (eff_op, k_other) = if tval == orig
        && let Some(DefInfo::Const(ke)) = defs.get(fval.index()).copied()
    {
        (cop, ke & mask)
    } else if fval == orig
        && let Some(DefInfo::Const(kt)) = defs.get(tval.index()).copied()
    {
        (cop.invert(), kt & mask)
    } else {
        return None;
    };

    if matches!(op, ICmpOp::Eq | ICmpOp::Ne) {
        let im_in_range = fold_icmp(ty, eff_op, im, mk)? != 0;
        if k_other != im && im_in_range {
            return Some((op, orig, im));
        }
        if k_other == im && !im_in_range {
            let res_op = if op == ICmpOp::Eq { eff_op.invert() } else { eff_op };
            return Some((res_op, orig, mk));
        }
        return None;
    }

    if matches!(eff_op, ICmpOp::ULe | ICmpOp::ULt)
        && matches!(op, ICmpOp::ULe | ICmpOp::ULt | ICmpOp::UGe | ICmpOp::UGt)
    {
        let upper = if eff_op == ICmpOp::ULe { mk } else { mk.checked_sub(1)? };
        let const_hit = fold_icmp(ty, op, k_other, im)? != 0;
        match op {
            ICmpOp::ULe if !const_hit => return Some((ICmpOp::ULe, orig, upper.min(im))),
            ICmpOp::UGt if const_hit => return Some((ICmpOp::UGt, orig, upper.min(im))),
            ICmpOp::ULt if !const_hit && im > 0 => {
                return if im - 1 <= upper {
                    Some((ICmpOp::ULt, orig, im))
                } else {
                    Some((ICmpOp::ULe, orig, upper))
                };
            }
            ICmpOp::UGe if const_hit && im > 0 => {
                return if im - 1 <= upper {
                    Some((ICmpOp::UGe, orig, im))
                } else {
                    Some((ICmpOp::UGt, orig, upper))
                };
            }
            _ => {}
        }
    }
    None
}

/// Wave 128: True if `a` and `b` are structurally identical `ICmp`/`ICmpImm` conditions (before `dom_gvn` CSE).
fn same_icmp_cond(a: Val, b: Val, defs: &[DefInfo]) -> bool {
    if a == b {
        return true;
    }
    match (defs.get(a.index()).copied(), defs.get(b.index()).copied()) {
        (Some(DefInfo::ICmp(t1, op1, x1, y1)), Some(DefInfo::ICmp(t2, op2, x2, y2))) => {
            t1 == t2 && op1 == op2 && x1 == x2 && y1 == y2
        }
        (Some(DefInfo::ICmpImm(t1, op1, x1, k1)), Some(DefInfo::ICmpImm(t2, op2, x2, k2))) => {
            t1 == t2 && op1 == op2 && x1 == x2 && (k1 & t1.mask_u64()) == (k2 & t2.mask_u64())
        }
        _ => false,
    }
}

/// Wave 103: True if `a` and `b` are provably exact logical complements (`0/1` booleans with `a == !b`).
fn is_inv_cond(a: Val, b: Val, defs: &[DefInfo]) -> bool {
    match (defs.get(a.index()).copied(), defs.get(b.index()).copied()) {
        (Some(DefInfo::ICmp(t1, op1, x1, y1)), Some(DefInfo::ICmp(t2, op2, x2, y2))) => {
            t1 == t2 && op1 == op2.invert() && x1 == x2 && y1 == y2
        }
        (Some(DefInfo::ICmpImm(t1, op1, x1, k1)), Some(DefInfo::ICmpImm(t2, op2, x2, k2))) => {
            t1 == t2 && op1 == op2.invert() && x1 == x2 && (k1 & t1.mask_u64()) == (k2 & t2.mask_u64())
        }
        (Some(DefInfo::ICmpImm(_, ICmpOp::Eq, x, 0)), _) if x == b && is_bool01(b, defs, 4) => true,
        (_, Some(DefInfo::ICmpImm(_, ICmpOp::Eq, x, 0))) if x == a && is_bool01(a, defs, 4) => true,
        (Some(DefInfo::BinImm(Ty::I8, IntBinOp::Xor, x, 1)), _) if x == b && is_bool01(b, defs, 4) => true,
        (_, Some(DefInfo::BinImm(Ty::I8, IntBinOp::Xor, x, 1))) if x == a && is_bool01(a, defs, 4) => true,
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

/// Wave 119 (#B): Returns true if `lhs <op> (imm & ty.mask())` holding mathematically proves `lhs != 0`.
#[inline]
fn cmp_imm_proves_nonzero(ty: Ty, op: ICmpOp, imm: u64) -> bool {
    let imm_u = imm & ty.mask_u64();
    let imm_s = crate::sccp::sext_i64(ty, imm_u);
    match op {
        ICmpOp::Eq => imm_u != 0,
        ICmpOp::Ne => imm_u == 0,
        ICmpOp::UGt => true,
        ICmpOp::UGe => imm_u >= 1,
        ICmpOp::SGt => imm_s >= 0,
        ICmpOp::SGe => imm_s >= 1,
        ICmpOp::SLt => imm_s <= 0,
        ICmpOp::SLe => imm_s <= -1,
        ICmpOp::ULt | ICmpOp::ULe => false,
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
    let eff_op = if then_bb == target {
        op
    } else if else_bb == target {
        op.invert()
    } else {
        return false;
    };
    cmp_imm_proves_nonzero(ty, eff_op, imm)
}

/// Lightweight condition-definition summary for Wave 119 (#B) `BrIf` branch-correlated narrowing.
#[derive(Clone, Copy)]
enum NzCondDef {
    None,
    ICmpImm(Ty, ICmpOp, Val, u64),
    ICmp(Ty, ICmpOp, Val, Val),
    And(Val, Val),
    Or(Val, Val),
    /// `Xor(inner, 1)` on an `I8` 0/1 boolean (`inner` is itself an `ICmp`/`ICmpImm`/bool).
    NotBool(Val),
}

/// Invokes `emit(v)` for every SSA value `v` mathematically proven non-zero when `cond` is known
/// non-zero (`is_true == true`) or zero (`is_true == false`) along an edge from predecessor `pr`.
#[allow(clippy::too_many_arguments)]
fn collect_cond_nonzero(
    f: &SsaFn,
    cond_def: &[NzCondDef],
    nz: &BlockNonZero,
    pr_bi: usize,
    cond: Val,
    is_true: bool,
    depth: u8,
    emit: &mut impl FnMut(Val),
) {
    if is_true && f.val_ty(cond) == Ty::I8 {
        emit(cond);
    }
    if depth == 0 {
        return;
    }
    match cond_def.get(cond.index()).copied().unwrap_or(NzCondDef::None) {
        NzCondDef::None => {}
        NzCondDef::ICmpImm(ty, op, lhs, imm) => {
            let eff_op = if is_true { op } else { op.invert() };
            if f.val_ty(lhs).bytes() == ty.bytes() && cmp_imm_proves_nonzero(ty, eff_op, imm) {
                emit(lhs);
            }
        }
        NzCondDef::ICmp(ty, op, lhs, rhs) => {
            let eff_op = if is_true { op } else { op.invert() };
            collect_cmp_nonzero(f, nz, pr_bi, ty, eff_op, lhs, rhs, emit);
        }
        NzCondDef::And(a, b) if is_true => {
            // `(a & b) != 0` proves BOTH `a != 0` and `b != 0` for any integer width!
            emit(a);
            emit(b);
            collect_cond_nonzero(f, cond_def, nz, pr_bi, a, true, depth - 1, emit);
            collect_cond_nonzero(f, cond_def, nz, pr_bi, b, true, depth - 1, emit);
        }
        NzCondDef::Or(a, b) if !is_true => {
            // `(a | b) == 0` proves BOTH `a == 0` and `b == 0` (e.g. `if x == 0 || y == 0 { return; }` -> else!).
            collect_cond_nonzero(f, cond_def, nz, pr_bi, a, false, depth - 1, emit);
            collect_cond_nonzero(f, cond_def, nz, pr_bi, b, false, depth - 1, emit);
        }
        NzCondDef::NotBool(inner) => {
            collect_cond_nonzero(f, cond_def, nz, pr_bi, inner, !is_true, depth - 1, emit);
        }
        NzCondDef::And(..) | NzCondDef::Or(..) => {}
    }
}

/// Invokes `emit(v)` for operands of `lhs <eff_op> rhs` proven non-zero when that comparison holds.
#[inline]
fn collect_cmp_nonzero(
    f: &SsaFn,
    nz: &BlockNonZero,
    pr_bi: usize,
    ty: Ty,
    eff_op: ICmpOp,
    lhs: Val,
    rhs: Val,
    emit: &mut impl FnMut(Val),
) {
    let lhs_ok = f.val_ty(lhs).bytes() == ty.bytes();
    let rhs_ok = f.val_ty(rhs).bytes() == ty.bytes();
    match eff_op {
        ICmpOp::UGt => {
            if lhs_ok {
                emit(lhs);
            }
        }
        ICmpOp::ULt => {
            if rhs_ok {
                emit(rhs);
            }
        }
        ICmpOp::Eq => {
            if lhs_ok && rhs_ok {
                if nz.known(pr_bi, lhs) {
                    emit(rhs);
                }
                if nz.known(pr_bi, rhs) {
                    emit(lhs);
                }
            }
        }
        ICmpOp::UGe => {
            if lhs_ok && rhs_ok && nz.known(pr_bi, rhs) {
                emit(lhs);
            }
        }
        ICmpOp::ULe => {
            if lhs_ok && rhs_ok && nz.known(pr_bi, lhs) {
                emit(rhs);
            }
        }
        _ => {}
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
    let mut cond_def: Vec<NzCondDef> = vec![NzCondDef::None; nv];
    let mut is_01_bool: Vec<bool> = vec![false; nv];
    for &b in &dom.rpo {
        for inst in &f.blocks[b.index()].insts {
            match *inst {
                Inst::Copy { dst, src, .. } => {
                    root[dst.index()] = root[src.index()];
                    cond_def[dst.index()] = cond_def[src.index()];
                    is_01_bool[dst.index()] = is_01_bool[src.index()];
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
                Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                    cond_def[dst.index()] = NzCondDef::ICmpImm(ty, op, lhs, imm);
                    is_01_bool[dst.index()] = true;
                }
                Inst::ICmp { dst, ty, op, lhs, rhs } => {
                    cond_def[dst.index()] = NzCondDef::ICmp(ty, op, lhs, rhs);
                    is_01_bool[dst.index()] = true;
                }
                Inst::IntBin { dst, op: IntBinOp::And, lhs, rhs, .. } => {
                    cond_def[dst.index()] = NzCondDef::And(lhs, rhs);
                    is_01_bool[dst.index()] = is_01_bool[lhs.index()] && is_01_bool[rhs.index()];
                }
                Inst::IntBin { dst, op: IntBinOp::Or, lhs, rhs, .. } => {
                    cond_def[dst.index()] = NzCondDef::Or(lhs, rhs);
                    is_01_bool[dst.index()] = is_01_bool[lhs.index()] && is_01_bool[rhs.index()];
                }
                Inst::IntBinImm { dst, ty: Ty::I8, op: IntBinOp::Xor, lhs, imm: 1 } if is_01_bool[lhs.index()] => {
                    cond_def[dst.index()] = NzCondDef::NotBool(lhs);
                    is_01_bool[dst.index()] = true;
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
        if nz.known(pr.index(), v) {
            return true;
        }
        let vr = root[v.index()];
        let v_bytes = f.val_ty(v).bytes();
        let mut proved = false;
        let mut check = |cand: Val| {
            if cand == v || (root[cand.index()] == vr && f.val_ty(cand).bytes() == v_bytes) {
                proved = true;
            }
        };
        match f.blocks[pr.index()].term {
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                if f.val_ty(lhs).bytes() == ty.bytes() && branch_proves_nonzero(ty, op, imm, then_bb, else_bb, b) {
                    check(lhs);
                }
            }
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } if then_bb != else_bb => {
                if then_bb == b {
                    collect_cmp_nonzero(f, nz, pr.index(), ty, op, lhs, rhs, &mut check);
                } else if else_bb == b {
                    collect_cmp_nonzero(f, nz, pr.index(), ty, op.invert(), lhs, rhs, &mut check);
                }
            }
            Terminator::Switch { val, ref cases, default, .. } => {
                let zero_target = cases.iter().find(|&&(k, _)| k == 0).map_or(default, |&(_, t)| t);
                if zero_target != b {
                    check(val);
                }
            }
            Terminator::BrIf { cond, then_bb, else_bb } if then_bb != else_bb => {
                if then_bb == b {
                    collect_cond_nonzero(f, &cond_def, nz, pr.index(), cond, true, 4, &mut check);
                } else if else_bb == b {
                    collect_cond_nonzero(f, &cond_def, nz, pr.index(), cond, false, 4, &mut check);
                }
            }
            _ => {}
        }
        proved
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
            // Single-predecessor branch edge facts (`BrICmpImm`, `BrICmp`, `Switch`, `BrIf` incl. `And`/`Or`!).
            // Never apply to entry block `bi == 0` (which has an implicit function-entry predecessor edge!).
            if bi != 0 && preds[bi].len() == 1 {
                let p = preds[bi][0];
                let mut edge_vals: [Val; 8] = [Val(0); 8];
                let mut n_edge = 0usize;
                let mut push_edge = |v: Val| {
                    if n_edge < edge_vals.len() {
                        edge_vals[n_edge] = v;
                        n_edge += 1;
                    }
                };
                match f.blocks[p.index()].term {
                    Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb }
                        if f.val_ty(lhs).bytes() == ty.bytes()
                            && branch_proves_nonzero(ty, op, imm, then_bb, else_bb, b) =>
                    {
                        push_edge(lhs);
                    }
                    Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } if then_bb != else_bb => {
                        if then_bb == b {
                            collect_cmp_nonzero(f, &nz, p.index(), ty, op, lhs, rhs, &mut push_edge);
                        } else if else_bb == b {
                            collect_cmp_nonzero(f, &nz, p.index(), ty, op.invert(), lhs, rhs, &mut push_edge);
                        }
                    }
                    Terminator::Switch { val, ref cases, default, .. } => {
                        let zero_target = cases.iter().find(|&&(k, _)| k == 0).map_or(default, |&(_, t)| t);
                        if zero_target != b {
                            push_edge(val);
                        }
                    }
                    Terminator::BrIf { cond, then_bb, else_bb } if then_bb != else_bb => {
                        if then_bb == b {
                            collect_cond_nonzero(f, &cond_def, &nz, p.index(), cond, true, 4, &mut push_edge);
                        } else if else_bb == b {
                            collect_cond_nonzero(f, &cond_def, &nz, p.index(), cond, false, 4, &mut push_edge);
                        }
                    }
                    _ => {}
                }
                for &v in &edge_vals[..n_edge] {
                    nz.prove(bi, true, v);
                    let rv = root[v.index()];
                    if rv != v && f.val_ty(rv).bytes() == f.val_ty(v).bytes() {
                        nz.prove(bi, true, rv);
                    }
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
                    Inst::StackAddr { dst, .. }
                    | Inst::GlobalAddr {
                        dst,
                        kind: GlobalKind::Data(_) | GlobalKind::Rodata(_) | GlobalKind::Func(_) | GlobalKind::Tls(_),
                    }
                    | Inst::ParamAddr { dst, .. } => {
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
    if tval == x && let Some(DefInfo::Const(ck_raw)) = defs.get(fval.index()).copied() {
        let ck = ck_raw & mask;
        if ck == km {
            return match op {
                ICmpOp::ULt | ICmpOp::ULe => Some(MinMaxImm::UMin(x, km)),
                ICmpOp::UGt | ICmpOp::UGe => Some(MinMaxImm::UMax(x, km)),
                ICmpOp::SLt | ICmpOp::SLe => Some(MinMaxImm::SMin(x, crate::sccp::sext_i64(ty, km))),
                ICmpOp::SGt | ICmpOp::SGe => Some(MinMaxImm::SMax(x, crate::sccp::sext_i64(ty, km))),
                _ => None,
            };
        }
        // `Select(x <=u k, x, k + 1) == umin(x, k + 1)` (e.g. `tracing::LevelFilter::from_usize`: `x <= 4 ? x : 5`)!
        if op == ICmpOp::ULe && km < mask && ck == km + 1 {
            return Some(MinMaxImm::UMin(x, ck));
        }
        if op == ICmpOp::UGe && km > 0 && ck == km - 1 {
            return Some(MinMaxImm::UMax(x, ck));
        }
    }
    if fval == x && let Some(DefInfo::Const(ck_raw)) = defs.get(tval.index()).copied() {
        let ck = ck_raw & mask;
        if ck == km {
            return match op {
                ICmpOp::UGt | ICmpOp::UGe => Some(MinMaxImm::UMin(x, km)),
                ICmpOp::ULt | ICmpOp::ULe => Some(MinMaxImm::UMax(x, km)),
                ICmpOp::SGt | ICmpOp::SGe => Some(MinMaxImm::SMin(x, crate::sccp::sext_i64(ty, km))),
                ICmpOp::SLt | ICmpOp::SLe => Some(MinMaxImm::SMax(x, crate::sccp::sext_i64(ty, km))),
                _ => None,
            };
        }
        if op == ICmpOp::UGt && km < mask && ck == km + 1 {
            return Some(MinMaxImm::UMin(x, ck));
        }
        if op == ICmpOp::ULt && km > 0 && ck == km - 1 {
            return Some(MinMaxImm::UMax(x, ck));
        }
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

/// `x` and `k`, if `lhs op rhs` is `x` rotated right by `k`: `(x >> k) | (x << (bits - k))`, also with `^` or `+`.
fn rotation(ty: Ty, op: IntBinOp, lhs: Val, rhs: Val, defs: &[DefInfo]) -> Option<(Val, u64)> {
    if !matches!(op, IntBinOp::Or | IntBinOp::Xor | IntBinOp::Add) || !matches!(ty, Ty::I32 | Ty::I64) {
        return None;
    }
    let shift = |v: Val| match defs[v.index()] {
        DefInfo::BinImm(t, op @ (IntBinOp::Shl | IntBinOp::LShr), x, k) if t == ty => Some((op, x, k)),
        _ => None,
    };
    let ((a, x, j), (b, y, k)) = (shift(lhs)?, shift(rhs)?);
    let whole = x == y && a != b && j > 0 && k > 0 && j + k == ty.bits() as u64;
    whole.then_some((x, if a == IntBinOp::LShr { j } else { k }))
}

/// Compact pre-scanned def table for `(h & (len - 1)) <u len <==> len != 0` and `(h & mask) <=u mask`
/// (handles both direct `idx = h & (len - 1)` AND loop-carried `Phi(h & mask, (idx + step) & mask)`!).
#[derive(Clone, Copy)]
enum MaskDef {
    None,
    And(Ty, Val, Val),
    MinusOne(Ty, Val),
    Phi(u32, u32),
}

#[inline]
fn is_len_minus_one(v: Val, len: Val, ty: Ty, mask_defs: &[MaskDef], defs: &[DefInfo]) -> bool {
    let full = ty.mask_u64();
    match defs.get(v.index()).copied() {
        Some(DefInfo::BinImm(mty, IntBinOp::Sub, x, 1)) if mty == ty && x == len => return true,
        Some(DefInfo::BinImm(mty, IntBinOp::Add, x, k)) if mty == ty && x == len && (k & full) == full => return true,
        _ => {}
    }
    matches!(mask_defs.get(v.index()).copied(), Some(MaskDef::MinusOne(mty, x)) if mty == ty && x == len)
}

fn is_masked_by_minus_one(
    v: Val,
    len: Val,
    ty: Ty,
    f: &SsaFn,
    mask_defs: &[MaskDef],
    defs: &[DefInfo],
    depth: u8,
) -> bool {
    let and_pair = match defs.get(v.index()).copied() {
        Some(DefInfo::And(aty, a, b)) if aty == ty => Some((a, b)),
        _ => match mask_defs.get(v.index()).copied() {
            Some(MaskDef::And(aty, a, b)) if aty == ty => Some((a, b)),
            _ => None,
        },
    };
    if let Some((a, b)) = and_pair {
        return is_len_minus_one(a, len, ty, mask_defs, defs)
            || is_len_minus_one(b, len, ty, mask_defs, defs);
    }
    if depth < 2
        && let Some(MaskDef::Phi(pbi, pi)) = mask_defs.get(v.index()).copied()
        && let Some(phi) = f.blocks.get(pbi as usize).and_then(|b| b.phis.get(pi as usize))
    {
        let mut saw_non_self = false;
        for &(_, arg) in &phi.args {
            if arg == v {
                continue;
            }
            saw_non_self = true;
            if !is_masked_by_minus_one(arg, len, ty, f, mask_defs, defs, depth + 1) {
                return false;
            }
        }
        return saw_non_self;
    }
    false
}

fn is_masked_by_val(
    v: Val,
    mask_v: Val,
    ty: Ty,
    f: &SsaFn,
    mask_defs: &[MaskDef],
    defs: &[DefInfo],
    depth: u8,
) -> bool {
    let and_pair = match defs.get(v.index()).copied() {
        Some(DefInfo::And(aty, a, b)) if aty == ty => Some((a, b)),
        _ => match mask_defs.get(v.index()).copied() {
            Some(MaskDef::And(aty, a, b)) if aty == ty => Some((a, b)),
            _ => None,
        },
    };
    if let Some((a, b)) = and_pair {
        return a == mask_v || b == mask_v;
    }
    if depth < 2
        && let Some(MaskDef::Phi(pbi, pi)) = mask_defs.get(v.index()).copied()
        && let Some(phi) = f.blocks.get(pbi as usize).and_then(|b| b.phis.get(pi as usize))
    {
        let mut saw_non_self = false;
        for &(_, arg) in &phi.args {
            if arg == v {
                continue;
            }
            saw_non_self = true;
            if !is_masked_by_val(arg, mask_v, ty, f, mask_defs, defs, depth + 1) {
                return false;
            }
        }
        return saw_non_self;
    }
    false
}

enum MaskedCmpFold {
    /// Fold directly to boolean constant (`0` or `1`).
    Const(u64),
    /// Fold to `len != 0` (`is_ne = true`) or `len == 0` (`is_ne = false`).
    LenZeroCheck { len: Val, is_ne: bool },
}

/// Exact universal unsigned masked-index identities:
/// 1. `(h & (len - 1)) <u len <==> len != 0` (sound for ALL `h, len`, including `len == 0` and non-pow2 `len`!)
/// 2. `(h & mask) <=u mask == true` and `(h & mask) >u mask == false` (sound for ALL `h, mask`!)
fn fold_icmp_masked_bound(
    ty: Ty,
    op: ICmpOp,
    lhs: Val,
    rhs: Val,
    f: &SsaFn,
    mask_defs: &[MaskDef],
    defs: &[DefInfo],
) -> Option<MaskedCmpFold> {
    if !ty.is_scalar_gpr() || ty.bits() < 8 {
        return None;
    }
    match op {
        ICmpOp::ULt => {
            if is_masked_by_minus_one(lhs, rhs, ty, f, mask_defs, defs, 0) {
                return Some(MaskedCmpFold::LenZeroCheck { len: rhs, is_ne: true });
            }
            if is_masked_by_val(rhs, lhs, ty, f, mask_defs, defs, 0) {
                return Some(MaskedCmpFold::Const(0));
            }
        }
        ICmpOp::UGe => {
            if is_masked_by_minus_one(lhs, rhs, ty, f, mask_defs, defs, 0) {
                return Some(MaskedCmpFold::LenZeroCheck { len: rhs, is_ne: false });
            }
            if is_masked_by_val(rhs, lhs, ty, f, mask_defs, defs, 0) {
                return Some(MaskedCmpFold::Const(1));
            }
        }
        ICmpOp::UGt => {
            if is_masked_by_minus_one(rhs, lhs, ty, f, mask_defs, defs, 0) {
                return Some(MaskedCmpFold::LenZeroCheck { len: lhs, is_ne: true });
            }
            if is_masked_by_val(lhs, rhs, ty, f, mask_defs, defs, 0) {
                return Some(MaskedCmpFold::Const(0));
            }
        }
        ICmpOp::ULe => {
            if is_masked_by_minus_one(rhs, lhs, ty, f, mask_defs, defs, 0) {
                return Some(MaskedCmpFold::LenZeroCheck { len: lhs, is_ne: false });
            }
            if is_masked_by_val(lhs, rhs, ty, f, mask_defs, defs, 0) {
                return Some(MaskedCmpFold::Const(1));
            }
        }
        _ => {}
    }
    None
}

#[inline]
fn sync_ic_vals(n: usize, defs: &mut Vec<DefInfo>, use_cnt: &mut Vec<u32>, repl: &mut Vec<Val>) {
    defs.resize(n, DefInfo::None);
    use_cnt.resize(n, 1);
    while repl.len() < n {
        let idx = repl.len() as u32;
        repl.push(Val(idx));
    }
}

/// Wave 133: Folds `Load`/`Store`/`VecLoad`/`VecStore` through transparent 64-bit `Bitcast(Ptr <-> I64)` and
/// `IntBinImm(Add|Sub, base, imm)` directly into the instruction's displacement `off` when the resulting offset
/// fits ARM64's unscaled `[-256, 255]` (`ldur`/`stur`) or scaled unsigned `[0, 4095 * bytes]` addressing mode.
#[inline]
fn try_fold_mem_imm_off(ty: Ty, ptr: Val, off: i32, defs: &[DefInfo], val_ty: &[Ty]) -> Option<(Val, i32)> {
    let mut cur = ptr;
    for _ in 0..3 {
        if let Some(DefInfo::Bitcast(inner)) = defs.get(cur.index()).copied()
            && matches!(val_ty.get(inner.index()).copied(), Some(Ty::Ptr | Ty::I64))
        {
            cur = inner;
        } else {
            break;
        }
    }
    let DefInfo::BinImm(bty, op @ (IntBinOp::Add | IntBinOp::Sub), base, imm) = defs.get(cur.index()).copied()? else {
        return None;
    };
    if !matches!(bty, Ty::Ptr | Ty::I64) || !matches!(val_ty.get(base.index()).copied(), Some(Ty::Ptr | Ty::I64)) {
        return None;
    }
    let delta: i64 = match op {
        IntBinOp::Add => imm as i64,
        IntBinOp::Sub => (imm as i64).checked_neg()?,
        _ => return None,
    };
    let new_off = i32::try_from((off as i64).checked_add(delta)?).ok()?;
    let bytes = ty.bytes();
    let fits = (-256..=255).contains(&new_off)
        || (new_off >= 0
            && bytes > 0
            && ((new_off as u32) & (bytes - 1)) == 0
            && ((new_off as u32) >> ty.log2()) < 4096);
    fits.then_some((base, new_off))
}

fn instcombine_pass(f: &mut SsaFn, opt_mode: u8, dom: &DomTree, preds: &[Vec<BlockId>]) -> (bool, bool) {
    with_gvn_scratch(|scratch| {
    let rpo = &dom.rpo;
    let nv = f.val_ty.len();
    let mut use_cnt = std::mem::take(&mut scratch.ic_use_cnt);
    use_cnt.clear();
    use_cnt.resize(nv, 0u32);
    let mut pre_const_one = std::mem::take(&mut scratch.ic_pre_const_one);
    pre_const_one.clear();
    pre_const_one.resize(nv, false);
    let mut mask_defs = std::mem::take(&mut scratch.ic_mask_defs);
    mask_defs.clear();
    mask_defs.resize(nv, MaskDef::None);
    for &b in rpo {
        let bi = b.index();
        let blk = &f.blocks[bi];
        for (pi, phi) in blk.phis.iter().enumerate() {
            mask_defs[phi.dst.index()] = MaskDef::Phi(bi as u32, pi as u32);
            for &(_, v) in &phi.args {
                use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1);
            }
        }
        for inst in &blk.insts {
            inst.for_each_use(|v| use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1));
            match *inst {
                Inst::Const { dst, ty, val } if (val & ty.mask_u64()) == 1 => {
                    pre_const_one[dst.index()] = true;
                }
                Inst::IntBin { dst, ty, op: IntBinOp::And, lhs, rhs } => {
                    mask_defs[dst.index()] = MaskDef::And(ty, lhs, rhs);
                }
                Inst::IntBin { dst, ty, op: IntBinOp::Sub, lhs, rhs } if pre_const_one[rhs.index()] => {
                    mask_defs[dst.index()] = MaskDef::MinusOne(ty, lhs);
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::Sub, lhs, imm } if (imm & ty.mask_u64()) == 1 => {
                    mask_defs[dst.index()] = MaskDef::MinusOne(ty, lhs);
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::Add, lhs, imm }
                    if ty.is_scalar_gpr() && (imm & ty.mask_u64()) == ty.mask_u64() =>
                {
                    mask_defs[dst.index()] = MaskDef::MinusOne(ty, lhs);
                }
                Inst::IntOvf {
                    dst_val,
                    ty,
                    op: crate::ir::OvfOp::SubU | crate::ir::OvfOp::SubS,
                    lhs,
                    rhs,
                    ..
                } if pre_const_one[rhs.index()] => {
                    mask_defs[dst_val.index()] = MaskDef::MinusOne(ty, lhs);
                }
                _ => {}
            }
        }
        blk.term.for_each_use(|v| use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1));
    }

    let block_nz = compute_block_nonzero(f, dom, preds);
    let mut defs = std::mem::take(&mut scratch.ic_defs);
    defs.clear();
    defs.resize(nv, DefInfo::None);
    for v in f.ret_bool_vals.iter() {
        if v.index() < nv {
            defs[v.index()] = DefInfo::Bool01;
        }
    }
    let mut repl = std::mem::take(&mut scratch.ic_repl);
    repl.clear();
    repl.extend((0..nv as u32).map(Val));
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
        // Seed `intra_nz` from single-predecessor `BrICmpImm`/`BrICmp`/`Switch` edges (catching freshly-fused
        // terminators created earlier in the same RPO pass, e.g. `Xor(ICmpImm(Eq, sz, 0), 1)`!).
        if bi != 0 && preds[bi].len() == 1 {
            let p = preds[bi][0];
            match f.blocks[p.index()].term {
                Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb }
                    if f.val_ty(lhs).bytes() == ty.bytes()
                        && branch_proves_nonzero(ty, op, imm, then_bb, else_bb, b) =>
                {
                    push_uniq_u32(&mut intra_nz, lhs.0);
                    push_uniq_u32(&mut intra_nz, strip_bc64(lhs, &defs, &f.val_ty).0);
                }
                Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } if then_bb != else_bb => {
                    let eff_op = if then_bb == b {
                        Some(op)
                    } else if else_bb == b {
                        Some(op.invert())
                    } else {
                        None
                    };
                    if let Some(eo) = eff_op {
                        if eo == ICmpOp::UGt && f.val_ty(lhs).bytes() == ty.bytes() {
                            push_uniq_u32(&mut intra_nz, lhs.0);
                            push_uniq_u32(&mut intra_nz, strip_bc64(lhs, &defs, &f.val_ty).0);
                        } else if eo == ICmpOp::ULt && f.val_ty(rhs).bytes() == ty.bytes() {
                            push_uniq_u32(&mut intra_nz, rhs.0);
                            push_uniq_u32(&mut intra_nz, strip_bc64(rhs, &defs, &f.val_ty).0);
                        }
                    }
                }
                Terminator::Switch { val, ref cases, default, .. } => {
                    let zero_target = cases.iter().find(|&&(k, _)| k == 0).map_or(default, |&(_, t)| t);
                    if zero_target != b {
                        push_uniq_u32(&mut intra_nz, val.0);
                        push_uniq_u32(&mut intra_nz, strip_bc64(val, &defs, &f.val_ty).0);
                    }
                }
                _ => {}
            }
        }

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
                        && matches!(ty, Ty::I64 | Ty::Ptr)
                        && let lhs_u = strip_bc64(lhs, &defs, &f.val_ty)
                        && let rhs_u = strip_bc64(rhs, &defs, &f.val_ty)
                        && let Some(DefInfo::Add(aty, a, b)) = defs.get(lhs_u.index()).copied()
                        && matches!(aty, Ty::I64 | Ty::Ptr)
                        && (strip_bc64(a, &defs, &f.val_ty) == rhs_u
                            || strip_bc64(b, &defs, &f.val_ty) == rhs_u)
                    {
                        let other = if strip_bc64(a, &defs, &f.val_ty) == rhs_u { b } else { a };
                        if f.val_ty(other) == ty {
                            repl[dst.index()] = other;
                            changed = true;
                            continue;
                        }
                        inst = Inst::Bitcast { dst, dst_ty: ty, src: other };
                        changed = true;
                    } else if op == IntBinOp::Sub
                        && matches!(ty, Ty::I64 | Ty::Ptr)
                        && let lhs_u = strip_bc64(lhs, &defs, &f.val_ty)
                        && let rhs_u = strip_bc64(rhs, &defs, &f.val_ty)
                        && let Some(DefInfo::PtrIdx(base, idx, scale)) = defs.get(lhs_u.index()).copied()
                        && strip_bc64(base, &defs, &f.val_ty) == rhs_u
                        && (scale == 0 || (scale < 64 && ty == Ty::I64 && f.val_ty(idx) == Ty::I64))
                    {
                        if scale == 0 {
                            if f.val_ty(idx) == ty {
                                repl[dst.index()] = idx;
                                changed = true;
                                continue;
                            }
                            inst = Inst::Bitcast { dst, dst_ty: ty, src: idx };
                        } else {
                            inst = Inst::IntBinImm {
                                dst,
                                ty: Ty::I64,
                                op: IntBinOp::Shl,
                                lhs: idx,
                                imm: scale as u64,
                            };
                        }
                        changed = true;
                    } else if op == IntBinOp::Sub
                        && let Some(DefInfo::Sub(sty, a, b)) = defs.get(rhs.index()).copied()
                        && sty == ty
                        && a == lhs
                    {
                        repl[dst.index()] = b;
                        changed = true;
                        continue;
                    } else if op == IntBinOp::Sub
                        && ty.is_scalar_gpr()
                        && let Some(c_fold) = {
                            let m = ty.mask_u64();
                            let ld = defs
                                .get(if matches!(ty, Ty::I64 | Ty::Ptr) {
                                    strip_bc64(lhs, &defs, &f.val_ty).index()
                                } else {
                                    lhs.index()
                                })
                                .copied();
                            let rd = defs
                                .get(if matches!(ty, Ty::I64 | Ty::Ptr) {
                                    strip_bc64(rhs, &defs, &f.val_ty).index()
                                } else {
                                    rhs.index()
                                })
                                .copied();
                            let ty_compat = |t: Ty| {
                                t == ty || (matches!(ty, Ty::I64 | Ty::Ptr) && matches!(t, Ty::I64 | Ty::Ptr))
                            };
                            let same_base = |a: Val, b: Val| -> bool {
                                a == b
                                    || (matches!(ty, Ty::I64 | Ty::Ptr)
                                        && strip_bc64(a, &defs, &f.val_ty)
                                            == strip_bc64(b, &defs, &f.val_ty))
                            };
                            match (ld, rd) {
                                // Wave 132: `(x + k) - x == k` and `(x - k) - x == -k` (eliminates
                                // `slice[i..i+N].try_into().unwrap()` length checks in `flate2` / `miniz_oxide`!).
                                (Some(DefInfo::BinImm(t1, IntBinOp::Add, b1, c1)), _)
                                    if ty_compat(t1) && same_base(b1, rhs) =>
                                {
                                    Some(c1 & m)
                                }
                                (Some(DefInfo::BinImm(t1, IntBinOp::Sub, b1, c1)), _)
                                    if ty_compat(t1) && same_base(b1, rhs) =>
                                {
                                    Some(c1.wrapping_neg() & m)
                                }
                                (_, Some(DefInfo::BinImm(t2, IntBinOp::Add, b2, c2)))
                                    if ty_compat(t2) && same_base(b2, lhs) =>
                                {
                                    Some(c2.wrapping_neg() & m)
                                }
                                (_, Some(DefInfo::BinImm(t2, IntBinOp::Sub, b2, c2)))
                                    if ty_compat(t2) && same_base(b2, lhs) =>
                                {
                                    Some(c2 & m)
                                }
                                (
                                    Some(DefInfo::BinImm(t1, IntBinOp::Sub, b1, c1)),
                                    Some(DefInfo::BinImm(t2, IntBinOp::Sub, b2, c2)),
                                ) if ty_compat(t1) && ty_compat(t2) && same_base(b1, b2) => {
                                    Some(c2.wrapping_sub(c1) & m)
                                }
                                (
                                    Some(DefInfo::BinImm(t1, IntBinOp::Add, b1, c1)),
                                    Some(DefInfo::BinImm(t2, IntBinOp::Sub, b2, c2)),
                                ) if t1 == ty && t2 == ty && same_base(b1, b2) => {
                                    Some(c1.wrapping_add(c2) & m)
                                }
                                (
                                    Some(DefInfo::BinImm(t1, IntBinOp::Sub, b1, c1)),
                                    Some(DefInfo::BinImm(t2, IntBinOp::Add, b2, c2)),
                                ) if t1 == ty && t2 == ty && same_base(b1, b2) => {
                                    Some(0u64.wrapping_sub(c1.wrapping_add(c2)) & m)
                                }
                                _ => None,
                            }
                        }
                    {
                        inst = Inst::Const { dst, ty, val: c_fold };
                        changed = true;
                    } else if op == IntBinOp::Add
                        && matches!(ty, Ty::I32 | Ty::I64)
                        && let Some((base_x, cond_v, inc_on_true)) = {
                            let match_bool_add = |x: Val, y: Val| -> Option<(Val, Val, bool)> {
                                if use_cnt.get(y.index()).copied().unwrap_or(0) != 1 {
                                    return None;
                                }
                                match defs.get(y.index()).copied() {
                                    Some(DefInfo::Select(c, tv, fv)) => {
                                        let tc = matches!(defs.get(tv.index()).copied(), Some(DefInfo::Const(1)));
                                        let fc = matches!(defs.get(fv.index()).copied(), Some(DefInfo::Const(0)));
                                        if tc && fc {
                                            return Some((x, c, true));
                                        }
                                        let tc0 = matches!(defs.get(tv.index()).copied(), Some(DefInfo::Const(0)));
                                        let fc1 = matches!(defs.get(fv.index()).copied(), Some(DefInfo::Const(1)));
                                        if tc0 && fc1 {
                                            return Some((x, c, false));
                                        }
                                        None
                                    }
                                    Some(DefInfo::ZExt(Ty::I8, c))
                                        if crate::alloc_opt::is_speed_o3_mode(opt_mode)
                                            && f.blocks[bi].loop_depth == 0
                                            && matches!(
                                                defs.get(c.index()).copied(),
                                                Some(DefInfo::ICmp(..) | DefInfo::ICmpImm(..))
                                            ) =>
                                    {
                                        Some((x, c, true))
                                    }
                                    _ => None,
                                }
                            };
                            match_bool_add(lhs, rhs).or_else(|| match_bool_add(rhs, lhs))
                        }
                    {
                        // Wave 122 (#B): Canonicalize `x + Select(c, 1, 0)` / `x + ZExt(ICmp)` into
                        // `Select(c, x + 1, x)` (or `Select(c, x, x + 1)`) for 1-insn ARM64 `csinc` / x64 `adc`!
                        let inc = f.new_val(ty);
                        sync_ic_vals(f.val_ty.len(), &mut defs, &mut use_cnt, &mut repl);
                        let inc_inst = Inst::IntBinImm { dst: inc, ty, op: IntBinOp::Add, lhs: base_x, imm: 1 };
                        record_def(&inc_inst, &mut defs);
                        out.push(inc_inst);
                        let (tval, fval) = if inc_on_true { (inc, base_x) } else { (base_x, inc) };
                        inst = Inst::Select { dst, ty, cond: cond_v, tval, fval };
                        changed = true;
                    } else if op == IntBinOp::Add
                        && let Some(DefInfo::Neg(nty, y)) = defs.get(rhs.index()).copied()
                        && nty == ty
                    {
                        inst = Inst::IntBin { dst, ty, op: IntBinOp::Sub, lhs, rhs: y };
                        changed = true;
                    } else if op == IntBinOp::Add
                        && let Some(DefInfo::Neg(nty, y)) = defs.get(lhs.index()).copied()
                        && nty == ty
                    {
                        inst = Inst::IntBin { dst, ty, op: IntBinOp::Sub, lhs: rhs, rhs: y };
                        changed = true;
                    } else if op == IntBinOp::Sub
                        && let Some(DefInfo::Neg(nty, y)) = defs.get(rhs.index()).copied()
                        && nty == ty
                    {
                        inst = Inst::IntBin { dst, ty, op: IntBinOp::Add, lhs, rhs: y };
                        changed = true;
                    } else if op == IntBinOp::Sub
                        && ty.is_scalar_gpr()
                        && let (
                            Some(DefInfo::BinImm(t1, IntBinOp::Add, b1, c1)),
                            Some(DefInfo::BinImm(t2, IntBinOp::Add, b2, c2)),
                        ) = (defs.get(lhs.index()).copied(), defs.get(rhs.index()).copied())
                        && t1 == ty
                        && t2 == ty
                        && b1 == b2
                    {
                        inst = Inst::Const { dst, ty, val: c1.wrapping_sub(c2) & ty.mask_u64() };
                        changed = true;
                    } else if op == IntBinOp::Sub
                        && let (Some(DefInfo::Add(t1, a1, b1)), Some(DefInfo::Add(t2, a2, b2))) =
                            (defs.get(lhs.index()).copied(), defs.get(rhs.index()).copied())
                        && t1 == ty
                        && t2 == ty
                        && let Some((nl, nr)) = if a1 == a2 {
                            Some((b1, b2))
                        } else if a1 == b2 {
                            Some((b1, a2))
                        } else if b1 == a2 {
                            Some((a1, b2))
                        } else if b1 == b2 {
                            Some((a1, a2))
                        } else {
                            None
                        }
                    {
                        inst = Inst::IntBin { dst, ty, op: IntBinOp::Sub, lhs: nl, rhs: nr };
                        changed = true;
                    } else if op == IntBinOp::Xor
                        && let Some(DefInfo::Xor(xty, a, b)) = defs.get(lhs.index()).copied()
                        && xty == ty
                        && (a == rhs || b == rhs)
                    {
                        repl[dst.index()] = if a == rhs { b } else { a };
                        changed = true;
                        continue;
                    } else if op == IntBinOp::Xor
                        && let Some(DefInfo::Xor(xty, a, b)) = defs.get(rhs.index()).copied()
                        && xty == ty
                        && (a == lhs || b == lhs)
                    {
                        repl[dst.index()] = if a == lhs { b } else { a };
                        changed = true;
                        continue;
                    } else if op == IntBinOp::Xor
                        && ty.is_scalar_gpr()
                        && let Some((cond_v, other_arm, a_val, other_on_true)) = {
                            let match_xor_sel =
                                |a: Val, sel_v: Val| -> Option<(Val, Result<Val, u64>, Val, bool)> {
                                    let DefInfo::Select(c, tv, fv) =
                                        defs.get(sel_v.index()).copied()?
                                    else {
                                        return None;
                                    };
                                    let check_arm = |arm: Val| -> Option<Result<Val, u64>> {
                                        match defs.get(arm.index()).copied() {
                                            Some(DefInfo::Xor(xty, x, y)) if xty == ty => {
                                                if x == a {
                                                    Some(Ok(y))
                                                } else if y == a {
                                                    Some(Ok(x))
                                                } else {
                                                    None
                                                }
                                            }
                                            Some(DefInfo::BinImm(xty, IntBinOp::Xor, x, k))
                                                if xty == ty && x == a =>
                                            {
                                                Some(Err(k & ty.mask_u64()))
                                            }
                                            _ => None,
                                        }
                                    };
                                    if matches!(defs.get(fv.index()).copied(), Some(DefInfo::Const(0)))
                                        && let Some(other) = check_arm(tv)
                                    {
                                        return Some((c, other, a, true));
                                    }
                                    if matches!(defs.get(tv.index()).copied(), Some(DefInfo::Const(0)))
                                        && let Some(other) = check_arm(fv)
                                    {
                                        return Some((c, other, a, false));
                                    }
                                    None
                                };
                            match_xor_sel(lhs, rhs).or_else(|| match_xor_sel(rhs, lhs))
                        }
                    {
                        // Wave 132: `a ^ Select(cond, a ^ b, 0) == Select(cond, b, a)` (collapses
                        // `miniz_oxide` branchless `min(x, 0x8000)` `eor + cmp + csel + eor` -> `cmp + csel`!).
                        let other_v = match other_arm {
                            Ok(v) => v,
                            Err(k) => {
                                let kv = f.new_val(ty);
                                sync_ic_vals(f.val_ty.len(), &mut defs, &mut use_cnt, &mut repl);
                                let ci = Inst::Const { dst: kv, ty, val: k };
                                record_def(&ci, &mut defs);
                                out.push(ci);
                                kv
                            }
                        };
                        let (tval, fval) =
                            if other_on_true { (other_v, a_val) } else { (a_val, other_v) };
                        inst = Inst::Select { dst, ty, cond: cond_v, tval, fval };
                        changed = true;
                    } else if op == IntBinOp::And
                        && ((matches!(defs.get(lhs.index()).copied(), Some(DefInfo::Or(oty, a, b)) if oty == ty && (a == rhs || b == rhs)))
                            || (matches!(defs.get(rhs.index()).copied(), Some(DefInfo::Or(oty, a, b)) if oty == ty && (a == lhs || b == lhs))))
                    {
                        let keep = if matches!(defs.get(lhs.index()).copied(), Some(DefInfo::Or(oty, a, b)) if oty == ty && (a == rhs || b == rhs)) {
                            rhs
                        } else {
                            lhs
                        };
                        repl[dst.index()] = keep;
                        changed = true;
                        continue;
                    } else if op == IntBinOp::Or
                        && ((matches!(defs.get(lhs.index()).copied(), Some(DefInfo::And(aty, a, b)) if aty == ty && (a == rhs || b == rhs)))
                            || (matches!(defs.get(rhs.index()).copied(), Some(DefInfo::And(aty, a, b)) if aty == ty && (a == lhs || b == lhs))))
                    {
                        let keep = if matches!(defs.get(lhs.index()).copied(), Some(DefInfo::And(aty, a, b)) if aty == ty && (a == rhs || b == rhs)) {
                            rhs
                        } else {
                            lhs
                        };
                        repl[dst.index()] = keep;
                        changed = true;
                        continue;
                    } else if op == IntBinOp::And
                        && let Some(DefInfo::And(aty, a, b)) = defs.get(lhs.index()).copied()
                        && aty == ty
                        && (a == rhs || b == rhs)
                    {
                        repl[dst.index()] = lhs;
                        changed = true;
                        continue;
                    } else if op == IntBinOp::And
                        && let Some(DefInfo::And(aty, a, b)) = defs.get(rhs.index()).copied()
                        && aty == ty
                        && (a == lhs || b == lhs)
                    {
                        repl[dst.index()] = rhs;
                        changed = true;
                        continue;
                    } else if op == IntBinOp::Or
                        && let Some(DefInfo::Or(oty, a, b)) = defs.get(lhs.index()).copied()
                        && oty == ty
                        && (a == rhs || b == rhs)
                    {
                        repl[dst.index()] = lhs;
                        changed = true;
                        continue;
                    } else if op == IntBinOp::Or
                        && let Some(DefInfo::Or(oty, a, b)) = defs.get(rhs.index()).copied()
                        && oty == ty
                        && (a == lhs || b == lhs)
                    {
                        repl[dst.index()] = rhs;
                        changed = true;
                        continue;
                    } else if ty == Ty::I8
                        && matches!(op, IntBinOp::And | IntBinOp::Or)
                        && let (
                            Some(DefInfo::ICmpImm(cty1, op1, x1, c1)),
                            Some(DefInfo::ICmpImm(cty2, op2, x2, c2)),
                        ) = (defs.get(lhs.index()).copied(), defs.get(rhs.index()).copied())
                        && cty1 == cty2
                        && x1 == x2
                        && matches!(cty1, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64)
                        && let Some(rf) = if op == IntBinOp::And {
                            intersect_icmp_imm_ranges(cty1, op1, c1, op2, c2)
                        } else {
                            intersect_icmp_imm_ranges(cty1, op1.invert(), c1, op2.invert(), c2)
                        }
                    {
                        // Wave 115: Fuse two-sided SSA range checks:
                        // `(x >= lo) & (x <= hi)` -> `(x - lo) <=u (hi - lo)`,
                        // `(x < lo) | (x > hi)` -> `(x - lo) >u (hi - lo)` (both signed & unsigned!).
                        let is_or = op == IntBinOp::Or;
                        match rf {
                            RangeFold::AlwaysFalse => {
                                inst = Inst::Const { dst, ty: Ty::I8, val: u64::from(is_or) };
                            }
                            RangeFold::AlwaysTrue => {
                                inst = Inst::Const { dst, ty: Ty::I8, val: u64::from(!is_or) };
                            }
                            RangeFold::SingleCmp(cop, k) => {
                                let final_op = if is_or { cop.invert() } else { cop };
                                inst = Inst::ICmpImm { dst, ty: cty1, op: final_op, lhs: x1, imm: k };
                            }
                            RangeFold::SubUle { lo, span } => {
                                let dv = f.new_val(cty1);
                                sync_ic_vals(f.val_ty.len(), &mut defs, &mut use_cnt, &mut repl);
                                let sub_inst = Inst::IntBinImm {
                                    dst: dv,
                                    ty: cty1,
                                    op: IntBinOp::Sub,
                                    lhs: x1,
                                    imm: lo,
                                };
                                record_def(&sub_inst, &mut defs);
                                out.push(sub_inst);
                                inst = Inst::ICmpImm {
                                    dst,
                                    ty: cty1,
                                    op: if is_or { ICmpOp::UGt } else { ICmpOp::ULe },
                                    lhs: dv,
                                    imm: span,
                                };
                            }
                        }
                        changed = true;
                    } else if let Some((src, imm)) = rotation(ty, op, lhs, rhs, &defs)
                        && use_cnt[lhs.index()] == 1
                        && use_cnt[rhs.index()] == 1
                    {
                        inst = Inst::IntBinImm { dst, ty, op: IntBinOp::Ror, lhs: src, imm };
                        changed = true;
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
                        // Wave 101: Shifted & aligned bit-slice reassembly identity fold: collapses both aligned
                        // SROA `(1B+1B+2B+4B)` chains back to `x`/`x & mask` AND unaligned shifted extractions
                        // (`((x>>8)&0xFFFF_FFFF) | (((x>>40)&0xFFFF)<<32) | (((x>>56)&0xFF)<<48)` -> `x >> 8`)!
                        let full = ty.mask_u64();
                        let l_sl = extract_shifted_bit_slice(lhs, ty, &defs, &f.val_ty, 0);
                        let r_sl = extract_shifted_bit_slice(rhs, ty, &defs, &f.val_ty, 0);
                        if let (Some((bl, rl, ml)), Some((br, rr, mr))) = (l_sl, r_sl)
                            && bl == br
                            && rl == rr
                        {
                            let comb = (ml | mr) & full;
                            if rl == 0 {
                                if comb == full {
                                    repl[dst.index()] = bl;
                                    changed = true;
                                    continue;
                                } else if is_cheap_a64_imm(ty, IntBinOp::And, comb) {
                                    inst = Inst::IntBinImm { dst, ty, op: IntBinOp::And, lhs: bl, imm: comb };
                                    changed = true;
                                }
                            } else if rl > 0 {
                                let sh = rl as u32;
                                let sh_full = full >> sh;
                                if comb == sh_full {
                                    inst = Inst::IntBinImm { dst, ty, op: IntBinOp::LShr, lhs: bl, imm: sh as u64 };
                                    changed = true;
                                } else if comb != ml && comb != mr && is_cheap_a64_imm(ty, IntBinOp::And, comb) {
                                    let sval = f.new_val(ty);
                                    sync_ic_vals(f.val_ty.len(), &mut defs, &mut use_cnt, &mut repl);
                                    repl[sval.index()] = sval;
                                    let sh_inst = Inst::IntBinImm {
                                        dst: sval,
                                        ty,
                                        op: IntBinOp::LShr,
                                        lhs: bl,
                                        imm: sh as u64,
                                    };
                                    record_def(&sh_inst, &mut defs);
                                    out.push(sh_inst);
                                    inst = Inst::IntBinImm { dst, ty, op: IntBinOp::And, lhs: sval, imm: comb };
                                    changed = true;
                                }
                            } else {
                                let ls = (-rl) as u32;
                                let sh_full = full.wrapping_shl(ls) & full;
                                if comb == sh_full {
                                    inst = Inst::IntBinImm { dst, ty, op: IntBinOp::Shl, lhs: bl, imm: ls as u64 };
                                    changed = true;
                                }
                            }
                        } else if let (Some(DefInfo::Or(oty, a, b)), Some((br, rr, mr))) =
                            (defs.get(lhs.index()).copied(), r_sl)
                            && oty == ty
                        {
                            // Collapse partial-update chain `(other | slice1) | slice2` -> `other | merged_slice`!
                            let merged = if let Some((bb, rb, mb)) =
                                extract_shifted_bit_slice(b, ty, &defs, &f.val_ty, 0)
                                && bb == br
                                && rb == rr
                            {
                                Some((a, (mb | mr) & full))
                            } else if let Some((ba, ra, ma)) = extract_shifted_bit_slice(a, ty, &defs, &f.val_ty, 0)
                                && ba == br
                                && ra == rr
                            {
                                Some((b, (ma | mr) & full))
                            } else {
                                None
                            };
                            if let Some((other, comb)) = merged {
                                if rr == 0 && comb != full && is_cheap_a64_imm(ty, IntBinOp::And, comb) {
                                    let mval = f.new_val(ty);
                                    sync_ic_vals(f.val_ty.len(), &mut defs, &mut use_cnt, &mut repl);
                                    repl[mval.index()] = mval;
                                    let mask_inst =
                                        Inst::IntBinImm { dst: mval, ty, op: IntBinOp::And, lhs: br, imm: comb };
                                    record_def(&mask_inst, &mut defs);
                                    out.push(mask_inst);
                                    inst = Inst::IntBin { dst, ty, op: IntBinOp::Or, lhs: other, rhs: mval };
                                    changed = true;
                                } else if rr > 0 && comb == (full >> (rr as u32)) {
                                    let sval = f.new_val(ty);
                                    sync_ic_vals(f.val_ty.len(), &mut defs, &mut use_cnt, &mut repl);
                                    repl[sval.index()] = sval;
                                    let sh_inst = Inst::IntBinImm {
                                        dst: sval,
                                        ty,
                                        op: IntBinOp::LShr,
                                        lhs: br,
                                        imm: rr as u64,
                                    };
                                    record_def(&sh_inst, &mut defs);
                                    out.push(sh_inst);
                                    inst = Inst::IntBin { dst, ty, op: IntBinOp::Or, lhs: other, rhs: sval };
                                    changed = true;
                                }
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
                    } else if (op == IntUnOp::Neg
                        && matches!(defs.get(src.index()).copied(), Some(DefInfo::Neg(t, _)) if t == ty))
                        || (op == IntUnOp::Not
                            && matches!(defs.get(src.index()).copied(), Some(DefInfo::Not(t, _)) if t == ty))
                        || (op == IntUnOp::Rbit
                            && matches!(defs.get(src.index()).copied(), Some(DefInfo::Rbit(t, _)) if t == ty))
                        || (op == IntUnOp::Bswap
                            && matches!(defs.get(src.index()).copied(), Some(DefInfo::Bswap(t, _)) if t == ty))
                    {
                        let inner = match defs[src.index()] {
                            DefInfo::Neg(_, x)
                            | DefInfo::Not(_, x)
                            | DefInfo::Rbit(_, x)
                            | DefInfo::Bswap(_, x) => x,
                            _ => unreachable!(),
                        };
                        repl[dst.index()] = inner;
                        changed = true;
                        continue;
                    } else if op == IntUnOp::Neg
                        && let Some(DefInfo::Sub(sty, a, b)) = defs.get(src.index()).copied()
                        && sty == ty
                    {
                        inst = Inst::IntBin { dst, ty, op: IntBinOp::Sub, lhs: b, rhs: a };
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
                    } else if matches!(op, ICmpOp::Eq | ICmpOp::Ne)
                        && let (Some(DefInfo::Add(t1, a1, b1)), Some(DefInfo::Add(t2, a2, b2))) =
                            (defs.get(lhs.index()).copied(), defs.get(rhs.index()).copied())
                        && t1 == ty
                        && t2 == ty
                        && let Some((nl, nr)) = if a1 == a2 {
                            Some((b1, b2))
                        } else if a1 == b2 {
                            Some((b1, a2))
                        } else if b1 == a2 {
                            Some((a1, b2))
                        } else if b1 == b2 {
                            Some((a1, a2))
                        } else {
                            None
                        }
                    {
                        inst = Inst::ICmp { dst, ty, op, lhs: nl, rhs: nr };
                        changed = true;
                    } else if matches!(op, ICmpOp::Eq | ICmpOp::Ne)
                        && let (Some(DefInfo::Xor(t1, a1, b1)), Some(DefInfo::Xor(t2, a2, b2))) =
                            (defs.get(lhs.index()).copied(), defs.get(rhs.index()).copied())
                        && t1 == ty
                        && t2 == ty
                        && let Some((nl, nr)) = if a1 == a2 {
                            Some((b1, b2))
                        } else if a1 == b2 {
                            Some((b1, a2))
                        } else if b1 == a2 {
                            Some((a1, b2))
                        } else if b1 == b2 {
                            Some((a1, a2))
                        } else {
                            None
                        }
                    {
                        inst = Inst::ICmp { dst, ty, op, lhs: nl, rhs: nr };
                        changed = true;
                    } else if let Some(mf) = fold_icmp_masked_bound(ty, op, lhs, rhs, f, &mask_defs, &defs) {
                        match mf {
                            MaskedCmpFold::Const(c) => {
                                inst = Inst::Const { dst, ty: Ty::I8, val: c };
                            }
                            MaskedCmpFold::LenZeroCheck { len, is_ne } => {
                                if is_known_nonzero(len, &f.val_ty, &defs, &block_nz, &intra_nz, bi, 4) {
                                    inst = Inst::Const { dst, ty: Ty::I8, val: u64::from(is_ne) };
                                } else {
                                    inst = Inst::ICmpImm {
                                        dst,
                                        ty,
                                        op: if is_ne { ICmpOp::Ne } else { ICmpOp::Eq },
                                        lhs: len,
                                        imm: 0,
                                    };
                                }
                            }
                        }
                        changed = true;
                    }
                }
                Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                    if let Some(DefInfo::Const(a)) = defs.get(lhs.index()).copied()
                        && let Some(c) = fold_icmp(ty, op, a, imm)
                    {
                        inst = Inst::Const { dst, ty: Ty::I8, val: c };
                        changed = true;
                    } else if matches!(op, ICmpOp::Eq | ICmpOp::Ne)
                        && (imm & ty.mask_u64()) == 0
                        && let Some(DefInfo::Sub(sty, a, b) | DefInfo::Xor(sty, a, b)) = defs.get(lhs.index()).copied()
                        && sty == ty
                    {
                        inst = Inst::ICmp { dst, ty, op, lhs: a, rhs: b };
                        changed = true;
                    } else if matches!(op, ICmpOp::Eq | ICmpOp::Ne)
                        && ty.is_scalar_gpr()
                        && let Some(DefInfo::BinImm(bty, bop, x, c1)) = defs.get(lhs.index()).copied()
                        && bty == ty
                        && matches!(bop, IntBinOp::Add | IntBinOp::Sub | IntBinOp::Xor)
                        && (use_cnt[lhs.index()] == 1
                            || match bop {
                                IntBinOp::Add => (imm.wrapping_sub(c1) & ty.mask_u64()) == 0,
                                IntBinOp::Sub => (imm.wrapping_add(c1) & ty.mask_u64()) == 0,
                                IntBinOp::Xor => ((imm ^ c1) & ty.mask_u64()) == 0,
                                _ => false,
                            })
                    {
                        let new_imm = match bop {
                            IntBinOp::Add => imm.wrapping_sub(c1) & ty.mask_u64(),
                            IntBinOp::Sub => imm.wrapping_add(c1) & ty.mask_u64(),
                            IntBinOp::Xor => (imm ^ c1) & ty.mask_u64(),
                            _ => unreachable!(),
                        };
                        inst = Inst::ICmpImm { dst, ty, op, lhs: x, imm: new_imm };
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
                                let min_nz = match defs.get(cur_lhs.index()).copied() {
                                    Some(DefInfo::BinImm(sty, IntBinOp::Shl, _, sh))
                                        if sty == cur_ty && cur_ty.is_scalar_gpr() && sh < cur_ty.bits() as u64 =>
                                    {
                                        1u64 << sh
                                    }
                                    _ => 1u64,
                                };
                                match cur_op {
                                    ICmpOp::Eq if cur_imm < min_nz => {
                                        folded_const = Some(0);
                                        break;
                                    }
                                    ICmpOp::Ne if cur_imm < min_nz => {
                                        folded_const = Some(1);
                                        break;
                                    }
                                    ICmpOp::ULt if cur_imm <= min_nz => {
                                        folded_const = Some(0);
                                        break;
                                    }
                                    ICmpOp::ULe if cur_imm < min_nz => {
                                        folded_const = Some(0);
                                        break;
                                    }
                                    ICmpOp::UGe if cur_imm <= min_nz => {
                                        folded_const = Some(1);
                                        break;
                                    }
                                    ICmpOp::UGt if cur_imm < min_nz => {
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
                            if let Some((nop, orig, nimm)) =
                                simplify_range_guarded_select_cmp(cur_op, cur_lhs, cur_imm, cur_ty, &defs)
                            {
                                cur_op = nop;
                                cur_lhs = orig;
                                cur_imm = nimm;
                                simplified = true;
                                continue;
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
                        // Wave 122 (#B): Unwrap `Xor(bool01, 1)` on `Select` condition by swapping arms
                        // (kills `eor #1` and exposes `Select(c, x, x + 1)` directly to ARM64 `csinc` / x64 `adc`!).
                        if let Some(DefInfo::BinImm(Ty::I8, IntBinOp::Xor, inner, 1)) =
                            defs.get(cur_cond.index()).copied()
                            && f.val_ty(inner) == Ty::I8
                            && is_bool01(inner, &defs, 4)
                        {
                            cur_cond = inner;
                            std::mem::swap(&mut cur_tval, &mut cur_fval);
                            sel_changed = true;
                            continue;
                        }
                        // Wave 103 / Wave 128: Collapse nested same-condition / inverted-condition `Select`
                        // (`Select(c, Select(c, a, _), d)` -> `Select(c, a, d)`, killing `intern_ty` & `tracing` double-`csel`!).
                        if let Some(DefInfo::Select(c2, a, b)) = defs.get(cur_tval.index()).copied() {
                            if same_icmp_cond(c2, cur_cond, &defs) {
                                cur_tval = a;
                                sel_changed = true;
                                continue;
                            } else if is_inv_cond(c2, cur_cond, &defs) {
                                cur_tval = b;
                                sel_changed = true;
                                continue;
                            }
                        }
                        if let Some(DefInfo::Select(c2, a, b)) = defs.get(cur_fval.index()).copied() {
                            if same_icmp_cond(c2, cur_cond, &defs) {
                                cur_fval = b;
                                sel_changed = true;
                                continue;
                            } else if is_inv_cond(c2, cur_cond, &defs) {
                                cur_fval = a;
                                sel_changed = true;
                                continue;
                            }
                        }
                        // Wave 115: Collapse single-use nested `Select` chains into combined boolean `And`/`Or`:
                        // `Select(c1, Select(c2, a, b), b)` -> `Select(c1 & c2, a, b)`
                        // `Select(c1, a, Select(c2, a, b))` -> `Select(c1 | c2, a, b)`
                        if f.val_ty(cur_cond) == Ty::I8 && is_bool01(cur_cond, &defs, 4) {
                            if use_cnt.get(cur_tval.index()).copied().unwrap_or(0) == 1
                                && let Some(DefInfo::Select(c2, a, b)) = defs.get(cur_tval.index()).copied()
                                && b == cur_fval
                                && f.val_ty(c2) == Ty::I8
                                && is_bool01(c2, &defs, 4)
                            {
                                let ac = f.new_val(Ty::I8);
                                sync_ic_vals(f.val_ty.len(), &mut defs, &mut use_cnt, &mut repl);
                                let and_inst = Inst::IntBin {
                                    dst: ac,
                                    ty: Ty::I8,
                                    op: IntBinOp::And,
                                    lhs: cur_cond,
                                    rhs: c2,
                                };
                                record_def(&and_inst, &mut defs);
                                out.push(and_inst);
                                cur_cond = ac;
                                cur_tval = a;
                                sel_changed = true;
                                continue;
                            }
                            if use_cnt.get(cur_fval.index()).copied().unwrap_or(0) == 1
                                && let Some(DefInfo::Select(c2, a, b)) = defs.get(cur_fval.index()).copied()
                                && a == cur_tval
                                && f.val_ty(c2) == Ty::I8
                                && is_bool01(c2, &defs, 4)
                            {
                                let oc = f.new_val(Ty::I8);
                                sync_ic_vals(f.val_ty.len(), &mut defs, &mut use_cnt, &mut repl);
                                let or_inst = Inst::IntBin {
                                    dst: oc,
                                    ty: Ty::I8,
                                    op: IntBinOp::Or,
                                    lhs: cur_cond,
                                    rhs: c2,
                                };
                                record_def(&or_inst, &mut defs);
                                out.push(or_inst);
                                cur_cond = oc;
                                cur_fval = b;
                                sel_changed = true;
                                continue;
                            }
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
                                        sync_ic_vals(f.val_ty.len(), &mut defs, &mut use_cnt, &mut repl);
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
                                        sync_ic_vals(f.val_ty.len(), &mut defs, &mut use_cnt, &mut repl);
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
                            sync_ic_vals(f.val_ty.len(), &mut defs, &mut use_cnt, &mut repl);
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
                            sync_ic_vals(f.val_ty.len(), &mut defs, &mut use_cnt, &mut repl);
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
                                sync_ic_vals(f.val_ty.len(), &mut defs, &mut use_cnt, &mut repl);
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
                Inst::VecSplat { dst, elem, src } => {
                    if let Some(DefInfo::Const(c)) = defs.get(src.index()).copied()
                        && let Some(w) = splat_int_const_u64(elem, c)
                    {
                        inst = Inst::VecConst { dst, lo: w, hi: w };
                        changed = true;
                    } else if elem == VecElem::I64
                        && let Some(DefInfo::VecExtract(VecElem::I64, vec, 0)) = defs.get(src.index()).copied()
                        && is_vec_dup64(&defs, vec)
                    {
                        repl[dst.index()] = vec;
                        changed = true;
                        continue;
                    }
                }
                Inst::VecInsert { dst, elem, vec, lane, val } => {
                    if elem == VecElem::I64
                        && lane <= 1
                        && let (Some(DefInfo::VecConst(lo, hi)), Some(DefInfo::Const(c))) =
                            (defs.get(vec.index()).copied(), defs.get(val.index()).copied())
                    {
                        inst = Inst::VecConst {
                            dst,
                            lo: if lane == 0 { c } else { lo },
                            hi: if lane == 1 { c } else { hi },
                        };
                        changed = true;
                    } else if let Some(DefInfo::VecExtract(e1, v1, l1)) = defs.get(val.index()).copied()
                        && e1 == elem
                        && l1 == lane
                    {
                        // No-op lane reinsert: `VecInsert(elem, v, l, VecExtract(elem, v, l)) -> v`.
                        if v1 == vec {
                            repl[dst.index()] = vec;
                            changed = true;
                            continue;
                        }
                        // Identity 2-lane 64-bit vector reassembly (`base64-simd` `encode_simd<SSSE3>` / `glam`):
                        // `VecInsert(I64|F64, VecInsert(_, 0|1, VecExtract(v, 0|1)), 1|0, VecExtract(v, 1|0)) -> v`,
                        // and `VecInsert(I64|F64, VecSplat(VecExtract(v, 0|1)), 1|0, VecExtract(v, 1|0)) -> v`!
                        if matches!(elem, VecElem::I64 | VecElem::F64) && lane <= 1 {
                            let other = 1 - lane;
                            let other_src = match defs.get(vec.index()).copied() {
                                Some(DefInfo::VecInsert(e0, _, l0, val0)) if e0 == elem && l0 == other => Some(val0),
                                Some(DefInfo::VecSplat(e0, val0)) if e0 == elem => Some(val0),
                                _ => None,
                            };
                            if let Some(val0) = other_src
                                && let Some(DefInfo::VecExtract(e0x, v0, l0x)) = defs.get(val0.index()).copied()
                                && e0x == elem
                                && v0 == v1
                                && l0x == other
                            {
                                repl[dst.index()] = v1;
                                changed = true;
                                continue;
                            }
                        }
                    }
                }
                Inst::VecExtract { dst, dst_ty, elem, vec, lane } => {
                    match defs.get(vec.index()).copied() {
                        Some(DefInfo::VecConst(lo, hi))
                            if dst_ty.is_scalar_gpr() && !elem.is_float() && lane < elem.lanes() =>
                        {
                            let full = u128::from(lo) | (u128::from(hi) << 64);
                            let val = ((full >> ((lane as u32) * elem.bits())) as u64) & dst_ty.mask_u64();
                            inst = Inst::Const { dst, ty: dst_ty, val };
                            changed = true;
                        }
                        Some(DefInfo::VecInsert(e1, base, l1, val1)) if e1 == elem => {
                            if l1 == lane && f.val_ty(val1) == dst_ty {
                                repl[dst.index()] = val1;
                                changed = true;
                                continue;
                            } else if l1 != lane {
                                inst = Inst::VecExtract { dst, dst_ty, elem, vec: base, lane };
                                changed = true;
                            }
                        }
                        Some(DefInfo::VecSplat(e1, src)) if e1 == elem && f.val_ty(src) == dst_ty => {
                            repl[dst.index()] = src;
                            changed = true;
                            continue;
                        }
                        _ => {}
                    }
                }
                Inst::VecBin { dst, elem, op, lhs, rhs } => {
                    let lc = match defs.get(lhs.index()).copied() {
                        Some(DefInfo::VecConst(lo, hi)) => Some((lo, hi)),
                        _ => None,
                    };
                    let rc = match defs.get(rhs.index()).copied() {
                        Some(DefInfo::VecConst(lo, hi)) => Some((lo, hi)),
                        _ => None,
                    };
                    if let (Some((al, ah)), Some((bl, bh))) = (lc, rc)
                        && let Some((lo, hi)) = fold_vec_bin_const(elem, op, al, ah, bl, bh)
                    {
                        inst = Inst::VecConst { dst, lo, hi };
                        changed = true;
                    } else if lhs == rhs {
                        match op {
                            VecBinOp::Xor
                            | VecBinOp::Sub
                            | VecBinOp::AbsDiffU
                            | VecBinOp::AbsDiffS
                            | VecBinOp::SubSatS
                            | VecBinOp::SubSatU => {
                                inst = Inst::VecConst { dst, lo: 0, hi: 0 };
                                changed = true;
                            }
                            VecBinOp::And
                            | VecBinOp::Or
                            | VecBinOp::MinS
                            | VecBinOp::MinU
                            | VecBinOp::MaxS
                            | VecBinOp::MaxU
                            | VecBinOp::AvgU => {
                                repl[dst.index()] = lhs;
                                changed = true;
                                continue;
                            }
                            VecBinOp::CmEq | VecBinOp::CmGeS | VecBinOp::CmGeU if !elem.is_float() => {
                                inst = Inst::VecConst { dst, lo: u64::MAX, hi: u64::MAX };
                                changed = true;
                            }
                            VecBinOp::CmGtS | VecBinOp::CmLtS | VecBinOp::CmGtU if !elem.is_float() => {
                                inst = Inst::VecConst { dst, lo: 0, hi: 0 };
                                changed = true;
                            }
                            _ => {}
                        }
                    } else {
                        let l0 = lc == Some((0, 0));
                        let r0 = rc == Some((0, 0));
                        let l1 = lc == Some((u64::MAX, u64::MAX));
                        let r1 = rc == Some((u64::MAX, u64::MAX));
                        match op {
                            VecBinOp::And if l0 || r0 => {
                                inst = Inst::VecConst { dst, lo: 0, hi: 0 };
                                changed = true;
                            }
                            VecBinOp::And if r1 => {
                                repl[dst.index()] = lhs;
                                changed = true;
                                continue;
                            }
                            VecBinOp::And if l1 => {
                                repl[dst.index()] = rhs;
                                changed = true;
                                continue;
                            }
                            VecBinOp::Or if l1 || r1 => {
                                inst = Inst::VecConst { dst, lo: u64::MAX, hi: u64::MAX };
                                changed = true;
                            }
                            VecBinOp::Or | VecBinOp::Xor | VecBinOp::Add | VecBinOp::AddSatS | VecBinOp::AddSatU
                                if r0 =>
                            {
                                repl[dst.index()] = lhs;
                                changed = true;
                                continue;
                            }
                            VecBinOp::Or | VecBinOp::Xor | VecBinOp::Add | VecBinOp::AddSatS | VecBinOp::AddSatU
                                if l0 =>
                            {
                                repl[dst.index()] = rhs;
                                changed = true;
                                continue;
                            }
                            VecBinOp::Sub | VecBinOp::SubSatS | VecBinOp::SubSatU if r0 => {
                                repl[dst.index()] = lhs;
                                changed = true;
                                continue;
                            }
                            VecBinOp::Mul if l0 || r0 => {
                                inst = Inst::VecConst { dst, lo: 0, hi: 0 };
                                changed = true;
                            }
                            _ => {}
                        }
                    }
                }
                Inst::VecUn { dst, op, src, .. } => match op {
                    VecUnOp::Not => match defs.get(src.index()).copied() {
                        Some(DefInfo::VecConst(lo, hi)) => {
                            inst = Inst::VecConst { dst, lo: !lo, hi: !hi };
                            changed = true;
                        }
                        Some(DefInfo::VecNot(inner)) => {
                            repl[dst.index()] = inner;
                            changed = true;
                            continue;
                        }
                        _ => {}
                    },
                    VecUnOp::ShlImm(0) | VecUnOp::SShrImm(0) | VecUnOp::UShrImm(0) => {
                        repl[dst.index()] = src;
                        changed = true;
                        continue;
                    }
                    _ => {}
                },
                Inst::VecBsl { dst, mask, tval, fval } => {
                    if tval == fval {
                        repl[dst.index()] = tval;
                        changed = true;
                        continue;
                    }
                    match defs.get(mask.index()).copied() {
                        Some(DefInfo::VecConst(0, 0)) => {
                            repl[dst.index()] = fval;
                            changed = true;
                            continue;
                        }
                        Some(DefInfo::VecConst(u64::MAX, u64::MAX)) => {
                            repl[dst.index()] = tval;
                            changed = true;
                            continue;
                        }
                        Some(DefInfo::VecConst(ml, mh)) => {
                            if let (Some(DefInfo::VecConst(tl, th)), Some(DefInfo::VecConst(fl, fh))) =
                                (defs.get(tval.index()).copied(), defs.get(fval.index()).copied())
                            {
                                inst = Inst::VecConst {
                                    dst,
                                    lo: (tl & ml) | (fl & !ml),
                                    hi: (th & mh) | (fh & !mh),
                                };
                                changed = true;
                            }
                        }
                        _ => {}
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
                // An index that is known by now: `a[i]` in a loop that is unrolled.
                Inst::LoadIdx { dst, ty, base, idx, scale } => {
                    if let Some(DefInfo::Const(c)) = defs.get(idx.index()).copied()
                        && c < 1 << 24
                    {
                        inst = Inst::Load { dst, ty, ptr: base, off: (c << scale) as i32 };
                        changed = true;
                    }
                }
                Inst::StoreIdx { ty, base, idx, scale, val } => {
                    if let Some(DefInfo::Const(c)) = defs.get(idx.index()).copied()
                        && c < 1 << 24
                    {
                        inst = Inst::Store { ty, ptr: base, off: (c << scale) as i32, val };
                        changed = true;
                    }
                }
                Inst::Load { dst, ty, ptr, off } => {
                    let mut folded = false;
                    if off == 0 {
                        if let Some(DefInfo::PtrIdx(base, idx, scale)) = defs.get(ptr.index()).copied()
                            && (scale == 0 || scale == ty.log2())
                        {
                            inst = Inst::LoadIdx { dst, ty, base, idx, scale };
                            changed = true;
                            folded = true;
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
                                folded = true;
                            } else if let Some(DefInfo::BinImm(_, IntBinOp::Shl, idx, s)) = defs.get(a.index()).copied()
                                && s == s_want
                            {
                                inst = Inst::LoadIdx { dst, ty, base: b, idx, scale: ty.log2() };
                                changed = true;
                                folded = true;
                            }
                        }
                    }
                    if !folded
                        && ty != Ty::I128
                        && let Some((base, new_off)) = try_fold_mem_imm_off(ty, ptr, off, &defs, &f.val_ty)
                    {
                        inst = Inst::Load { dst, ty, ptr: base, off: new_off };
                        changed = true;
                    }
                }
                Inst::Store { ty, ptr, off, val } => {
                    let mut folded = false;
                    if off == 0 {
                        if let Some(DefInfo::PtrIdx(base, idx, scale)) = defs.get(ptr.index()).copied()
                            && (scale == 0 || scale == ty.log2())
                        {
                            inst = Inst::StoreIdx { ty, base, idx, scale, val };
                            changed = true;
                            folded = true;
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
                                folded = true;
                            } else if let Some(DefInfo::BinImm(_, IntBinOp::Shl, idx, s)) = defs.get(a.index()).copied()
                                && s == s_want
                            {
                                inst = Inst::StoreIdx { ty, base: b, idx, scale: ty.log2(), val };
                                changed = true;
                                folded = true;
                            }
                        }
                    }
                    if !folded
                        && ty != Ty::I128
                        && let Some((base, new_off)) = try_fold_mem_imm_off(ty, ptr, off, &defs, &f.val_ty)
                    {
                        inst = Inst::Store { ty, ptr: base, off: new_off, val };
                        changed = true;
                    }
                }
                Inst::VecLoad { dst, ptr, off } => {
                    if let Some((base, new_off)) = try_fold_mem_imm_off(Ty::V128, ptr, off, &defs, &f.val_ty) {
                        inst = Inst::VecLoad { dst, ptr: base, off: new_off };
                        changed = true;
                    }
                }
                Inst::VecStore { ptr, off, val } => {
                    if let Some((base, new_off)) = try_fold_mem_imm_off(Ty::V128, ptr, off, &defs, &f.val_ty) {
                        inst = Inst::VecStore { ptr: base, off: new_off, val };
                        changed = true;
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
                        sync_ic_vals(f.val_ty.len(), &mut defs, &mut use_cnt, &mut repl);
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
                    // 2. Reassociate `(x op c1) op c2` when same associative op (64-bit scalar GPR only:
                    //    `Ty::I128` has `mask_u64() == u64::MAX`, so 64-bit mask/shift rewrites would wrap/truncate!).
                    if ty.is_scalar_gpr()
                        && let Some(DefInfo::BinImm(bty, bop, x, c1)) = defs.get(lhs.index()).copied()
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
                            (IntBinOp::Or, IntBinOp::And) => {
                                let m = c & mask;
                                let o = c1 & mask;
                                if (o & m) == m {
                                    inst = Inst::Const { dst, ty, val: m };
                                    changed = true;
                                } else if (o & m) == 0 {
                                    inst = Inst::IntBinImm { dst, ty, op: IntBinOp::And, lhs: x, imm: m };
                                    changed = true;
                                }
                            }
                            (IntBinOp::Shl, IntBinOp::LShr) => {
                                let s1 = (c1 & (bits as u64 - 1)) as u32;
                                let s2 = (c & (bits as u64 - 1)) as u32;
                                if s1 == s2 && s1 > 0 && s1 < bits {
                                    let keep = mask >> s1;
                                    if is_cheap_a64_imm(ty, IntBinOp::And, keep) {
                                        inst = Inst::IntBinImm { dst, ty, op: IntBinOp::And, lhs: x, imm: keep };
                                        changed = true;
                                    }
                                }
                            }
                            (IntBinOp::LShr, IntBinOp::Shl) => {
                                let s1 = (c1 & (bits as u64 - 1)) as u32;
                                let s2 = (c & (bits as u64 - 1)) as u32;
                                if s1 == s2 && s1 > 0 && s1 < bits {
                                    let keep = (mask << s1) & mask;
                                    if is_cheap_a64_imm(ty, IntBinOp::And, keep) {
                                        inst = Inst::IntBinImm { dst, ty, op: IntBinOp::And, lhs: x, imm: keep };
                                        changed = true;
                                    }
                                }
                            }
                            (IntBinOp::Shl, IntBinOp::Shl)
                            | (IntBinOp::LShr, IntBinOp::LShr)
                            | (IntBinOp::AShr, IntBinOp::AShr) => {
                                let s = (c1 & (bits as u64 - 1)) + (c & (bits as u64 - 1));
                                if s < bits as u64 {
                                    inst = Inst::IntBinImm { dst, ty, op, lhs: x, imm: s };
                                    changed = true;
                                } else if !matches!(op, IntBinOp::AShr) {
                                    inst = Inst::Const { dst, ty, val: 0 };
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
                            IntBinOp::Shl => {
                                // Wave 101: `(ZExt(Trunc(small, orig)) << sh)` -> `orig << sh` when all upper bits
                                // cleared by `ZExt(Trunc)` are shifted out (`sh + small.bits() >= ty.bits()`), and
                                // `((orig & m) << sh)` -> `orig << sh` when `m` preserves all surviving low bits!
                                let sh = (c & (bits as u64 - 1)) as u32;
                                if let Some(DefInfo::ZExt(src_ty, z_inner)) = defs.get(lhs.index()).copied()
                                    && src_ty.is_scalar_gpr()
                                    && sh + (src_ty.bits() as u32) >= bits as u32
                                    && let Some(DefInfo::Trunc(tty, orig)) = defs.get(z_inner.index()).copied()
                                    && tty == src_ty
                                    && f.val_ty.get(orig.index()).copied() == Some(ty)
                                {
                                    inst = Inst::IntBinImm { dst, ty, op: IntBinOp::Shl, lhs: orig, imm: sh as u64 };
                                    changed = true;
                                } else if ty.is_scalar_gpr()
                                    && let Some(DefInfo::BinImm(aty, IntBinOp::And, orig, am)) =
                                        defs.get(lhs.index()).copied()
                                    && aty == ty
                                    && ((am.wrapping_shl(sh)) & mask) == ((mask.wrapping_shl(sh)) & mask)
                                {
                                    inst = Inst::IntBinImm { dst, ty, op: IntBinOp::Shl, lhs: orig, imm: sh as u64 };
                                    changed = true;
                                }
                            }
                            IntBinOp::LShr => {
                                // `(lo | (hi << sh)) >> sh` -> `hi` when `lo` fits in `< sh` bits (`ZExt`/`AndImm`/`Const`)
                                // and `hi` fits in `<= ty.bits() - sh` bits (`ZExt`/`AndImm`/`LShr`!).
                                let sh = c & (bits as u64 - 1);
                                let lo_fits_under = |v: Val, sh: u64| -> bool {
                                    match defs.get(v.index()).copied() {
                                        Some(DefInfo::ZExt(lo_t, _)) => (lo_t.bits() as u64) <= sh,
                                        Some(DefInfo::BinImm(_, IntBinOp::And, _, m))
                                            if ty.is_scalar_gpr() =>
                                        {
                                            sh >= 64 || (m >> sh) == 0
                                        }
                                        Some(DefInfo::BinImm(lty, IntBinOp::LShr, _, s1))
                                            if lty == ty && ty.is_scalar_gpr() =>
                                        {
                                            (s1 & (bits as u64 - 1)).saturating_add(sh)
                                                >= bits as u64
                                        }
                                        Some(DefInfo::Const(k)) if ty.is_scalar_gpr() => {
                                            sh >= 64 || (k >> sh) == 0
                                        }
                                        _ => false,
                                    }
                                };
                                let match_hi = |lo_v: Val, hi_v: Val, oty_bits: u64| -> Option<(Val, Option<(Ty, Val)>)> {
                                    if !lo_fits_under(lo_v, sh) {
                                        return None;
                                    }
                                    let Some(DefInfo::BinImm(_, IntBinOp::Shl, hi_inner, s)) = defs.get(hi_v.index()).copied()
                                    else {
                                        return None;
                                    };
                                    if (s & (oty_bits - 1)) != sh {
                                        return None;
                                    }
                                    let rem = oty_bits - sh;
                                    match defs.get(hi_inner.index()).copied() {
                                        Some(DefInfo::ZExt(hi_t, hi_orig)) if (hi_t.bits() as u64) <= rem => {
                                            Some((hi_inner, Some((hi_t, hi_orig))))
                                        }
                                        Some(DefInfo::BinImm(_, IntBinOp::And, _, m))
                                            if ty.is_scalar_gpr() && (rem >= 64 || (m >> rem) == 0) =>
                                        {
                                            Some((hi_inner, None))
                                        }
                                        Some(DefInfo::BinImm(lty, IntBinOp::LShr, _, s2))
                                            if lty.bits() as u64 == oty_bits && (s2 & (oty_bits - 1)) >= sh =>
                                        {
                                            Some((hi_inner, None))
                                        }
                                        _ => None,
                                    }
                                };
                                if ty.is_scalar_gpr() && sh > 0 && lo_fits_under(lhs, sh) {
                                    inst = Inst::Const { dst, ty, val: 0 };
                                    changed = true;
                                } else if let Some(DefInfo::Or(oty, a, b)) =
                                    defs.get(lhs.index()).copied()
                                    && oty == ty
                                {
                                    if let Some((hi_val, _)) =
                                        match_hi(a, b, ty.bits() as u64).or_else(|| match_hi(b, a, ty.bits() as u64))
                                    {
                                        repl[dst.index()] = hi_val;
                                        changed = true;
                                        skip = true;
                                    } else if ty.is_scalar_gpr() && sh > 0 {
                                        // Wave 111b: `(lo | (orig & top_mask)) >> sh` -> `orig >> sh` when `lo` fits
                                        // strictly under `sh` and `top_mask` preserves all bits `>= sh`!
                                        let top_keep = mask >> sh;
                                        let match_hi_and = |lo_v: Val, hi_v: Val| -> Option<Val> {
                                            if !lo_fits_under(lo_v, sh) {
                                                return None;
                                            }
                                            if let Some(DefInfo::BinImm(aty, IntBinOp::And, orig, am)) =
                                                defs.get(hi_v.index()).copied()
                                                && aty == ty
                                                && ((am & mask) >> sh) == top_keep
                                            {
                                                Some(orig)
                                            } else {
                                                None
                                            }
                                        };
                                        if let Some(orig) = match_hi_and(a, b).or_else(|| match_hi_and(b, a)) {
                                            inst = Inst::IntBinImm { dst, ty, op: IntBinOp::LShr, lhs: orig, imm: sh };
                                            changed = true;
                                        }
                                    }
                                } else if let Some(DefInfo::ZExt(z_src_ty, z_inner)) = defs.get(lhs.index()).copied()
                                    && z_src_ty.is_scalar_gpr()
                                    && sh < z_src_ty.bits() as u64
                                    && let Some(DefInfo::Or(oty, a, b)) = defs.get(z_inner.index()).copied()
                                    && oty == z_src_ty
                                    && let Some((_, Some((hi_t, hi_orig)))) = match_hi(a, b, z_src_ty.bits() as u64)
                                        .or_else(|| match_hi(b, a, z_src_ty.bits() as u64))
                                {
                                    inst = Inst::ZExt { dst, dst_ty: ty, src_ty: hi_t, src: hi_orig };
                                    changed = true;
                                } else if ty.is_scalar_gpr() && sh == 3 {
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
                                inst = if ty == Ty::I128 {
                                    Inst::Const128 { dst, lo: 0, hi: 0 }
                                } else {
                                    Inst::Const { dst, ty, val: 0 }
                                };
                                changed = true;
                            }
                            IntBinOp::Mul if c == 1 => {
                                repl[dst.index()] = lhs;
                                changed = true;
                                skip = true;
                            }
                            IntBinOp::Mul if ty.is_scalar_gpr() && c == mask => {
                                inst = Inst::IntUn { dst, ty, op: IntUnOp::Neg, src: lhs };
                                changed = true;
                            }
                            IntBinOp::Mul if ty.is_scalar_gpr() && c.is_power_of_two() => {
                                inst = Inst::IntBinImm { dst, ty, op: IntBinOp::Shl, lhs, imm: c.trailing_zeros() as u64 };
                                changed = true;
                            }
                            IntBinOp::And if c == 0 => {
                                inst = if ty == Ty::I128 {
                                    Inst::Const128 { dst, lo: 0, hi: 0 }
                                } else {
                                    Inst::Const { dst, ty, val: 0 }
                                };
                                changed = true;
                            }
                            IntBinOp::And if ty.is_scalar_gpr() && c == mask => {
                                repl[dst.index()] = lhs;
                                changed = true;
                                skip = true;
                            }
                            IntBinOp::And if ty.is_scalar_gpr() && (c & 1) == 1 && is_bool01(lhs, &defs, 4) => {
                                repl[dst.index()] = lhs;
                                changed = true;
                                skip = true;
                            }
                            IntBinOp::And if ty.is_scalar_gpr() => {
                                // Wave 126: Fold `And(URem(x, k), m)` / `And(UDiv(x, k), m)` BEFORE
                                // Granlund-Montgomery magic-div lowering obscures the tight upper-zero bound!
                                let bound_mask = match defs.get(lhs.index()).copied() {
                                    Some(DefInfo::BinImm(bty, IntBinOp::URem, _, k)) if bty == ty && (k & mask) > 0 => {
                                        let max_v = (k & mask) - 1;
                                        Some(if max_v == 0 { 0 } else { u64::MAX >> max_v.leading_zeros() })
                                    }
                                    Some(DefInfo::BinImm(bty, IntBinOp::UDiv, _, k)) if bty == ty && (k & mask) > 0 => {
                                        let max_v = mask / (k & mask);
                                        Some(if max_v == 0 { 0 } else { u64::MAX >> max_v.leading_zeros() })
                                    }
                                    _ => None,
                                };
                                let mut and_folded = false;
                                if let Some(bm) = bound_mask {
                                    if (c & bm) == 0 {
                                        inst = Inst::Const { dst, ty, val: 0 };
                                        changed = true;
                                        and_folded = true;
                                    } else if (c & bm) == bm {
                                        repl[dst.index()] = lhs;
                                        changed = true;
                                        skip = true;
                                        and_folded = true;
                                    }
                                }
                                // SwissTable SWAR identity: `((a | (a - (a >> 7))) & M) == a` when `M = 0x8080...80`.
                                let swar_msb = match ty {
                                    Ty::I64 => 0x8080_8080_8080_8080u64,
                                    Ty::I32 => 0x8080_8080u64,
                                    _ => 0,
                                };
                                if !and_folded
                                    && swar_msb != 0
                                    && c == swar_msb
                                    && let Some(a) = swar_msb_spread_src(lhs, ty, &defs)
                                {
                                    repl[dst.index()] = a;
                                    changed = true;
                                    skip = true;
                                    and_folded = true;
                                }
                                if !and_folded && !skip {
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
                            IntBinOp::Or if ty.is_scalar_gpr() && c == mask => {
                                inst = Inst::Const { dst, ty, val: mask };
                                changed = true;
                            }
                            IntBinOp::Xor if ty.is_scalar_gpr() => {
                                if c == 1 && ty == Ty::I8 {
                                    match defs.get(lhs.index()).copied() {
                                        Some(DefInfo::ICmp(cty, cop, a, b)) => {
                                            inst = Inst::ICmp { dst, ty: cty, op: cop.invert(), lhs: a, rhs: b };
                                            changed = true;
                                        }
                                        Some(DefInfo::ICmpImm(cty, cop, a, k)) => {
                                            inst = Inst::ICmpImm { dst, ty: cty, op: cop.invert(), lhs: a, imm: k };
                                            changed = true;
                                        }
                                        _ => {}
                                    }
                                }
                                // Wave 103: `Xor(Select(c, Xor(orig, k), Const(cf)), k)` -> `Select(c, orig, Const(cf ^ k))`!
                                if !changed
                                    && let Some(DefInfo::Select(cond, tval, fval)) = defs.get(lhs.index()).copied()
                                {
                                    let push_xor = if let (
                                        Some(DefInfo::BinImm(bty, IntBinOp::Xor, orig, k1)),
                                        Some(DefInfo::Const(cf)),
                                    ) = (defs.get(tval.index()).copied(), defs.get(fval.index()).copied())
                                        && bty == ty
                                        && (k1 & mask) == c
                                    {
                                        Some((orig, (cf ^ c) & mask, true))
                                    } else if let (
                                        Some(DefInfo::Const(ct)),
                                        Some(DefInfo::BinImm(bty, IntBinOp::Xor, orig, k1)),
                                    ) = (defs.get(tval.index()).copied(), defs.get(fval.index()).copied())
                                        && bty == ty
                                        && (k1 & mask) == c
                                    {
                                        Some((orig, (ct ^ c) & mask, false))
                                    } else {
                                        None
                                    };
                                    if let Some((orig, k_other, orig_is_tval)) = push_xor {
                                        let kv = f.new_val(ty);
                                        sync_ic_vals(f.val_ty.len(), &mut defs, &mut use_cnt, &mut repl);
                                        repl[kv.index()] = kv;
                                        defs[kv.index()] = DefInfo::Const(k_other);
                                        out.push(Inst::Const { dst: kv, ty, val: k_other });
                                        inst = if orig_is_tval {
                                            Inst::Select { dst, ty, cond, tval: orig, fval: kv }
                                        } else {
                                            Inst::Select { dst, ty, cond, tval: kv, fval: orig }
                                        };
                                        changed = true;
                                    }
                                }
                            }
                            IntBinOp::UDiv | IntBinOp::SDiv if c == 1 => {
                                repl[dst.index()] = lhs;
                                changed = true;
                                skip = true;
                            }
                            IntBinOp::URem | IntBinOp::SRem if ty.is_scalar_gpr() && c == 1 => {
                                inst = Inst::Const { dst, ty, val: 0 };
                                changed = true;
                            }
                            // (`MIN / -1` does not get here: the program tests for it.)
                            IntBinOp::SDiv if ty.is_scalar_gpr() && c == mask => {
                                inst = Inst::IntUn { dst, ty, op: IntUnOp::Neg, src: lhs };
                                changed = true;
                            }
                            IntBinOp::SRem if ty.is_scalar_gpr() && c == mask => {
                                inst = Inst::Const { dst, ty, val: 0 };
                                changed = true;
                            }
                            IntBinOp::UDiv if ty.is_scalar_gpr() && c.is_power_of_two() => {
                                inst = Inst::IntBinImm { dst, ty, op: IntBinOp::LShr, lhs, imm: c.trailing_zeros() as u64 };
                                changed = true;
                            }
                            IntBinOp::URem if ty.is_scalar_gpr() && c.is_power_of_two() => {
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
                // Wave 127: Preserve semantic `DefInfo::BinImm(ty, UDiv | URem, ..)` for `dst` after
                // Granlund-Montgomery lowering so downstream `And(rem, !mask)` / `And(div, !mask)` still fold!
                if matches!(inst, Inst::IntBinImm { op: IntBinOp::UDiv | IntBinOp::URem, .. }) {
                    record_def(&inst, &mut defs);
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
            if let Inst::IntOvf {
                dst_val,
                dst_ovf,
                ty: ty @ (Ty::I8 | Ty::I16),
                op: crate::ir::OvfOp::SubU,
                lhs,
                rhs,
            } = inst
                && let Some(DefInfo::Const(k)) = defs.get(rhs.index()).copied()
            {
                let km = k & ty.mask_u64();
                let v_inst = if km == 0 {
                    Inst::Copy { dst: dst_val, ty, src: lhs }
                } else {
                    Inst::IntBinImm { dst: dst_val, ty, op: IntBinOp::Sub, lhs, imm: km }
                };
                let o_inst = if km == 0 {
                    Inst::Const { dst: dst_ovf, ty: Ty::I8, val: 0 }
                } else if km == 1 {
                    Inst::ICmpImm { dst: dst_ovf, ty, op: ICmpOp::Eq, lhs, imm: 0 }
                } else {
                    Inst::ICmpImm { dst: dst_ovf, ty, op: ICmpOp::ULt, lhs, imm: km }
                };
                record_def(&v_inst, &mut defs);
                record_def(&o_inst, &mut defs);
                out.push(v_inst);
                out.push(o_inst);
                changed = true;
                continue;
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
        if let Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } = f.blocks[bi].term {
            if let Some(mf) = fold_icmp_masked_bound(ty, op, lhs, rhs, f, &mask_defs, &defs) {
                match mf {
                    MaskedCmpFold::Const(c) => {
                        f.blocks[bi].term = Terminator::Jump(if c != 0 { then_bb } else { else_bb });
                        changed = true;
                        cfg_changed = true;
                    }
                    MaskedCmpFold::LenZeroCheck { len, is_ne } => {
                        f.blocks[bi].term = Terminator::BrICmpImm {
                            ty,
                            op: if is_ne { ICmpOp::Ne } else { ICmpOp::Eq },
                            lhs: len,
                            imm: 0,
                            then_bb,
                            else_bb,
                        };
                        changed = true;
                    }
                }
            }
        }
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
                if let Some((nop, orig, nimm)) =
                    simplify_range_guarded_select_cmp(cur_op, cur_lhs, cur_imm, cur_ty, &defs)
                {
                    cur_op = nop;
                    cur_lhs = orig;
                    cur_imm = nimm;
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
                    let min_nz = match defs.get(cur_lhs.index()).copied() {
                        Some(DefInfo::BinImm(sty, IntBinOp::Shl, _, sh))
                            if sty == cur_ty && cur_ty.is_scalar_gpr() && sh < cur_ty.bits() as u64 =>
                        {
                            1u64 << sh
                        }
                        _ => 1u64,
                    };
                    match cur_op {
                        ICmpOp::Eq if cur_imm < min_nz => {
                            folded_const = Some(0);
                            break;
                        }
                        ICmpOp::Ne if cur_imm < min_nz => {
                            folded_const = Some(1);
                            break;
                        }
                        ICmpOp::ULt if cur_imm <= min_nz => {
                            folded_const = Some(0);
                            break;
                        }
                        ICmpOp::ULe if cur_imm < min_nz => {
                            folded_const = Some(0);
                            break;
                        }
                        ICmpOp::UGe if cur_imm <= min_nz => {
                            folded_const = Some(1);
                            break;
                        }
                        ICmpOp::UGt if cur_imm < min_nz => {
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
                    Some(DefInfo::BinImm(Ty::I8, IntBinOp::Xor, inner, 1)) if is_bool01(inner, &defs, 4) => {
                        cur_cond = inner;
                        std::mem::swap(&mut cur_then, &mut cur_else);
                        br_changed = true;
                        continue;
                    }
                    Some(DefInfo::BinImm(Ty::I8, IntBinOp::And, inner, 1)) if is_bool01(inner, &defs, 4) => {
                        cur_cond = inner;
                        br_changed = true;
                        continue;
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
        // Wave 119 (#B): Prune dead `0` case from `Terminator::Switch` when `val` is proven non-zero
        // (eliminating redundant `Option::None` / null-tag dispatches in dominated blocks!).
        if let Terminator::Switch { val, ref mut cases, default, .. } = f.blocks[bi].term
            && cases.iter().any(|&(k, _)| k == 0)
            && is_known_nonzero(val, &f.val_ty, &defs, &block_nz, &intra_nz, bi, 4)
        {
            cases.retain(|&(k, _)| k != 0);
            if cases.is_empty() {
                f.blocks[bi].term = Terminator::Jump(default);
            }
            changed = true;
            cfg_changed = true;
        }
    }

    if changed {
        apply_val_replacements(f, &mut repl);
    }
    if cfg_changed {
        crate::sccp::simplify_cfg(f);
    }
    trim_vec(&mut use_cnt);
    trim_vec(&mut pre_const_one);
    trim_vec(&mut mask_defs);
    trim_vec(&mut defs);
    trim_vec(&mut repl);
    scratch.ic_use_cnt = use_cnt;
    scratch.ic_pre_const_one = pre_const_one;
    scratch.ic_mask_defs = mask_defs;
    scratch.ic_defs = defs;
    scratch.ic_repl = repl;
    (changed, cfg_changed)
    })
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
            if si == 0
                || si == hi
                || is_lpad[si]
                || preds[si].len() != 1
                || preds[si][0] != h_id
                || dom.rpo_idx[si] == u32::MAX
            {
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

/// Wave 104 (`#2428` §2C): O(N) Dominator-Tree Scoped Known-Bits (`known_zero` / `known_one`) Branch & Bitmask
/// Pruning pass! Propagates bitflag facts (`(flags & M) == 0`, `(flags & (1 << b)) != 0`, `(flags & M) == K`,
/// `Switch` single-key arms, `(x >> s) & M == K`, `ZExt`/`And`/`Or`/`Xor`/`LShr`/`Shl`) down single-predecessor
/// dominated CFG edges to eliminate redundant `tbz`/`tbnz`/`tst`/`and`/`or`/enum-tag branches (e.g. `TypeFlags`
/// checks across inlined `rustc` helpers!).
fn prune_dom_known_bits(f: &mut SsaFn, dom: &DomTree, preds: &[Vec<BlockId>]) -> (bool, bool) {
    crate::check::pass(f, "gvn.dom_known_bits", |f| prune_dom_known_bits_pass(f, dom, preds))
}

fn prune_dom_known_bits_pass(f: &mut SsaFn, dom: &DomTree, preds: &[Vec<BlockId>]) -> (bool, bool) {
    let nb = f.blocks.len();
    if nb == 0 || dom.rpo.is_empty() {
        return (false, false);
    }
    let has_work = f.blocks.iter().any(|b| {
        matches!(
            b.term,
            Terminator::BrICmp { .. }
                | Terminator::BrICmpImm { .. }
                | Terminator::BrIf { .. }
                | Terminator::Switch { .. }
        ) || b.insts.iter().any(|i| {
            matches!(
                i,
                Inst::ICmp { .. }
                    | Inst::ICmpImm { .. }
                    | Inst::SExt { .. }
                    | Inst::ZExt { .. }
                    | Inst::IntBinImm { op: IntBinOp::And | IntBinOp::Or, .. }
            )
        })
    });
    if !has_work {
        return (false, false);
    }

    let nv = f.val_ty.len();
    with_gvn_scratch(|scratch| {
    let mut defs = std::mem::take(&mut scratch.kb_defs);
    defs.clear();
    defs.resize(nv, DefInfo::None);
    let mut is_lpad = std::mem::take(&mut scratch.kb_is_lpad);
    is_lpad.clear();
    is_lpad.resize(nb, false);
    let mut kz = std::mem::take(&mut scratch.kb_kz);
    kz.clear();
    kz.resize(nv, 0u64);
    let mut ko = std::mem::take(&mut scratch.kb_ko);
    ko.clear();
    ko.resize(nv, 0u64);
    let mut u_min: Vec<u64> = vec![0u64; nv];
    let mut u_max: Vec<u64> = (0..nv)
        .map(|i| {
            let ty = f.val_ty[i];
            if ty.is_scalar_gpr() { ty.mask_u64() } else { u64::MAX }
        })
        .collect();

    #[inline]
    fn known_bits_add(lz: u64, lo: u64, rz: u64, ro: u64, m: u64) -> (u64, u64) {
        let lhs_min = lo & m;
        let lhs_max = !lz & m;
        let rhs_min = ro & m;
        let rhs_max = !rz & m;
        let sum_min = lhs_min.wrapping_add(rhs_min) & m;
        let sum_max = lhs_max.wrapping_add(rhs_max) & m;
        let carry_min = (sum_min ^ lhs_min ^ rhs_min) & m;
        let carry_max = (sum_max ^ lhs_max ^ rhs_max) & m;
        let unknown = ((!lz & !lo) | (!rz & !ro) | (carry_max ^ carry_min)) & m;
        let out_o = (sum_min & !unknown) & m;
        let out_z = ((!sum_min & !unknown) & m) | !m;
        (out_z, out_o)
    }

    #[inline]
    fn known_bits_sub(lz: u64, lo: u64, rz: u64, ro: u64, m: u64) -> (u64, u64) {
        let lhs_min = lo & m;
        let lhs_max = !lz & m;
        let nb_min = rz & m;
        let nb_max = !ro & m;
        let sum_min = lhs_min.wrapping_add(nb_min).wrapping_add(1) & m;
        let sum_max = lhs_max.wrapping_add(nb_max).wrapping_add(1) & m;
        let carry_min = (sum_min ^ lhs_min ^ nb_min) & m;
        let carry_max = (sum_max ^ lhs_max ^ nb_max) & m;
        let unknown = ((!lz & !lo) | (!rz & !ro) | (carry_max ^ carry_min)) & m;
        let out_o = (sum_min & !unknown) & m;
        let out_z = ((!sum_min & !unknown) & m) | !m;
        (out_z, out_o)
    }

    let slots_ref = &f.slots;
    let val_ty_ref = &f.val_ty;
    let compute_inst_bits = |inst: &Inst, kz: &[u64], ko: &[u64]| -> Option<(Val, u64, u64)> {
        match *inst {
            Inst::Const { dst, ty, val } if ty.is_scalar_gpr() => {
                let m = ty.mask_u64();
                let c = val & m;
                Some((dst, ((!c) & m) | !m, c))
            }
            Inst::StackAddr { dst, slot, off } => {
                // Soundness: native ARM64/x86_64 stack frames align `sp` to 16 bytes (never 32/64B),
                // so cap assumed stack-slot alignment at 16 bytes (`#[repr(align(32/64))]` slots!).
                let align = slots_ref.get(slot.index()).map_or(1, |s| s.align).clamp(1, 16);
                if align.is_power_of_two() && align > 1 {
                    let lo_z = (align - 1) as u64;
                    let off_u = off as u64;
                    let (oz, oo) = known_bits_add(lo_z, 0, !off_u, off_u, u64::MAX);
                    Some((dst, oz, oo))
                } else {
                    None
                }
            }
            Inst::Load { dst, ty, .. } | Inst::SlotLoad { dst, ty, .. } | Inst::LoadIdx { dst, ty, .. }
                if ty.is_scalar_gpr() =>
            {
                Some((dst, !ty.mask_u64(), 0))
            }
            Inst::ICmp { dst, .. } | Inst::ICmpImm { dst, .. } | Inst::FCmp { dst, .. } => {
                Some((dst, !1u64, 0))
            }
            Inst::ZExt { dst, dst_ty, src_ty, src } if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() => {
                let sm = src_ty.mask_u64();
                Some((dst, (kz[src.index()] & sm) | !sm, ko[src.index()] & sm))
            }
            Inst::SExt { dst, dst_ty, src_ty, src } if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() => {
                let sm = src_ty.mask_u64();
                let dm = dst_ty.mask_u64();
                let sign_bit = 1u64 << (src_ty.bits() - 1);
                let sz = kz[src.index()] & sm;
                let so = ko[src.index()] & sm;
                let ext = dm & !sm;
                if (sz & sign_bit) != 0 {
                    Some((dst, sz | ext | !dm, so))
                } else if (so & sign_bit) != 0 {
                    Some((dst, sz | !dm, so | ext))
                } else {
                    Some((dst, sz | !dm, so))
                }
            }
            Inst::Trunc { dst, dst_ty, src, .. } if dst_ty.is_scalar_gpr() => {
                let m = dst_ty.mask_u64();
                Some((dst, (kz[src.index()] & m) | !m, ko[src.index()] & m))
            }
            Inst::Copy { dst, ty, src } if ty.is_scalar_gpr() => {
                let m = ty.mask_u64();
                Some((dst, (kz[src.index()] & m) | !m, ko[src.index()] & m))
            }
            Inst::Bitcast { dst, dst_ty, src }
                if dst_ty.is_scalar_gpr() && val_ty_ref[src.index()].bytes() == dst_ty.bytes() =>
            {
                let m = dst_ty.mask_u64();
                Some((dst, (kz[src.index()] & m) | !m, ko[src.index()] & m))
            }
            Inst::Select { dst, ty, tval, fval, .. } if ty.is_scalar_gpr() => {
                let m = ty.mask_u64();
                Some((
                    dst,
                    (kz[tval.index()] & kz[fval.index()] & m) | !m,
                    ko[tval.index()] & ko[fval.index()] & m,
                ))
            }
            Inst::IntUn { dst, ty, op, src } if ty.is_scalar_gpr() => {
                let m = ty.mask_u64();
                let sz = kz[src.index()] & m;
                let so = ko[src.index()] & m;
                match op {
                    IntUnOp::Not => Some((dst, so | !m, sz)),
                    IntUnOp::Neg => {
                        let (oz, oo) = known_bits_sub(u64::MAX, 0, sz, so, m);
                        Some((dst, oz, oo))
                    }
                    IntUnOp::Clz | IntUnOp::Popcnt => {
                        let bits = ty.bits() as u64;
                        let max_mask = (1u64 << (64 - bits.leading_zeros())) - 1;
                        Some((dst, !max_mask, 0))
                    }
                    IntUnOp::Bswap if ty.bits() == 64 => Some((dst, sz.swap_bytes(), so.swap_bytes())),
                    IntUnOp::Bswap if ty.bits() == 32 => {
                        Some((dst, ((sz as u32).swap_bytes() as u64) | !m, (so as u32).swap_bytes() as u64))
                    }
                    IntUnOp::Rbit if ty.bits() == 64 => Some((dst, sz.reverse_bits(), so.reverse_bits())),
                    IntUnOp::Rbit if ty.bits() == 32 => {
                        Some((dst, ((sz as u32).reverse_bits() as u64) | !m, (so as u32).reverse_bits() as u64))
                    }
                    _ => Some((dst, !m, 0)),
                }
            }
            Inst::IntBinImm { dst, ty, op, lhs, imm } if ty.is_scalar_gpr() => {
                let m = ty.mask_u64();
                let k = imm & m;
                let lz = kz[lhs.index()] & m;
                let lo = ko[lhs.index()] & m;
                match op {
                    IntBinOp::And => Some((dst, lz | !k | !m, lo & k)),
                    IntBinOp::Or => Some((dst, (lz & !k) | !m, (lo | k) & m)),
                    IntBinOp::Xor => Some((dst, ((lz & !k) | (lo & k)) | !m, ((lo & !k) | (lz & k)) & m)),
                    IntBinOp::Add => {
                        let (oz, oo) = known_bits_add(lz, lo, (!k & m) | !m, k, m);
                        Some((dst, oz, oo))
                    }
                    IntBinOp::Sub => {
                        let (oz, oo) = known_bits_sub(lz, lo, (!k & m) | !m, k, m);
                        Some((dst, oz, oo))
                    }
                    IntBinOp::LShr if k < ty.bits() as u64 => {
                        let sh = k as u32;
                        let hi_z = if sh == 0 { 0 } else { !((m >> sh) & m) };
                        Some((dst, (lz >> sh) | hi_z, lo >> sh))
                    }
                    IntBinOp::AShr if k < ty.bits() as u64 => {
                        let sh = k as u32;
                        let sign_bit = 1u64 << (ty.bits() - 1);
                        let hi_fill = if sh == 0 { 0 } else { m & !(m >> sh) };
                        if (lz & sign_bit) != 0 {
                            Some((dst, (lz >> sh) | hi_fill | !m, lo >> sh))
                        } else if (lo & sign_bit) != 0 {
                            Some((dst, (lz >> sh) | !m, (lo >> sh) | hi_fill))
                        } else {
                            Some((dst, (lz >> sh) | !m, lo >> sh))
                        }
                    }
                    IntBinOp::Shl if k < ty.bits() as u64 => {
                        let sh = k as u32;
                        let lo_z = if sh == 0 { 0 } else { (1u64 << sh) - 1 };
                        Some((dst, (((lz << sh) | lo_z) & m) | !m, (lo << sh) & m))
                    }
                    IntBinOp::URem if k > 0 => {
                        let max_rem = (k - 1).min(!lz & m);
                        let valid_mask = if max_rem == 0 { 0 } else { u64::MAX >> max_rem.leading_zeros() };
                        Some((dst, !valid_mask, 0))
                    }
                    IntBinOp::UDiv if k > 0 => {
                        let max_q = (!lz & m) / k;
                        let valid_mask = if max_q == 0 { 0 } else { u64::MAX >> max_q.leading_zeros() };
                        Some((dst, !valid_mask, 0))
                    }
                    _ => Some((dst, !m, 0)),
                }
            }
            Inst::IntBin { dst, ty, op, lhs, rhs } if ty.is_scalar_gpr() => {
                let m = ty.mask_u64();
                let lz = kz[lhs.index()] & m;
                let lo = ko[lhs.index()] & m;
                let rz = kz[rhs.index()] & m;
                let ro = ko[rhs.index()] & m;
                match op {
                    IntBinOp::And => Some((dst, lz | rz | !m, lo & ro)),
                    IntBinOp::Or => Some((dst, (lz & rz) | !m, (lo | ro) & m)),
                    IntBinOp::Xor => Some((dst, ((lz & rz) | (lo & ro)) | !m, ((lo & rz) | (lz & ro)) & m)),
                    IntBinOp::Add => {
                        let (oz, oo) = known_bits_add(lz, lo, rz, ro, m);
                        Some((dst, oz, oo))
                    }
                    IntBinOp::Sub => {
                        let (oz, oo) = known_bits_sub(lz, lo, rz, ro, m);
                        Some((dst, oz, oo))
                    }
                    _ => Some((dst, !m, 0)),
                }
            }
            _ => None,
        }
    };

    let eff_urange = |mut v: Val,
                      ty: Ty,
                      defs: &[DefInfo],
                      kz: &[u64],
                      ko: &[u64],
                      u_min: &[u64],
                      u_max: &[u64]|
     -> (u64, u64) {
        if !v.is_valid() || !ty.is_scalar_gpr() {
            return (0, ty.mask_u64());
        }
        let m = ty.mask_u64();
        let mut lo = u_min[v.index()].max(ko[v.index()] & m);
        let mut hi = u_max[v.index()].min((!kz[v.index()]) & m);
        for _ in 0..3 {
            match defs.get(v.index()).copied().unwrap_or(DefInfo::None) {
                DefInfo::ZExt(src_ty, inner) if src_ty.is_scalar_gpr() && inner.is_valid() => {
                    let sm = src_ty.mask_u64();
                    let ilo = u_min[inner.index()].max(ko[inner.index()] & sm);
                    let ihi = u_max[inner.index()].min((!kz[inner.index()]) & sm);
                    lo = lo.max(ilo);
                    hi = hi.min(ihi);
                    v = inner;
                }
                DefInfo::Bitcast(inner)
                    if inner.is_valid() && val_ty_ref[inner.index()].bytes() == ty.bytes() =>
                {
                    let ilo = u_min[inner.index()].max(ko[inner.index()] & m);
                    let ihi = u_max[inner.index()].min((!kz[inner.index()]) & m);
                    lo = lo.max(ilo);
                    hi = hi.min(ihi);
                    v = inner;
                }
                _ => break,
            }
        }
        if lo > hi { (0, m) } else { (lo, hi) }
    };

    let compute_inst_urange = |inst: &Inst,
                               defs: &[DefInfo],
                               kz: &[u64],
                               ko: &[u64],
                               u_min: &[u64],
                               u_max: &[u64]|
     -> Option<(Val, u64, u64)> {
        match *inst {
            Inst::Const { dst, ty, val } if ty.is_scalar_gpr() => {
                let c = val & ty.mask_u64();
                Some((dst, c, c))
            }
            Inst::ICmp { dst, .. } | Inst::ICmpImm { dst, .. } | Inst::FCmp { dst, .. } => {
                Some((dst, 0, 1))
            }
            Inst::ZExt { dst, dst_ty, src_ty, src }
                if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() =>
            {
                let (lo, hi) = eff_urange(src, src_ty, defs, kz, ko, u_min, u_max);
                Some((dst, lo, hi))
            }
            Inst::Copy { dst, ty, src } if ty.is_scalar_gpr() => {
                let (lo, hi) = eff_urange(src, ty, defs, kz, ko, u_min, u_max);
                Some((dst, lo, hi))
            }
            Inst::Bitcast { dst, dst_ty, src }
                if dst_ty.is_scalar_gpr() && val_ty_ref[src.index()].bytes() == dst_ty.bytes() =>
            {
                let (lo, hi) = eff_urange(src, dst_ty, defs, kz, ko, u_min, u_max);
                Some((dst, lo, hi))
            }
            Inst::Trunc { dst, dst_ty, src_ty, src }
                if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() =>
            {
                let m = dst_ty.mask_u64();
                let (lo, hi) = eff_urange(src, src_ty, defs, kz, ko, u_min, u_max);
                if hi <= m { Some((dst, lo, hi)) } else { Some((dst, 0, m)) }
            }
            Inst::Select { dst, ty, tval, fval, .. } if ty.is_scalar_gpr() => {
                let (tlo, thi) = eff_urange(tval, ty, defs, kz, ko, u_min, u_max);
                let (flo, fhi) = eff_urange(fval, ty, defs, kz, ko, u_min, u_max);
                Some((dst, tlo.min(flo), thi.max(fhi)))
            }
            Inst::IntBinImm { dst, ty, op, lhs, imm } if ty.is_scalar_gpr() => {
                let m = ty.mask_u64();
                let k = imm & m;
                let (lo, hi) = eff_urange(lhs, ty, defs, kz, ko, u_min, u_max);
                match op {
                    IntBinOp::And => Some((dst, ko[dst.index()] & m, hi.min(k).min((!kz[dst.index()]) & m))),
                    IntBinOp::Add => {
                        let nhi = hi.checked_add(k)?;
                        (nhi <= m).then_some((dst, lo + k, nhi))
                    }
                    IntBinOp::Sub => (lo >= k).then(|| (dst, lo - k, hi - k)),
                    IntBinOp::LShr if k < ty.bits() as u64 => Some((dst, lo >> k, hi >> k)),
                    IntBinOp::Shl if k < ty.bits() as u64 => {
                        (hi <= (m >> k)).then(|| (dst, lo << k, hi << k))
                    }
                    IntBinOp::URem if k > 0 => Some((dst, 0, hi.min(k - 1))),
                    IntBinOp::UDiv if k > 0 => Some((dst, lo / k, hi / k)),
                    _ => None,
                }
            }
            Inst::IntBin { dst, ty, op, lhs, rhs } if ty.is_scalar_gpr() => {
                let m = ty.mask_u64();
                let (llo, lhi) = eff_urange(lhs, ty, defs, kz, ko, u_min, u_max);
                let (rlo, rhi) = eff_urange(rhs, ty, defs, kz, ko, u_min, u_max);
                match op {
                    IntBinOp::Add => {
                        let nhi = lhi.checked_add(rhi)?;
                        (nhi <= m).then(|| (dst, llo + rlo, nhi))
                    }
                    IntBinOp::Sub => (llo >= rhi).then(|| (dst, llo - rhi, lhi - rlo)),
                    IntBinOp::And => Some((dst, ko[dst.index()] & m, lhi.min(rhi).min((!kz[dst.index()]) & m))),
                    _ => None,
                }
            }
            _ => None,
        }
    };

    // Pass 1: RPO baseline `(kz, ko)` + `(u_min, u_max)` + `defs` + `is_lpad`.
    for (pos, &b) in dom.rpo.iter().enumerate() {
        let bi = b.index();
        for phi in &f.blocks[bi].phis {
            if phi.ty.is_scalar_gpr() && !phi.args.is_empty() {
                let all_earlier = phi.args.iter().all(|&(pr, v)| {
                    dom.rpo_idx[pr.index()] < pos as u32 && v.is_valid()
                });
                let m = phi.ty.mask_u64();
                if all_earlier {
                    let mut pz = u64::MAX;
                    let mut po = u64::MAX;
                    let mut pmin = u64::MAX;
                    let mut pmax = 0u64;
                    for &(_, v) in &phi.args {
                        pz &= kz[v.index()];
                        po &= ko[v.index()];
                        let (vlo, vhi) = eff_urange(v, phi.ty, &defs, &kz, &ko, &u_min, &u_max);
                        pmin = pmin.min(vlo);
                        pmax = pmax.max(vhi);
                    }
                    kz[phi.dst.index()] = (pz & m) | !m;
                    ko[phi.dst.index()] = po & m;
                    u_min[phi.dst.index()] = pmin.max(po & m);
                    u_max[phi.dst.index()] = pmax.min((!pz) & m);
                } else {
                    kz[phi.dst.index()] = !m;
                    u_min[phi.dst.index()] = 0;
                    u_max[phi.dst.index()] = m;
                }
            }
        }
        for inst in &f.blocks[bi].insts {
            record_def(inst, &mut defs);
            if let Inst::Call(ci) = inst {
                if let Some(lp) = ci.lpad {
                    is_lpad[lp.index()] = true;
                }
                for &(_, rty, rv) in &ci.rets {
                    if rty.is_scalar_gpr() && f.ret_bool_vals.contains(rv) {
                        kz[rv.index()] = !1u64;
                        ko[rv.index()] = 0;
                        u_min[rv.index()] = 0;
                        u_max[rv.index()] = 1;
                    }
                }
            }
            if let Some((dst, z, o)) = compute_inst_bits(inst, &kz, &ko)
                && (z & o) == 0
            {
                kz[dst.index()] = z;
                ko[dst.index()] = o;
                let m = val_ty_ref[dst.index()].mask_u64();
                u_min[dst.index()] = u_min[dst.index()].max(o & m);
                u_max[dst.index()] = u_max[dst.index()].min((!z) & m);
            }
            if let Some((dst, lo, hi)) = compute_inst_urange(inst, &defs, &kz, &ko, &u_min, &u_max)
                && lo <= hi
            {
                u_min[dst.index()] = u_min[dst.index()].max(lo);
                u_max[dst.index()] = u_max[dst.index()].min(hi);
            }
        }
    }

    #[inline]
    fn tighten(
        v: Val,
        add_z: u64,
        add_o: u64,
        kz: &mut [u64],
        ko: &mut [u64],
        undo: &mut Vec<(u32, u64, u64)>,
    ) {
        if !v.is_valid() {
            return;
        }
        let i = v.index();
        let nz = kz[i] | add_z;
        let no = ko[i] | add_o;
        if (nz & no) != 0 {
            return;
        }
        if nz != kz[i] || no != ko[i] {
            undo.push((v.0, kz[i], ko[i]));
            kz[i] = nz;
            ko[i] = no;
        }
    }

    fn apply_eq_fact(
        v: Val,
        ty: Ty,
        k: u64,
        defs: &[DefInfo],
        kz: &mut [u64],
        ko: &mut [u64],
        undo: &mut Vec<(u32, u64, u64)>,
        depth: u8,
    ) {
        if depth == 0 || !v.is_valid() || !ty.is_scalar_gpr() {
            return;
        }
        let m = ty.mask_u64();
        let ck = k & m;
        tighten(v, ((!ck) & m) | !m, ck, kz, ko, undo);
        match defs.get(v.index()).copied().unwrap_or(DefInfo::None) {
            DefInfo::ZExt(src_ty, inner) if src_ty.is_scalar_gpr() => {
                if ck <= src_ty.mask_u64() {
                    apply_eq_fact(inner, src_ty, ck, defs, kz, ko, undo, depth - 1);
                }
            }
            DefInfo::Bitcast(inner) => {
                apply_eq_fact(inner, ty, ck, defs, kz, ko, undo, depth - 1);
            }
            DefInfo::BinImm(bty, IntBinOp::And, x, mask) if bty == ty => {
                let bm = mask & m;
                if (ck & !bm) == 0 {
                    tighten(x, bm & !ck, bm & ck, kz, ko, undo);
                }
            }
            DefInfo::BinImm(bty, IntBinOp::Or, x, mask) if bty == ty && ck == 0 => {
                if (mask & m) == 0 {
                    apply_eq_fact(x, ty, 0, defs, kz, ko, undo, depth - 1);
                }
            }
            DefInfo::Or(bty, a, b) if bty == ty && ck == 0 => {
                apply_eq_fact(a, ty, 0, defs, kz, ko, undo, depth - 1);
                apply_eq_fact(b, ty, 0, defs, kz, ko, undo, depth - 1);
            }
            DefInfo::BinImm(bty, IntBinOp::Xor, x, mask) if bty == ty => {
                apply_eq_fact(x, ty, ck ^ (mask & m), defs, kz, ko, undo, depth - 1);
            }
            DefInfo::BinImm(bty, IntBinOp::LShr, x, sh) if bty == ty && sh < ty.bits() as u64 => {
                let sh_u = sh as u32;
                let kept = m >> sh_u;
                if (ck & !kept) == 0 {
                    tighten(x, ((!ck) & kept) << sh_u, (ck & kept) << sh_u, kz, ko, undo);
                }
            }
            DefInfo::BinImm(bty, IntBinOp::Shl, x, sh) if bty == ty && sh < ty.bits() as u64 => {
                let sh_u = sh as u32;
                let lo_mask = if sh_u == 0 { 0 } else { (1u64 << sh_u) - 1 };
                if (ck & lo_mask) == 0 {
                    let kept = m >> sh_u;
                    tighten(x, ((!ck) >> sh_u) & kept, (ck >> sh_u) & kept, kz, ko, undo);
                }
            }
            _ => {}
        }
    }

    fn apply_ne_zero_fact(
        v: Val,
        ty: Ty,
        defs: &[DefInfo],
        kz: &mut [u64],
        ko: &mut [u64],
        undo: &mut Vec<(u32, u64, u64)>,
        depth: u8,
    ) {
        if depth == 0 || !v.is_valid() || !ty.is_scalar_gpr() {
            return;
        }
        let m = ty.mask_u64();
        let maybe_one = (!kz[v.index()]) & m;
        if maybe_one.is_power_of_two() {
            tighten(v, 0, maybe_one, kz, ko, undo);
        }
        match defs.get(v.index()).copied().unwrap_or(DefInfo::None) {
            DefInfo::ZExt(src_ty, inner) if src_ty.is_scalar_gpr() => {
                apply_ne_zero_fact(inner, src_ty, defs, kz, ko, undo, depth - 1);
            }
            DefInfo::Bitcast(inner) => {
                apply_ne_zero_fact(inner, ty, defs, kz, ko, undo, depth - 1);
            }
            DefInfo::BinImm(bty, IntBinOp::And, x, mask) if bty == ty => {
                let cand = mask & m & !kz[x.index()];
                if cand.is_power_of_two() {
                    tighten(x, 0, cand, kz, ko, undo);
                }
            }
            DefInfo::BinImm(bty, IntBinOp::LShr, x, sh) if bty == ty && sh < ty.bits() as u64 => {
                let sh_u = sh as u32;
                let cand = ((!kz[v.index()]) & m) << sh_u;
                if cand.is_power_of_two() {
                    tighten(x, 0, cand, kz, ko, undo);
                }
            }
            _ => {}
        }
    }

    /// Wave 122 (#A): Two-operand known-bits & range-disjoint `ICmp`/`BrICmp` evaluator.
    /// Decides `Eq`/`Ne` via bitwise contradiction (`(lo & rz) | (lz & ro) != 0`), exact equality,
    /// unsigned interval disjointness (`l_max < r_min` / `l_min > r_max`), and signed interval disjointness!
    #[inline]
    fn eval_known_bits_icmp2(
        ty: Ty,
        op: ICmpOp,
        lz_raw: u64,
        lo_raw: u64,
        rz_raw: u64,
        ro_raw: u64,
    ) -> Option<bool> {
        if !ty.is_scalar_gpr() {
            return None;
        }
        let m = ty.mask_u64();
        let lz = lz_raw & m;
        let lo = lo_raw & m;
        let rz = rz_raw & m;
        let ro = ro_raw & m;
        if (lz & lo) != 0 || (rz & ro) != 0 {
            return None;
        }
        let l_min = lo;
        let l_max = (!lz) & m;
        let r_min = ro;
        let r_max = (!rz) & m;
        let bit_disjoint = ((lo & rz) | (lz & ro)) != 0;
        let exact_eq = l_min == l_max && r_min == r_max && l_min == r_min;
        match op {
            ICmpOp::Eq => {
                if bit_disjoint || l_max < r_min || l_min > r_max {
                    Some(false)
                } else if exact_eq {
                    Some(true)
                } else {
                    None
                }
            }
            ICmpOp::Ne => {
                if bit_disjoint || l_max < r_min || l_min > r_max {
                    Some(true)
                } else if exact_eq {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpOp::ULt => {
                if l_max < r_min { Some(true) } else if l_min >= r_max { Some(false) } else { None }
            }
            ICmpOp::ULe => {
                if l_max <= r_min { Some(true) } else if l_min > r_max { Some(false) } else { None }
            }
            ICmpOp::UGt => {
                if l_min > r_max { Some(true) } else if l_max <= r_min { Some(false) } else { None }
            }
            ICmpOp::UGe => {
                if l_min >= r_max { Some(true) } else if l_max < r_min { Some(false) } else { None }
            }
            ICmpOp::SLt | ICmpOp::SLe | ICmpOp::SGt | ICmpOp::SGe => {
                let sign = 1u64 << (ty.bits() - 1);
                let l_smin = crate::sccp::sext_i64(ty, if (lz & sign) != 0 { l_min } else { l_min | sign });
                let l_smax = crate::sccp::sext_i64(ty, if (lo & sign) != 0 { l_max } else { l_max & !sign });
                let r_smin = crate::sccp::sext_i64(ty, if (rz & sign) != 0 { r_min } else { r_min | sign });
                let r_smax = crate::sccp::sext_i64(ty, if (ro & sign) != 0 { r_max } else { r_max & !sign });
                match op {
                    ICmpOp::SLt => {
                        if l_smax < r_smin { Some(true) } else if l_smin >= r_smax { Some(false) } else { None }
                    }
                    ICmpOp::SLe => {
                        if l_smax <= r_smin { Some(true) } else if l_smin > r_smax { Some(false) } else { None }
                    }
                    ICmpOp::SGt => {
                        if l_smin > r_smax { Some(true) } else if l_smax <= r_smin { Some(false) } else { None }
                    }
                    ICmpOp::SGe => {
                        if l_smin >= r_smax { Some(true) } else if l_smax < r_smin { Some(false) } else { None }
                    }
                    _ => unreachable!(),
                }
            }
        }
    }

    #[inline]
    fn eval_known_bits_icmp(ty: Ty, op: ICmpOp, z_raw: u64, o_raw: u64, imm: u64) -> Option<bool> {
        if !ty.is_scalar_gpr() {
            return None;
        }
        let m = ty.mask_u64();
        let k = imm & m;
        let z = z_raw & m;
        let o = o_raw & m;
        if (z & o) != 0 {
            return None;
        }
        if (z | o) == m {
            return fold_icmp(ty, op, o, k).map(|r| r != 0);
        }
        let min_u = o;
        let max_u = (!z) & m;
        match op {
            ICmpOp::Eq => ((o & !k) != 0 || (z & k) != 0).then_some(false),
            ICmpOp::Ne => ((o & !k) != 0 || (z & k) != 0).then_some(true),
            ICmpOp::ULt => {
                if max_u < k {
                    Some(true)
                } else if min_u >= k {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpOp::ULe => {
                if max_u <= k {
                    Some(true)
                } else if min_u > k {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpOp::UGt => {
                if min_u > k {
                    Some(true)
                } else if max_u <= k {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpOp::UGe => {
                if min_u >= k {
                    Some(true)
                } else if max_u < k {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpOp::SLt | ICmpOp::SLe | ICmpOp::SGt | ICmpOp::SGe => {
                let sbit = 1u64 << (ty.bits() - 1);
                if ((z | o) & sbit) == 0 {
                    return None;
                }
                let min_s = sext_ty_i64(min_u, ty);
                let max_s = sext_ty_i64(max_u, ty);
                let ks = sext_ty_i64(k, ty);
                match op {
                    ICmpOp::SLt => {
                        if max_s < ks {
                            Some(true)
                        } else if min_s >= ks {
                            Some(false)
                        } else {
                            None
                        }
                    }
                    ICmpOp::SLe => {
                        if max_s <= ks {
                            Some(true)
                        } else if min_s > ks {
                            Some(false)
                        } else {
                            None
                        }
                    }
                    ICmpOp::SGt => {
                        if min_s > ks {
                            Some(true)
                        } else if max_s <= ks {
                            Some(false)
                        } else {
                            None
                        }
                    }
                    ICmpOp::SGe => {
                        if min_s >= ks {
                            Some(true)
                        } else if max_s < ks {
                            Some(false)
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
        }
    }

    #[inline]
    fn tighten_urange(
        v: Val,
        ty: Ty,
        new_lo: u64,
        new_hi: u64,
        u_min: &mut [u64],
        u_max: &mut [u64],
        kz: &mut [u64],
        ko: &mut [u64],
        undo: &mut Vec<(u32, u64, u64)>,
        range_undo: &mut Vec<(u32, u64, u64)>,
    ) {
        if !v.is_valid() || !ty.is_scalar_gpr() {
            return;
        }
        let m = ty.mask_u64();
        let i = v.index();
        let lo = u_min[i].max(new_lo & m);
        let hi = u_max[i].min(new_hi & m);
        if lo > hi {
            return;
        }
        if lo != u_min[i] || hi != u_max[i] {
            range_undo.push((v.0, u_min[i], u_max[i]));
            u_min[i] = lo;
            u_max[i] = hi;
        }
        let hi_z = if hi == 0 {
            m
        } else {
            let top = 64 - hi.leading_zeros();
            if top >= 64 { 0 } else { m & !((1u64 << top) - 1) }
        };
        if hi_z != 0 {
            tighten(v, hi_z, 0, kz, ko, undo);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_urange_fact(
        v: Val,
        ty: Ty,
        op: ICmpOp,
        ck: u64,
        defs: &[DefInfo],
        u_min: &mut [u64],
        u_max: &mut [u64],
        kz: &mut [u64],
        ko: &mut [u64],
        undo: &mut Vec<(u32, u64, u64)>,
        range_undo: &mut Vec<(u32, u64, u64)>,
        depth: u8,
    ) {
        if depth == 0 || !v.is_valid() || !ty.is_scalar_gpr() {
            return;
        }
        let m = ty.mask_u64();
        let (lo, hi) = match op {
            ICmpOp::Eq => (ck, ck),
            ICmpOp::ULt if ck > 0 => (0, ck - 1),
            ICmpOp::ULe => (0, ck),
            ICmpOp::UGe => (ck, m),
            ICmpOp::UGt if ck < m => (ck + 1, m),
            _ => return,
        };
        tighten_urange(v, ty, lo, hi, u_min, u_max, kz, ko, undo, range_undo);
        match defs.get(v.index()).copied().unwrap_or(DefInfo::None) {
            DefInfo::ZExt(src_ty, inner) if src_ty.is_scalar_gpr() => {
                let sm = src_ty.mask_u64();
                if lo <= sm {
                    tighten_urange(inner, src_ty, lo, hi.min(sm), u_min, u_max, kz, ko, undo, range_undo);
                }
            }
            DefInfo::Bitcast(inner) => {
                apply_urange_fact(
                    inner, ty, op, ck, defs, u_min, u_max, kz, ko, undo, range_undo, depth - 1,
                );
            }
            DefInfo::BinImm(bty, bop @ (IntBinOp::Sub | IntBinOp::Add), base, k)
                if bty == ty && matches!(op, ICmpOp::ULt | ICmpOp::ULe) =>
            {
                let sub_k = match bop {
                    IntBinOp::Sub => k & m,
                    IntBinOp::Add => (k & m).wrapping_neg() & m,
                    _ => unreachable!(),
                };
                if let Some(base_hi) = sub_k.checked_add(hi)
                    && base_hi <= m
                {
                    tighten_urange(base, ty, sub_k, base_hi, u_min, u_max, kz, ko, undo, range_undo);
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn eval_urange_icmp(ty: Ty, op: ICmpOp, llo: u64, lhi: u64, rlo: u64, rhi: u64) -> Option<bool> {
        if !ty.is_scalar_gpr() || llo > lhi || rlo > rhi {
            return None;
        }
        match op {
            ICmpOp::Eq => {
                if lhi < rlo || llo > rhi {
                    Some(false)
                } else if llo == lhi && rlo == rhi && llo == rlo {
                    Some(true)
                } else {
                    None
                }
            }
            ICmpOp::Ne => {
                if lhi < rlo || llo > rhi {
                    Some(true)
                } else if llo == lhi && rlo == rhi && llo == rlo {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpOp::ULt => {
                if lhi < rlo { Some(true) } else if llo >= rhi { Some(false) } else { None }
            }
            ICmpOp::ULe => {
                if lhi <= rlo { Some(true) } else if llo > rhi { Some(false) } else { None }
            }
            ICmpOp::UGt => {
                if llo > rhi { Some(true) } else if lhi <= rlo { Some(false) } else { None }
            }
            ICmpOp::UGe => {
                if llo >= rhi { Some(true) } else if lhi < rlo { Some(false) } else { None }
            }
            _ => None,
        }
    }

    let has_select = defs.iter().any(|d| matches!(d, DefInfo::Select(..)));

    let eval_known_cond = |cond: Val,
                           val_ty: &[Ty],
                           defs: &[DefInfo],
                           kz: &[u64],
                           ko: &[u64],
                           u_min: &[u64],
                           u_max: &[u64]|
     -> Option<bool> {
        let cty = val_ty[cond.index()];
        if cty.is_scalar_gpr() {
            let (lo, hi) = eff_urange(cond, cty, defs, kz, ko, u_min, u_max);
            if hi == 0 {
                return Some(false);
            }
            if lo >= 1 {
                return Some(true);
            }
        }
        match defs.get(cond.index()).copied().unwrap_or(DefInfo::None) {
            DefInfo::ICmpImm(ty, op, lhs, imm) if ty.is_scalar_gpr() => {
                let ck = imm & ty.mask_u64();
                let (llo, lhi) = eff_urange(lhs, ty, defs, kz, ko, u_min, u_max);
                eval_known_bits_icmp(ty, op, kz[lhs.index()], ko[lhs.index()], imm)
                    .or_else(|| eval_urange_icmp(ty, op, llo, lhi, ck, ck))
            }
            DefInfo::ICmp(ty, op, lhs, rhs) if ty.is_scalar_gpr() => {
                let (llo, lhi) = eff_urange(lhs, ty, defs, kz, ko, u_min, u_max);
                let (rlo, rhi) = eff_urange(rhs, ty, defs, kz, ko, u_min, u_max);
                eval_known_bits_icmp2(ty, op, kz[lhs.index()], ko[lhs.index()], kz[rhs.index()], ko[rhs.index()])
                    .or_else(|| eval_urange_icmp(ty, op, llo, lhi, rlo, rhi))
            }
            _ => None,
        }
    };

    let resolve_dom_select = |mut v: Val,
                              val_ty: &[Ty],
                              defs: &[DefInfo],
                              kz: &[u64],
                              ko: &[u64],
                              u_min: &[u64],
                              u_max: &[u64]|
     -> Val {
        for _ in 0..4 {
            if !v.is_valid() {
                break;
            }
            let Some(DefInfo::Select(cond, tval, fval)) = defs.get(v.index()).copied() else {
                break;
            };
            match eval_known_cond(cond, val_ty, defs, kz, ko, u_min, u_max) {
                Some(true) => v = tval,
                Some(false) => v = fval,
                None => break,
            }
        }
        v
    };

    let mut changed = false;
    let mut cfg_changed = false;
    let mut undo: Vec<(u32, u64, u64)> = Vec::new();
    let mut range_undo: Vec<(u32, u64, u64)> = Vec::new();
    enum Step {
        Enter(Option<BlockId>, BlockId),
        Leave(usize, usize),
    }
    let mut work: Vec<Step> = Vec::with_capacity(nb * 2);
    work.push(Step::Enter(None, BlockId::ENTRY));

    while let Some(step) = work.pop() {
        match step {
            Step::Leave(mark, rmark) => {
                while undo.len() > mark {
                    let (vi, old_z, old_o) = undo.pop().unwrap();
                    kz[vi as usize] = old_z;
                    ko[vi as usize] = old_o;
                }
                while range_undo.len() > rmark {
                    let (vi, old_lo, old_hi) = range_undo.pop().unwrap();
                    u_min[vi as usize] = old_lo;
                    u_max[vi as usize] = old_hi;
                }
            }
            Step::Enter(parent_opt, blk) => {
                let mark = undo.len();
                let rmark = range_undo.len();
                work.push(Step::Leave(mark, rmark));
                let bi = blk.index();

                if let Some(parent) = parent_opt
                    && bi != 0
                    && !is_lpad[bi]
                    && preds[bi].len() == 1
                    && preds[bi][0] == parent
                {
                    match f.blocks[parent.index()].term {
                        Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } if then_bb != else_bb => {
                            let eff = if blk == then_bb {
                                Some(op)
                            } else if blk == else_bb {
                                Some(op.invert())
                            } else {
                                None
                            };
                            if let Some(eff_op) = eff {
                                let m = ty.mask_u64();
                                let ck = imm & m;
                                match eff_op {
                                    ICmpOp::Eq => {
                                        apply_eq_fact(lhs, ty, ck, &defs, &mut kz, &mut ko, &mut undo, 4);
                                        apply_urange_fact(
                                            lhs, ty, eff_op, ck, &defs, &mut u_min, &mut u_max, &mut kz,
                                            &mut ko, &mut undo, &mut range_undo, 3,
                                        );
                                    }
                                    ICmpOp::Ne if ck == 0 => {
                                        apply_ne_zero_fact(lhs, ty, &defs, &mut kz, &mut ko, &mut undo, 4);
                                        tighten_urange(
                                            lhs, ty, 1, m, &mut u_min, &mut u_max, &mut kz, &mut ko,
                                            &mut undo, &mut range_undo,
                                        );
                                    }
                                    ICmpOp::ULt | ICmpOp::ULe | ICmpOp::UGt | ICmpOp::UGe => {
                                        apply_urange_fact(
                                            lhs, ty, eff_op, ck, &defs, &mut u_min, &mut u_max, &mut kz,
                                            &mut ko, &mut undo, &mut range_undo, 3,
                                        );
                                    }
                                    _ => {}
                                }
                            }
                        }
                        Terminator::BrIf { cond, then_bb, else_bb } if then_bb != else_bb => {
                            let is_then = if blk == then_bb {
                                Some(true)
                            } else if blk == else_bb {
                                Some(false)
                            } else {
                                None
                            };
                            if let Some(t) = is_then {
                                let cty = val_ty_ref[cond.index()];
                                if cty.is_scalar_gpr() {
                                    if t {
                                        apply_ne_zero_fact(cond, cty, &defs, &mut kz, &mut ko, &mut undo, 4);
                                        tighten_urange(
                                            cond, cty, 1, cty.mask_u64(), &mut u_min, &mut u_max,
                                            &mut kz, &mut ko, &mut undo, &mut range_undo,
                                        );
                                    } else {
                                        apply_eq_fact(cond, cty, 0, &defs, &mut kz, &mut ko, &mut undo, 4);
                                        tighten_urange(
                                            cond, cty, 0, 0, &mut u_min, &mut u_max,
                                            &mut kz, &mut ko, &mut undo, &mut range_undo,
                                        );
                                    }
                                }
                                if let Some(DefInfo::ICmpImm(ty, op, lhs, imm)) = defs.get(cond.index()).copied() {
                                    let eff_op = if t { op } else { op.invert() };
                                    let m = ty.mask_u64();
                                    let ck = imm & m;
                                    match eff_op {
                                        ICmpOp::Eq => {
                                            apply_eq_fact(lhs, ty, ck, &defs, &mut kz, &mut ko, &mut undo, 4);
                                            apply_urange_fact(
                                                lhs, ty, eff_op, ck, &defs, &mut u_min, &mut u_max,
                                                &mut kz, &mut ko, &mut undo, &mut range_undo, 3,
                                            );
                                        }
                                        ICmpOp::Ne if ck == 0 => {
                                            apply_ne_zero_fact(lhs, ty, &defs, &mut kz, &mut ko, &mut undo, 4);
                                            tighten_urange(
                                                lhs, ty, 1, m, &mut u_min, &mut u_max, &mut kz, &mut ko,
                                                &mut undo, &mut range_undo,
                                            );
                                        }
                                        ICmpOp::ULt | ICmpOp::ULe | ICmpOp::UGt | ICmpOp::UGe => {
                                            apply_urange_fact(
                                                lhs, ty, eff_op, ck, &defs, &mut u_min, &mut u_max,
                                                &mut kz, &mut ko, &mut undo, &mut range_undo, 3,
                                            );
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        Terminator::Switch { val, ty, default, ref cases } if blk != default => {
                            let mut unique_k: Option<u64> = None;
                            let mut multi = false;
                            for &(k, tgt) in cases {
                                if tgt == blk {
                                    if unique_k.is_some() {
                                        multi = true;
                                        break;
                                    }
                                    unique_k = Some(k);
                                }
                            }
                            if !multi
                                && let Some(k) = unique_k
                            {
                                apply_eq_fact(val, ty, k, &defs, &mut kz, &mut ko, &mut undo, 4);
                                tighten_urange(
                                    val, ty, k, k, &mut u_min, &mut u_max, &mut kz, &mut ko,
                                    &mut undo, &mut range_undo,
                                );
                            }
                        }
                        _ => {}
                    }
                }

                for inst in &mut f.blocks[bi].insts {
                    if has_select {
                        inst.remap_uses(|v| {
                            let nv = resolve_dom_select(*v, val_ty_ref, &defs, &kz, &ko, &u_min, &u_max);
                            if nv != *v {
                                *v = nv;
                                changed = true;
                            }
                        });
                    }
                    if let Some((dst, z, o)) = compute_inst_bits(inst, &kz, &ko) {
                        tighten(dst, z, o, &mut kz, &mut ko, &mut undo);
                    }
                    if let Some((dst, lo, hi)) = compute_inst_urange(inst, &defs, &kz, &ko, &u_min, &u_max) {
                        let dty = val_ty_ref[dst.index()];
                        tighten_urange(
                            dst, dty, lo, hi, &mut u_min, &mut u_max, &mut kz, &mut ko,
                            &mut undo, &mut range_undo,
                        );
                    }
                    match *inst {
                        Inst::Select { dst, ty, cond, tval, fval } => {
                            if let Some(b) = eval_known_cond(cond, val_ty_ref, &defs, &kz, &ko, &u_min, &u_max) {
                                let chosen = if b { tval } else { fval };
                                *inst = Inst::Copy { dst, ty, src: chosen };
                                if ty.is_scalar_gpr() {
                                    tighten(dst, kz[chosen.index()], ko[chosen.index()], &mut kz, &mut ko, &mut undo);
                                    let (clo, chi) = eff_urange(chosen, ty, &defs, &kz, &ko, &u_min, &u_max);
                                    tighten_urange(
                                        dst, ty, clo, chi, &mut u_min, &mut u_max, &mut kz, &mut ko,
                                        &mut undo, &mut range_undo,
                                    );
                                }
                                changed = true;
                            }
                        }
                        Inst::IntBinImm { dst, ty, op: IntBinOp::And, lhs, imm } if ty.is_scalar_gpr() => {
                            let m = ty.mask_u64();
                            let k = imm & m;
                            let lz = kz[lhs.index()] & m;
                            let lo = ko[lhs.index()] & m;
                            if (k & !lz) == 0 {
                                *inst = Inst::Const { dst, ty, val: 0 };
                                tighten(dst, u64::MAX, 0, &mut kz, &mut ko, &mut undo);
                                changed = true;
                            } else if (k & !lo) == 0 {
                                *inst = Inst::Const { dst, ty, val: k };
                                tighten(dst, ((!k) & m) | !m, k, &mut kz, &mut ko, &mut undo);
                                changed = true;
                            } else if ((!lz) & m & !k) == 0 {
                                *inst = Inst::Copy { dst, ty, src: lhs };
                                changed = true;
                            }
                        }
                        Inst::IntBinImm { dst, ty, op: IntBinOp::Or, lhs, imm } if ty.is_scalar_gpr() => {
                            let m = ty.mask_u64();
                            let k = imm & m;
                            let lo = ko[lhs.index()] & m;
                            if (k & !lo) == 0 {
                                *inst = Inst::Copy { dst, ty, src: lhs };
                                changed = true;
                            }
                        }
                        Inst::ICmpImm { dst, ty, op, lhs, imm } if ty.is_scalar_gpr() => {
                            let ck = imm & ty.mask_u64();
                            let (llo, lhi) = eff_urange(lhs, ty, &defs, &kz, &ko, &u_min, &u_max);
                            if let Some(res) = eval_known_bits_icmp(ty, op, kz[lhs.index()], ko[lhs.index()], imm)
                                .or_else(|| eval_urange_icmp(ty, op, llo, lhi, ck, ck))
                            {
                                let c = u64::from(res);
                                *inst = Inst::Const { dst, ty: Ty::I8, val: c };
                                tighten(dst, (!c) | !1u64, c, &mut kz, &mut ko, &mut undo);
                                changed = true;
                            }
                        }
                        Inst::ICmp { dst, ty, op, lhs, rhs } if ty.is_scalar_gpr() => {
                            let (llo, lhi) = eff_urange(lhs, ty, &defs, &kz, &ko, &u_min, &u_max);
                            let (rlo, rhi) = eff_urange(rhs, ty, &defs, &kz, &ko, &u_min, &u_max);
                            if let Some(res) = eval_known_bits_icmp2(
                                ty,
                                op,
                                kz[lhs.index()],
                                ko[lhs.index()],
                                kz[rhs.index()],
                                ko[rhs.index()],
                            )
                            .or_else(|| eval_urange_icmp(ty, op, llo, lhi, rlo, rhi))
                            {
                                let c = u64::from(res);
                                *inst = Inst::Const { dst, ty: Ty::I8, val: c };
                                tighten(dst, (!c) | !1u64, c, &mut kz, &mut ko, &mut undo);
                                changed = true;
                            }
                        }
                        Inst::SExt { dst, dst_ty, src_ty, src }
                            if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() =>
                        {
                            let sign = 1u64 << (src_ty.bits() - 1);
                            if (kz[src.index()] & sign) != 0 {
                                let sm = src_ty.mask_u64();
                                let sz = kz[src.index()] & sm;
                                let so = ko[src.index()] & sm;
                                if (sz & so) == 0 && (sz | so) == sm {
                                    *inst = Inst::Const { dst, ty: dst_ty, val: so };
                                    tighten(
                                        dst,
                                        ((!so) & dst_ty.mask_u64()) | !dst_ty.mask_u64(),
                                        so,
                                        &mut kz,
                                        &mut ko,
                                        &mut undo,
                                    );
                                } else if let DefInfo::Trunc(tty, orig) = defs[src.index()]
                                    && tty == src_ty
                                    && f.val_ty.get(orig.index()).copied() == Some(dst_ty)
                                    && (kz[orig.index()] & (dst_ty.mask_u64() & !sm))
                                        == (dst_ty.mask_u64() & !sm)
                                {
                                    *inst = Inst::Copy { dst, ty: dst_ty, src: orig };
                                } else {
                                    *inst = Inst::ZExt { dst, dst_ty, src_ty, src };
                                }
                                changed = true;
                            }
                        }
                        Inst::ZExt { dst, dst_ty, src_ty, src }
                            if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() =>
                        {
                            let sm = src_ty.mask_u64();
                            let sz = kz[src.index()] & sm;
                            let so = ko[src.index()] & sm;
                            if (sz & so) == 0 && (sz | so) == sm {
                                *inst = Inst::Const { dst, ty: dst_ty, val: so };
                                tighten(dst, ((!so) & dst_ty.mask_u64()) | !dst_ty.mask_u64(), so, &mut kz, &mut ko, &mut undo);
                                changed = true;
                            } else if let DefInfo::Trunc(tty, orig) = defs[src.index()]
                                && tty == src_ty
                                && f.val_ty.get(orig.index()).copied() == Some(dst_ty)
                            {
                                let upper = dst_ty.mask_u64() & !sm;
                                if (kz[orig.index()] & upper) == upper {
                                    *inst = Inst::Copy { dst, ty: dst_ty, src: orig };
                                    changed = true;
                                }
                            }
                        }
                        _ => {}
                    }
                }

                if has_select {
                    f.blocks[bi].term.remap_uses(|v| {
                        let nv = resolve_dom_select(*v, val_ty_ref, &defs, &kz, &ko, &u_min, &u_max);
                        if nv != *v {
                            *v = nv;
                            changed = true;
                        }
                    });
                }

                match f.blocks[bi].term {
                    Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } if then_bb != else_bb => {
                        let ck = imm & ty.mask_u64();
                        let (llo, lhi) = eff_urange(lhs, ty, &defs, &kz, &ko, &u_min, &u_max);
                        if let Some(res) = eval_known_bits_icmp(ty, op, kz[lhs.index()], ko[lhs.index()], imm)
                            .or_else(|| eval_urange_icmp(ty, op, llo, lhi, ck, ck))
                        {
                            f.blocks[bi].term = Terminator::Jump(if res { then_bb } else { else_bb });
                            changed = true;
                            cfg_changed = true;
                        }
                    }
                    Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } if then_bb != else_bb => {
                        let (llo, lhi) = eff_urange(lhs, ty, &defs, &kz, &ko, &u_min, &u_max);
                        let (rlo, rhi) = eff_urange(rhs, ty, &defs, &kz, &ko, &u_min, &u_max);
                        if let Some(res) = eval_known_bits_icmp2(
                            ty,
                            op,
                            kz[lhs.index()],
                            ko[lhs.index()],
                            kz[rhs.index()],
                            ko[rhs.index()],
                        )
                        .or_else(|| eval_urange_icmp(ty, op, llo, lhi, rlo, rhi))
                        {
                            f.blocks[bi].term = Terminator::Jump(if res { then_bb } else { else_bb });
                            changed = true;
                            cfg_changed = true;
                        }
                    }
                    Terminator::BrIf { cond, then_bb, else_bb } if then_bb != else_bb => {
                        if (kz[cond.index()] & 0xFF) == 0xFF {
                            f.blocks[bi].term = Terminator::Jump(else_bb);
                            changed = true;
                            cfg_changed = true;
                        } else if (ko[cond.index()] & 0xFF) != 0 {
                            f.blocks[bi].term = Terminator::Jump(then_bb);
                            changed = true;
                            cfg_changed = true;
                        }
                    }
                    _ => {}
                }

                for &ch in dom.children[bi].iter().rev() {
                    work.push(Step::Enter(Some(blk), ch));
                }
            }
        }
    }

    trim_vec(&mut defs);
    trim_vec(&mut is_lpad);
    trim_vec(&mut kz);
    trim_vec(&mut ko);
    scratch.kb_defs = defs;
    scratch.kb_is_lpad = is_lpad;
    scratch.kb_kz = kz;
    scratch.kb_ko = ko;
    (changed, cfg_changed)
    })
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

fn fn_may_have_readonly_load(f: &SsaFn) -> bool {
    let mut has_load = false;
    let mut has_ro_source = !f.param_readonly.is_empty() || !f.param_word_freeze.is_empty();
    for b in &f.blocks {
        for inst in &b.insts {
            match *inst {
                Inst::Load { .. } | Inst::VecLoad { .. } | Inst::LoadIdx { .. } => has_load = true,
                Inst::GlobalAddr { kind: GlobalKind::Rodata(_), .. } => has_ro_source = true,
                _ => {}
            }
            if has_load && has_ro_source {
                return true;
            }
        }
    }
    false
}

fn dom_gvn_pass(f: &mut SsaFn, attrs: Option<&[FnAttrs]>, dom: &DomTree, preds: &[Vec<BlockId>]) -> bool {
    if dom.rpo.is_empty() {
        return false;
    }
    let ptrs_opt = fn_may_have_readonly_load(f).then(|| crate::mem_opt::PtrTable::build_with_rpo(f, &dom.rpo));
    let ptrs_ref = ptrs_opt.as_ref();
    let nv = f.val_ty.len();
    with_gvn_scratch(|scratch| {
    scratch.gvn_repl.clear();
    scratch.gvn_repl.extend((0..nv as u32).map(Val));
    scratch.gvn_table.clear();
    scratch.gvn_undo.clear();
    scratch.gvn_pure_calls.clear();
    scratch.gvn_undo_calls.clear();
    let repl = &mut scratch.gvn_repl;
    let table = &mut scratch.gvn_table;
    let undo = &mut scratch.gvn_undo;
    let pure_calls = &mut scratch.gvn_pure_calls;
    let undo_calls = &mut scratch.gvn_undo_calls;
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
        ptrs: Option<&crate::mem_opt::PtrTable>,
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
        let n_insts = f.blocks[bi].insts.len();
        let mut write = 0usize;
        for read in 0..n_insts {
            {
                let inst = &mut f.blocks[bi].insts[read];
                inst.remap_uses(|v| {
                    let r = resolve(*v, repl);
                    if r != *v {
                        *v = r;
                        *changed = true;
                    }
                });
                if let Inst::Call(ref ci) = *inst
                    && let Some(lp) = ci.lpad
                {
                    if pre_lpad_mark.is_none() {
                        pre_lpad_mark = Some((undo.len(), undo_calls.len()));
                    }
                    lpad_targets.push(lp);
                }
                if let Inst::Copy { dst, src, .. } = *inst {
                    repl[dst.index()] = src;
                    *changed = true;
                    continue;
                }
                if let Inst::Call(ref ci) = *inst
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
            }
            let key_dst = {
                let inst = &f.blocks[bi].insts[read];
                inst.dst().and_then(|dst| {
                    expr_key(inst)
                        .or_else(|| {
                            let ptrs = ptrs?;
                            match *inst {
                                Inst::Load { ty, ptr, off, .. } => {
                                    let loc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                                    ptrs.is_readonly_loc(f, loc).then_some(ExprKey::RoLoad(loc.base, loc.off, ty))
                                }
                                Inst::VecLoad { ptr, off, .. } => {
                                    let loc = ptrs.loc_of_ptr(ptr, off, 16);
                                    ptrs.is_readonly_loc(f, loc).then_some(ExprKey::RoLoad(loc.base, loc.off, Ty::V128))
                                }
                                Inst::LoadIdx { ty, base, idx, scale, .. } if ptrs.is_readonly_ptr(base) => {
                                    let (b, boff) = ptrs.base_and_off(base);
                                    Some(ExprKey::RoLoadIdx(b, boff, idx, scale, ty))
                                }
                                _ => None,
                            }
                        })
                        .map(|k| (dst, k))
                })
            };
            if let Some((dst, key)) = key_dst {
                if let Some(&prev) = table.get(&key) {
                    repl[dst.index()] = prev;
                    *changed = true;
                    continue;
                }
                let prev_entry = table.insert(key, dst);
                undo.push((key, prev_entry));
            }
            if write != read {
                f.blocks[bi].insts.swap(write, read);
            }
            write += 1;
        }
        f.blocks[bi].insts.truncate(write);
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
                dfs(f, dom, preds, ptrs, attrs, child, repl, table, undo, pure_calls, undo_calls, changed);
            }
            unwind_to(table, undo, pure_calls, undo_calls, lp_undo, lp_calls);
            for child in pre_call_children {
                dfs(f, dom, preds, ptrs, attrs, child, repl, table, undo, pure_calls, undo_calls, changed);
            }
        } else {
            for &child in &dom.children[bi] {
                dfs(f, dom, preds, ptrs, attrs, child, repl, table, undo, pure_calls, undo_calls, changed);
            }
        }
        unwind_to(table, undo, pure_calls, undo_calls, mark, mark_calls);
    }

    crate::deep::walk(f.blocks.len(), || {
        dfs(
            f,
            dom,
            preds,
            ptrs_ref,
            attrs,
            BlockId::ENTRY,
            repl,
            table,
            undo,
            pure_calls,
            undo_calls,
            &mut changed,
        );
    });
    if changed {
        apply_val_replacements(f, repl);
    }
    trim_vec(&mut scratch.gvn_repl);
    scratch.gvn_table.clear();
    if scratch.gvn_table.capacity() > MAX_GVN_SCRATCH_CAP {
        scratch.gvn_table.shrink_to(0);
    }
    trim_vec(&mut scratch.gvn_undo);
    scratch.gvn_pure_calls.clear();
    if scratch.gvn_pure_calls.capacity() > MAX_GVN_SCRATCH_CAP {
        scratch.gvn_pure_calls.shrink_to(0);
    }
    trim_vec(&mut scratch.gvn_undo_calls);
    changed
    })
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

/// Wave 108 (`#2525`): Lightweight `O(N)` GVN-PRE (Partial Redundancy Elimination) for 2-predecessor merge
/// blocks (both diamond merges `A -> B/C -> M` AND loop headers `pre/latch -> hdr`)!
/// Eliminates partially-redundant pure non-trapping ALU/address expressions AND `readonly` loads (`Rodata`,
/// `param_readonly`, `param_word_freeze`) that are already available on one predecessor (or its dominators)
/// by hoisting a single copy onto the non-critical missing predecessor (`Terminator::Jump(M)`) and merging
/// via a header/merge `Phi` (or merging directly via `Phi` when available on BOTH predecessors!).
fn gvn_pre(f: &mut SsaFn, dom: &DomTree, preds: &[Vec<BlockId>]) -> bool {
    if f.blocks.len() < 3 || dom.rpo.is_empty() {
        return false;
    }
    let has_merge_cand = dom.rpo.iter().any(|&m_bb| {
        if m_bb == BlockId::ENTRY {
            return false;
        }
        let mi = m_bb.index();
        if preds[mi].len() != 2 {
            return false;
        }
        let p0 = preds[mi][0];
        let p1 = preds[mi][1];
        p0 != p1
            && p0 != m_bb
            && p1 != m_bb
            && dom.is_reachable(p0)
            && dom.is_reachable(p1)
            && f.blocks[mi].insts.iter().any(|inst| {
                matches!(
                    *inst,
                    Inst::IntBin { .. }
                        | Inst::IntBinImm { .. }
                        | Inst::IntUn { .. }
                        | Inst::PtrIdx { .. }
                        | Inst::MAdd { .. }
                        | Inst::Load { .. }
                )
            })
    });
    if !has_merge_cand {
        return false;
    }
    crate::check::pass(f, "gvn.pre", |f| gvn_pre_pass(f, dom, preds))
}

fn gvn_pre_pass(f: &mut SsaFn, dom: &DomTree, preds: &[Vec<BlockId>]) -> bool {
    const MAX_PRE_PER_FN: usize = 8;

    let nb = f.blocks.len();
    let nv = f.val_ty.len();
    let ptrs_opt = fn_may_have_readonly_load(f).then(|| crate::mem_opt::PtrTable::build_with_rpo(f, &dom.rpo));

    let mut is_lpad = vec![false; nb];
    let mut def_blk = vec![u32::MAX; nv];
    let mut blk_has_lpad_call = vec![false; nb];
    for (bi, b) in f.blocks.iter().enumerate() {
        let bu = bi as u32;
        for phi in &b.phis {
            def_blk[phi.dst.index()] = bu;
        }
        for inst in &b.insts {
            inst.for_each_def(|d| def_blk[d.index()] = bu);
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
            {
                blk_has_lpad_call[bi] = true;
                if lp.index() < nb {
                    is_lpad[lp.index()] = true;
                }
            }
        }
    }

    let pre_key = |f: &SsaFn, inst: &Inst| -> Option<ExprKey> {
        match *inst {
            Inst::IntBin { op, .. }
                if !matches!(op, IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem) =>
            {
                expr_key(inst)
            }
            Inst::IntBinImm { ty, op, imm, .. } if !op.may_trap_by(ty, imm) => expr_key(inst),
            Inst::IntUn { .. } | Inst::PtrIdx { .. } | Inst::MAdd { .. } => expr_key(inst),
            Inst::Load { ty, ptr, off, .. } => {
                let ptrs = ptrs_opt.as_ref()?;
                let loc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                ptrs.is_readonly_loc(f, loc).then_some(ExprKey::RoLoad(loc.base, loc.off, ty))
            }
            _ => None,
        }
    };

    // Build per-block available `ExprKey -> Val` map (skipping blocks with unwinding calls so post-call defs never leak).
    let mut blk_exprs: Vec<FxMap<ExprKey, Val>> = vec![FxMap::default(); nb];
    for &b in &dom.rpo {
        let bi = b.index();
        if blk_has_lpad_call[bi] {
            continue;
        }
        for inst in &f.blocks[bi].insts {
            if let Some(dst) = inst.dst()
                && let Some(k) = pre_key(f, inst)
            {
                blk_exprs[bi].entry(k).or_insert(dst);
            }
        }
    }

    // Lookup `key` in `start_bb` or any dominator of `start_bb` (walk up `dom.idom`, bounded by tree height).
    let lookup_avail = |start_bb: BlockId, key: &ExprKey, blk_exprs: &[FxMap<ExprKey, Val>]| -> Option<Val> {
        let mut cur = start_bb;
        for _ in 0..64 {
            if let Some(&v) = blk_exprs[cur.index()].get(key) {
                return Some(v);
            }
            if cur == BlockId::ENTRY {
                break;
            }
            let parent = BlockId(dom.idom[cur.index()]);
            if parent == cur || parent.index() >= nb {
                break;
            }
            cur = parent;
        }
        None
    };

    let mut repl: Vec<Val> = (0..nv as u32).map(Val).collect();
    let mut total_pre = 0usize;
    let mut changed = false;

    for &m_bb in &dom.rpo {
        if total_pre >= MAX_PRE_PER_FN {
            break;
        }
        let mi = m_bb.index();
        if m_bb == BlockId::ENTRY || is_lpad[mi] || preds[mi].len() != 2 {
            continue;
        }
        let p0 = preds[mi][0];
        let p1 = preds[mi][1];
        if p0 == p1 || p0 == m_bb || p1 == m_bb || !dom.is_reachable(p0) || !dom.is_reachable(p1) {
            continue;
        }
        // Build `M`-Phi operand translation maps for `p0` and `p1`.
        let mut phi_for_p0: FxMap<u32, Val> = FxMap::default();
        let mut phi_for_p1: FxMap<u32, Val> = FxMap::default();
        for phi in &f.blocks[mi].phis {
            if let Some(&(_, v0)) = phi.args.iter().find(|&&(pr, _)| pr == p0)
                && let Some(&(_, v1)) = phi.args.iter().find(|&&(pr, _)| pr == p1)
            {
                phi_for_p0.insert(phi.dst.0, v0);
                phi_for_p1.insert(phi.dst.0, v1);
            }
        }

        let inst_len = f.blocks[mi].insts.len();
        let mut drop_ii: Vec<usize> = Vec::new();
        for ii in 0..inst_len {
            if total_pre >= MAX_PRE_PER_FN {
                break;
            }
            let inst = f.blocks[mi].insts[ii].clone();
            let Some(dst) = inst.dst() else { continue };
            // Require every operand to either be an `M`-Phi or strictly dominate `m_bb` (not defined earlier in `M`).
            let mut ops_ok = true;
            inst.for_each_use(|u| {
                let db = def_blk.get(u.index()).copied().unwrap_or(u32::MAX);
                if db == mi as u32 && !phi_for_p0.contains_key(&u.0) {
                    ops_ok = false;
                } else if db == u32::MAX {
                    ops_ok = false;
                }
            });
            if !ops_ok {
                continue;
            }
            // Build translated instructions for `p0` and `p1`.
            let mut i0 = inst.clone();
            i0.remap_uses(|u| {
                if let Some(&v) = phi_for_p0.get(&u.0) {
                    *u = v;
                }
            });
            let mut i1 = inst.clone();
            i1.remap_uses(|u| {
                if let Some(&v) = phi_for_p1.get(&u.0) {
                    *u = v;
                }
            });
            let (Some(k0), Some(k1)) = (pre_key(f, &i0), pre_key(f, &i1)) else {
                continue;
            };
            let v0_opt = lookup_avail(p0, &k0, &blk_exprs);
            let v1_opt = lookup_avail(p1, &k1, &blk_exprs);

            match (v0_opt, v1_opt) {
                (Some(v0), Some(v1)) => {
                    // Fully redundant across BOTH predecessors!
                    let dty = f.val_ty(dst);
                    let pv = f.new_val(dty);
                    repl.push(pv);
                    def_blk.push(mi as u32);
                    f.blocks[mi].phis.push(crate::ir::Phi { dst: pv, ty: dty, args: vec![(p0, v0), (p1, v1)] });
                    repl[dst.index()] = pv;
                    drop_ii.push(ii);
                    total_pre += 1;
                    changed = true;
                }
                (Some(v_avail), None) | (None, Some(v_avail)) => {
                    let (p_avail, p_miss, mut i_miss, k_miss) = if v0_opt.is_some() {
                        (p0, p1, i1, k1)
                    } else {
                        (p1, p0, i0, k0)
                    };
                    // Strictly require non-critical edge (`Terminator::Jump(m_bb)`) on `p_miss` so moving
                    // `i_miss` into `p_miss` NEVER executes on any path that didn't already execute `m_bb`!
                    if f.blocks[p_miss.index()].term != Terminator::Jump(m_bb) || blk_has_lpad_call[p_miss.index()] {
                        continue;
                    }
                    // Verify all operands of `i_miss` dominate `p_miss`.
                    let mut miss_dom_ok = true;
                    i_miss.for_each_use(|u| {
                        let db = def_blk.get(u.index()).copied().unwrap_or(u32::MAX);
                        if db == u32::MAX || !dom.dominates(BlockId(db), p_miss) {
                            miss_dom_ok = false;
                        }
                    });
                    if !miss_dom_ok {
                        continue;
                    }
                    // Also require `v_avail` to dominate `p_avail` (guaranteed by `lookup_avail`).
                    let dty = f.val_ty(dst);
                    let nv = f.new_val(dty);
                    repl.push(nv);
                    def_blk.push(p_miss.0);
                    i_miss.remap_defs(|d| *d = nv);
                    f.blocks[p_miss.index()].insts.push(i_miss);
                    blk_exprs[p_miss.index()].insert(k_miss, nv);

                    let pv = f.new_val(dty);
                    repl.push(pv);
                    def_blk.push(mi as u32);
                    let args = if p_avail == p0 { vec![(p0, v_avail), (p1, nv)] } else { vec![(p0, nv), (p1, v_avail)] };
                    f.blocks[mi].phis.push(crate::ir::Phi { dst: pv, ty: dty, args });
                    repl[dst.index()] = pv;
                    drop_ii.push(ii);
                    total_pre += 1;
                    changed = true;
                }
                (None, None) => {}
            }
        }
        if !drop_ii.is_empty() {
            let mut idx = 0usize;
            f.blocks[mi].insts.retain(|_| {
                let keep = !drop_ii.contains(&idx);
                idx += 1;
                keep
            });
        }
    }

    if changed {
        apply_val_replacements(f, &mut repl);
    }
    changed
}

/// Wave 115: Result of intersecting two constant-RHS comparisons on the same integer scalar `x`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RangeFold {
    AlwaysFalse,
    AlwaysTrue,
    SingleCmp(ICmpOp, u64),
    SubUle { lo: u64, span: u64 },
}

/// Exact two-sided interval intersection for `(x op1 c1) && (x op2 c2)` on `I8 | I16 | I32 | I64`.
/// Sound for ALL unsigned & signed values in two's complement (including ranges straddling 0).
fn intersect_icmp_imm_ranges(ty: Ty, op1: ICmpOp, c1: u64, op2: ICmpOp, c2: u64) -> Option<RangeFold> {
    if !matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64) {
        return None;
    }
    let mask = ty.mask_u64();
    let is_u = |op: ICmpOp| matches!(op, ICmpOp::ULt | ICmpOp::ULe | ICmpOp::UGt | ICmpOp::UGe);
    let is_s = |op: ICmpOp| matches!(op, ICmpOp::SLt | ICmpOp::SLe | ICmpOp::SGt | ICmpOp::SGe);

    let (use_signed, ok) = match (op1, op2) {
        (a, b) if is_u(a) && is_u(b) => (false, true),
        (a, b) if is_s(a) && is_s(b) => (true, true),
        (ICmpOp::Eq, b) if is_u(b) => (false, true),
        (a, ICmpOp::Eq) if is_u(a) => (false, true),
        (ICmpOp::Eq, b) if is_s(b) => (true, true),
        (a, ICmpOp::Eq) if is_s(a) => (true, true),
        (ICmpOp::Eq, ICmpOp::Eq) => (false, true),
        _ => (false, false),
    };
    if !ok {
        return None;
    }

    if !use_signed {
        let u_iv = |op: ICmpOp, raw: u64| -> Option<(u64, u64)> {
            let c = raw & mask;
            match op {
                ICmpOp::Eq => Some((c, c)),
                ICmpOp::UGe => Some((c, mask)),
                ICmpOp::UGt => (c < mask).then_some((c + 1, mask)),
                ICmpOp::ULe => Some((0, c)),
                ICmpOp::ULt => (c > 0).then_some((0, c - 1)),
                _ => None,
            }
        };
        let (Some((lo1, hi1)), Some((lo2, hi2))) = (u_iv(op1, c1), u_iv(op2, c2)) else {
            return Some(RangeFold::AlwaysFalse);
        };
        let lo = lo1.max(lo2);
        let hi = hi1.min(hi2);
        if lo > hi {
            return Some(RangeFold::AlwaysFalse);
        }
        if lo == 0 && hi == mask {
            return Some(RangeFold::AlwaysTrue);
        }
        if lo == hi {
            return Some(RangeFold::SingleCmp(ICmpOp::Eq, lo));
        }
        if lo == 0 {
            return Some(RangeFold::SingleCmp(ICmpOp::ULe, hi));
        }
        if hi == mask {
            return Some(RangeFold::SingleCmp(ICmpOp::UGe, lo));
        }
        Some(RangeFold::SubUle { lo, span: hi - lo })
    } else {
        let (s_min, s_max) = signed_ty_bounds(ty);
        let s_iv = |op: ICmpOp, raw: u64| -> Option<(i64, i64)> {
            let sc = sext_ty_i64(raw & mask, ty);
            match op {
                ICmpOp::Eq => Some((sc, sc)),
                ICmpOp::SGe => Some((sc, s_max)),
                ICmpOp::SGt => (sc < s_max).then_some((sc + 1, s_max)),
                ICmpOp::SLe => Some((s_min, sc)),
                ICmpOp::SLt => (sc > s_min).then_some((s_min, sc - 1)),
                _ => None,
            }
        };
        let (Some((lo1, hi1)), Some((lo2, hi2))) = (s_iv(op1, c1), s_iv(op2, c2)) else {
            return Some(RangeFold::AlwaysFalse);
        };
        let lo = lo1.max(lo2);
        let hi = hi1.min(hi2);
        if lo > hi {
            return Some(RangeFold::AlwaysFalse);
        }
        if lo == s_min && hi == s_max {
            return Some(RangeFold::AlwaysTrue);
        }
        let lo_u = (lo as u64) & mask;
        let hi_u = (hi as u64) & mask;
        if lo == hi {
            return Some(RangeFold::SingleCmp(ICmpOp::Eq, lo_u));
        }
        if lo == s_min {
            return Some(RangeFold::SingleCmp(ICmpOp::SLe, hi_u));
        }
        if hi == s_max {
            return Some(RangeFold::SingleCmp(ICmpOp::SGe, lo_u));
        }
        Some(RangeFold::SubUle { lo: lo_u, span: hi_u.wrapping_sub(lo_u) & mask })
    }
}

/// Wave 115: Collapses chained two-sided range-check branches on the same integer `x`:
///   `A: if x >= lo { goto B } else { goto M }`
///   `B: if x <= hi { goto P } else { goto M }`
/// (and all OR/inverted/signed forms such as `x < lo || x > hi`) into a SINGLE unsigned range check:
///   `A: diff = x - lo; if diff <=u (hi - lo) { goto P } else { goto M }`!
fn fold_range_check_branches(f: &mut SsaFn, preds: &[Vec<BlockId>]) -> bool {
    if f.blocks.len() < 3 {
        return false;
    }
    crate::check::pass(f, "gvn.range_br", |f| fold_range_check_branches_pass(f, preds))
}

fn fold_range_check_branches_pass(f: &mut SsaFn, preds: &[Vec<BlockId>]) -> bool {
    let nb = f.blocks.len();
    let has_cand = f.blocks.iter().enumerate().any(|(ai, b)| {
        let Terminator::BrICmpImm { ty, then_bb, else_bb, .. } = b.term else {
            return false;
        };
        if then_bb == else_bb || !matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64) {
            return false;
        }
        let a_bb = BlockId(ai as u32);
        [then_bb, else_bb].iter().any(|&bb| {
            let bi = bb.index();
            bi != 0
                && bi != ai
                && preds[bi].len() == 1
                && preds[bi][0] == a_bb
                && f.blocks[bi].phis.is_empty()
                && f.blocks[bi].insts.is_empty()
                && matches!(f.blocks[bi].term, Terminator::BrICmpImm { .. })
        })
    });
    if !has_cand {
        return false;
    }
    let mut preds: Vec<Vec<BlockId>> = preds.to_vec();
    let mut consumed = vec![false; nb];
    let mut changed = false;

    for ai in 0..nb {
        if consumed[ai] {
            continue;
        }
        let a_bb = BlockId(ai as u32);
        for _ in 0..2 {
            let Terminator::BrICmpImm { ty, op: op1, lhs: x, imm: c1, then_bb: t1, else_bb: e1 } = f.blocks[ai].term
            else {
                break;
            };
            if t1 == e1 || !matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64) {
                break;
            }

            let mut matched: Option<(BlockId, BlockId, BlockId, RangeFold)> = None;
            for (b_bb, shared_bb, cond1_op) in [(t1, e1, op1), (e1, t1, op1.invert())] {
                let bi = b_bb.index();
                if bi == 0 || b_bb == a_bb || b_bb == shared_bb || consumed[bi] {
                    continue;
                }
                if preds[bi].len() != 1 || preds[bi][0] != a_bb {
                    continue;
                }
                if !f.blocks[bi].phis.is_empty() || !f.blocks[bi].insts.is_empty() {
                    continue;
                }
                let Terminator::BrICmpImm {
                    ty: ty2,
                    op: op2,
                    lhs: x2,
                    imm: c2,
                    then_bb: t2,
                    else_bb: e2,
                } = f.blocks[bi].term
                else {
                    continue;
                };
                if ty2 != ty || x2 != x || t2 == e2 {
                    continue;
                }
                let (other_bb, cond2_op) = if e2 == shared_bb {
                    (t2, op2)
                } else if t2 == shared_bb {
                    (e2, op2.invert())
                } else {
                    continue;
                };
                if other_bb == a_bb || other_bb == b_bb || other_bb == shared_bb {
                    continue;
                }
                if ends_with_unwinding_call(&f.blocks[ai])
                    || f.blocks[ai]
                        .insts
                        .iter()
                        .any(|i| matches!(i, Inst::Call(ci) if ci.lpad == Some(other_bb)))
                {
                    continue;
                }
                let shared_phis_ok = f.blocks[shared_bb.index()].phis.iter().all(|phi| {
                    let va = phi.args.iter().find(|&&(pr, _)| pr == a_bb).map(|&(_, v)| v);
                    let vb = phi.args.iter().find(|&&(pr, _)| pr == b_bb).map(|&(_, v)| v);
                    va.is_some() && va == vb
                });
                if !shared_phis_ok {
                    continue;
                }
                if f.blocks[other_bb.index()].phis.iter().any(|phi| phi.args.iter().any(|&(pr, _)| pr == a_bb)) {
                    continue;
                }
                if let Some(rf) = intersect_icmp_imm_ranges(ty, cond1_op, c1, cond2_op, c2) {
                    matched = Some((b_bb, shared_bb, other_bb, rf));
                    break;
                }
            }

            let Some((b_bb, shared_bb, other_bb, rf)) = matched else {
                break;
            };
            let bi = b_bb.index();
            let si = shared_bb.index();
            let oi = other_bb.index();

            match rf {
                RangeFold::AlwaysFalse => {
                    f.blocks[ai].term = Terminator::Jump(shared_bb);
                    for phi in &mut f.blocks[si].phis {
                        phi.args.retain(|&(pr, _)| pr != b_bb);
                    }
                    for phi in &mut f.blocks[oi].phis {
                        phi.args.retain(|&(pr, _)| pr != b_bb);
                    }
                    preds[si].retain(|&p| p != b_bb);
                    preds[oi].retain(|&p| p != b_bb);
                }
                RangeFold::AlwaysTrue => {
                    f.blocks[ai].term = Terminator::Jump(other_bb);
                    for phi in &mut f.blocks[si].phis {
                        phi.args.retain(|&(pr, _)| pr != a_bb && pr != b_bb);
                    }
                    for phi in &mut f.blocks[oi].phis {
                        for (pr, _) in &mut phi.args {
                            if *pr == b_bb {
                                *pr = a_bb;
                            }
                        }
                    }
                    preds[si].retain(|&p| p != a_bb && p != b_bb);
                    for p in &mut preds[oi] {
                        if *p == b_bb {
                            *p = a_bb;
                        }
                    }
                }
                RangeFold::SingleCmp(cop, k) => {
                    f.blocks[ai].term = Terminator::BrICmpImm {
                        ty,
                        op: cop,
                        lhs: x,
                        imm: k,
                        then_bb: other_bb,
                        else_bb: shared_bb,
                    };
                    for phi in &mut f.blocks[si].phis {
                        phi.args.retain(|&(pr, _)| pr != b_bb);
                    }
                    for phi in &mut f.blocks[oi].phis {
                        for (pr, _) in &mut phi.args {
                            if *pr == b_bb {
                                *pr = a_bb;
                            }
                        }
                    }
                    preds[si].retain(|&p| p != b_bb);
                    for p in &mut preds[oi] {
                        if *p == b_bb {
                            *p = a_bb;
                        }
                    }
                }
                RangeFold::SubUle { lo, span } => {
                    let diff = f.new_val(ty);
                    f.blocks[ai].insts.push(Inst::IntBinImm {
                        dst: diff,
                        ty,
                        op: IntBinOp::Sub,
                        lhs: x,
                        imm: lo,
                    });
                    f.blocks[ai].term = Terminator::BrICmpImm {
                        ty,
                        op: ICmpOp::ULe,
                        lhs: diff,
                        imm: span,
                        then_bb: other_bb,
                        else_bb: shared_bb,
                    };
                    for phi in &mut f.blocks[si].phis {
                        phi.args.retain(|&(pr, _)| pr != b_bb);
                    }
                    for phi in &mut f.blocks[oi].phis {
                        for (pr, _) in &mut phi.args {
                            if *pr == b_bb {
                                *pr = a_bb;
                            }
                        }
                    }
                    preds[si].retain(|&p| p != b_bb);
                    for p in &mut preds[oi] {
                        if *p == b_bb {
                            *p = a_bb;
                        }
                    }
                }
            }
            f.blocks[bi].term = Terminator::Unreachable;
            preds[bi].clear();
            consumed[bi] = true;
            changed = true;
        }
    }

    changed
}

/// Wave 106 (`#2456` §2) + Wave 115: Branchless Multi-Word `PartialEq` (`Xor + Or`) Collapse!
/// Collapses chained pure/stack-slot/`param_word_freeze` equality conjunctions:
///   - Intermediate `BrICmp -> BrICmp` links (`A: a0 == b0 ? B : M`, `B: a1 == b1 ? C : M`), AND
///   - Wave 115 terminal `#[derive(PartialEq)]` `Ret(ICmp(Eq, last_a, last_b))` and `Jump(merge)` Phi tails!
/// Up to 4 words (32B structs like `Rec32`, `SpanData`, `DefId`, `Ty`, `Predicate`, `Clause`) collapse into
/// ONE block `((a0 ^ b0) | (a1 ^ b1) | ...) == 0`, immediately feeding `vectorize_eq_xor_or_to_v128`!
fn fold_eq_chains_to_xor_or_with_rpo(
    f: &mut SsaFn,
    preds: &[Vec<BlockId>],
    rpo_hint: Option<&[BlockId]>,
) -> bool {
    if f.blocks.len() < 3 {
        return false;
    }
    let has_cand = f.blocks.iter().enumerate().any(|(ai, b)| {
        if ends_with_unwinding_call(b) {
            return false;
        }
        let next_pair = match b.term {
            Terminator::BrICmp { ty, op: ICmpOp::Eq, then_bb, else_bb, .. }
            | Terminator::BrICmpImm { ty, op: ICmpOp::Eq, then_bb, else_bb, .. }
                if ty.is_scalar_gpr() && then_bb != else_bb =>
            {
                Some((then_bb, else_bb))
            }
            Terminator::BrICmp { ty, op: ICmpOp::Ne, then_bb, else_bb, .. }
            | Terminator::BrICmpImm { ty, op: ICmpOp::Ne, then_bb, else_bb, .. }
                if ty.is_scalar_gpr() && then_bb != else_bb =>
            {
                Some((else_bb, then_bb))
            }
            _ => None,
        };
        let Some((b_bb, miss_bb)) = next_pair else {
            return false;
        };
        let a_bb = BlockId(ai as u32);
        let bi = b_bb.index();
        bi != 0
            && b_bb != a_bb
            && b_bb != miss_bb
            && a_bb != miss_bb
            && preds[bi].len() == 1
            && preds[bi][0] == a_bb
            && f.blocks[bi].phis.is_empty()
            && f.blocks[bi].insts.len() <= 12
    });
    if !has_cand {
        return false;
    }
    crate::check::pass(f, "gvn.eq_xor_or", |f| {
        fold_eq_chains_to_xor_or_pass(f, preds, rpo_hint)
    })
}

fn fold_eq_chains_to_xor_or_pass(
    f: &mut SsaFn,
    preds: &[Vec<BlockId>],
    rpo_hint: Option<&[BlockId]>,
) -> bool {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum EqRhs {
        Val(Val),
        Imm(u64),
    }

    let parse_eq = |term: &Terminator| -> Option<(Ty, Val, EqRhs, BlockId, BlockId)> {
        match *term {
            Terminator::BrICmp { ty, op: ICmpOp::Eq, lhs, rhs, then_bb, else_bb }
                if ty.is_scalar_gpr() && then_bb != else_bb =>
            {
                Some((ty, lhs, EqRhs::Val(rhs), then_bb, else_bb))
            }
            Terminator::BrICmp { ty, op: ICmpOp::Ne, lhs, rhs, then_bb, else_bb }
                if ty.is_scalar_gpr() && then_bb != else_bb =>
            {
                Some((ty, lhs, EqRhs::Val(rhs), else_bb, then_bb))
            }
            Terminator::BrICmpImm { ty, op: ICmpOp::Eq, lhs, imm, then_bb, else_bb }
                if ty.is_scalar_gpr() && then_bb != else_bb =>
            {
                Some((ty, lhs, EqRhs::Imm(imm & ty.mask_u64()), then_bb, else_bb))
            }
            Terminator::BrICmpImm { ty, op: ICmpOp::Ne, lhs, imm, then_bb, else_bb }
                if ty.is_scalar_gpr() && then_bb != else_bb =>
            {
                Some((ty, lhs, EqRhs::Imm(imm & ty.mask_u64()), else_bb, then_bb))
            }
            _ => None,
        }
    };

    // Pre-scan `StackAddr`, constant pointer offsets, and scalar constants so we can safely speculate
    // in-bounds stack/`param_word_freeze` loads AND fold terminal `#[derive(PartialEq)]` `Ret`/`Phi` tails.
    let mut stack_ptrs: Vec<Option<(crate::ir::SlotId, i32)>> = vec![None; f.val_ty.len()];
    let mut base_off: Vec<Option<(Val, i64)>> = vec![None; f.val_ty.len()];
    let mut const_val: Vec<Option<u64>> = vec![None; f.val_ty.len()];
    for b in &f.blocks {
        for inst in &b.insts {
            match *inst {
                Inst::Const { dst, val, .. } => {
                    const_val[dst.index()] = Some(val);
                }
                Inst::StackAddr { dst, slot, off } => {
                    stack_ptrs[dst.index()] = Some((slot, off));
                }
                Inst::Copy { dst, src, .. } => {
                    if let Some(c) = const_val[src.index()] {
                        const_val[dst.index()] = Some(c);
                    }
                    if let Some(sp) = stack_ptrs[src.index()] {
                        stack_ptrs[dst.index()] = Some(sp);
                    }
                    base_off[dst.index()] = base_off[src.index()].or(Some((src, 0)));
                }
                Inst::Bitcast { dst, src, .. } => {
                    if let Some(sp) = stack_ptrs[src.index()] {
                        stack_ptrs[dst.index()] = Some(sp);
                    }
                    base_off[dst.index()] = base_off[src.index()].or(Some((src, 0)));
                }
                Inst::IntBinImm { dst, op: IntBinOp::Add | IntBinOp::Sub, lhs, imm, .. } => {
                    let is_sub = matches!(*inst, Inst::IntBinImm { op: IntBinOp::Sub, .. });
                    let raw_d = imm as i64;
                    let d_opt = if is_sub { raw_d.checked_neg() } else { Some(raw_d) };
                    let Some(d) = d_opt else {
                        continue;
                    };
                    if let Some((slot, so)) = stack_ptrs[lhs.index()]
                        && let Some(tot) = (so as i64).checked_add(d)
                        && let Ok(tot32) = i32::try_from(tot)
                    {
                        stack_ptrs[dst.index()] = Some((slot, tot32));
                    }
                    let (bp, bo) = base_off[lhs.index()].unwrap_or((lhs, 0));
                    if let Some(tot) = bo.checked_add(d) {
                        base_off[dst.index()] = Some((bp, tot));
                    }
                }
                _ => {}
            }
        }
    }

    let slot_sizes: Vec<u32> = f.slots.iter().map(|s| s.size).collect();
    let word_freeze: Vec<(Val, u64)> = f.param_word_freeze.clone();
    let param_wf_covers = |ptr: Val, off: i32, bytes: u32| -> bool {
        if word_freeze.is_empty() || bytes == 0 {
            return false;
        }
        let (root_ptr, extra_off) = base_off.get(ptr.index()).copied().flatten().unwrap_or((ptr, 0));
        let Some(tot_off) = extra_off.checked_add(off as i64) else {
            return false;
        };
        if tot_off < 0 {
            return false;
        }
        let Some(hi) = tot_off.checked_add(bytes as i64) else {
            return false;
        };
        if hi > 512 {
            return false;
        }
        let Some(&(_, mask)) = word_freeze.iter().find(|&&(pv, _)| pv == root_ptr) else {
            return false;
        };
        let w_lo = (tot_off as u64) >> 3;
        let w_hi = ((hi - 1) as u64) >> 3;
        let span = w_hi - w_lo + 1;
        let need = if span >= 64 { u64::MAX } else { ((1u64 << span) - 1) << w_lo };
        (mask & need) == need
    };
    let is_safe_spec_inst = |inst: &Inst| -> bool {
        match *inst {
            Inst::Const { .. }
            | Inst::Copy { .. }
            | Inst::Bitcast { .. }
            | Inst::ZExt { .. }
            | Inst::SExt { .. }
            | Inst::Trunc { .. }
            | Inst::SlotLoad { .. }
            | Inst::StackAddr { .. }
            | Inst::IntUn { .. }
            | Inst::ICmp { .. }
            | Inst::ICmpImm { .. }
            | Inst::Select { .. } => true,
            Inst::Load { ty, ptr, off, .. } => {
                if let Some((slot, s_off)) = stack_ptrs.get(ptr.index()).copied().flatten()
                    && let Some(tot) = s_off.checked_add(off)
                    && tot >= 0
                    && let Some(&sz) = slot_sizes.get(slot.index())
                {
                    (tot as u64).saturating_add(ty.bytes() as u64) <= sz as u64
                } else {
                    param_wf_covers(ptr, off, ty.bytes())
                }
            }
            Inst::IntBin { op, .. } | Inst::IntBinImm { op, .. } => {
                !matches!(op, IntBinOp::SDiv | IntBinOp::UDiv | IntBinOp::SRem | IntBinOp::URem)
            }
            _ => false,
        }
    };

    let extract_tail_eq = |insts: &[Inst], mut v: Val| -> Option<(Ty, ICmpOp, Val, EqRhs)> {
        for _ in 0..3 {
            let found = insts.iter().rev().find(|i| i.dst() == Some(v))?;
            match *found {
                Inst::Copy { src, .. } | Inst::ZExt { src, .. } => v = src,
                Inst::ICmp { ty, op: op @ (ICmpOp::Eq | ICmpOp::Ne), lhs, rhs, .. } if ty.is_scalar_gpr() => {
                    return Some((ty, op, lhs, EqRhs::Val(rhs)));
                }
                Inst::ICmpImm { ty, op: op @ (ICmpOp::Eq | ICmpOp::Ne), lhs, imm, .. } if ty.is_scalar_gpr() => {
                    return Some((ty, op, lhs, EqRhs::Imm(imm & ty.mask_u64())));
                }
                _ => return None,
            }
        }
        None
    };

    let to_int_ty = |t: Ty| -> Ty { if t == Ty::Ptr { Ty::I64 } else { t } };

    let emit_diff = |f: &mut SsaFn, ai: usize, ty: Ty, lhs: Val, rhs: EqRhs, out_ty: Ty| -> Val {
        let ity = to_int_ty(ty);
        let l_int = if ty == Ty::Ptr {
            let v = f.new_val(Ty::I64);
            f.blocks[ai].insts.push(Inst::Bitcast { dst: v, dst_ty: Ty::I64, src: lhs });
            v
        } else {
            lhs
        };
        let d_raw = match rhs {
            EqRhs::Imm(0) => l_int,
            EqRhs::Imm(k) => {
                let v = f.new_val(ity);
                f.blocks[ai].insts.push(Inst::IntBinImm { dst: v, ty: ity, op: IntBinOp::Xor, lhs: l_int, imm: k });
                v
            }
            EqRhs::Val(r) => {
                let r_int = if ty == Ty::Ptr {
                    let v = f.new_val(Ty::I64);
                    f.blocks[ai].insts.push(Inst::Bitcast { dst: v, dst_ty: Ty::I64, src: r });
                    v
                } else {
                    r
                };
                let v = f.new_val(ity);
                f.blocks[ai].insts.push(Inst::IntBin { dst: v, ty: ity, op: IntBinOp::Xor, lhs: l_int, rhs: r_int });
                v
            }
        };
        if ity == out_ty {
            d_raw
        } else {
            let z = f.new_val(out_ty);
            f.blocks[ai].insts.push(Inst::ZExt { dst: z, dst_ty: out_ty, src_ty: ity, src: d_raw });
            z
        }
    };

    let nb = f.blocks.len();
    let owned_rpo;
    let rpo: &[BlockId] = match rpo_hint {
        Some(h) => h,
        None => {
            owned_rpo = f.rpo();
            &owned_rpo
        }
    };
    let mut preds: Vec<Vec<BlockId>> = preds.to_vec();
    let mut consumed = vec![false; nb];
    let mut changed = false;

    // Wave 120 (#B, `#2852` §3): Walk in RPO order so the leading field-0 compare (`a == ta`) ALWAYS absorbs
    // `b1 -> b2 -> b3` top-down (instead of `b1` absorbing `b2+b3` first and leaving field 0 outside!).
    for &a_bb in rpo {
        let ai = a_bb.index();
        if consumed[ai] || ends_with_unwinding_call(&f.blocks[ai]) {
            continue;
        }
        for _ in 0..3 {
            let Some((ty_a, lhs_a, rhs_a, b_bb, miss_bb)) = parse_eq(&f.blocks[ai].term) else {
                break;
            };
            let bi = b_bb.index();
            if bi == 0 || b_bb == a_bb || b_bb == miss_bb || a_bb == miss_bb || consumed[bi] {
                break;
            }
            if preds[bi].len() != 1 || preds[bi][0] != a_bb || !f.blocks[bi].phis.is_empty() {
                break;
            }
            // Allow up to 12 safe-spec instructions in `b_bb` so an already-folded 3-field `((b^tb)|(c^tc)|(d^td)) == 0`
            // block (5–11 pure/safe-spec ops) STILL folds cleanly into the leading field-0 `a == ta` block!
            if f.blocks[bi].insts.len() > 12 || !f.blocks[bi].insts.iter().all(is_safe_spec_inst) {
                break;
            }
            let Some((ty_b, lhs_b, rhs_b, c_bb, miss_b)) = parse_eq(&f.blocks[bi].term) else {
                break;
            };
            if miss_b != miss_bb || c_bb == a_bb || c_bb == b_bb || c_bb == miss_bb {
                break;
            }
            let miss_phis_ok = f.blocks[miss_bb.index()].phis.iter().all(|phi| {
                let va = phi.args.iter().find(|&&(pr, _)| pr == a_bb).map(|&(_, v)| v);
                let vb = phi.args.iter().find(|&&(pr, _)| pr == b_bb).map(|&(_, v)| v);
                va.is_some() && va == vb
            });
            if !miss_phis_ok {
                break;
            }
            if f.blocks[c_bb.index()].phis.iter().any(|phi| phi.args.iter().any(|&(pr, _)| pr == a_bb)) {
                break;
            }

            let (comb_ty, comb) = {
                let b_insts = std::mem::take(&mut f.blocks[bi].insts);
                let old_len = f.blocks[ai].insts.len();
                f.blocks[ai].insts.extend(b_insts);
                f.forget_nonnull(a_bb, old_len);
                let ct = if to_int_ty(ty_a).bytes() >= to_int_ty(ty_b).bytes() { to_int_ty(ty_a) } else { to_int_ty(ty_b) };
                let (d0, d1) = (emit_diff(f, ai, ty_a, lhs_a, rhs_a, ct), emit_diff(f, ai, ty_b, lhs_b, rhs_b, ct));
                let comb = f.new_val(ct);
                f.blocks[ai].insts.push(Inst::IntBin { dst: comb, ty: ct, op: IntBinOp::Or, lhs: d0, rhs: d1 });
                (ct, comb)
            };
            f.blocks[ai].term = Terminator::BrICmpImm { ty: comb_ty, op: ICmpOp::Eq, lhs: comb, imm: 0, then_bb: c_bb, else_bb: miss_bb };

            for phi in &mut f.blocks[miss_bb.index()].phis {
                phi.args.retain(|&(pr, _)| pr != b_bb);
            }
            for phi in &mut f.blocks[c_bb.index()].phis {
                for (pr, _) in &mut phi.args {
                    if *pr == b_bb {
                        *pr = a_bb;
                    }
                }
            }
            f.blocks[bi].term = Terminator::Unreachable;
            preds[miss_bb.index()].retain(|&p| p != b_bb);
            for p in &mut preds[c_bb.index()] {
                if *p == b_bb {
                    *p = a_bb;
                }
            }
            preds[bi].clear();
            consumed[bi] = true;
            changed = true;
        }

        // Wave 115 + Wave 117: Fold terminal `#[derive(PartialEq)]` final-field `ICmp(Eq|Ne)` tails
        // (Form 2 `Ret(cmp)`, Form 2b `Ret(Select)`, Form 3 `Merge Phi` bool, Form 4 `Merge Phi` `Select`).
        if let Some((ty_a, lhs_a, rhs_a, b_bb, miss_bb)) = parse_eq(&f.blocks[ai].term) {
            let bi = b_bb.index();
            let mi = miss_bb.index();
            if bi != 0
                && b_bb != a_bb
                && b_bb != miss_bb
                && a_bb != miss_bb
                && !consumed[bi]
                && !consumed[mi]
                && preds[bi].len() == 1
                && preds[bi][0] == a_bb
                && f.blocks[bi].phis.is_empty()
                && f.blocks[bi].insts.len() <= 12
                && f.blocks[bi].insts.iter().all(is_safe_spec_inst)
            {
                let extract_tail_select = |insts: &[Inst], v: Val, miss_v: Val| -> Option<(Ty, Val, Ty, Val, EqRhs)> {
                    let Inst::Select { ty, cond, tval, fval, .. } = *insts.iter().rev().find(|i| i.dst() == Some(v))? else { return None };
                    let (ty_b, tail_op, lhs_b, rhs_b) = extract_tail_eq(insts, cond)?;
                    let hit_v = match tail_op {
                        ICmpOp::Eq if fval == miss_v => tval,
                        ICmpOp::Ne if tval == miss_v => fval,
                        _ => return None,
                    };
                    Some((ty, hit_v, ty_b, lhs_b, rhs_b))
                };
                let splice_and_cmp = |f: &mut SsaFn, ty_b: Ty, lhs_b: Val, rhs_b: EqRhs, op: ICmpOp, splice_mi: bool| -> Val {
                    let b_insts = std::mem::take(&mut f.blocks[bi].insts);
                    let old_len = f.blocks[ai].insts.len();
                    f.blocks[ai].insts.extend(b_insts);
                    f.forget_nonnull(a_bb, old_len);
                    if splice_mi {
                        let m_insts = std::mem::take(&mut f.blocks[mi].insts);
                        let m_old = f.blocks[ai].insts.len();
                        f.blocks[ai].insts.extend(m_insts);
                        f.forget_nonnull(a_bb, m_old);
                    }
                    let comb_ty = if to_int_ty(ty_a).bytes() >= to_int_ty(ty_b).bytes() { to_int_ty(ty_a) } else { to_int_ty(ty_b) };
                    let (d0, d1) = (emit_diff(f, ai, ty_a, lhs_a, rhs_a, comb_ty), emit_diff(f, ai, ty_b, lhs_b, rhs_b, comb_ty));
                    let comb = f.new_val(comb_ty);
                    f.blocks[ai].insts.push(Inst::IntBin { dst: comb, ty: comb_ty, op: IntBinOp::Or, lhs: d0, rhs: d1 });
                    let cmp_v = f.new_val(Ty::I8);
                    f.blocks[ai].insts.push(Inst::ICmpImm { dst: cmp_v, ty: comb_ty, op, lhs: comb, imm: 0 });
                    cmp_v
                };
                let ret_tail = if let Terminator::Ret(ref b_rets) = f.blocks[bi].term
                    && b_rets.len() == 1
                    && let (reg, r_ty, b_rv) = b_rets[0]
                    && matches!(r_ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64)
                    && let Some((ty_b, tail_op, lhs_b, rhs_b)) = extract_tail_eq(&f.blocks[bi].insts, b_rv)
                    && f.blocks[mi].phis.is_empty()
                    && f.blocks[mi].insts.iter().all(|i| matches!(i, Inst::Const { .. } | Inst::Copy { .. }))
                    && let Terminator::Ret(ref m_rets) = f.blocks[mi].term
                    && m_rets.len() == 1
                    && m_rets[0].0 == reg
                    && m_rets[0].1 == r_ty
                    && let Some(mc) = const_val.get(m_rets[0].2.index()).copied().flatten()
                {
                    let want = if tail_op == ICmpOp::Eq { 0 } else { 1 };
                    ((mc & r_ty.mask_u64()) == want).then_some((reg, r_ty, ty_b, tail_op, lhs_b, rhs_b))
                } else {
                    None
                };
                let ret_sel_tail = if ret_tail.is_none()
                    && let Terminator::Ret(ref b_rets) = f.blocks[bi].term
                    && b_rets.len() == 1
                    && let (reg, r_ty, b_rv) = b_rets[0]
                    && f.blocks[mi].phis.is_empty()
                    && f.blocks[mi].insts.is_empty()
                    && let Terminator::Ret(ref m_rets) = f.blocks[mi].term
                    && m_rets.len() == 1
                    && m_rets[0].0 == reg
                    && m_rets[0].1 == r_ty
                    && let vm = m_rets[0].2
                    && let Some((sel_ty, hit_v, ty_b, lhs_b, rhs_b)) = extract_tail_select(&f.blocks[bi].insts, b_rv, vm)
                    && sel_ty == r_ty
                {
                    Some((reg, r_ty, hit_v, vm, ty_b, lhs_b, rhs_b))
                } else {
                    None
                };

                if ret_tail.is_some() || ret_sel_tail.is_some() {
                    let (reg, r_ty, final_v) = if let Some((reg, r_ty, ty_b, tail_op, lhs_b, rhs_b)) = ret_tail {
                        let cmp_v = splice_and_cmp(f, ty_b, lhs_b, rhs_b, tail_op, false);
                        let fv = if r_ty == Ty::I8 {
                            cmp_v
                        } else {
                            let zv = f.new_val(r_ty);
                            f.blocks[ai].insts.push(Inst::ZExt { dst: zv, dst_ty: r_ty, src_ty: Ty::I8, src: cmp_v });
                            zv
                        };
                        (reg, r_ty, fv)
                    } else {
                        let (reg, r_ty, hit_v, vm, ty_b, lhs_b, rhs_b) = ret_sel_tail.unwrap();
                        let eq_v = splice_and_cmp(f, ty_b, lhs_b, rhs_b, ICmpOp::Eq, false);
                        let fv = f.new_val(r_ty);
                        f.blocks[ai].insts.push(Inst::Select { dst: fv, ty: r_ty, cond: eq_v, tval: hit_v, fval: vm });
                        (reg, r_ty, fv)
                    };
                    f.blocks[ai].term = Terminator::Ret(vec![(reg, r_ty, final_v)]);
                    f.blocks[bi].term = Terminator::Unreachable;
                    preds[bi].clear();
                    consumed[bi] = true;
                    preds[mi].retain(|&p| p != a_bb);
                    if preds[mi].is_empty() && mi != 0 {
                        f.blocks[mi].term = Terminator::Unreachable;
                        consumed[mi] = true;
                    }
                    changed = true;
                } else if let Terminator::Jump(merge_bb) = f.blocks[bi].term
                    && merge_bb != a_bb
                    && merge_bb != b_bb
                    && !f.blocks[ai].insts.iter().any(|i| matches!(i, Inst::Call(ci) if ci.lpad == Some(merge_bb)))
                {
                    let miss_is_tramp = miss_bb != merge_bb
                        && mi != 0
                        && preds[mi].len() == 1
                        && preds[mi][0] == a_bb
                        && f.blocks[mi].phis.is_empty()
                        && f.blocks[mi].term == Terminator::Jump(merge_bb)
                        && f.blocks[mi].insts.iter().all(|i| matches!(i, Inst::Const { .. } | Inst::Copy { .. }));
                    let miss_edge = if miss_bb == merge_bb { Some(a_bb) } else if miss_is_tramp { Some(miss_bb) } else { None };
                    let mgi = merge_bb.index();
                    if let Some(m_pred) = miss_edge
                        && (!miss_is_tramp || !preds[mgi].contains(&a_bb))
                        && !f.blocks[mgi].phis.is_empty()
                    {
                        let mut diff_phi: Option<(usize, Ty, Ty, ICmpOp, Val, EqRhs)> = None;
                        let mut phis_ok = true;
                        for (pi, phi) in f.blocks[mgi].phis.iter().enumerate() {
                            let (Some(&(_, vm)), Some(&(_, vb))) = (
                                phi.args.iter().find(|&&(pr, _)| pr == m_pred),
                                phi.args.iter().find(|&&(pr, _)| pr == b_bb),
                            ) else { phis_ok = false; break; };
                            if vm == vb { continue; }
                            let Some((ty_b, tail_op, lhs_b, rhs_b)) = extract_tail_eq(&f.blocks[bi].insts, vb) else { phis_ok = false; break; };
                            let Some(mc) = const_val.get(vm.index()).copied().flatten() else { phis_ok = false; break; };
                            let want = if tail_op == ICmpOp::Eq { 0 } else { 1 };
                            if diff_phi.is_some()
                                || !matches!(phi.ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64)
                                || (mc & phi.ty.mask_u64()) != want
                            {
                                phis_ok = false;
                                break;
                            }
                            diff_phi = Some((pi, phi.ty, ty_b, tail_op, lhs_b, rhs_b));
                        }
                        let mut new_phi_vals: Option<Vec<(usize, Val)>> = None;
                        if phis_ok && let Some((phi_idx, p_ty, ty_b, tail_op, lhs_b, rhs_b)) = diff_phi {
                            let cmp_v = splice_and_cmp(f, ty_b, lhs_b, rhs_b, tail_op, false);
                            let fv = if p_ty == Ty::I8 {
                                cmp_v
                            } else {
                                let zv = f.new_val(p_ty);
                                f.blocks[ai].insts.push(Inst::ZExt { dst: zv, dst_ty: p_ty, src_ty: Ty::I8, src: cmp_v });
                                zv
                            };
                            new_phi_vals = Some(vec![(phi_idx, fv)]);
                        } else {
                            let mut sel_key: Option<(Ty, Val, EqRhs)> = None;
                            let mut sel_phis: Vec<(usize, Ty, Val, Val)> = Vec::new();
                            let mut sel_ok = true;
                            for (pi, phi) in f.blocks[mgi].phis.iter().enumerate() {
                                let (Some(&(_, vm)), Some(&(_, vb))) = (
                                    phi.args.iter().find(|&&(pr, _)| pr == m_pred),
                                    phi.args.iter().find(|&&(pr, _)| pr == b_bb),
                                ) else { sel_ok = false; break; };
                                if vm == vb { continue; }
                                let Some((sel_ty, hit_v, ty_b, lhs_b, rhs_b)) = extract_tail_select(&f.blocks[bi].insts, vb, vm) else { sel_ok = false; break; };
                                if sel_ty != phi.ty || sel_key.is_some_and(|(kt, kl, kr)| kt != ty_b || kl != lhs_b || kr != rhs_b) {
                                    sel_ok = false;
                                    break;
                                }
                                sel_key = Some((ty_b, lhs_b, rhs_b));
                                sel_phis.push((pi, phi.ty, hit_v, vm));
                            }
                            if sel_ok && !sel_phis.is_empty() && let Some((ty_b, lhs_b, rhs_b)) = sel_key {
                                let eq_v = splice_and_cmp(f, ty_b, lhs_b, rhs_b, ICmpOp::Eq, miss_is_tramp);
                                new_phi_vals = Some(sel_phis.iter().map(|&(pi, p_ty, hit_v, vm)| {
                                    let sv = f.new_val(p_ty);
                                    f.blocks[ai].insts.push(Inst::Select { dst: sv, ty: p_ty, cond: eq_v, tval: hit_v, fval: vm });
                                    (pi, sv)
                                }).collect());
                            }
                        }
                        if let Some(new_vals) = new_phi_vals {
                            f.blocks[ai].term = Terminator::Jump(merge_bb);
                            for (pi, phi) in f.blocks[mgi].phis.iter_mut().enumerate() {
                                let keep_v = new_vals.iter().find(|&&(idx, _)| idx == pi).map(|&(_, v)| v)
                                    .unwrap_or_else(|| phi.args.iter().find(|&&(pr, _)| pr == m_pred).unwrap().1);
                                phi.args.retain(|&(pr, _)| pr != b_bb && pr != m_pred);
                                phi.args.push((a_bb, keep_v));
                            }
                            f.blocks[bi].term = Terminator::Unreachable;
                            preds[bi].clear();
                            consumed[bi] = true;
                            if miss_is_tramp {
                                f.blocks[mi].term = Terminator::Unreachable;
                                preds[mi].clear();
                                consumed[mi] = true;
                            }
                            preds[mgi].retain(|&p| p != b_bb && p != m_pred);
                            preds[mgi].push(a_bb);
                            changed = true;
                        }
                    }
                }
            }
        }
    }

    changed
}

/// Wave 108 (`#2525` `I-12a`): 16B & 32B SIMD `PartialEq` (`1×`/`2× V128` `VecLoad + VecXor + VecOr + VecAnyTrue`)!
/// Replaces contiguous 2-word (16B) or 4-word (32B) in-block `((Load(a, o+8k) ^ Load(b, o+8k)) | ...) == 0`
/// (and all-zero `[a, o+8k] == 0` or contiguous-vs-scalar-register `[a, o+8k] ^ reg_k == 0`) tests with
/// 128-bit `VecLoad + VecBin(Xor|Or) + VecAnyTrue` (native on BOTH ARM64 NEON AND x86_64 SSE2!).
/// 100% memory-safe: ONLY vectorizes loads that ALREADY unconditionally execute in the same block with zero
/// intervening stores/calls/atomics!
/// Wave 120 (#B, `#2852` §3): Folds short-circuit multi-field `PartialEq` chains into `Xor`/`Or` AND
/// immediately lowers 16B/32B contiguous chains to `1×`/`2× V128` (`VecLoad + VecXor + VecOr + VecAnyTrue`).
/// Called from `loop_opt` right after `hoist_cond_strided_elem_loads` so `struct32_eq_scan` becomes a single
/// branchless `2× V128` loop BEFORE AoS stride-4 vectorization runs!
pub(crate) fn fold_eq_chains_and_v128(f: &mut SsaFn) -> bool {
    if f.blocks.is_empty() {
        return false;
    }
    let preds = f.preds();
    let mut ch = fold_eq_chains_to_xor_or_with_rpo(f, &preds, None);
    if ch {
        crate::sccp::simplify_cfg(f);
    }
    if vectorize_eq_xor_or_to_v128_with_rpo(f, None) {
        ch = true;
    }
    if ch {
        dce(f);
    }
    ch
}

fn vectorize_eq_xor_or_to_v128_with_rpo(f: &mut SsaFn, rpo_hint: Option<&[BlockId]>) -> bool {
    if f.blocks.is_empty() {
        return false;
    }
    let has_cand = f.blocks.iter().any(|b| {
        b.insts.len() >= 4
            && (matches!(b.term, Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq | ICmpOp::Ne, imm: 0, .. })
                || b.insts.iter().any(|i| {
                    matches!(*i, Inst::ICmpImm { ty: Ty::I64, op: ICmpOp::Eq | ICmpOp::Ne, imm: 0, .. })
                }))
    });
    if !has_cand {
        return false;
    }
    crate::check::pass(f, "gvn.eq_v128", |f| vectorize_eq_xor_or_to_v128_pass(f, rpo_hint))
}

fn vectorize_eq_xor_or_to_v128_pass(f: &mut SsaFn, rpo_hint: Option<&[BlockId]>) -> bool {
    let may_write_mem = |inst: &Inst| -> bool {
        matches!(
            inst,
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
                | Inst::Fence { .. }
        )
    };

    let nb = f.blocks.len();
    let mut changed = false;
    let mut ptr_base_off: Option<Vec<Option<(Val, i32)>>> = None;

    for bi in 0..nb {
        if f.blocks[bi].insts.len() < 4 {
            continue;
        }
        let has_call = f.blocks[bi].insts.iter().any(|i| matches!(i, Inst::Call(_)));

        let mut cands: Vec<(Option<usize>, Val)> = Vec::new();
        for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
            if let Inst::ICmpImm { ty: Ty::I64, op: ICmpOp::Eq | ICmpOp::Ne, lhs, imm: 0, .. } = *inst {
                cands.push((Some(ii), lhs));
            }
        }
        if let Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq | ICmpOp::Ne, lhs, imm: 0, .. } = f.blocks[bi].term {
            cands.push((None, lhs));
        }
        if cands.is_empty() {
            continue;
        }

        let ptr_map = ptr_base_off.get_or_insert_with(|| {
            let owned_rpo;
            let rpo: &[BlockId] = match rpo_hint {
                Some(h) => h,
                None => {
                    owned_rpo = f.rpo();
                    &owned_rpo
                }
            };
            let mut m: Vec<Option<(Val, i32)>> = vec![None; f.val_ty.len()];
            for &bid in rpo {
                for inst in &f.blocks[bid.index()].insts {
                    match *inst {
                        Inst::Copy { dst, src, .. } | Inst::Bitcast { dst, src, .. }
                            if f.val_ty[dst.index()] == Ty::Ptr && f.val_ty[src.index()] == Ty::Ptr =>
                        {
                            m[dst.index()] = m[src.index()].or(Some((src, 0)));
                        }
                        Inst::IntBinImm { dst, op: IntBinOp::Add | IntBinOp::Sub, lhs, imm, .. }
                            if f.val_ty[dst.index()] == Ty::Ptr && f.val_ty[lhs.index()] == Ty::Ptr =>
                        {
                            let is_sub = matches!(*inst, Inst::IntBinImm { op: IntBinOp::Sub, .. });
                            let raw_d = imm as i64;
                            if let Some(d64) = if is_sub { raw_d.checked_neg() } else { Some(raw_d) }
                                && let Ok(d) = i32::try_from(d64)
                            {
                                let (bp, bo) = m[lhs.index()].unwrap_or((lhs, 0));
                                if let Some(no) = bo.checked_add(d) {
                                    m[dst.index()] = Some((bp, no));
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            m
        });

        let mut local_def: FxMap<u32, usize> = FxMap::default();
        for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
            if let Some(d) = inst.dst() {
                local_def.insert(d.0, ii);
            }
        }

        let unwrap_load64 = |insts: &[Inst], local_def: &FxMap<u32, usize>, mut v: Val| -> Option<(usize, Val, i32)> {
            for _ in 0..3 {
                let &ii = local_def.get(&v.0)?;
                match insts[ii] {
                    Inst::Load { ty: Ty::I64 | Ty::Ptr, mut ptr, mut off, .. } => {
                        if let Some((bp, bo)) = ptr_map.get(ptr.index()).copied().flatten()
                            && let Some(no) = off.checked_add(bo)
                        {
                            ptr = bp;
                            off = no;
                        }
                        return Some((ii, ptr, off));
                    }
                    Inst::Copy { src, .. } | Inst::Bitcast { src, .. } => v = src,
                    _ => return None,
                }
            }
            None
        };

        let is_zero_const = |insts: &[Inst], local_def: &FxMap<u32, usize>, v: Val| -> bool {
            local_def
                .get(&v.0)
                .is_some_and(|&ii| matches!(insts[ii], Inst::Const { val: 0, .. }))
        };

        #[derive(Clone, Copy)]
        enum V128EqPlan {
            DualPtr { ptr_a: Val, off_a: i32, ptr_b: Val, off_b: i32, n_vecs: usize },
            ZeroPtr { ptr_a: Val, off_a: i32, n_vecs: usize },
            PtrVsRegs { ptr_a: Val, off_a: i32, regs: [Val; 4], n_vecs: usize },
        }

        let mut planned: Option<(usize, Option<usize>, V128EqPlan)> = None;
        for (cons_opt, acc) in cands {
            let mut leaves: Vec<Val> = Vec::with_capacity(4);
            let mut work: Vec<Val> = vec![acc];
            let mut ok = true;
            while let Some(cur) = work.pop() {
                if leaves.len() + work.len() > 4 {
                    ok = false;
                    break;
                }
                if let Some(&ii) = local_def.get(&cur.0)
                    && let Inst::IntBin { ty: Ty::I64, op: IntBinOp::Or, lhs, rhs, .. } = f.blocks[bi].insts[ii]
                {
                    work.push(rhs);
                    work.push(lhs);
                } else {
                    leaves.push(cur);
                }
            }
            if !ok || (leaves.len() != 2 && leaves.len() != 4) {
                continue;
            }
            let n_words = leaves.len();
            let n_vecs = n_words / 2;

            #[derive(Clone, Copy)]
            enum RegLane {
                One(Val, i32, Val),
                Two((Val, i32, Val), (Val, i32, Val)),
            }

            let mut min_load_ii = usize::MAX;
            let mut max_load_ii = 0usize;
            let mut dual_pairs: Vec<(Val, i32, Val, i32)> = Vec::with_capacity(n_words);
            let mut zero_lanes: Vec<(Val, i32)> = Vec::with_capacity(n_words);
            let mut reg_lanes: Vec<RegLane> = Vec::with_capacity(n_words);
            let mut all_dual = true;
            let mut all_zero = true;
            let mut all_reg = true;

            for &leaf in &leaves {
                let Some(&lii) = local_def.get(&leaf.0) else {
                    all_dual = false;
                    all_zero = false;
                    all_reg = false;
                    break;
                };
                match f.blocks[bi].insts[lii] {
                    Inst::IntBin { ty: Ty::I64, op: IntBinOp::Xor, lhs, rhs, .. } => {
                        let la = unwrap_load64(&f.blocks[bi].insts, &local_def, lhs);
                        let lb = unwrap_load64(&f.blocks[bi].insts, &local_def, rhs);
                        match (la, lb) {
                            (Some((ia, pa, oa)), Some((ib, pb, ob))) => {
                                min_load_ii = min_load_ii.min(ia).min(ib);
                                max_load_ii = max_load_ii.max(ia).max(ib);
                                dual_pairs.push((pa, oa, pb, ob));
                                all_zero = false;
                                // Wave 120 (#B): Keep BOTH sides as `PtrVsRegs` candidates so mixed blocks where
                                // `target.a` is loaded in `bi` while `target.b/.c/.d` are hoisted to preheader
                                // STILL vectorize to `2× V128`!
                                reg_lanes.push(RegLane::Two((pa, oa, rhs), (pb, ob, lhs)));
                            }
                            (Some((ia, pa, oa)), None) => {
                                min_load_ii = min_load_ii.min(ia);
                                max_load_ii = max_load_ii.max(ia);
                                all_dual = false;
                                if is_zero_const(&f.blocks[bi].insts, &local_def, rhs) {
                                    zero_lanes.push((pa, oa));
                                } else {
                                    all_zero = false;
                                }
                                reg_lanes.push(RegLane::One(pa, oa, rhs));
                            }
                            (None, Some((ib, pb, ob))) => {
                                min_load_ii = min_load_ii.min(ib);
                                max_load_ii = max_load_ii.max(ib);
                                all_dual = false;
                                if is_zero_const(&f.blocks[bi].insts, &local_def, lhs) {
                                    zero_lanes.push((pb, ob));
                                } else {
                                    all_zero = false;
                                }
                                reg_lanes.push(RegLane::One(pb, ob, lhs));
                            }
                            (None, None) => {
                                all_dual = false;
                                all_zero = false;
                                all_reg = false;
                                break;
                            }
                        }
                    }
                    _ => {
                        if let Some((ia, pa, oa)) = unwrap_load64(&f.blocks[bi].insts, &local_def, leaf) {
                            min_load_ii = min_load_ii.min(ia);
                            max_load_ii = max_load_ii.max(ia);
                            zero_lanes.push((pa, oa));
                            all_dual = false;
                            all_reg = false;
                        } else {
                            all_dual = false;
                            all_zero = false;
                            all_reg = false;
                            break;
                        }
                    }
                }
            }

            if !all_dual && !all_zero && !all_reg {
                continue;
            }
            if min_load_ii == usize::MAX || max_load_ii >= f.blocks[bi].insts.len() {
                continue;
            }
            if f.blocks[bi].insts[min_load_ii..=max_load_ii].iter().any(may_write_mem) {
                continue;
            }
            if let Some(cii) = cons_opt
                && cii < max_load_ii
            {
                continue;
            }
            if has_call
                && (cons_opt.is_none()
                    || cons_opt.is_some_and(|cii| {
                        f.blocks[bi].insts[max_load_ii..cii].iter().any(|i| matches!(i, Inst::Call(_)))
                    }))
            {
                continue;
            }

            if all_dual {
                let (base_a, _, base_b, _) = dual_pairs[0];
                let mut norm: Vec<(i32, i32)> = Vec::with_capacity(n_words);
                let mut bases_ok = true;
                for &(pa, oa, pb, ob) in &dual_pairs {
                    if pa == base_a && pb == base_b {
                        norm.push((oa, ob));
                    } else if pa == base_b && pb == base_a {
                        norm.push((ob, oa));
                    } else {
                        bases_ok = false;
                        break;
                    }
                }
                if !bases_ok {
                    continue;
                }
                norm.sort_unstable_by_key(|&(oa, _)| oa);
                let min_a = norm[0].0;
                let min_b = norm[0].1;
                let contig = norm.iter().enumerate().all(|(k, &(oa, ob))| {
                    let d = (k as i32) * 8;
                    min_a.checked_add(d) == Some(oa) && min_b.checked_add(d) == Some(ob)
                });
                if contig && min_a.checked_add(16).is_some() && min_b.checked_add(16).is_some() {
                    planned = Some((
                        max_load_ii + 1,
                        cons_opt,
                        V128EqPlan::DualPtr { ptr_a: base_a, off_a: min_a, ptr_b: base_b, off_b: min_b, n_vecs },
                    ));
                    break;
                }
            } else if all_zero {
                let base_a = zero_lanes[0].0;
                if zero_lanes.iter().all(|&(p, _)| p == base_a) {
                    let mut offs: Vec<i32> = zero_lanes.iter().map(|&(_, o)| o).collect();
                    offs.sort_unstable();
                    let min_a = offs[0];
                    let contig = offs.iter().enumerate().all(|(k, &o)| min_a.checked_add((k as i32) * 8) == Some(o));
                    if contig && min_a.checked_add(16).is_some() {
                        planned = Some((
                            max_load_ii + 1,
                            cons_opt,
                            V128EqPlan::ZeroPtr { ptr_a: base_a, off_a: min_a, n_vecs },
                        ));
                        break;
                    }
                }
            } else if all_reg {
                // Pick the candidate base pointer from the first `One` lane (or try both sides of the first `Two` lane).
                let cand_bases: [Option<Val>; 2] = if let Some(p) = reg_lanes.iter().find_map(|rl| match *rl {
                    RegLane::One(p, _, _) => Some(p),
                    RegLane::Two(..) => None,
                }) {
                    [Some(p), None]
                } else if let Some(RegLane::Two((pa, _, _), (pb, _, _))) = reg_lanes.first().copied() {
                    [Some(pa), Some(pb)]
                } else {
                    [None, None]
                };
                for base_a in cand_bases.into_iter().flatten() {
                    let mut pairs: Vec<(i32, Val)> = Vec::with_capacity(n_words);
                    let mut regs_dom = true;
                    for &rl in &reg_lanes {
                        let chosen = match rl {
                            RegLane::One(p, o, rv) if p == base_a => Some((o, rv)),
                            RegLane::Two((pa, oa, rva), (pb, ob, rvb)) => {
                                if pa == base_a {
                                    Some((oa, rva))
                                } else if pb == base_a {
                                    Some((ob, rvb))
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        let Some((o, rv)) = chosen else {
                            regs_dom = false;
                            break;
                        };
                        if local_def.get(&rv.0).is_some_and(|&di| di > max_load_ii) {
                            regs_dom = false;
                            break;
                        }
                        pairs.push((o, rv));
                    }
                    if regs_dom {
                        pairs.sort_unstable_by_key(|&(o, _)| o);
                        let min_a = pairs[0].0;
                        let contig =
                            pairs.iter().enumerate().all(|(k, &(o, _))| min_a.checked_add((k as i32) * 8) == Some(o));
                        if contig && min_a.checked_add(16).is_some() {
                            let mut regs = [Val::INVALID; 4];
                            for (k, &(_, rv)) in pairs.iter().enumerate() {
                                regs[k] = rv;
                            }
                            planned = Some((
                                max_load_ii + 1,
                                cons_opt,
                                V128EqPlan::PtrVsRegs { ptr_a: base_a, off_a: min_a, regs, n_vecs },
                            ));
                            break;
                        }
                    }
                }
                if planned.is_some() {
                    break;
                }
            }
        }

        let Some((insert_at, cons_opt, plan)) = planned else {
            continue;
        };

        let mut vec_insts: Vec<Inst> = Vec::with_capacity(12);
        let any_v = f.new_val(Ty::I64);
        match plan {
            V128EqPlan::DualPtr { ptr_a, off_a, ptr_b, off_b, n_vecs } => {
                let va0 = f.new_val(Ty::V128);
                let vb0 = f.new_val(Ty::V128);
                let x0 = f.new_val(Ty::V128);
                vec_insts.push(Inst::VecLoad { dst: va0, ptr: ptr_a, off: off_a });
                vec_insts.push(Inst::VecLoad { dst: vb0, ptr: ptr_b, off: off_b });
                vec_insts.push(Inst::VecBin { dst: x0, elem: VecElem::I64, op: VecBinOp::Xor, lhs: va0, rhs: vb0 });
                let final_v = if n_vecs == 2 {
                    let va1 = f.new_val(Ty::V128);
                    let vb1 = f.new_val(Ty::V128);
                    let x1 = f.new_val(Ty::V128);
                    let orv = f.new_val(Ty::V128);
                    vec_insts.push(Inst::VecLoad { dst: va1, ptr: ptr_a, off: off_a + 16 });
                    vec_insts.push(Inst::VecLoad { dst: vb1, ptr: ptr_b, off: off_b + 16 });
                    vec_insts.push(Inst::VecBin { dst: x1, elem: VecElem::I64, op: VecBinOp::Xor, lhs: va1, rhs: vb1 });
                    vec_insts.push(Inst::VecBin { dst: orv, elem: VecElem::I64, op: VecBinOp::Or, lhs: x0, rhs: x1 });
                    orv
                } else {
                    x0
                };
                vec_insts.push(Inst::VecAnyTrue { dst: any_v, vec: final_v });
            }
            V128EqPlan::ZeroPtr { ptr_a, off_a, n_vecs } => {
                let va0 = f.new_val(Ty::V128);
                vec_insts.push(Inst::VecLoad { dst: va0, ptr: ptr_a, off: off_a });
                let final_v = if n_vecs == 2 {
                    let va1 = f.new_val(Ty::V128);
                    let orv = f.new_val(Ty::V128);
                    vec_insts.push(Inst::VecLoad { dst: va1, ptr: ptr_a, off: off_a + 16 });
                    vec_insts.push(Inst::VecBin { dst: orv, elem: VecElem::I64, op: VecBinOp::Or, lhs: va0, rhs: va1 });
                    orv
                } else {
                    va0
                };
                vec_insts.push(Inst::VecAnyTrue { dst: any_v, vec: final_v });
            }
            V128EqPlan::PtrVsRegs { ptr_a, off_a, regs, n_vecs } => {
                let va0 = f.new_val(Ty::V128);
                let vb0_s = f.new_val(Ty::V128);
                let vb0 = f.new_val(Ty::V128);
                let x0 = f.new_val(Ty::V128);
                vec_insts.push(Inst::VecLoad { dst: va0, ptr: ptr_a, off: off_a });
                vec_insts.push(Inst::VecSplat { dst: vb0_s, elem: VecElem::I64, src: regs[0] });
                vec_insts.push(Inst::VecInsert { dst: vb0, elem: VecElem::I64, vec: vb0_s, lane: 1, val: regs[1] });
                vec_insts.push(Inst::VecBin { dst: x0, elem: VecElem::I64, op: VecBinOp::Xor, lhs: va0, rhs: vb0 });
                let final_v = if n_vecs == 2 {
                    let va1 = f.new_val(Ty::V128);
                    let vb1_s = f.new_val(Ty::V128);
                    let vb1 = f.new_val(Ty::V128);
                    let x1 = f.new_val(Ty::V128);
                    let orv = f.new_val(Ty::V128);
                    vec_insts.push(Inst::VecLoad { dst: va1, ptr: ptr_a, off: off_a + 16 });
                    vec_insts.push(Inst::VecSplat { dst: vb1_s, elem: VecElem::I64, src: regs[2] });
                    vec_insts.push(Inst::VecInsert { dst: vb1, elem: VecElem::I64, vec: vb1_s, lane: 1, val: regs[3] });
                    vec_insts.push(Inst::VecBin { dst: x1, elem: VecElem::I64, op: VecBinOp::Xor, lhs: va1, rhs: vb1 });
                    vec_insts.push(Inst::VecBin { dst: orv, elem: VecElem::I64, op: VecBinOp::Or, lhs: x0, rhs: x1 });
                    orv
                } else {
                    x0
                };
                vec_insts.push(Inst::VecAnyTrue { dst: any_v, vec: final_v });
            }
        }

        let n_ins = vec_insts.len();
        let old = std::mem::take(&mut f.blocks[bi].insts);
        let mut out = Vec::with_capacity(old.len() + n_ins);
        out.extend_from_slice(&old[..insert_at]);
        out.extend(vec_insts);
        out.extend_from_slice(&old[insert_at..]);
        f.blocks[bi].insts = out;

        match cons_opt {
            Some(cii) => {
                let adj = if cii >= insert_at { cii + n_ins } else { cii };
                if let Inst::ICmpImm { lhs, .. } = &mut f.blocks[bi].insts[adj] {
                    *lhs = any_v;
                }
            }
            None => {
                if let Terminator::BrICmpImm { lhs, .. } = &mut f.blocks[bi].term {
                    *lhs = any_v;
                }
            }
        }
        changed = true;
    }

    changed
}

/// Converts small pure diamond (`H -> (T, E) -> M`) and triangle (`H -> T -> M, H -> M`) branches — including nested
/// multi-way `if / else if / else` chains feeding a multi-predecessor merge block `M` — into branchless `Inst::Select`
/// (`csel` on ARM64), unlocking NEON auto-vectorization and eliminating branch mispredicts.
#[cfg(test)]
pub(crate) fn if_convert_diamonds(f: &mut SsaFn) -> bool {
    if_convert_diamonds_with_preds(f, None)
}

fn if_convert_diamonds_with_preds(f: &mut SsaFn, preds_hint: Option<&[Vec<BlockId>]>) -> bool {
    if f.blocks.len() < 3
        || !f.blocks.iter().any(|b| {
            matches!(
                b.term,
                Terminator::BrIf { .. } | Terminator::BrICmp { .. } | Terminator::BrICmpImm { .. }
            )
        })
    {
        return false;
    }
    crate::check::pass(f, "gvn.if_convert", |f| {
        let changed = if_convert_diamonds_pass(f, preds_hint);
        if changed {
            // (A header may be nothing but a call and a branch on its result.)
            f.cut_after_unwinding_calls();
        }
        changed
    })
}

fn if_convert_diamonds_pass(f: &mut SsaFn, preds_hint: Option<&[Vec<BlockId>]>) -> bool {
    const MAX_ARM_INSTS: usize = 8;
    let mut any_changed = false;

    for round in 0..4 {
        let nb = f.blocks.len();
        if nb < 3 {
            break;
        }
        let owned_preds;
        let preds: &[Vec<BlockId>] = if round == 0
            && let Some(h) = preds_hint
        {
            h
        } else {
            owned_preds = f.preds();
            &owned_preds
        };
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
            if touched[hi] || ends_with_unwinding_call(&f.blocks[hi]) {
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

            // Wave 115: Direct short-circuit `&&`/`||` chain if-conversion:
            //   `H_0 -> H_1 -> ... -> H_{k-1} -> Body -> Merge` (2 <= k <= 6)
            // where every `H_j` short-circuits to `Merge` with identical Phi values and every hoisted block is
            // pure speculable ALU (`total_insts <= 16`). Collapses all `k` branches into ONE `And` chain +
            // ONE `Select` per Phi (eliminating branch mispredicts & nested `csel` chains in `multi_cond_filter`!).
            let mut chain_hit: Option<(BlockId, Vec<(BlockId, bool)>, BlockId)> = None;
            for (first_next, merge_cand, first_cont_then) in [(then_bb, else_bb, true), (else_bb, then_bb, false)] {
                let mi_c = merge_cand.index();
                if touched[mi_c] || is_lpad[mi_c] || f.blocks[mi_c].phis.is_empty() {
                    continue;
                }
                let mut chain: Vec<(BlockId, bool)> = Vec::with_capacity(6);
                chain.push((h_id, first_cont_then));
                let mut prev = h_id;
                let mut cur = first_next;
                let mut total_insts = 0usize;
                let mut body_opt: Option<BlockId> = None;
                while chain.len() <= 6 {
                    let ci = cur.index();
                    if ci == 0
                        || cur == merge_cand
                        || touched[ci]
                        || is_lpad[ci]
                        || chain.iter().any(|&(b, _)| b == cur)
                    {
                        break;
                    }
                    if ci == 0 || preds[ci].len() != 1 || preds[ci][0] != prev {
                        break;
                    }
                    let cb = &f.blocks[ci];
                    if !cb.phis.is_empty() || !cb.insts.iter().all(is_speculable) {
                        break;
                    }
                    match cb.term {
                        Terminator::Jump(m) if m == merge_cand => {
                            if chain.len() >= 2
                                && cb.insts.len() <= MAX_ARM_INSTS
                                && total_insts + cb.insts.len() <= 16
                            {
                                body_opt = Some(cur);
                            }
                            break;
                        }
                        Terminator::BrIf { then_bb: ct, else_bb: ce, .. }
                        | Terminator::BrICmp { then_bb: ct, else_bb: ce, .. }
                        | Terminator::BrICmpImm { then_bb: ct, else_bb: ce, .. }
                            if ct != ce && chain.len() < 6 && cb.insts.len() <= 4 && total_insts + cb.insts.len() <= 16 =>
                        {
                            if ce == merge_cand {
                                total_insts += cb.insts.len();
                                chain.push((cur, true));
                                prev = cur;
                                cur = ct;
                            } else if ct == merge_cand {
                                total_insts += cb.insts.len();
                                chain.push((cur, false));
                                prev = cur;
                                cur = ce;
                            } else {
                                break;
                            }
                        }
                        _ => break,
                    }
                }
                if let Some(body_bb) = body_opt {
                    let mb = &f.blocks[mi_c];
                    let all_preds_in = chain.iter().all(|&(b, _)| preds[mi_c].contains(&b))
                        && preds[mi_c].contains(&body_bb);
                    let phis_ok = all_preds_in
                        && mb.phis.iter().all(|p| {
                            if !(p.ty.is_scalar_gpr() || p.ty.is_float()) {
                                return false;
                            }
                            let Some(&(_, fv0)) = p.args.iter().find(|&&(pr, _)| pr == h_id) else {
                                return false;
                            };
                            p.args.iter().any(|&(pr, _)| pr == body_bb)
                                && chain.iter().all(|&(hb, _)| {
                                    p.args.iter().find(|&&(pr, _)| pr == hb).is_some_and(|&(_, v)| v == fv0)
                                })
                        });
                    if phis_ok {
                        chain_hit = Some((merge_cand, chain, body_bb));
                        break;
                    }
                }
            }

            if let Some((merge_bb, chain, body_bb)) = chain_hit {
                let mi = merge_bb.index();
                let is_exact_preds = preds[mi].len() == chain.len() + 1;
                let mut acc_cond: Option<Val> = None;
                for (step_idx, &(hb, cont_on_then)) in chain.iter().enumerate() {
                    let hbi = hb.index();
                    let term = f.blocks[hbi].term.clone();
                    if step_idx > 0 {
                        f.forget_nonnull(hb, 0);
                        let moved = std::mem::take(&mut f.blocks[hbi].insts);
                        f.blocks[hi].insts.extend(moved);
                        f.blocks[hbi].term = Terminator::Unreachable;
                        touched[hbi] = true;
                    }
                    let c_step = match term {
                        Terminator::BrIf { cond, .. } => {
                            let c = f.new_val(Ty::I8);
                            f.blocks[hi].insts.push(Inst::ICmpImm {
                                dst: c,
                                ty: Ty::I8,
                                op: if cont_on_then { ICmpOp::Ne } else { ICmpOp::Eq },
                                lhs: cond,
                                imm: 0,
                            });
                            c
                        }
                        Terminator::BrICmp { ty, op, lhs, rhs, .. } => {
                            let c = f.new_val(Ty::I8);
                            f.blocks[hi].insts.push(Inst::ICmp {
                                dst: c,
                                ty,
                                op: if cont_on_then { op } else { op.invert() },
                                lhs,
                                rhs,
                            });
                            c
                        }
                        Terminator::BrICmpImm { ty, op, lhs, imm, .. } => {
                            let c = f.new_val(Ty::I8);
                            f.blocks[hi].insts.push(Inst::ICmpImm {
                                dst: c,
                                ty,
                                op: if cont_on_then { op } else { op.invert() },
                                lhs,
                                imm,
                            });
                            c
                        }
                        _ => unreachable!(),
                    };
                    acc_cond = Some(match acc_cond {
                        None => c_step,
                        Some(prev_c) => {
                            let comb = f.new_val(Ty::I8);
                            f.blocks[hi].insts.push(Inst::IntBin {
                                dst: comb,
                                ty: Ty::I8,
                                op: IntBinOp::And,
                                lhs: prev_c,
                                rhs: c_step,
                            });
                            comb
                        }
                    });
                }
                let cond = acc_cond.unwrap();
                let bi = body_bb.index();
                f.forget_nonnull(body_bb, 0);
                let b_insts = std::mem::take(&mut f.blocks[bi].insts);
                f.blocks[hi].insts.extend(b_insts);
                f.blocks[bi].term = Terminator::Unreachable;
                touched[bi] = true;

                if is_exact_preds {
                    let m_phis = std::mem::take(&mut f.blocks[mi].phis);
                    for phi in m_phis {
                        let tv = phi.args.iter().find(|&&(pr, _)| pr == body_bb).unwrap().1;
                        let fv = phi.args.iter().find(|&&(pr, _)| pr == h_id).unwrap().1;
                        if tv == fv {
                            f.blocks[hi].insts.push(Inst::Copy { dst: phi.dst, ty: phi.ty, src: tv });
                        } else {
                            f.blocks[hi].insts.push(Inst::Select { dst: phi.dst, ty: phi.ty, cond, tval: tv, fval: fv });
                        }
                    }
                } else {
                    let n_phis = f.blocks[mi].phis.len();
                    for pi in 0..n_phis {
                        let pty = f.blocks[mi].phis[pi].ty;
                        let tv = f.blocks[mi].phis[pi].args.iter().find(|&&(pr, _)| pr == body_bb).unwrap().1;
                        let fv = f.blocks[mi].phis[pi].args.iter().find(|&&(pr, _)| pr == h_id).unwrap().1;
                        let merged_v = if tv == fv {
                            tv
                        } else {
                            let sel = f.new_val(pty);
                            f.blocks[hi].insts.push(Inst::Select { dst: sel, ty: pty, cond, tval: tv, fval: fv });
                            sel
                        };
                        f.blocks[mi]
                            .phis[pi]
                            .args
                            .retain(|&(pr, _)| pr != body_bb && !chain.iter().any(|&(hb, _)| hb == pr));
                        f.blocks[mi].phis[pi].args.push((h_id, merged_v));
                    }
                }
                f.blocks[hi].term = Terminator::Jump(merge_bb);
                touched[hi] = true;
                touched[mi] = true;
                changed = true;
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
            f.cut_after_unwinding_calls();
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
    if f.blocks.len() < 6 {
        return false;
    }
    let (dom, preds) = DomTree::compute_with_preds(f);
    fold_switch_chains_with_cfg(f, &dom.rpo, &preds)
}

/// Lightweight single-pass RPO unsigned upper-bound analysis (`max_u[v]`) for switch domain pruning
/// and identity/exhaustive switch collapsing (`and w, #3` -> `max_u = 3`, `lsr #62` -> `max_u = 3`, etc.).
fn compute_val_max_u64_with_rpo(f: &SsaFn, rpo_hint: Option<&[BlockId]>) -> Vec<u64> {
    let nv = f.val_ty.len();
    let mut max_u: Vec<u64> = f.val_ty.iter().map(|t| t.mask_u64()).collect();
    let owned_rpo;
    let rpo: &[BlockId] = match rpo_hint {
        Some(h) => h,
        None => {
            owned_rpo = f.rpo();
            &owned_rpo
        }
    };
    for &b in rpo {
        for inst in &f.blocks[b.index()].insts {
            match *inst {
                Inst::Const { dst, ty, val } if ty.is_scalar_gpr() => {
                    max_u[dst.index()] = val & ty.mask_u64();
                }
                Inst::Copy { dst, ty, src } if ty.is_scalar_gpr() => {
                    max_u[dst.index()] = max_u[src.index()];
                }
                Inst::Bitcast { dst, dst_ty, src }
                    if dst_ty.is_scalar_gpr() && dst_ty.bytes() == f.val_ty[src.index()].bytes() =>
                {
                    max_u[dst.index()] = max_u[src.index()];
                }
                Inst::ZExt { dst, dst_ty, src_ty, src } if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() => {
                    max_u[dst.index()] = max_u[src.index()].min(src_ty.mask_u64());
                }
                Inst::Trunc { dst, dst_ty, src_ty, src } if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() => {
                    max_u[dst.index()] = max_u[src.index()].min(dst_ty.mask_u64());
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::And, lhs, imm } if ty.is_scalar_gpr() => {
                    max_u[dst.index()] = max_u[lhs.index()].min(imm & ty.mask_u64());
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::LShr, lhs, imm } if ty.is_scalar_gpr() => {
                    let bits = ty.bits();
                    if bits > 0 {
                        let sh = (imm as u32) & (bits - 1);
                        max_u[dst.index()] = (max_u[lhs.index()] & ty.mask_u64()) >> sh;
                    }
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::URem, imm, .. } if ty.is_scalar_gpr() => {
                    let k = imm & ty.mask_u64();
                    if k > 0 {
                        max_u[dst.index()] = k - 1;
                    }
                }
                Inst::IntBin { dst, ty, op: IntBinOp::And, lhs, rhs } if ty.is_scalar_gpr() => {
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

fn fold_switch_chains_with_cfg(f: &mut SsaFn, rpo: &[BlockId], preds: &[Vec<BlockId>]) -> bool {
    if f.blocks.len() < 4 {
        return false;
    }
    let mut br_cnt = 0u32;
    for b in &f.blocks {
        if matches!(
            b.term,
            Terminator::BrICmpImm { .. } | Terminator::BrICmp { .. } | Terminator::BrIf { .. }
        ) {
            br_cnt += 1;
            if br_cnt >= 2 {
                break;
            }
        }
    }
    if br_cnt < 2 {
        return false;
    }
    crate::check::pass(f, "gvn.switch_chains", |f| {
        fold_switch_chains_with_preds_pass(f, Some(rpo), preds)
    })
}

fn fold_switch_chains_with_preds_pass(
    f: &mut SsaFn,
    rpo_hint: Option<&[BlockId]>,
    preds: &[Vec<BlockId>],
) -> bool {
    let nb = f.blocks.len();
    if nb < 4 {
        return false;
    }
    let nv = f.val_ty.len();
    let max_u = compute_val_max_u64_with_rpo(f, rpo_hint);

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
            if bb.index() == 0 || preds[bb.index()].len() != 1 || !b.phis.is_empty() || b.insts.len() > 3 {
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
        // Wave 103: Also detect multi-key same-target chains (`x == k0 || x == k1 || ... -> hit_bb`, else `default_bb`)
        // for fast `-O3` contiguous range (`>= 2` keys -> 1 branch) and 64-bit bitmask (`>= 3` keys, `span < 64` -> 1..2 branches)!
        let single_hit_cand = !is_const_tramp_chain
            && !default_is_dead_trap
            && cases_map.len() >= 2
            && default_bb.is_some_and(|d| {
                let mut hit: Option<BlockId> = None;
                let mut min_k = u64::MAX;
                let mut max_k = 0u64;
                let mut n_hit = 0usize;
                for (&k, &b) in &cases_map {
                    if b == d {
                        continue;
                    }
                    match hit {
                        None => hit = Some(b),
                        Some(hb) if hb == b => {}
                        Some(_) => return false,
                    }
                    if k < min_k {
                        min_k = k;
                    }
                    if k > max_k {
                        max_k = k;
                    }
                    n_hit += 1;
                }
                hit.is_some()
                    && n_hit >= 2
                    && max_k >= min_k
                    && {
                        let span = max_k - min_k;
                        (span < root_ty.mask_u64() && span + 1 == n_hit as u64)
                            || (n_hit >= 3 && span < 64)
                    }
            });
        if cases_map.len() < 5 && !is_const_tramp_chain && !default_is_dead_trap && !single_hit_cand {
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
        if !is_const_tramp_chain
            && !default_is_dead_trap
            && !single_hit_cand
            && (cases.len() < 5 || !is_dense_jump_table(root_ty, &cases))
        {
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

        // Wave 103: Fast `-O3` same-target multi-key collapse -> 1 range branch (`>= 2` contiguous keys) or
        // 1..2 bitmask branches (`>= 3` sparse keys in `< 64` span), avoiding jump tables & branch chains!
        let mut kept_test_bb: Option<BlockId> = None;
        if single_hit_cand
            && !ends_with_unwinding_call(&f.blocks[hi])
            && let Some(&(_, hit_bb)) = cases.first()
            && hit_bb != default
            && cases.iter().all(|&(_, b)| b == hit_bb)
        {
            let min_k = cases[0].0;
            let max_k = cases.last().unwrap().0;
            let span = max_k - min_k;
            let is_contiguous = span < root_ty.mask_u64() && span + 1 == cases.len() as u64;
            if is_contiguous {
                // Rewrite Phis on `hit_bb` & `default`: single predecessor `head_bb`.
                for &exit_bb in &[hit_bb, default] {
                    for phi in &mut f.blocks[exit_bb.index()].phis {
                        let v = phi.args.iter().find(|&&(pr, _)| internal.contains(&pr)).unwrap().1;
                        phi.args.retain(|&(pr, _)| !internal.contains(&pr));
                        phi.args.push((head_bb, v));
                    }
                }
                let cmp_lhs = if min_k == 0 {
                    root_val
                } else {
                    let d = f.new_val(root_ty);
                    f.blocks[hi].insts.push(Inst::IntBinImm {
                        dst: d,
                        ty: root_ty,
                        op: IntBinOp::Sub,
                        lhs: root_val,
                        imm: min_k,
                    });
                    d
                };
                f.blocks[hi].term = Terminator::BrICmpImm {
                    ty: root_ty,
                    op: ICmpOp::ULe,
                    lhs: cmp_lhs,
                    imm: span,
                    then_bb: hit_bb,
                    else_bb: default,
                };
            } else {
                // Sparse 64-bit bitmask (`span < 64`).
                let x64 = if root_ty == Ty::I64 {
                    root_val
                } else {
                    let z = f.new_val(Ty::I64);
                    f.blocks[hi].insts.push(Inst::ZExt { dst: z, dst_ty: Ty::I64, src_ty: root_ty, src: root_val });
                    z
                };
                if root_max <= 63 && max_k <= 63 {
                    // Proven `root_val <= 63` (e.g. `DefKind`/`TyKind`/`PatKind` enum tags):
                    // 1 single branch, ZERO `sub #min_k`, ZERO range guard!
                    let mut bitmask = 0u64;
                    for &(k, _) in &cases {
                        bitmask |= 1u64 << k;
                    }
                    for &exit_bb in &[hit_bb, default] {
                        for phi in &mut f.blocks[exit_bb.index()].phis {
                            let v = phi.args.iter().find(|&&(pr, _)| internal.contains(&pr)).unwrap().1;
                            phi.args.retain(|&(pr, _)| !internal.contains(&pr));
                            phi.args.push((head_bb, v));
                        }
                    }
                    let mc = f.new_val(Ty::I64);
                    let sh = f.new_val(Ty::I64);
                    let bit = f.new_val(Ty::I64);
                    f.blocks[hi].insts.push(Inst::Const { dst: mc, ty: Ty::I64, val: bitmask });
                    f.blocks[hi].insts.push(Inst::IntBin { dst: sh, ty: Ty::I64, op: IntBinOp::LShr, lhs: mc, rhs: x64 });
                    f.blocks[hi].insts.push(Inst::IntBinImm { dst: bit, ty: Ty::I64, op: IntBinOp::And, lhs: sh, imm: 1 });
                    f.blocks[hi].term = Terminator::BrICmpImm {
                        ty: Ty::I64,
                        op: ICmpOp::Ne,
                        lhs: bit,
                        imm: 0,
                        then_bb: hit_bb,
                        else_bb: default,
                    };
                } else {
                    // General 2-branch range-guarded 64-bit bitmask: `head_bb` guards `d <=u span`,
                    // reusing one swallowed internal block as `test_bb`!
                    let mut bitmask = 0u64;
                    for &(k, _) in &cases {
                        bitmask |= 1u64 << (k - min_k);
                    }
                    let d = if min_k == 0 {
                        x64
                    } else {
                        let sub = f.new_val(Ty::I64);
                        f.blocks[hi].insts.push(Inst::IntBinImm {
                            dst: sub,
                            ty: Ty::I64,
                            op: IntBinOp::Sub,
                            lhs: x64,
                            imm: min_k,
                        });
                        sub
                    };
                    let test_bb = *internal.iter().find(|&&ib| ib != head_bb).unwrap();
                    kept_test_bb = Some(test_bb);
                    for phi in &mut f.blocks[hit_bb.index()].phis {
                        let v = phi.args.iter().find(|&&(pr, _)| internal.contains(&pr)).unwrap().1;
                        phi.args.retain(|&(pr, _)| !internal.contains(&pr));
                        phi.args.push((test_bb, v));
                    }
                    for phi in &mut f.blocks[default.index()].phis {
                        let v = phi.args.iter().find(|&&(pr, _)| internal.contains(&pr)).unwrap().1;
                        phi.args.retain(|&(pr, _)| !internal.contains(&pr));
                        phi.args.push((head_bb, v));
                        phi.args.push((test_bb, v));
                    }
                    f.blocks[hi].term = Terminator::BrICmpImm {
                        ty: Ty::I64,
                        op: ICmpOp::UGt,
                        lhs: d,
                        imm: span,
                        then_bb: default,
                        else_bb: test_bb,
                    };
                    let mc = f.new_val(Ty::I64);
                    let sh = f.new_val(Ty::I64);
                    let bit = f.new_val(Ty::I64);
                    f.blocks[test_bb.index()].phis.clear();
                    f.blocks[test_bb.index()].insts = vec![
                        Inst::Const { dst: mc, ty: Ty::I64, val: bitmask },
                        Inst::IntBin { dst: sh, ty: Ty::I64, op: IntBinOp::LShr, lhs: mc, rhs: d },
                        Inst::IntBinImm { dst: bit, ty: Ty::I64, op: IntBinOp::And, lhs: sh, imm: 1 },
                    ];
                    f.blocks[test_bb.index()].term = Terminator::BrICmpImm {
                        ty: Ty::I64,
                        op: ICmpOp::Ne,
                        lhs: bit,
                        imm: 0,
                        then_bb: hit_bb,
                        else_bb: default,
                    };
                    f.blocks[test_bb.index()].loop_depth = f.blocks[hi].loop_depth;
                    f.blocks[test_bb.index()].is_cold = f.blocks[hi].is_cold;
                }
            }
        } else {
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
        }
        consumed[hi] = true;
        for &ib in &internal {
            if ib != head_bb {
                consumed[ib.index()] = true;
                if Some(ib) != kept_test_bb {
                    f.blocks[ib.index()].phis.clear();
                    f.blocks[ib.index()].insts.clear();
                    f.blocks[ib.index()].term = Terminator::Unreachable;
                }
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
#[cfg(test)]
fn fold_const_switches(f: &mut SsaFn) -> bool {
    fold_const_switches_with_cfg(f, None, None)
}

fn fold_const_switches_with_cfg(
    f: &mut SsaFn,
    rpo_hint: Option<&[BlockId]>,
    preds_hint: Option<&[Vec<BlockId>]>,
) -> bool {
    if f.blocks.is_empty() || !f.blocks.iter().any(|b| matches!(b.term, Terminator::Switch { .. })) {
        return false;
    }
    crate::check::pass(f, "gvn.const_switches", |f| {
        let changed = fold_const_switches_pass(f, rpo_hint, preds_hint);
        if changed {
            // (A header may be nothing but a call and a branch on its result.)
            f.cut_after_unwinding_calls();
        }
        changed
    })
}

fn fold_const_switches_pass(
    f: &mut SsaFn,
    rpo_hint: Option<&[BlockId]>,
    preds_hint: Option<&[Vec<BlockId>]>,
) -> bool {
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

    let max_u = compute_val_max_u64_with_rpo(f, rpo_hint);
    let mut preds = match preds_hint {
        Some(p) => p.to_vec(),
        None => f.preds(),
    };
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
        // Soundness: reject self-looping switches, blocks ending in an unwinding call, or landing-pad targets sharing `head_bb`.
        if arm_blocks.contains(&head_bb)
            || ends_with_unwinding_call(&f.blocks[hi])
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
                    // The way to `merge_bb` leads past `ab` from now on, whether `ab` has other ways in or goes: only `ab`
                    // and `merge_bb`'s Phi entries `(ab, _)` may use what it defines.
                    let local_uses = |d: Val| {
                        let mut n = mb.phis.iter().flat_map(|p| &p.args).filter(|&&(pr, v)| pr == ab && v == d).count();
                        b.insts.iter().for_each(|i| i.for_each_use(|u| n += usize::from(u == d)));
                        n as u32
                    };
                    let uses = |d: Val| val_uses.get(d.index()).copied().unwrap_or(u32::MAX);
                    if b.insts.iter().filter_map(|i| i.dst()).any(|d| uses(d) != local_uses(d)) {
                        merge_ok = false;
                        break;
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

        // Shape 2B (Wave 100): Separate `default` arm (e.g. `panic_fmt`/`unreachable` in `vec_cache::bucket_for_index`,
        // `associated_items`'s 20-case `0..=20` jump table!) where every non-default case arm is a pure trampoline
        // `Jump(merge_bb)` (or `merge_bb` itself) feeding a contiguous affine or constant Phi value -> single
        // `BrICmpImm(UGt, val - lo, span, default, merge_bb)` + `c0 + step * (val - lo)`!
        if shape.is_none()
            && cases.len() >= 3
            && !arm_blocks.is_empty()
        {
            let mut case_blocks: Vec<BlockId> = Vec::with_capacity(cases.len().min(32));
            for &(_, tgt) in &cases {
                if tgt != default && !case_blocks.contains(&tgt) {
                    case_blocks.push(tgt);
                }
            }
            if !case_blocks.is_empty()
                && let Some(merge_bb) = case_blocks.iter().copied().find_map(|ab| {
                    let b = &f.blocks[ab.index()];
                    if b.phis.is_empty()
                        && let Terminator::Jump(tgt) = b.term
                        && tgt != head_bb
                        && tgt != default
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
                    for &ab in &case_blocks {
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
                        let local_uses = |d: Val| {
                            let mut n = mb.phis.iter().flat_map(|p| &p.args).filter(|&&(pr, v)| pr == ab && v == d).count();
                            b.insts.iter().for_each(|i| i.for_each_use(|u| n += usize::from(u == d)));
                            n as u32
                        };
                        let uses = |d: Val| val_uses.get(d.index()).copied().unwrap_or(u32::MAX);
                        if b.insts.iter().filter_map(|i| i.dst()).any(|d| uses(d) != local_uses(d)) {
                            merge_ok = false;
                            break;
                        }
                    }
                }
                if merge_ok {
                    let mut arm_defs: Vec<Val> = Vec::new();
                    for &ab in &case_blocks {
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
                        let mut edge_vals: Vec<(BlockId, Val)> = Vec::with_capacity(case_blocks.len());
                        for &ab in &case_blocks {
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
                        } else if target_phi.is_none() && matches!(phi.ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64) {
                            let r_mask = phi.ty.mask_u64();
                            let mut arm_consts = Vec::with_capacity(case_blocks.len());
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
                        let ty_mask = ty.mask_u64();
                        let mut case_map: Vec<(u64, BlockId)> = Vec::with_capacity(cases.len());
                        let mut dup_bad = false;
                        for &(k, tgt) in &cases {
                            let km = k & ty_mask;
                            if let Some(&(_, prev)) = case_map.iter().find(|&&(pk, _)| pk == km) {
                                if prev != tgt {
                                    dup_bad = true;
                                    break;
                                }
                            } else if tgt != default {
                                case_map.push((km, tgt));
                            }
                        }
                        case_map.sort_unstable_by_key(|&(k, _)| k);
                        if !dup_bad && case_map.len() >= 3 {
                            let lo = case_map[0].0;
                            let hi_k = case_map.last().unwrap().0;
                            let span = hi_k - lo;
                            let contiguous = span < 256 && (case_map.len() as u64) == span + 1;
                            // Also ensure no `(k, default)` key sits inside `[lo, hi_k]`.
                            let no_def_hole = !cases.iter().any(|&(k, t)| {
                                let km = k & ty_mask;
                                t == default && km >= lo && km <= hi_k
                            });
                            if contiguous && no_def_hole {
                                let affine_ok = match &target_phi {
                                    None => Some(None),
                                    Some((phi_idx, r_ty, arm_consts)) => {
                                        let r_mask = r_ty.mask_u64();
                                        let c_of = |b: BlockId| arm_consts.iter().find(|&&(bb, _)| bb == b).unwrap().1;
                                        let c0 = c_of(case_map[0].1);
                                        let step = c_of(case_map[1].1).wrapping_sub(c0) & r_mask;
                                        if matches!(step, 0 | 1 | 2 | 4 | 8)
                                            && case_map.iter().enumerate().all(|(i, &(_, tgt))| {
                                                c_of(tgt) == c0.wrapping_add((i as u64).wrapping_mul(step)) & r_mask
                                            })
                                        {
                                            Some(Some((*phi_idx, *r_ty, c0, step)))
                                        } else {
                                            None
                                        }
                                    }
                                };
                                if let Some(tp_plan) = affine_ok {
                                    let dead_arms: Vec<BlockId> = case_blocks
                                        .iter()
                                        .copied()
                                        .filter(|&ab| {
                                            ab.index() != 0
                                                && ab != merge_bb
                                                && preds[ab.index()].len() == 1
                                                && preds[ab.index()][0] == head_bb
                                        })
                                        .collect();
                                    let mut emit: Vec<Inst> = Vec::with_capacity(6);
                                    let diff_ty = if lo == 0 {
                                        val
                                    } else {
                                        let s = f.new_val(ty);
                                        emit.push(Inst::IntBinImm { dst: s, ty, op: IntBinOp::Sub, lhs: val, imm: lo });
                                        s
                                    };
                                    let resolved_tp = tp_plan.map(|(phi_idx, r_ty, c0, step)| {
                                        let res = if step == 0 {
                                            let d = f.new_val(r_ty);
                                            emit.push(Inst::Const { dst: d, ty: r_ty, val: c0 });
                                            d
                                        } else {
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
                                            if c0 == 0 {
                                                scaled
                                            } else {
                                                let a = f.new_val(r_ty);
                                                emit.push(Inst::IntBinImm { dst: a, ty: r_ty, op: IntBinOp::Add, lhs: scaled, imm: c0 });
                                                a
                                            }
                                        };
                                        (phi_idx, res)
                                    });
                                    let mut resolved_inv: Vec<(usize, Val)> = Vec::with_capacity(inv_phis.len());
                                    for (pi, iv) in inv_phis {
                                        let v_same = match iv {
                                            InvPhiVal::Existing(v) => v,
                                            InvPhiVal::MaterializeConst(pty, c) => {
                                                let nv = f.new_val(pty);
                                                emit.push(Inst::Const { dst: nv, ty: pty, val: c });
                                                nv
                                            }
                                        };
                                        resolved_inv.push((pi, v_same));
                                    }
                                    f.blocks[hi].insts.extend(emit);
                                    f.blocks[hi].term = Terminator::BrICmpImm {
                                        ty,
                                        op: ICmpOp::UGt,
                                        lhs: diff_ty,
                                        imm: span,
                                        then_bb: default,
                                        else_bb: merge_bb,
                                    };
                                    let mb = &mut f.blocks[merge_bb.index()];
                                    if let Some((phi_idx, res)) = resolved_tp {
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
                                    for &ab in &case_blocks {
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
                            }
                        }
                    }
                }
            }
        }

        let Some(shape) = shape else {
            // Wave 111: 2-Target Control-Flow `Terminator::Switch` -> Contiguous Range / Complement-1 / Branchless
            // 64-Bit Bitmask! Eliminates indirect jump tables & multi-branch cascades for arbitrary non-constant
            // Rust `match tok { A | B | C | D => ..., _ => ... }` blocks (calls, loops, stores, etc.)!
            if arm_blocks.len() == 2
                && !f.blocks[hi].insts.iter().any(|i| matches!(i, Inst::Call(ci) if ci.lpad.is_some()))
            {
                let else_bb = default;
                let then_bb = arm_blocks[1];
                let mut hit_keys: Vec<u64> = Vec::with_capacity(cases.len());
                let mut seen_keys: FxMap<u64, BlockId> = FxMap::default();
                let mut conflict = false;
                for &(k, tgt) in &cases {
                    let km = k & ty_mask_init;
                    if let Some(&prev) = seen_keys.get(&km) {
                        if prev != tgt {
                            conflict = true;
                            break;
                        }
                    } else {
                        seen_keys.insert(km, tgt);
                        if tgt == then_bb {
                            hit_keys.push(km);
                        }
                    }
                }
                if !conflict {
                    hit_keys.sort_unstable();
                    if hit_keys.is_empty() {
                        f.blocks[hi].term = Terminator::Jump(else_bb);
                        preds[then_bb.index()].retain(|&p| p != head_bb);
                        for phi in &mut f.blocks[then_bb.index()].phis {
                            phi.args.retain(|&(pr, _)| pr != head_bb);
                        }
                        any_changed = true;
                    } else if hit_keys.len() == 1 {
                        f.blocks[hi].term = Terminator::BrICmpImm {
                            ty,
                            op: ICmpOp::Eq,
                            lhs: val,
                            imm: hit_keys[0],
                            then_bb,
                            else_bb,
                        };
                        any_changed = true;
                    } else {
                        let lo = hit_keys[0];
                        let hi_k = *hit_keys.last().unwrap();
                        let span = hi_k - lo;
                        let contiguous = (hit_keys.len() as u64) == span.saturating_add(1);
                        let single_miss = if domain_max <= 63 && (hit_keys.len() as u64) == domain_max {
                            (0..=domain_max).find(|k| hit_keys.binary_search(k).is_err())
                        } else {
                            None
                        };
                        if contiguous && (hit_keys.len() as u128) == (ty_mask_init as u128) + 1 {
                            f.blocks[hi].term = Terminator::Jump(then_bb);
                            preds[else_bb.index()].retain(|&p| p != head_bb);
                            for phi in &mut f.blocks[else_bb.index()].phis {
                                phi.args.retain(|&(pr, _)| pr != head_bb);
                            }
                            any_changed = true;
                        } else if let Some(miss) = single_miss {
                            f.blocks[hi].term = Terminator::BrICmpImm {
                                ty,
                                op: ICmpOp::Ne,
                                lhs: val,
                                imm: miss,
                                then_bb,
                                else_bb,
                            };
                            any_changed = true;
                        } else if contiguous {
                            let cmp_v = if lo == 0 {
                                val
                            } else {
                                let d = f.new_val(ty);
                                f.blocks[hi].insts.push(Inst::IntBinImm {
                                    dst: d,
                                    ty,
                                    op: IntBinOp::Sub,
                                    lhs: val,
                                    imm: lo,
                                });
                                d
                            };
                            f.blocks[hi].term = Terminator::BrICmpImm {
                                ty,
                                op: ICmpOp::ULe,
                                lhs: cmp_v,
                                imm: span,
                                then_bb,
                                else_bb,
                            };
                            any_changed = true;
                        } else if hit_keys.len() >= 3 && span < 64 {
                            let base = if hi_k < 64 { 0 } else { lo };
                            let range = hi_k - base;
                            let mut bmask = 0u64;
                            for &k in &hit_keys {
                                bmask |= 1u64 << (k - base);
                            }
                            let delta = if base == 0 {
                                val
                            } else {
                                let d = f.new_val(ty);
                                f.blocks[hi].insts.push(Inst::IntBinImm {
                                    dst: d,
                                    ty,
                                    op: IntBinOp::Sub,
                                    lhs: val,
                                    imm: base,
                                });
                                d
                            };
                            let delta64 = if ty == Ty::I64 {
                                delta
                            } else {
                                let z = f.new_val(Ty::I64);
                                f.blocks[hi].insts.push(Inst::ZExt {
                                    dst: z,
                                    dst_ty: Ty::I64,
                                    src_ty: ty,
                                    src: delta,
                                });
                                z
                            };
                            let mv = f.new_val(Ty::I64);
                            let sh = f.new_val(Ty::I64);
                            let bit = f.new_val(Ty::I64);
                            f.blocks[hi].insts.push(Inst::Const { dst: mv, ty: Ty::I64, val: bmask });
                            f.blocks[hi].insts.push(Inst::IntBin {
                                dst: sh,
                                ty: Ty::I64,
                                op: IntBinOp::LShr,
                                lhs: mv,
                                rhs: delta64,
                            });
                            f.blocks[hi].insts.push(Inst::IntBinImm {
                                dst: bit,
                                ty: Ty::I64,
                                op: IntBinOp::And,
                                lhs: sh,
                                imm: 1,
                            });
                            let test_v = if base == 0 && domain_max < 64 {
                                bit
                            } else {
                                let in_r = f.new_val(Ty::I8);
                                let in_r64 = f.new_val(Ty::I64);
                                let cond = f.new_val(Ty::I64);
                                f.blocks[hi].insts.push(Inst::ICmpImm {
                                    dst: in_r,
                                    ty,
                                    op: ICmpOp::ULe,
                                    lhs: delta,
                                    imm: range,
                                });
                                f.blocks[hi].insts.push(Inst::ZExt {
                                    dst: in_r64,
                                    dst_ty: Ty::I64,
                                    src_ty: Ty::I8,
                                    src: in_r,
                                });
                                f.blocks[hi].insts.push(Inst::IntBin {
                                    dst: cond,
                                    ty: Ty::I64,
                                    op: IntBinOp::And,
                                    lhs: bit,
                                    rhs: in_r64,
                                });
                                cond
                            };
                            f.blocks[hi].term = Terminator::BrICmpImm {
                                ty: Ty::I64,
                                op: ICmpOp::Ne,
                                lhs: test_v,
                                imm: 0,
                                then_bb,
                                else_bb,
                            };
                            any_changed = true;
                        }
                    }
                }
            }
            continue;
        };

        // Fast path: all Phi values at `merge_bb` are identical across every arm -> collapse directly to `Jump(M)`!
        if let SwitchShape::MergeAllInv { merge_bb, inv_phis } = shape {
            let dead_arms: Vec<BlockId> = arm_blocks
                .iter()
                .copied()
                .filter(|&ab| {
                    ab.index() != 0 && ab != merge_bb && preds[ab.index()].len() == 1 && preds[ab.index()][0] == head_bb
                })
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
                let r_mask = r_ty.mask_u64();
                // Check `Affine` BEFORE `PackedLut`: `0=>0, 1=>1, 2=>2, 3=>3, 4=>4, _=>5` (`LevelFilter::from_usize`)
                // is a 2-insn `Select(x <= 4, x, 5)` (`UMin(x, 5)` -> folds `> 0`/`> 1` to 1 insn!) rather than a
                // 10-insn 4-bit nibble LUT `0x43210`!
                let affine_step = if contiguous && non_def.len() >= 3 {
                    let c0 = non_def[0].1;
                    let step = non_def[1].1.wrapping_sub(c0) & r_mask;
                    if matches!(step, 1 | 2 | 4 | 8)
                        && non_def
                            .iter()
                            .enumerate()
                            .all(|(i, &(_, ck))| ck == c0.wrapping_add((i as u64).wrapping_mul(step)) & r_mask)
                    {
                        Some((c0, step))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let all_nibble = non_def.iter().all(|&(_, c)| c <= 15);
                let all_byte = non_def.iter().all(|&(_, c)| c <= 255);
                if let Some((c0, step)) = affine_step {
                    Some(ConstSwitchPlan::Affine { lo, span, c0, step, c_def })
                } else if span < 16 && all_nibble && (contiguous || c_def <= 15) {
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
                    .filter(|&ab| {
                    ab.index() != 0 && ab != merge_bb && preds[ab.index()].len() == 1 && preds[ab.index()][0] == head_bb
                })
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

    with_gvn_scratch(|scratch| {
        scratch.dce_def_loc.clear();
        scratch.dce_def_loc.resize(nv, DceDefLoc::None);
        scratch.dce_live_val.clear();
        scratch.dce_live_val.resize(nv, false);
        scratch.dce_wl.clear();
        let def_loc = &mut scratch.dce_def_loc;
        let live_val = &mut scratch.dce_live_val;
        let wl = &mut scratch.dce_wl;

        let mark = |v: Val, live: &mut [bool], wl: &mut Vec<Val>| {
            if v.is_valid() && !live[v.index()] {
                live[v.index()] = true;
                wl.push(v);
            }
        };

        for (bi, b) in f.blocks.iter().enumerate() {
            let b32 = bi as u32;
            for (pi, phi) in b.phis.iter().enumerate() {
                def_loc[phi.dst.index()] = DceDefLoc::Phi(b32, pi as u32);
            }
            for (ii, inst) in b.insts.iter().enumerate() {
                inst.for_each_def(|d| def_loc[d.index()] = DceDefLoc::Inst(b32, ii as u32));
                if inst.has_side_effects() {
                    inst.for_each_use(|v| mark(v, live_val, wl));
                }
            }
            b.term.for_each_use(|v| mark(v, live_val, wl));
        }

        while let Some(v) = wl.pop() {
            match def_loc[v.index()] {
                DceDefLoc::None => {}
                DceDefLoc::Phi(b, pi) => {
                    for &(_, a) in &f.blocks[b as usize].phis[pi as usize].args {
                        mark(a, live_val, wl);
                    }
                }
                DceDefLoc::Inst(b, ii) => {
                    f.blocks[b as usize].insts[ii as usize].for_each_use(|u| mark(u, live_val, wl));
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
        trim_vec(&mut scratch.dce_def_loc);
        trim_vec(&mut scratch.dce_live_val);
        trim_vec(&mut scratch.dce_wl);
        changed
    })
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
    use crate::ir::{AbiReg, OvfOp, Phi};

    /// `x.checked_div(d).unwrap_or(y)`: a division by -1 stays behind the test for `MIN`, as x86-64 traps on `MIN / -1`.
    /// (optfuzz seed 200026) Divisions by other constants may run early.
    #[test]
    fn a_division_by_minus_one_does_not_run_early() {
        use crate::testgen::Build;
        for ty in [Ty::I32, Ty::I64] {
            let (min, all) = (1u64 << (ty.bits() - 1), ty.mask_u64());
            for (op, d) in [IntBinOp::SDiv, IntBinOp::SRem].into_iter().flat_map(|o| [(o, all), (o, u64::MAX), (o, 7)]) {
                let (mut b, p) = Build::new(3, 3);
                let x = b.def(ty, |dst| match ty { Ty::I64 => Inst::Copy { dst, ty, src: p[0] }, _ => Inst::Trunc { dst, dst_ty: ty, src_ty: Ty::I64, src: p[0] } });
                b.f.blocks[0].term = Terminator::BrICmpImm { ty, op: ICmpOp::Eq, lhs: x, imm: min, then_bb: BlockId(2), else_bb: BlockId(1) };
                b.to(1);
                let q = b.def(ty, |dst| Inst::IntBinImm { dst, ty, op, lhs: x, imm: d });
                let q = b.def(Ty::I64, |dst| match ty { Ty::I64 => Inst::Copy { dst, ty, src: q }, _ => Inst::ZExt { dst, dst_ty: Ty::I64, src_ty: ty, src: q } });
                b.jump(2);
                b.to(2);
                let out = b.phi(&[(0, p[1]), (1, q)]);
                b.ret(&[out]);
                let before = b.f;
                before.verify().unwrap();
                let mut f = before.clone();
                assert_eq!(if_convert_diamonds(&mut f), d == 7, "{ty:?} {op:?} {d}");
                let mut f = before.clone();
                run(&mut f, 3);
                let divides = |i: &Inst| matches!(i, Inst::IntBinImm { op: IntBinOp::SDiv | IntBinOp::SRem, .. });
                assert!(!f.blocks.iter().flat_map(|b| &b.insts).any(divides), "{}", crate::dump::text(&f));
                let world = crate::runcheck::World::default();
                assert_eq!(crate::runcheck::differs(&world, &before, &f, 0..60, &mut Default::default()), None);
            }
        }
    }

    /// `if a < 5 || match b { 1 | 5 => true, _ => true } { k = 119 } loop { .. } k`: all arms of the switch lead to the
    /// block that defines `k`, which has another way in. A way around that block would leave `k` without a value.
    #[test]
    fn a_switch_does_not_go_around_a_constant_that_is_used_later() {
        use crate::testgen::Build;
        for used_later in [true, false] {
            let (mut b, p) = Build::new(3, 5);
            b.br_imm(ICmpOp::ULt, p[0], 5, 2, 1);
            let cases = vec![(1, BlockId(2)), (5, BlockId(2))];
            b.f.blocks[1].term = Terminator::Switch { val: p[1], ty: Ty::I64, default: BlockId(2), cases };
            b.to(2);
            let k = b.konst(119);
            b.jump(3);
            b.to(3);
            let i = b.phi(&[(2, k)]);
            let next = b.imm(IntBinOp::Add, i, 1);
            b.arg(i, 3, next);
            b.br_imm(ICmpOp::ULt, next, 130, 3, 4);
            b.to(4);
            b.ret(&[next, if used_later { k } else { p[2] }]);
            let before = b.f;
            before.verify().unwrap();
            let mut f = before.clone();
            assert_eq!(fold_const_switches(&mut f), !used_later);
            f.verify().unwrap();
            let world = crate::runcheck::World::default();
            assert_eq!(crate::runcheck::differs(&world, &before, &f, 0..60, &mut Default::default()), None);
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
                if m.add_n { q = q.wrapping_add(n); }
                if m.shift > 0 { q >>= m.shift; }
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
                if m.add_n { q = q.wrapping_add(n); }
                if m.shift > 0 { q >>= m.shift; }
                q = q.wrapping_add(((q as u64) >> 63) as i64);
                assert_eq!(q, n / d, "i64 {n} / {d}");
            }
        }
    }

    #[test]
    fn gvn_if_converts_diamond_to_select_and_fuses_madd() {
        let mut f = SsaFn::new(0, "diamond_madd".into());
        let [b0, b1, b2, b3] = new_blocks(&mut f);
        let [x, y, prod, acc, t_val, e_val, res] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, y)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntBin { dst: prod, ty: Ty::I64, op: IntBinOp::Mul, lhs: x, rhs: y },
            Inst::IntBin { dst: acc, ty: Ty::I64, op: IntBinOp::Add, lhs: prod, rhs: x },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::SGt, lhs: acc, imm: 100, then_bb: b1, else_bb: b2 };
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
        let [idx, n, shl] = new_vals(&mut f, Ty::I64);
        let (ptr, ld) = (f.new_val(Ty::Ptr), f.new_val(Ty::I32));
        let [q, r] = new_vals(&mut f, Ty::I64);
        let sq = f.new_val(Ty::I32);
        let [sum, ld_ext, sq_ext, t1, out] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, base), (AbiReg::Gpr(1), Ty::I64, idx), (AbiReg::Gpr(2), Ty::I64, n)];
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
        assert!(!f.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::UDiv | IntBinOp::URem | IntBinOp::SDiv, .. } )));
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntBin { op: IntBinOp::MulHU, .. })));
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntBin { op: IntBinOp::MulHS, .. })));
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::LoadIdx { scale: 2, .. })));
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::StoreIdx { scale: 2, .. })));
    }

    #[test]
    fn gvn_flattens_nested_3way_if_else_if_else_and_preserves_64bit_mul_const() {
        let mut f = SsaFn::new(0, "clamp_3way".into());
        let [b0, b_lo, b_mid, b_hi, b_else, b_merge] = new_blocks(&mut f);
        let [v, c_lo, c_hi, res, k64, prod] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, v)];
        f.blocks[b0.index()].insts = vec![Inst::Param { dst: v, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::SLt, lhs: v, imm: (-500i64) as u64, then_bb: b_lo, else_bb: b_mid };
        f.blocks[b_lo.index()].insts = vec![Inst::Const { dst: c_lo, ty: Ty::I64, val: (-500i64) as u64 }];
        f.blocks[b_lo.index()].term = Terminator::Jump(b_merge);
        f.blocks[b_mid.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::SGt, lhs: v, imm: 500, then_bb: b_hi, else_bb: b_else };
        f.blocks[b_hi.index()].insts = vec![Inst::Const { dst: c_hi, ty: Ty::I64, val: 500 }];
        f.blocks[b_hi.index()].term = Terminator::Jump(b_merge);
        f.blocks[b_else.index()].term = Terminator::Jump(b_merge);
        f.blocks[b_merge.index()].phis = vec![Phi { dst: res, ty: Ty::I64, args: vec![(b_lo, c_lo), (b_hi, c_hi), (b_else, v)] }];
        f.blocks[b_merge.index()].insts = vec![Inst::Const { dst: k64, ty: Ty::I64, val: 0x517C_C1B7_2722_0A95 }, Inst::IntBin { dst: prod, ty: Ty::I64, op: IntBinOp::Mul, lhs: res, rhs: k64 }];
        f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, prod)]);
        assert!(run(&mut f, 3));
        assert!(f.verify().is_ok());
        assert_eq!(f.blocks.len(), 1, "3-way if/else-if/else must flatten to 1 branchless block");
        assert_eq!(f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Select {.. })).count(), 2, "3-way clamp must produce 2 Select instructions");
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::Const { val: 0x517C_C1B7_2722_0A95, .. })), "64-bit Mul constant must remain Inst::Const for LICM hoisting");
    }

    #[test]
    fn gvn_folds_if_else_chain_to_switch_jump_table_and_runs_jit() {
        let keys = [10u64, 11, 12, 14, 15, 16, 17, 18];
        let vals = [101u64, 202, 303, 404, 505, 606, 707, 808];
        let mut f = SsaFn::new(0, "if_chain8".into());
        let [x, y, res, out] = new_vals(&mut f, Ty::I64);
        let test_bbs: Vec<BlockId> = (0..keys.len()).map(|_| f.new_block()).collect();
        let arm_bbs: Vec<BlockId> = (0..keys.len()).map(|_| f.new_block()).collect();
        let [def_bb, merge_bb] = new_blocks(&mut f);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, y)];
        f.blocks[test_bbs[0].index()].insts = vec![Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) }, Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) }];
        let mut phi_args = Vec::new();
        for i in 0..keys.len() {
            let next_bb = if i + 1 < keys.len() { test_bbs[i + 1] } else { def_bb };
            f.blocks[test_bbs[i].index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: x, imm: keys[i], then_bb: arm_bbs[i], else_bb: next_bb };
            let v = f.new_val(Ty::I64);
            f.blocks[arm_bbs[i].index()].insts = vec![Inst::IntBinImm { dst: v, ty: Ty::I64, op: IntBinOp::Add, lhs: y, imm: vals[i] }];
            f.blocks[arm_bbs[i].index()].term = Terminator::Jump(merge_bb);
            phi_args.push((arm_bbs[i], v));
        }
        let def_v = f.new_val(Ty::I64);
        f.blocks[def_bb.index()].insts = vec![Inst::Const { dst: def_v, ty: Ty::I64, val: 9999 }];
        f.blocks[def_bb.index()].term = Terminator::Jump(merge_bb);
        phi_args.push((def_bb, def_v));
        f.blocks[merge_bb.index()].phis = vec![Phi { dst: res, ty: Ty::I64, args: phi_args }];
        f.blocks[merge_bb.index()].insts = vec![Inst::IntBinImm { dst: out, ty: Ty::I64, op: IntBinOp::Xor, lhs: res, imm: 0x55 }];
        f.blocks[merge_bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        assert!(run(&mut f, 2));
        assert!(f.verify().is_ok());
        match &f.blocks[0].term {
            Terminator::Switch { cases, .. } => { assert_eq!(cases.len(), 8, "all 8 arms must collapse into Terminator::Switch"); }
            other => panic!("expected Terminator::Switch, got {other:?}"),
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
            assert!(nf.words.iter().any(|&w| (w & 0xFFFF_FC1F) == 0xD61F_0000), "8-arm if/else chain MUST lower to an ARM64 `br` jump table! words={:08x?}", nf.words);
            let jit = JitImage::load(&m, JitConfig::default()).expect("JIT load");
            let addr = jit.fn_addr(sym_hash("_w68_if_chain8")).expect("sym");
            let fptr: extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(addr as *const ()) };
            let expected = |k: u64, yv: u64| -> u64 { let r = keys.iter().position(|&kk| kk == k).map_or(9999, |i| yv.wrapping_add(vals[i])); r ^ 0x55 };
            for k in (8u64..=21).chain([0, 9, 13, 19, 1000, u64::MAX]) { assert_eq!(fptr(k, 77), expected(k, 77), "mismatch for key {k}"); }
        }
    }

    #[test]
    fn gvn_folds_bsearch_tree_to_switch_jump_table_and_preserves_sparse_tree() {
        {
            let mut f = SsaFn::new(0, "sparse_bsearch".into());
            let x = f.new_val(Ty::I64);
            let [b0, b_left, b_eq3, b_right, b_l1, b_l2, b_r1, b_r2] = new_blocks(&mut f);
            let arms: Vec<BlockId> = (0..6).map(|_| f.new_block()).collect();
            let def = f.new_block();
            f.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
            f.blocks[b0.index()].insts = vec![Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
            f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::ULt, lhs: x, imm: 3000, then_bb: b_left, else_bb: b_eq3 };
            f.blocks[b_eq3.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: x, imm: 3000, then_bb: arms[3], else_bb: b_right };
            f.blocks[b_left.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: x, imm: 0, then_bb: arms[0], else_bb: b_l1 };
            f.blocks[b_l1.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: x, imm: 1000, then_bb: arms[1], else_bb: b_l2 };
            f.blocks[b_l2.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: x, imm: 2000, then_bb: arms[2], else_bb: def };
            f.blocks[b_right.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: x, imm: 4000, then_bb: arms[4], else_bb: b_r1 };
            f.blocks[b_r1.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: x, imm: 5000, then_bb: arms[5], else_bb: b_r2 };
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
            assert!(!matches!(f.blocks[0].term, Terminator::Switch { .. }), "sparse 6-arm bsearch tree must NOT degrade to Switch!" );
        }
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
            assert!(nf.words.iter().any(|&w| (w & 0xFFFF_FC1F) == 0xD61F_0000), "10-arm emit_bsearch_tree MUST collapse to Switch + ARM64 `br` jump table! words={:08x?}", nf.words);
            let jit = JitImage::load(&m, JitConfig::default()).expect("JIT load");
            let addr = jit.fn_addr(sym_hash("_w68_bsearch10")).expect("sym");
            let fptr: extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(addr as *const ()) };
            let expected = |k: u64, yv: u64| -> u64 { keys.iter().position(|&kk| kk == k).map_or(0xDEAD, |i| yv.wrapping_add((i as u64 + 1) * 17 + k)) };
            for k in (0u64..=15).chain([100, 999, u64::MAX]) { assert_eq!(fptr(k, 1000), expected(k, 1000), "bsearch mismatch for key {k}"); }
        }
    }

    #[test]
    fn gvn_cses_pure_direct_calls_and_preserves_impure_calls() {
        let mut f = SsaFn::new(0, "pure_cse".into());
        let b0 = f.new_block();
        let [x, p1, p2, i1, i2, s1, s2, out] = new_vals(&mut f, Ty::I64);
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
        let pure_calls = f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(1))).count();
        let impure_calls = f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(2))).count();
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
        use concorde_codegen::patch::sym_hash;
        let mut f_iter = SsaFn::new(0, "_w71_iter_mut_fill".into());
        {
            let [b_entry, b_pre, b_hdr, b_body, b_exit] = new_blocks(&mut f_iter);
            let (base, len, end) = (f_iter.new_val(Ty::Ptr), f_iter.new_val(Ty::I64), f_iter.new_val(Ty::Ptr));
            let [seed0, c0] = new_vals(&mut f_iter, Ty::I64);
            let (cur, state, has_more, has64) = (f_iter.new_val(Ty::Ptr), f_iter.new_val(Ty::I64), f_iter.new_val(Ty::I8), f_iter.new_val(Ty::I64));
            let next_p = f_iter.new_val(Ty::Ptr);
            let (mask, opt_ptr, tag_bit) = (f_iter.new_val(Ty::I64), f_iter.new_val(Ty::Ptr), f_iter.new_val(Ty::I8));
            let [tag64, cmul, cadd, s1, state_next, ret_v] = new_vals(&mut f_iter, Ty::I64);
            f_iter.params = vec![(AbiReg::Gpr(0), Ty::Ptr, base), (AbiReg::Gpr(1), Ty::I64, len)];
            f_iter.blocks[b_entry.index()].insts = vec![
                Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            ];
            f_iter.blocks[b_entry.index()].term = Terminator::BrICmpImm { ty: Ty::Ptr, op: ICmpOp::Eq, lhs: base, imm: 0, then_bb: b_exit, else_bb: b_pre };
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
            f_iter.blocks[b_hdr.index()].insts = vec![
                Inst::ICmp { dst: has_more, ty: Ty::Ptr, op: ICmpOp::Ne, lhs: cur, rhs: end },
                Inst::ZExt { dst: has64, dst_ty: Ty::I64, src_ty: Ty::I8, src: has_more },
                Inst::PtrIdx { dst: next_p, base: cur, idx: has64, scale: 3 },
                Inst::IntUn { dst: mask, ty: Ty::I64, op: IntUnOp::Neg, src: has64 },
                Inst::IntBin { dst: opt_ptr, ty: Ty::Ptr, op: IntBinOp::And, lhs: cur, rhs: mask },
                Inst::ICmpImm { dst: tag_bit, ty: Ty::Ptr, op: ICmpOp::Ne, lhs: opt_ptr, imm: 0 },
                Inst::ZExt { dst: tag64, dst_ty: Ty::I64, src_ty: Ty::I8, src: tag_bit },
            ];
            f_iter.blocks[b_hdr.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: tag64, imm: 0, then_bb: b_body, else_bb: b_exit };
            f_iter.blocks[b_body.index()].insts = vec![
                Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Mul, lhs: state, rhs: cmul },
                Inst::IntBin { dst: state_next, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: cadd },
                Inst::Store { ty: Ty::I64, ptr: opt_ptr, off: 0, val: state_next },
            ];
            f_iter.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
            f_iter.blocks[b_exit.index()].phis = vec![Phi { dst: ret_v, ty: Ty::I64, args: vec![(b_entry, c0), (b_hdr, state)] }];
            f_iter.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret_v)]);
        }
        assert!(run(&mut f_iter, 3));
        f_iter.verify().expect("valid SSA after IterMut::next niche collapse");
        assert!(f_iter.blocks[b_hdr_idx(&f_iter)].insts.is_empty(), "IterMut::next header niche chain must collapse to 0 insts! got: {:?}", f_iter.blocks[b_hdr_idx(&f_iter)].insts);
        assert!(!f_iter.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::IntUn { op: IntUnOp::Neg, .. } | Inst::IntBin { op: IntBinOp::And, .. } | Inst::ZExt { .. }))), "all Neg/And/ZExt niche instructions must be completely eliminated!");
        crate::loop_opt::run(&mut f_iter, &crate::OptConfig::for_mode(3));
        f_iter.verify().expect("valid SSA after loop rotation");
        let mut f_sel = SsaFn::new(1, "_w71_select_niche".into());
        {
            let b0 = f_sel.new_block();
            let s0 = f_sel.new_slot(8, 8, 0);
            let [x, y] = new_vals(&mut f_sel, Ty::I64);
            let p = f_sel.new_val(Ty::Ptr);
            let [c0, c7] = new_vals(&mut f_sel, Ty::I64);
            let (cmp1, sel1, nz1, z1) = (f_sel.new_val(Ty::I8), f_sel.new_val(Ty::I64), f_sel.new_val(Ty::I8), f_sel.new_val(Ty::I64));
            let [b1, cmp2] = new_vals(&mut f_sel, Ty::I8);
            let (sel2, eq0) = (f_sel.new_val(Ty::Ptr), f_sel.new_val(Ty::I8));
            let [o1, o2, sh, out] = new_vals(&mut f_sel, Ty::I64);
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
        assert!(!f_sel.blocks[0].insts.iter().any(|i| matches!(i, Inst::Select { .. })), "Select niche checks must collapse with zero remaining Select insts: {:?}", f_sel.blocks[0].insts);
        let nf_iter = crate::emit_a64::compile_fn(&f_iter).expect("compile _w71_iter_mut_fill");
        let nf_sel = crate::emit_a64::compile_fn(&f_sel).expect("compile _w71_select_niche");
        let jit = jit_load_natives(vec![("_w71_iter_mut_fill", nf_iter), ("_w71_select_niche", nf_sel)]);
        let fill_fn: extern "C" fn(*mut u64, u64) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w71_iter_mut_fill")).unwrap() as usize) };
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
        let sel_fn: extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w71_select_niche")).unwrap() as usize) };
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
        use concorde_codegen::patch::sym_hash;
        let mut f_trunc = SsaFn::new(0, "_w72_cas_trunc".into());
        let ok_trunc;
        {
            let [b_entry, b_ok, b_err] = new_blocks(&mut f_trunc);
            let ptr = f_trunc.new_val(Ty::Ptr);
            let [exp, des, old, ok] = new_vals(&mut f_trunc, Ty::I8);
            ok_trunc = ok;
            let [c0_8, c1_8, tag] = new_vals(&mut f_trunc, Ty::I8);
            let [tag16, old16, old_sh, packed16] = new_vals(&mut f_trunc, Ty::I16);
            let (packed64, tag_out) = (f_trunc.new_val(Ty::I64), f_trunc.new_val(Ty::I8));
            let [r_ok, r_err] = new_vals(&mut f_trunc, Ty::I64);
            f_trunc.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)];
            f_trunc.blocks[b_entry.index()].insts = vec![
                Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: exp, ty: Ty::I8, val: 0 },
                Inst::Const { dst: des, ty: Ty::I8, val: 1 },
                Inst::AtomicCas { dst_old: old, dst_ok: ok, ty: Ty::I8, ord: AtomicOrd::Acquire, ptr, expected: exp, desired: des },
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
            f_trunc.blocks[b_entry.index()].term = Terminator::BrICmpImm { ty: Ty::I8, op: ICmpOp::Eq, lhs: tag_out, imm: 0, then_bb: b_ok, else_bb: b_err };
            f_trunc.blocks[b_ok.index()].insts = vec![Inst::Const { dst: r_ok, ty: Ty::I64, val: 1 }];
            f_trunc.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_ok)]);
            f_trunc.blocks[b_err.index()].insts = vec![Inst::Const { dst: r_err, ty: Ty::I64, val: 0 }];
            f_trunc.blocks[b_err.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_err)]);
        }
        let mut f_and = SsaFn::new(1, "_w72_cas_andmask".into());
        let ok_and;
        {
            let [b_entry, b_ok, b_err] = new_blocks(&mut f_and);
            let ptr = f_and.new_val(Ty::Ptr);
            let [exp, des, old, ok] = new_vals(&mut f_and, Ty::I8);
            ok_and = ok;
            let [c0_8, c1_8, tag] = new_vals(&mut f_and, Ty::I8);
            let [tag16, old16, old_sh, packed16] = new_vals(&mut f_and, Ty::I16);
            let [packed64, tag_m, r_ok, old_hi] = new_vals(&mut f_and, Ty::I64);
            let old_tr = f_and.new_val(Ty::I8);
            let [old64, r_err] = new_vals(&mut f_and, Ty::I64);
            f_and.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)];
            f_and.blocks[b_entry.index()].insts = vec![
                Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: exp, ty: Ty::I8, val: 0 },
                Inst::Const { dst: des, ty: Ty::I8, val: 1 },
                Inst::AtomicCas { dst_old: old, dst_ok: ok, ty: Ty::I8, ord: AtomicOrd::Acquire, ptr, expected: exp, desired: des },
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
            f_and.blocks[b_entry.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: tag_m, imm: 0, then_bb: b_err, else_bb: b_ok };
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
            assert!(matches!(func.blocks[0].term, Terminator::BrICmpImm { ty: Ty::I8, op: ICmpOp::Eq | ICmpOp::Ne, lhs, imm: 0, .. } if lhs == ok_v), "{name} entry terminator must collapse directly to BrICmpImm(Eq|Ne, ok, 0)! got: {:?}", func.blocks[0].term);
        }
        let nf_trunc = crate::emit_a64::compile_fn(&f_trunc).expect("compile _w72_cas_trunc");
        let nf_and = crate::emit_a64::compile_fn(&f_and).expect("compile _w72_cas_andmask");
        for (name, nf) in [("_w72_cas_trunc", &nf_trunc), ("_w72_cas_andmask", &nf_and)] {
            let csel_cnt = nf.words.iter().filter(|&&w| (w & 0x7FE0_0C00) == 0x1A80_0000).count();
            assert_eq!(csel_cnt, 0, "{name} must emit 0 CSEL instructions!");
        }
        let jit = jit_load_natives(vec![("_w72_cas_trunc", nf_trunc), ("_w72_cas_andmask", nf_and)]);
        let fn_trunc: extern "C" fn(*mut u8) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w72_cas_trunc")).unwrap() as usize) };
        let fn_and: extern "C" fn(*mut u8) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w72_cas_andmask")).unwrap() as usize) };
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
        use concorde_codegen::patch::sym_hash;
        let mut f = SsaFn::new(0, "_w72_bitmask_probe".into());
        let [b_entry, b_hdr, b_body, b_cont, b_found, b_miss] = new_blocks(&mut f);
        let keys = f.new_val(Ty::Ptr);
        let [init_mask, target] = new_vals(&mut f, Ty::I64);
        let [c0_8, c1_8] = new_vals(&mut f, Ty::I8);
        let [c0_64, c_miss] = new_vals(&mut f, Ty::I64);
        let (mask, is_empty) = (f.new_val(Ty::I64), f.new_val(Ty::I8));
        let [rbit, tz, bit_idx, m_sub1, cleared, next_self_mask] = new_vals(&mut f, Ty::I64);
        let (opt_tag, opt_val) = (f.new_val(Ty::I8), f.new_val(Ty::I64));
        let (key_ptr, key_val) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64));
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, keys), (AbiReg::Gpr(1), Ty::I64, init_mask), (AbiReg::Gpr(2), Ty::I64, target)];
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
        f.blocks[b_hdr.index()].phis = vec![Phi { dst: mask, ty: Ty::I64, args: vec![(b_entry, init_mask), (b_cont, next_self_mask)] }];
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
        f.blocks[b_hdr.index()].term = Terminator::BrICmpImm { ty: Ty::I8, op: ICmpOp::Eq, lhs: opt_tag, imm: 1, then_bb: b_body, else_bb: b_miss };
        f.blocks[b_body.index()].insts = vec![Inst::PtrIdx { dst: key_ptr, base: keys, idx: opt_val, scale: 3 }, Inst::Load { dst: key_val, ty: Ty::I64, ptr: key_ptr, off: 0 }];
        f.blocks[b_body.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: key_val, rhs: target, then_bb: b_found, else_bb: b_cont };
        f.blocks[b_cont.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_found.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, opt_val)]);
        f.blocks[b_miss.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c_miss)]);
        assert!(run(&mut f, 3));
        f.verify().expect("valid SSA after BitMaskIter::next collapse");
        assert!(!f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::Select { .. }))), "BitMaskIter::next must eliminate ALL Select instructions! got: {:?}", f.blocks);
        assert!(
            matches!(f.blocks[b_hdr.index()].term, Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs, imm: 0, then_bb, else_bb } if lhs == mask && then_bb == b_body && else_bb == b_miss),
            "BitMaskIter::next header branch must collapse directly to `mask != 0`! got: {:?}",
            f.blocks[b_hdr.index()].term
        );
        assert!(f.blocks[b_hdr.index()].phis[0].args.iter().any(|&(p, v)| p == b_cont && v == cleared), "dominated-child backedge Phi must receive `cleared` directly (not Select)! got: {:?}", f.blocks[b_hdr.index()].phis);
        assert!(f.blocks[b_hdr.index()].insts.len() <= 5, "BitMaskIter::next header must have <= 5 ALU insts (rbit, clz, lsr, sub, and)! got: {:?}", f.blocks[b_hdr.index()].insts);
        let nf = crate::emit_a64::compile_fn(&f).expect("compile _w72_bitmask_probe");
        let csel_cnt = nf.words.iter().filter(|&&w| (w & 0x7FE0_0C00) == 0x1A80_0000).count();
        assert_eq!(csel_cnt, 0, "_w72_bitmask_probe must emit 0 CSEL instructions!");
        let jit = jit_load_natives(vec![("_w72_bitmask_probe", nf)]);
        let probe_fn: extern "C" fn(*const u64, u64, u64) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w72_bitmask_probe")).unwrap() as usize) };
        let table: [u64; 8] = [10, 20, 30, 40, 50, 60, 70, 80];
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
        use concorde_codegen::patch::sym_hash;
        let k_mul: u64 = 0x517c_c1b7_2722_0a95;
        let mut f = SsaFn::new(0, "_w74_fxhash_step".into());
        let b0 = f.new_block();
        let [state, idx, cancel_add, cancel_sub, x, q, r, qr, rot, ck, mul, t1, res] = new_vals(&mut f, Ty::I64);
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
        assert!(!f.blocks[0].insts.iter().any(|i| matches!(i, Inst::MAdd {.. })), "x % 7 must strength-reduce away MAdd/msub: {:?}", f.blocks[0].insts);
        let final_xor = f.blocks[0].insts.iter().find(|i| matches!(i, Inst::IntBin { dst, op: IntBinOp::Xor, .. } if *dst == res)).expect("final res xor");
        assert!(matches!(*final_xor, Inst::IntBin { lhs, rhs, .. } if lhs == qr || rhs == qr), "late `qr` must be pushed to the outer XOR after `(rot ^ mul)`: {final_xor:?}");
        let nf = crate::emit_a64::compile_fn(&f).expect("compile _w74_fxhash_step");
        let jit = jit_load_natives(vec![("_w74_fxhash_step", nf)]);
        let step: extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w74_fxhash_step")).unwrap() as usize) };
        for (s, i) in [(0u64, 0u64), (1, 7), (42, 13), (0xdead_beef_cafe_babe, 1234567), (u64::MAX, 999_999)] {
            let x = s ^ i;
            let want = s.rotate_left(5) ^ ((x / 13).wrapping_add(x % 7)) ^ x.wrapping_mul(k_mul);
            assert_eq!(step(s, i), want, "mismatch for s={s:#x} i={i}");
        }
    }

    #[test]
    fn wave76_bit_slice_reassembly_folds_4way_sroa_chain_and_partial_update() {
        let mut f = SsaFn::new(0, "_w76_reassemble_id".into());
        let b0 = f.new_block();
        let (p, bc, t0) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::I8));
        let [z0, s1] = new_vals(&mut f, Ty::I64);
        let t1 = f.new_val(Ty::I8);
        let [z1, h1, o1, s2] = new_vals(&mut f, Ty::I64);
        let t2 = f.new_val(Ty::I16);
        let [z2, h2, o2, s3] = new_vals(&mut f, Ty::I64);
        let t3 = f.new_val(Ty::I32);
        let [z3, h3, o3] = new_vals(&mut f, Ty::I64);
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
        let mut f2 = SsaFn::new(1, "_w76_reassemble_partial".into());
        let b = f2.new_block();
        let [x, tag, s1] = new_vals(&mut f2, Ty::I64);
        let t1 = f2.new_val(Ty::I8);
        let [z1, h1, o1, s2] = new_vals(&mut f2, Ty::I64);
        let t2 = f2.new_val(Ty::I16);
        let [z2, h2, o2, s3] = new_vals(&mut f2, Ty::I64);
        let t3 = f2.new_val(Ty::I32);
        let [z3, h3, o3] = new_vals(&mut f2, Ty::I64);
        f2.params.extend([(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, tag)]);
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
        assert!(f2.blocks[0].insts.len() <= 4, "partial update must collapse to AndImm + Or: {:?}", f2.blocks[0].insts);
        assert!(f2.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::And, imm: 0xFFFF_FFFF_FFFF_FF00, .. })));
    }

    #[test]
    fn wave78_elim_dominated_branches_collapses_4x_bounds_check_tightening_and_switch() {
        let mut f = SsaFn::new(0, "_wave78_bchk".into());
        let [b0, b1, b2, b3, b4, b_oob0, b_oob1, b_oob2, b_oob3] = new_blocks(&mut f);
        let (c, p) = (f.new_val(Ty::I64), f.new_val(Ty::Ptr));
        let [v1, v2, sum] = new_vals(&mut f, Ty::I64);
        f.params.extend([(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I64, c)]);
        f.blocks[b0.index()].insts = vec![Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) }, Inst::Param { dst: c, ty: Ty::I64, reg: AbiReg::Gpr(1) }];
        f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::ULt, lhs: c, imm: 36, then_bb: b1, else_bb: b_oob0 };
        f.blocks[b1.index()].insts = vec![Inst::LoadIdx { dst: v1, ty: Ty::I64, base: p, idx: c, scale: 3 }];
        f.blocks[b1.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::ULt, lhs: c, imm: 36, then_bb: b2, else_bb: b_oob1 };
        f.blocks[b2.index()].insts = vec![Inst::LoadIdx { dst: v2, ty: Ty::I64, base: p, idx: c, scale: 3 }];
        f.blocks[b2.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::ULt, lhs: c, imm: 64, then_bb: b3, else_bb: b_oob2 };
        f.blocks[b3.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: c, imm: 40, then_bb: b_oob3, else_bb: b4 };
        f.blocks[b4.index()].insts = vec![Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: v1, rhs: v2 }];
        f.blocks[b4.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        for oob in [b_oob0, b_oob1, b_oob2, b_oob3] { f.blocks[oob.index()].term = Terminator::Trap; }
        assert!(run(&mut f, 3));
        f.verify().expect("valid SSA");
        let traps = f.blocks.iter().filter(|b| matches!(b.term, Terminator::Trap)).count();
        assert_eq!(traps, 1, "4 dominated bounds checks must collapse to exactly 1 Trap: {:?}", f.blocks);
        let cond_brs = f.blocks.iter().filter(|b| matches!(b.term, Terminator::BrICmp { .. } | Terminator::BrICmpImm { .. } | Terminator::BrIf { .. })).count();
        assert_eq!(cond_brs, 1, "only the first `c < 36` branch must remain: {:?}", f.blocks);
    }

    #[test]
    fn wave79_range_bce_vec_push_ovf_elim_and_cold_location_sinking() {
        let mut f = SsaFn::new(0, "_w79_range_bce".into());
        let [b0, b1, b2, b3, b4, b_trap0, b_trap1, b_trap2, b_trap3] = new_blocks(&mut f);
        let byte_p = f.new_val(Ty::I8);
        let [x_p, z_byte, nib, masked, rem7, s1, s2, s3] = new_vals(&mut f, Ty::I64);
        f.params.extend([(AbiReg::Gpr(0), Ty::I8, byte_p), (AbiReg::Gpr(1), Ty::I64, x_p)]);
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
        for t in [b_trap0, b_trap1, b_trap2, b_trap3] { f.blocks[t.index()].term = Terminator::Trap; }
        assert!(run(&mut f, 3));
        f.verify().expect("valid SSA");
        assert!(!f.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)), "all 4 range-proven bounds checks must vanish: {:?}", f.blocks );
        let mut f2 = SsaFn::new(1, "_w79_ovf_elim".into());
        let [e0, e1, e2, e_grow, e_ovf1, e_ovf2] = new_blocks(&mut f2);
        let [len, cap, c1, next_len] = new_vals(&mut f2, Ty::I64);
        let (ovf1, prev_cap, ovf2, out) = (f2.new_val(Ty::I8), f2.new_val(Ty::I64), f2.new_val(Ty::I8), f2.new_val(Ty::I64));
        f2.params.extend([(AbiReg::Gpr(0), Ty::I64, len), (AbiReg::Gpr(1), Ty::I64, cap)]);
        f2.blocks[e0.index()].insts = vec![Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(0) }, Inst::Param { dst: cap, ty: Ty::I64, reg: AbiReg::Gpr(1) }, Inst::Const { dst: c1, ty: Ty::I64, val: 1 }];
        f2.blocks[e0.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: len, rhs: cap, then_bb: e1, else_bb: e_grow };
        f2.blocks[e1.index()].insts = vec![Inst::IntOvf { dst_val: next_len, dst_ovf: ovf1, ty: Ty::I64, op: OvfOp::AddU, lhs: len, rhs: c1 }];
        f2.blocks[e1.index()].term = Terminator::BrIf { cond: ovf1, then_bb: e_ovf1, else_bb: e2 };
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
        assert!(!f2.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::IntOvf { .. })), "both len+1 and cap-1 IntOvf checks after len <u cap must vanish: {:?}", f2.blocks);
        assert!(!f2.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)), "both overflow panic traps must vanish: {:?}", f2.blocks );
        let mut f3 = SsaFn::new(2, "_w79_cold_sink".into());
        let [h0, h_ok, h_panic] = new_blocks(&mut f3);
        let [idx, n] = new_vals(&mut f3, Ty::I64);
        let [loc_base, loc_ptr, hot_tbl] = new_vals(&mut f3, Ty::Ptr);
        let loaded = f3.new_val(Ty::I64);
        f3.params.extend([(AbiReg::Gpr(0), Ty::I64, idx), (AbiReg::Gpr(1), Ty::I64, n)]);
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
        f3.blocks[h_panic.index()].insts = vec![mk_call(CallTarget::Direct(99), vec![ (AbiReg::Gpr(0), Ty::I64, idx), (AbiReg::Gpr(1), Ty::I64, n), (AbiReg::Gpr(2), Ty::Ptr, loc_ptr), ], vec![])];
        f3.blocks[h_panic.index()].term = Terminator::Trap;
        assert!(run(&mut f3, 3));
        f3.verify().expect("valid SSA");
        assert!(!f3.blocks[h0.index()] .insts .iter() .any(|i| matches!(i, Inst::GlobalAddr { kind: GlobalKind::Rodata(0x100), .. })), "panic Location GlobalAddr must sink OUT of hot block h0: {:?}", f3.blocks[h0.index()].insts);
        assert!(f3.blocks[h_panic.index()] .insts .iter() .any(|i| matches!(i, Inst::GlobalAddr { kind: GlobalKind::Rodata(0x100), .. })), "panic Location GlobalAddr must land inside cold panic block h_panic: {:?}", f3.blocks[h_panic.index()].insts);
        assert!(f3.blocks[h0.index()] .insts .iter() .any(|i| matches!(i, Inst::GlobalAddr { kind: GlobalKind::Rodata(0x200), .. })), "hot table GlobalAddr used in non-cold h_ok must stay in h0: {:?}", f3.blocks[h0.index()].insts);
    }

    #[test]
    fn wave80_dom_gvn_never_replaces_lpad_def_with_post_call_def() {
        let mut f = SsaFn::new(0, "_w80_dom_gvn_lpad".into());
        let [b0, b_lp, b_merge] = new_blocks(&mut f);
        let s = f.new_slot(128, 16, 0);
        f.slots[s.index()].escaped = true;
        let [p_pre, p_post, lp_pre, lp_post, m_post] = new_vals(&mut f, Ty::Ptr);
        f.blocks[b0.index()].insts = vec![
            Inst::StackAddr { dst: p_pre, slot: s, off: 0x10 },
            mk_call_lp(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, p_pre)], vec![], b_lp, false),
            Inst::StackAddr { dst: p_post, slot: s, off: 0x50 },
            mk_call(CallTarget::Direct(2), vec![(AbiReg::Gpr(0), Ty::Ptr, p_post)], vec![]),
        ];
        f.blocks[b0.index()].term = Terminator::Jump(b_merge);
        f.blocks[b_lp.index()].insts = vec![
            Inst::StackAddr { dst: lp_pre, slot: s, off: 0x10 },
            Inst::StackAddr { dst: lp_post, slot: s, off: 0x50 },
            mk_call(CallTarget::Direct(3), vec![(AbiReg::Gpr(0), Ty::Ptr, lp_pre), (AbiReg::Gpr(1), Ty::Ptr, lp_post)], vec![]),
        ];
        f.blocks[b_lp.index()].term = Terminator::Jump(b_merge);
        f.blocks[b_merge.index()].insts = vec![Inst::StackAddr { dst: m_post, slot: s, off: 0x50 }, mk_call(CallTarget::Direct(4), vec![(AbiReg::Gpr(0), Ty::Ptr, m_post)], vec![])];
        f.blocks[b_merge.index()].term = Terminator::Ret(vec![]);
        let (dom, preds) = DomTree::compute_with_preds(&f);
        dom_gvn(&mut f, None, &dom, &preds);
        f.verify_step().expect("valid SSA after dom_gvn");
        let lp_call = f.blocks[b_lp.index()].insts.iter().find_map(|i| match i { Inst::Call(ci) => Some(ci), _ => None, }).expect("lp call");
        assert_eq!(lp_call.args[0].2, p_pre, "pre-call StackAddr(0x10) dominates lpad and may CSE");
        assert_eq!(lp_call.args[1].2, lp_post, "post-call StackAddr(0x50) does NOT dominate lpad and MUST NEVER replace lp_post!" );
        let m_call = f.blocks[b_merge.index()].insts.iter().find_map(|i| match i { Inst::Call(ci) => Some(ci), _ => None, }).expect("merge call");
        assert_eq!(m_call.args[0].2, m_post, "post-call StackAddr(0x50) does NOT dominate merge block reachable via lpad!" );
    }

    #[test]
    fn wave80_zext_equality_and_transitive_bce() {
        let mut f = SsaFn::new(1, "_w80_bce".into());
        let [b0, b1, b2, b3, b4, b5, b6, b_done, b_trap] = new_blocks(&mut f);
        let [i32_v, len32_v] = new_vals(&mut f, Ty::I32);
        let [len2, cap, zi, zlen1, c0] = new_vals(&mut f, Ty::I64);
        f.params.extend([(AbiReg::Gpr(0), Ty::I32, i32_v), (AbiReg::Gpr(1), Ty::I32, len32_v), (AbiReg::Gpr(2), Ty::I64, len2), (AbiReg::Gpr(3), Ty::I64, cap)]);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: i32_v, ty: Ty::I32, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len32_v, ty: Ty::I32, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: len2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: cap, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::ZExt { dst: zi, dst_ty: Ty::I64, src_ty: Ty::I32, src: i32_v },
            Inst::ZExt { dst: zlen1, dst_ty: Ty::I64, src_ty: Ty::I32, src: len32_v },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmp { ty: Ty::I32, op: ICmpOp::ULt, lhs: i32_v, rhs: len32_v, then_bb: b1, else_bb: b_done };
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
        assert!(!f.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)), "ZExt order-preservation `i32 <u32 len32 -> zext(i32) <u64 zext(len32)` must eliminate trap: {:?}", f.blocks);
        let mut f2 = SsaFn::new(2, "_w80_eq_bce".into());
        let [e0, e1, e2, e_done, e_trap] = new_blocks(&mut f2);
        let [idx, l1, l2] = new_vals(&mut f2, Ty::I64);
        f2.params.extend([(AbiReg::Gpr(0), Ty::I64, idx), (AbiReg::Gpr(1), Ty::I64, l1), (AbiReg::Gpr(2), Ty::I64, l2)]);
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
        let mut f3 = SsaFn::new(3, "_w80_trans_bce".into());
        let [t0, t1, t2, t_done, t_trap] = new_blocks(&mut f3);
        let [ti, tn, tc] = new_vals(&mut f3, Ty::I64);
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
        assert!(!f2.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)), "1-hop Eq substitution `idx <u l1 && l1 == l2 -> idx <u l2` must eliminate trap: {:?}", f2.blocks);
        assert!(run(&mut f3, 3));
        f3.verify().expect("valid SSA");
        assert!(!f3.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)), "transitive `i <u n && n <=u cap -> i <u cap` must eliminate trap: {:?}", f3.blocks);
    }

    #[test]
    fn wave81_lpad_cold_sink_never_clobbers_live_in_exc_ptr_arm64_and_x64() {
        let mut f = SsaFn::new(0, "_w81_lpad_sink_exc".into());
        let s0 = f.new_slot(8, 8, 0);
        let [b0, b_lp] = new_blocks(&mut f);
        f.blocks[b_lp.index()].is_cold = true;
        let x = f.new_val(Ty::I64);
        let [addr_s0, exc] = new_vals(&mut f, Ty::Ptr);
        f.params.push((AbiReg::Gpr(0), Ty::I64, x));
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::SlotStore { slot: s0, off: 0, ty: Ty::I64, val: x },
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
        assert!(matches!(f.blocks[b_lp.index()].insts.first(), Some(Inst::Param { dst, reg: AbiReg::Gpr(0), .. }) if *dst == exc), "landing pad MUST keep `Inst::Param(Gpr(0))` at index 0 after cold sinking: {:?}", f.blocks[b_lp.index()].insts);
        let mut mf = crate::isel::select_fn(&f).expect("arm64 isel");
        crate::regalloc::allocate(&mut mf);
        crate::peep_a64::run(&mut mf);
        crate::sched_a64::schedule_func(&mut mf);
        let lp_a64 = &mf.blocks[b_lp.index()].insts;
        let first_a64 = lp_a64.first().expect("non-empty ARM64 lpad");
        assert!(
            matches!(*first_a64, crate::isel::MInst::Mov { dst, src, class: crate::isel::RegClass::Gpr } if src == crate::isel::VReg::phys(0) && dst != crate::isel::VReg::phys(0)),
            "ARM64 landing pad MUST save live-in x0 before clobbering x0 (e.g. with SlotAddr): {lp_a64:?}"
        );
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
        let mut f = SsaFn::new(0, "_w81_arena_bump".into());
        let b0 = f.new_block();
        let ptr = f.new_val(Ty::Ptr);
        let [p_int, sub56, aligned, diff] = new_vals(&mut f, Ty::I64);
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
        assert!(!f.blocks[0].insts.iter().any(|i| matches!(i, Inst::PtrIdx { .. } | Inst::IntBin { op: IntBinOp::Sub, .. })), "DroplessArena `ptr + (aligned - ptr)` MUST collapse directly to `aligned` with 0 Sub/PtrIdx: {:?}", f.blocks[0].insts);
        let mut f2 = SsaFn::new(1, "_w81_const_phi_thread".into());
        let [e0, e_fast, e_slow, e_m, e_ok, e_cold] = new_blocks(&mut f2);
        let x = f2.new_val(Ty::I64);
        let [c0, flag, tag_phi] = new_vals(&mut f2, Ty::I8);
        f2.params.push((AbiReg::Gpr(0), Ty::I64, x));
        f2.blocks[e0.index()].insts = vec![Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) }, Inst::Const { dst: c0, ty: Ty::I8, val: 0 }];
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
        assert!(f2.blocks.iter().all(|b| b.phis.is_empty()), "constant-0 incoming Phi edge must thread straight to `e_ok`, collapsing `e_m`'s Phi: {:?}", f2.blocks);
    }

    #[test]
    fn wave83_symbolic_bce_swisstable_swar_identity_select_and_multipred_phi_guard() {
        let mut f1 = SsaFn::new(0, "_w83_swar_and_sel".into());
        let b0 = f1.new_block();
        let (x, p) = (f1.new_val(Ty::I64), f1.new_val(Ty::Ptr));
        let m = 0x8080_8080_8080_8080u64;
        let [a, sh, sub, orv, swar_out] = new_vals(&mut f1, Ty::I64);
        let (c0p, cmp0, sel) = (f1.new_val(Ty::Ptr), f1.new_val(Ty::I8), f1.new_val(Ty::Ptr));
        let [sel_i, res] = new_vals(&mut f1, Ty::I64);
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
            !f1.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::LShr, .. } | Inst::IntBin { op: IntBinOp::Sub | IntBinOp::Or, .. } | Inst::Select { .. })),
            "SwissTable SWAR tail + identity Select must collapse completely: {:?}",
            f1.blocks[0].insts
        );
        let mut f2 = SsaFn::new(1, "_w83_symbolic_bce".into());
        let [s0, s1, s2, s3, s4, s5, s6, s_ok, s_trap] = new_blocks(&mut f2);
        let [h, len] = new_vals(&mut f2, Ty::I64);
        let [au32, bu32] = new_vals(&mut f2, Ty::I32);
        let [mask, idx_pow2, idx_rem, idx_15, za, zb] = new_vals(&mut f2, Ty::I64);
        f2.params = vec![(AbiReg::Gpr(0), Ty::I64, h), (AbiReg::Gpr(1), Ty::I64, len), (AbiReg::Gpr(2), Ty::I32, au32), (AbiReg::Gpr(3), Ty::I32, bu32)];
        f2.blocks[s0.index()].insts = vec![
            Inst::Param { dst: h, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: au32, ty: Ty::I32, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: bu32, ty: Ty::I32, reg: AbiReg::Gpr(3) },
        ];
        f2.blocks[s0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::UGe, lhs: len, imm: 16, then_bb: s1, else_bb: s_ok };
        f2.blocks[s1.index()].insts = vec![Inst::IntBinImm { dst: mask, ty: Ty::I64, op: IntBinOp::Sub, lhs: len, imm: 1 }, Inst::IntBin { dst: idx_pow2, ty: Ty::I64, op: IntBinOp::And, lhs: h, rhs: mask }];
        f2.blocks[s1.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: idx_pow2, rhs: len, then_bb: s2, else_bb: s_trap };
        f2.blocks[s2.index()].insts = vec![Inst::IntBin { dst: idx_rem, ty: Ty::I64, op: IntBinOp::URem, lhs: h, rhs: len }];
        f2.blocks[s2.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: idx_rem, rhs: len, then_bb: s3, else_bb: s_trap };
        f2.blocks[s3.index()].insts = vec![Inst::IntBinImm { dst: idx_15, ty: Ty::I64, op: IntBinOp::And, lhs: h, imm: 15 }];
        f2.blocks[s3.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: idx_15, rhs: len, then_bb: s4, else_bb: s_trap };
        f2.blocks[s4.index()].term = Terminator::BrICmp { ty: Ty::I32, op: ICmpOp::ULt, lhs: au32, rhs: bu32, then_bb: s5, else_bb: s_ok };
        f2.blocks[s5.index()].insts = vec![Inst::ZExt { dst: zb, dst_ty: Ty::I64, src_ty: Ty::I32, src: bu32 }];
        f2.blocks[s5.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULe, lhs: zb, rhs: len, then_bb: s6, else_bb: s_ok };
        f2.blocks[s6.index()].insts = vec![Inst::ZExt { dst: za, dst_ty: Ty::I64, src_ty: Ty::I32, src: au32 }];
        f2.blocks[s6.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: za, rhs: len, then_bb: s_ok, else_bb: s_trap };
        f2.blocks[s_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, h)]);
        f2.blocks[s_trap.index()].term = Terminator::Trap;
        assert!(run(&mut f2, 3));
        f2.verify().expect("valid SSA");
        assert!(!f2.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)), "all 4 symbolic/masked/URem/max_u/ZExt bounds checks must collapse cleanly: {:?}", f2.blocks);
        let mut f3 = SsaFn::new(2, "_w83_rotated_phi_guard".into());
        let [r_pre, r_body, r_ok, r_trap, r_exit] = new_blocks(&mut f3);
        let [rn, rc0, riv, rnext] = new_vals(&mut f3, Ty::I64);
        f3.params.push((AbiReg::Gpr(0), Ty::I64, rn));
        f3.blocks[r_pre.index()].insts = vec![Inst::Param { dst: rn, ty: Ty::I64, reg: AbiReg::Gpr(0) }, Inst::Const { dst: rc0, ty: Ty::I64, val: 0 }];
        f3.blocks[r_pre.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: rn, imm: 0, then_bb: r_body, else_bb: r_exit };
        f3.blocks[r_body.index()].phis = vec![crate::ir::Phi { dst: riv, ty: Ty::I64, args: vec![(r_pre, rc0), (r_ok, rnext)] }];
        f3.blocks[r_body.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: riv, rhs: rn, then_bb: r_ok, else_bb: r_trap };
        f3.blocks[r_ok.index()].insts = vec![Inst::IntBinImm { dst: rnext, ty: Ty::I64, op: IntBinOp::Add, lhs: riv, imm: 1 }];
        f3.blocks[r_ok.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: rnext, rhs: rn, then_bb: r_body, else_bb: r_exit };
        f3.blocks[r_trap.index()].term = Terminator::Trap;
        f3.blocks[r_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rn)]);
        assert!(run(&mut f3, 3));
        f3.verify().expect("valid SSA");
        assert!(!f3.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)), "rotated-loop multi-pred Phi guard must eliminate `iv <u n` bounds check: {:?}", f3.blocks);
    }

    #[test]
    fn wave84_swar_msb_spread_collapses_cbz_ctz_shift3_and_clz() {
        let mut f = SsaFn::new(0, "_w84_swar_spread".into());
        let [b0, b_nz, b_z] = new_blocks(&mut f);
        let [x, a, sh7, diff, m, rb, ctz] = new_vals(&mut f, Ty::I64);
        let ctz32 = f.new_val(Ty::I32);
        let [ctz64, lane, hi, sum, c0] = new_vals(&mut f, Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, x));
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: a, ty: Ty::I64, op: IntBinOp::And, lhs: x, imm: 0x8080_8080_8080_8080 },
            Inst::IntBinImm { dst: sh7, ty: Ty::I64, op: IntBinOp::LShr, lhs: a, imm: 7 },
            Inst::IntBin { dst: diff, ty: Ty::I64, op: IntBinOp::Sub, lhs: a, rhs: sh7 },
            Inst::IntBin { dst: m, ty: Ty::I64, op: IntBinOp::Or, lhs: a, rhs: diff },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: m, imm: 0, then_bb: b_z, else_bb: b_nz };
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
            !f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::LShr, imm: 7, .. } | Inst::IntBin { op: IntBinOp::Sub | IntBinOp::Or, .. })),
            "SWAR `a | (a - (a >> 7))` must vanish completely from b0: {:?}",
            f.blocks[b0.index()].insts
        );
        assert!(matches!(f.blocks[b0.index()].term, Terminator::BrICmpImm { lhs, .. } if lhs == a), "BrICmpImm must test `a` directly: {:?}", f.blocks[b0.index()].term);
    }

    #[test]
    fn wave87_discriminant_jump_threading_switch_option_result_and_phi_target() {
        let mut f = SsaFn::new(0, "_w87_switch_thread".into());
        let [entry, p0, p1, p2, m, arm0, arm1, arm2] = new_blocks(&mut f);
        let [sel, dyn_tag, c0, c2, tag_phi, r0, r1, r2] = new_vals(&mut f, Ty::I64);
        f.params.extend([(AbiReg::Gpr(0), Ty::I64, sel), (AbiReg::Gpr(1), Ty::I64, dyn_tag)]);
        f.blocks[entry.index()].insts = vec![Inst::Param { dst: sel, ty: Ty::I64, reg: AbiReg::Gpr(0) }, Inst::Param { dst: dyn_tag, ty: Ty::I64, reg: AbiReg::Gpr(1) }];
        f.blocks[entry.index()].term = Terminator::Switch { ty: Ty::I64, val: sel, default: p2, cases: vec![(0, p0), (1, p1)] };
        f.blocks[p0.index()].insts = vec![Inst::Const { dst: c0, ty: Ty::I64, val: 0 }];
        f.blocks[p0.index()].term = Terminator::Jump(m);
        f.blocks[p1.index()].insts = vec![Inst::Const { dst: c2, ty: Ty::I64, val: 2 }];
        f.blocks[p1.index()].term = Terminator::Jump(m);
        f.blocks[p2.index()].term = Terminator::Jump(m);
        f.blocks[m.index()].phis = vec![Phi { dst: tag_phi, ty: Ty::I64, args: vec![(p0, c0), (p1, c2), (p2, dyn_tag)] }];
        f.blocks[m.index()].term = Terminator::Switch { ty: Ty::I64, val: tag_phi, default: arm1, cases: vec![(0, arm0), (2, arm2)] };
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
        let mut f2 = SsaFn::new(1, "_w87_option_2phi_thread".into());
        let [e0, p_some, p_none, m2, b_some, b_none] = new_blocks(&mut f2);
        let [cond, x] = new_vals(&mut f2, Ty::I64);
        let [t1, t0] = new_vals(&mut f2, Ty::I8);
        let (z64, tag2, pay2, is_some) = (f2.new_val(Ty::I64), f2.new_val(Ty::I8), f2.new_val(Ty::I64), f2.new_val(Ty::I8));
        let [doubled, ret0] = new_vals(&mut f2, Ty::I64);
        f2.params.extend([(AbiReg::Gpr(0), Ty::I64, cond), (AbiReg::Gpr(1), Ty::I64, x)]);
        f2.blocks[e0.index()].insts = vec![Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(0) }, Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(1) }];
        f2.blocks[e0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: cond, imm: 0, then_bb: p_some, else_bb: p_none };
        f2.blocks[p_some.index()].insts = vec![Inst::Const { dst: t1, ty: Ty::I8, val: 1 }];
        f2.blocks[p_some.index()].term = Terminator::Jump(m2);
        f2.blocks[p_none.index()].insts = vec![Inst::Const { dst: t0, ty: Ty::I8, val: 0 }, Inst::Const { dst: z64, ty: Ty::I64, val: 0 }];
        f2.blocks[p_none.index()].term = Terminator::Jump(m2);
        f2.blocks[m2.index()].phis = vec![Phi { dst: tag2, ty: Ty::I8, args: vec![(p_some, t1), (p_none, t0)] }, Phi { dst: pay2, ty: Ty::I64, args: vec![(p_some, x), (p_none, z64)] }];
        f2.blocks[m2.index()].insts = vec![Inst::ICmpImm { dst: is_some, ty: Ty::I8, op: ICmpOp::Ne, lhs: tag2, imm: 0 }];
        f2.blocks[m2.index()].term = Terminator::BrIf { cond: is_some, then_bb: b_some, else_bb: b_none };
        f2.blocks[b_some.index()].insts = vec![Inst::IntBin { dst: doubled, ty: Ty::I64, op: IntBinOp::Add, lhs: pay2, rhs: pay2 }];
        f2.blocks[b_some.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, doubled)]);
        f2.blocks[b_none.index()].insts = vec![Inst::Const { dst: ret0, ty: Ty::I64, val: 0 }];
        f2.blocks[b_none.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret0)]);
        assert!(run(&mut f2, 2));
        f2.verify().expect("valid SSA after 2-Phi Option jump threading");
        let n_branches = f2.blocks.iter().filter(|b| matches!(b.term, Terminator::BrIf { .. } | Terminator::BrICmp { .. } | Terminator::BrICmpImm { .. })).count();
        assert_eq!(n_branches, 1, "redundant Option tag branch must completely vanish: {:?}", f2.blocks);
    }

    #[test]
    fn wave88_dom_branch_zext_switch_default_ctz_and_phi_max_u_bounds() {
        let mut f = SsaFn::new(0, "_w88_zext_switch_default".into());
        let [b0, a0, a0_ok, a1, a2, a3, a3_ok, btrap] = new_blocks(&mut f);
        let [x, tag8] = new_vals(&mut f, Ty::I8);
        let [tag64, r0, r1, r2, r3] = new_vals(&mut f, Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I8, x));
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I8, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: tag8, ty: Ty::I8, op: IntBinOp::And, lhs: x, imm: 3 },
            Inst::ZExt { dst: tag64, dst_ty: Ty::I64, src_ty: Ty::I8, src: tag8 },
        ];
        f.blocks[b0.index()].term = Terminator::Switch { ty: Ty::I64, val: tag64, default: a3, cases: vec![(0, a0), (1, a1), (2, a2)] };
        f.blocks[a0.index()].term = Terminator::BrICmpImm { ty: Ty::I8, op: ICmpOp::Eq, lhs: tag8, imm: 0, then_bb: a0_ok, else_bb: btrap };
        f.blocks[a0_ok.index()].insts = vec![Inst::Const { dst: r0, ty: Ty::I64, val: 10 }];
        f.blocks[a0_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);
        f.blocks[a1.index()].insts = vec![Inst::Const { dst: r1, ty: Ty::I64, val: 20 }];
        f.blocks[a1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r1)]);
        f.blocks[a2.index()].insts = vec![Inst::Const { dst: r2, ty: Ty::I64, val: 30 }];
        f.blocks[a2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r2)]);
        f.blocks[a3.index()].term = Terminator::BrICmpImm { ty: Ty::I8, op: ICmpOp::Eq, lhs: tag8, imm: 3, then_bb: a3_ok, else_bb: btrap };
        f.blocks[a3_ok.index()].insts = vec![Inst::Const { dst: r3, ty: Ty::I64, val: 40 }];
        f.blocks[a3_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r3)]);
        f.blocks[btrap.index()].term = Terminator::Trap;
        assert!(run(&mut f, 2));
        f.verify().expect("valid SSA");
        assert!(!f.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)), "both ZExt arm0 check and Switch default tag8==3 check must eliminate Trap: {:?}", f.blocks);
        let mut f2 = SsaFn::new(1, "_w88_ctz_phi_max_u".into());
        let [e0, e1, e2, em, eok, etrap] = new_blocks(&mut f2);
        let [cond, v, ctz, lane, c0, phi_l] = new_vals(&mut f2, Ty::I64);
        f2.params = vec![(AbiReg::Gpr(0), Ty::I64, cond), (AbiReg::Gpr(1), Ty::I64, v)];
        f2.blocks[e0.index()].insts = vec![Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(0) }, Inst::Param { dst: v, ty: Ty::I64, reg: AbiReg::Gpr(1) }];
        f2.blocks[e0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: cond, imm: 0, then_bb: e1, else_bb: e2 };
        f2.blocks[e1.index()].insts = vec![Inst::IntUn { dst: ctz, ty: Ty::I64, op: IntUnOp::Clz, src: v }, Inst::IntBinImm { dst: lane, ty: Ty::I64, op: IntBinOp::LShr, lhs: ctz, imm: 3 }];
        f2.blocks[e1.index()].term = Terminator::Jump(em);
        f2.blocks[e2.index()].insts = vec![Inst::Const { dst: c0, ty: Ty::I64, val: 0 }];
        f2.blocks[e2.index()].term = Terminator::Jump(em);
        f2.blocks[em.index()].phis = vec![Phi { dst: phi_l, ty: Ty::I64, args: vec![(e1, lane), (e2, c0)] }];
        f2.blocks[em.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::ULt, lhs: phi_l, imm: 9, then_bb: eok, else_bb: etrap };
        f2.blocks[eok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, phi_l)]);
        f2.blocks[etrap.index()].term = Terminator::Trap;
        assert!(run(&mut f2, 2));
        f2.verify().expect("valid SSA");
        assert!(!f2.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)), "Ctz>>3 + acyclic Phi max_u <= 8 must eliminate `phi <u 9` Trap: {:?}", f2.blocks);
    }

    #[test]
    fn wave89_gvn_canonicalizes_swapped_ordered_icmp() {
        let mut f = SsaFn::new(0, "_w89_swapped_icmp".into());
        let b0 = f.new_block();
        let [a, b] = new_vals(&mut f, Ty::I64);
        let [c1, c2, xr] = new_vals(&mut f, Ty::I8);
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
        assert!(run(&mut f, 2));
        f.verify().expect("valid SSA");
        let n_icmps_after = f.blocks[b0.index()].insts.iter().filter(|i| matches!(i, Inst::ICmp { .. })).count();
        assert_eq!(n_icmps_after, 0, "c1 ^ c1 must fold to 0 and DCE ICmp: {:?}", f.blocks[b0.index()].insts);
    }

    #[test]
    fn wave90_thread_const_phi_packed_tag_and_niche_option_none() {
        for has_arm_store in [false, true] {
            let mut f = SsaFn::new(0, format!("_w90_packed_tag_store_{has_arm_store}"));
            let [b0, p_none, p_some, bm, b_none, b_some] = new_blocks(&mut f);
            let (cond, out_p) = (f.new_val(Ty::I64), f.new_val(Ty::Ptr));
            let [c_none, c_some, phi_pk, tag, r0, r1] = new_vals(&mut f, Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::I64, cond), (AbiReg::Gpr(1), Ty::Ptr, out_p)];
            f.blocks[b0.index()].insts = vec![Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(0) }, Inst::Param { dst: out_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) }];
            f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: cond, imm: 0, then_bb: p_none, else_bb: p_some };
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
            f.blocks[bm.index()].insts = vec![Inst::IntBinImm { dst: tag, ty: Ty::I64, op: IntBinOp::LShr, lhs: phi_pk, imm: 32 }];
            f.blocks[bm.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: tag, imm: 0, then_bb: b_none, else_bb: b_some };
            f.blocks[b_none.index()].insts = vec![Inst::Const { dst: r0, ty: Ty::I64, val: 100 }];
            f.blocks[b_none.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);
            f.blocks[b_some.index()].insts = vec![Inst::Const { dst: r1, ty: Ty::I64, val: 200 }];
            f.blocks[b_some.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r1)]);
            assert!(run(&mut f, 2));
            f.verify().expect("valid SSA");
            assert!(!f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::LShr, .. }))), "has_arm_store={has_arm_store}: packed tag LShr merge must collapse completely: {:?}", f.blocks);
            assert!(!f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::Select { .. }))), "has_arm_store={has_arm_store}: Select(c, 0, 1) must fold straight into BrICmpImm: {:?}", f.blocks);
        }
        {
            let mut f = SsaFn::new(1, "_w90_niche_option_thread".into());
            let [b0, p_none, p_some, bm, b_none, b_some] = new_blocks(&mut f);
            let cond = f.new_val(Ty::I64);
            let [ptr_in, c_null, phi_ptr] = new_vals(&mut f, Ty::Ptr);
            let [r0, ld] = new_vals(&mut f, Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::I64, cond), (AbiReg::Gpr(1), Ty::Ptr, ptr_in)];
            f.blocks[b0.index()].insts = vec![Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(0) }, Inst::Param { dst: ptr_in, ty: Ty::Ptr, reg: AbiReg::Gpr(1) }];
            f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: cond, imm: 0, then_bb: p_none, else_bb: p_some };
            f.blocks[p_none.index()].insts = vec![Inst::Const { dst: c_null, ty: Ty::Ptr, val: 0 }];
            f.blocks[p_none.index()].term = Terminator::Jump(bm);
            f.blocks[p_some.index()].term = Terminator::Jump(bm);
            f.blocks[bm.index()].phis = vec![Phi { dst: phi_ptr, ty: Ty::Ptr, args: vec![(p_none, c_null), (p_some, ptr_in)] }];
            f.blocks[bm.index()].term = Terminator::BrICmpImm { ty: Ty::Ptr, op: ICmpOp::Eq, lhs: phi_ptr, imm: 0, then_bb: b_none, else_bb: b_some };
            f.blocks[b_none.index()].insts = vec![Inst::Const { dst: r0, ty: Ty::I64, val: 0 }];
            f.blocks[b_none.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);
            f.blocks[b_some.index()].insts = vec![Inst::Load { dst: ld, ty: Ty::I64, ptr: phi_ptr, off: 0 }];
            f.blocks[b_some.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ld)]);
            assert!(run(&mut f, 2));
            f.verify().expect("valid SSA");
            assert!(f.blocks.iter().all(|b| b.phis.is_empty()), "niche Option None edge must thread straight to Ret(0), eliminating phi_ptr: {:?}", f.blocks);
        }
    }

    #[test]
    fn wave91_minmax_clamp_icmp_and_bitwise_impossible_bound_folding() {
        let mut f = SsaFn::new(0, "_w91_minmax_clamp_bit".into());
        let [b0, b_trap, b_ok] = new_blocks(&mut f);
        let [x, c4, c8, c16] = new_vals(&mut f, Ty::I64);
        let (cmp_max, cap, cmp_m1, m1) = (f.new_val(Ty::I8), f.new_val(Ty::I64), f.new_val(Ty::I8), f.new_val(Ty::I64));
        let (cmp_m2, m2, z_le, masked) = (f.new_val(Ty::I8), f.new_val(Ty::I64), f.new_val(Ty::I8), f.new_val(Ty::I64));
        let imp_eq = f.new_val(Ty::I8);
        let [z64, e64, r1, r2] = new_vals(&mut f, Ty::I64);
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
        f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: cap, imm: 0, then_bb: b_trap, else_bb: b_ok };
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
        assert!(!f.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)), "max_u(x, 4) == 0 must fold to false and eliminate Trap: {:?}", f.blocks);
        let n_selects: usize = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::Select { .. })).count();
        assert_eq!(n_selects, 1, "cap and redundant min_u(min_u(x,8),16) must fold, leaving only min_u(x,8): {:?}", f.blocks);
        let mut f2 = SsaFn::new(1, "_w91_minmax_absorb".into());
        let e0 = f2.new_block();
        let [a, b] = new_vals(&mut f2, Ty::I64);
        let (c_gt, mx, c_lt, mn) = (f2.new_val(Ty::I8), f2.new_val(Ty::I64), f2.new_val(Ty::I8), f2.new_val(Ty::I64));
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
        assert_eq!(f2.blocks[e0.index()].term, Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, a)]), "min_u(max_u(a, b), a) must fold directly to a!");
    }

    #[test]
    fn wave92_fold_const_switches_bitmask_lut_affine_and_shared_merge_live_jit() {
        let make_ret_switch = |name: &str, ty: Ty, r_ty: Ty, cases: &[(u64, u64)], def_c: u64| -> SsaFn {
            let mut f = SsaFn::new(0, name.into());
            let [b0, b_def] = new_blocks(&mut f);
            let (x, cd) = (f.new_val(ty), f.new_val(r_ty));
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
        let mut f_bm = make_ret_switch("_w92_sw_bitmask", Ty::I64, Ty::I8, &[(1, 1), (3, 1), (7, 1), (12, 1), (60, 1)], 0);
        assert!(run(&mut f_bm, 2));
        f_bm.verify().expect("valid SSA (bitmask)");
        assert!(!f_bm.blocks.iter().any(|b| matches!(b.term, Terminator::Switch { .. })), "bitmask Switch must fold");
        let mut f_lut4 = SsaFn::new(1, "_w92_sw_lut4_merge".into());
        let [b_entry, b_sw, b_merge, b_def, b_c0, b_c1, b_c3, b_c5] = new_blocks(&mut f_lut4);
        let (x32, flag) = (f_lut4.new_val(Ty::I32), f_lut4.new_val(Ty::I64));
        let [c_def, c0, c1, c3, c5, phi_res] = new_vals(&mut f_lut4, Ty::I32);
        f_lut4.params = vec![(AbiReg::Gpr(0), Ty::I32, x32), (AbiReg::Gpr(1), Ty::I64, flag)];
        f_lut4.blocks[b_entry.index()].insts = vec![Inst::Param { dst: x32, ty: Ty::I32, reg: AbiReg::Gpr(0) }, Inst::Param { dst: flag, ty: Ty::I64, reg: AbiReg::Gpr(1) }];
        f_lut4.blocks[b_entry.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: flag, imm: 0, then_bb: b_c1, else_bb: b_sw };
        f_lut4.blocks[b_sw.index()].term = Terminator::Switch { val: x32, ty: Ty::I32, default: b_def, cases: vec![(0, b_c0), (1, b_c1), (3, b_c3), (5, b_c5)] };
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
        let mut f_lut8 = make_ret_switch("_w92_sw_lut8", Ty::I8, Ty::I32, &[(2, 10), (3, 200), (5, 42)], 255);
        assert!(run(&mut f_lut8, 2));
        f_lut8.verify().expect("valid SSA (lut8)");
        assert!(!f_lut8.blocks.iter().any(|b| matches!(b.term, Terminator::Switch { .. })), "8-bit LUT Switch must fold");
        let mut f_aff = make_ret_switch("_w92_sw_affine", Ty::I64, Ty::I64, &[(10, 100), (11, 104), (12, 108), (13, 112), (14, 116)], 999);
        assert!(run(&mut f_aff, 2));
        f_aff.verify().expect("valid SSA (affine)");
        assert!(!f_aff.blocks.iter().any(|b| matches!(b.term, Terminator::Switch { .. })), "affine Switch must fold");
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
                assert!(!nf.words.iter().any(|&w| (w & 0xFFFF_FC1F) == 0xD61F_0000), "{name}: folded const Switch must emit ZERO ARM64 `br` jump-table branches!");
            }
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 4, blocks: 8 }).unwrap();
            let fns = vec![("_w92_sw_bitmask", nf_bm), ("_w92_sw_lut4_merge", nf_lut4), ("_w92_sw_lut8", nf_lut8), ("_w92_sw_affine", nf_aff)];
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
                let want = match x { 0 => 5, 1 => 9, 3 => 14, 5 => 2, _ => 7 };
                let got = (jit.call_i64(sym_hash("_w92_sw_lut4_merge"), x as i64, 0).unwrap() as u32) as i64;
                assert_eq!(got, want, "lut4 mismatch for x={x}, flag=0");
                let got_shared = (jit.call_i64(sym_hash("_w92_sw_lut4_merge"), x as i64, 1).unwrap() as u32) as i64;
                assert_eq!(got_shared, 9, "lut4 shared external arm mismatch for x={x}, flag=1");
            }
            for x in [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 255] {
                let want = match x { 2 => 10, 3 => 200, 5 => 42, _ => 255 };
                let got = (jit.call_i64(sym_hash("_w92_sw_lut8"), x as i64, 0).unwrap() as u32) as i64;
                assert_eq!(got, want, "lut8 mismatch for x={x}");
            }
            for x in [0u64, 9, 10, 11, 12, 13, 14, 15, 100, u64::MAX] {
                let want = match x { 10..=14 => 100 + 4 * (x - 10) as i64, _ => 999 };
                let got = jit.call_i64(sym_hash("_w92_sw_affine"), x as i64, 0).unwrap();
                assert_eq!(got, want, "affine mismatch for x={x}");
            }
        }
    }

    #[test]
    fn wave92_nonzero_deref_and_slice_len_eliminates_null_and_empty_checks() {
        let mut f = SsaFn::new(0, "_w92_nonzero_elim".into());
        let [b0, b_check, b_body, b_ok, b_trap] = new_blocks(&mut f);
        let [p, dst] = new_vals(&mut f, Ty::Ptr);
        let [len, x, ld] = new_vals(&mut f, Ty::I64);
        let (dst_nz, nz_or, nz_chk) = (f.new_val(Ty::I8), f.new_val(Ty::I64), f.new_val(Ty::I8));
        let [z1, z2, s1, s2] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::Ptr, dst), (AbiReg::Gpr(2), Ty::I64, len), (AbiReg::Gpr(3), Ty::I64, x)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: dst, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Load { dst: ld, ty: Ty::I64, ptr: p, off: 8 },
            Inst::MemCpy { dst, src: p, len: 16 },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::Ptr, op: ICmpOp::Eq, lhs: p, imm: 0, then_bb: b_trap, else_bb: b_check };
        f.blocks[b_check.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::UGe, lhs: len, imm: 1, then_bb: b_body, else_bb: b_trap };
        f.blocks[b_body.index()].insts = vec![
            Inst::ICmpImm { dst: dst_nz, ty: Ty::Ptr, op: ICmpOp::Ne, lhs: dst, imm: 0 },
            Inst::IntBinImm { dst: nz_or, ty: Ty::I64, op: IntBinOp::Or, lhs: x, imm: 1 },
            Inst::ICmpImm { dst: nz_chk, ty: Ty::I64, op: ICmpOp::ULe, lhs: nz_or, imm: 0 },
        ];
        f.blocks[b_body.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: len, imm: 0, then_bb: b_trap, else_bb: b_ok };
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
        let n_br_icmp: usize = f.blocks.iter().filter(|b| matches!(b.term, Terminator::BrICmpImm {.. })).count();
        assert_eq!(n_br_icmp, 1, "only the initial `len >=u 1` check may remain: {:?}", f.blocks);
        assert!(!f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::ICmpImm { .. }))), "both `dst != 0` and `(x | 1) <=u 0` must fold to constants: {:?}", f.blocks);
        let mut f_neg = SsaFn::new(1, "_w92_pre_deref_null_keep".into());
        let [n0, n_null, n_deref] = new_blocks(&mut f_neg);
        let np = f_neg.new_val(Ty::Ptr);
        let [c0, nld] = new_vals(&mut f_neg, Ty::I64);
        f_neg.params = vec![(AbiReg::Gpr(0), Ty::Ptr, np)];
        f_neg.blocks[n0.index()].insts = vec![Inst::Param { dst: np, ty: Ty::Ptr, reg: AbiReg::Gpr(0) }];
        f_neg.blocks[n0.index()].term = Terminator::BrICmpImm { ty: Ty::Ptr, op: ICmpOp::Eq, lhs: np, imm: 0, then_bb: n_null, else_bb: n_deref };
        f_neg.blocks[n_null.index()].insts = vec![Inst::Const { dst: c0, ty: Ty::I64, val: 0 }];
        f_neg.blocks[n_null.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c0)]);
        f_neg.blocks[n_deref.index()].insts = vec![Inst::Load { dst: nld, ty: Ty::I64, ptr: np, off: 0 }];
        f_neg.blocks[n_deref.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, nld)]);
        run(&mut f_neg, 2);
        f_neg.verify().expect("valid SSA");
        assert!(f_neg.blocks.iter().any(|b| matches!(b.term, Terminator::BrICmpImm { .. })), "pre-deref null check `if p == 0 {{ 0 }} else {{ *p }}` MUST NEVER be folded away!");
    }

    #[test]
    fn wave93_slice_iter_stride40_madd_and_select_niche_loop_collapse_live_jit() {
        let mut f = SsaFn::new(0, "_w93_iter_stride40".into());
        let [b_entry, b_hdr, b_body, b_exit] = new_blocks(&mut f);
        let base = f.new_val(Ty::Ptr);
        let [len, c40, c0] = new_vals(&mut f, Ty::I64);
        let [end, cur] = new_vals(&mut f, Ty::Ptr);
        let (acc, has_more, has64, next_p) = (f.new_val(Ty::I64), f.new_val(Ty::I8), f.new_val(Ty::I64), f.new_val(Ty::Ptr));
        let (mask, opt_ptr, byte) = (f.new_val(Ty::I64), f.new_val(Ty::Ptr), f.new_val(Ty::I8));
        let [byte64, acc_next] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, base), (AbiReg::Gpr(1), Ty::I64, len)];
        f.blocks[b_entry.index()].insts = vec![
            Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c40, ty: Ty::I64, val: 40 },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::MAdd { dst: end, ty: Ty::Ptr, lhs: len, rhs: c40, acc: base, is_sub: false },
        ];
        f.blocks[b_entry.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_hdr.index()].phis = vec![Phi { dst: cur, ty: Ty::Ptr, args: vec![(b_entry, base), (b_body, next_p)] }, Phi { dst: acc, ty: Ty::I64, args: vec![(b_entry, c0), (b_body, acc_next)] }];
        f.blocks[b_hdr.index()].insts = vec![
            Inst::ICmp { dst: has_more, ty: Ty::Ptr, op: ICmpOp::Ne, lhs: cur, rhs: end },
            Inst::ZExt { dst: has64, dst_ty: Ty::I64, src_ty: Ty::I8, src: has_more },
            Inst::MAdd { dst: next_p, ty: Ty::Ptr, lhs: has64, rhs: c40, acc: cur, is_sub: false },
            Inst::IntUn { dst: mask, ty: Ty::I64, op: IntUnOp::Neg, src: has64 },
            Inst::IntBin { dst: opt_ptr, ty: Ty::Ptr, op: IntBinOp::And, lhs: cur, rhs: mask },
        ];
        f.blocks[b_hdr.index()].term = Terminator::BrICmpImm { ty: Ty::Ptr, op: ICmpOp::Eq, lhs: opt_ptr, imm: 0, then_bb: b_exit, else_bb: b_body };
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
        crate::sccp::simplify_cfg(&mut f);
        f.verify().expect("valid SSA");
        let loop_blks: Vec<_> = f
            .blocks
            .iter()
            .enumerate()
            .filter(|&(bi, b)| { let mut self_loop = false; b.term.for_each_succ(|s| { if s.index() == bi { self_loop = true; } }); self_loop })
            .collect();
        assert!(!loop_blks.is_empty(), "stride-40 Iter::next loop must rotate into a single-block bottom-tested loop: {}", crate::dump::text(&f));
        for &(_, blk) in &loop_blks {
            assert!(!blk.insts.iter().any(|i| matches!(i, Inst::MAdd { .. } | Inst::IntUn { op: IntUnOp::Neg, .. })), "rotated stride-40 loop MUST have ZERO MAdd and ZERO Neg: {:?}", blk.insts);
            assert!(matches!(blk.term, Terminator::BrICmp { op: ICmpOp::Ne, .. } | Terminator::BrICmpImm { op: ICmpOp::Ne, imm: 0, .. }), "rotated stride-40 loop latch MUST fold to direct `BrICmp(Ne, cur_next, end)`, or count down: {:?}", blk.term);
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
        let mut f = SsaFn::new(0, "_w93_is_barrier_repro".into());
        let [b_entry, b_sw, b_false, b_true, b_ret] = new_blocks(&mut f);
        let [tag, c0, c1, phi_res] = new_vals(&mut f, Ty::I8);
        f.params = vec![(AbiReg::Gpr(0), Ty::I8, tag)];
        f.blocks[b_entry.index()].insts = vec![Inst::Param { dst: tag, ty: Ty::I8, reg: AbiReg::Gpr(0) }];
        f.blocks[b_entry.index()].term = Terminator::BrICmpImm { ty: Ty::I8, op: ICmpOp::Eq, lhs: tag, imm: 0, then_bb: b_false, else_bb: b_sw };
        f.blocks[b_sw.index()].term = Terminator::Switch { val: tag, ty: Ty::I8, default: b_true, cases: vec![(0x20, b_true), (0x33, b_true), (0x37, b_true), (0x38, b_true)] };
        f.blocks[b_false.index()].insts = vec![Inst::Const { dst: c0, ty: Ty::I8, val: 0 }];
        f.blocks[b_false.index()].term = Terminator::Jump(b_ret);
        f.blocks[b_true.index()].insts = vec![Inst::Const { dst: c1, ty: Ty::I8, val: 1 }];
        f.blocks[b_true.index()].term = Terminator::Jump(b_ret);
        f.blocks[b_ret.index()].phis = vec![Phi { dst: phi_res, ty: Ty::I8, args: vec![(b_false, c0), (b_true, c1)] }];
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
                assert_eq!(jit.call_i64(sym_hash("_w93_is_barrier_repro"), t, 0).unwrap() & 0xFF, 1, "MergeAllInv const def lost for tag={t:#x}!");
            }
        }
    }

    #[test]
    fn wave94_slice_iter_stride40_with_i64_ptr_bitcasts_collapses_live_jit() {
        let mut f = SsaFn::new(0, "_w94_slice_iter_stride40".into());
        let [b_entry, b_hdr, b_body, b_exit] = new_blocks(&mut f);
        let [base, end] = new_vals(&mut f, Ty::Ptr);
        let (c0, cur, acc, has) = (f.new_val(Ty::I64), f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::I8));
        let [has64, cur_i64, c40] = new_vals(&mut f, Ty::I64);
        let next_p = f.new_val(Ty::Ptr);
        let [neg, opt_i64] = new_vals(&mut f, Ty::I64);
        let opt_p = f.new_val(Ty::Ptr);
        let [elem, acc_next] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, base), (AbiReg::Gpr(1), Ty::Ptr, end)];
        f.blocks[b_entry.index()].insts = vec![
            Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: end, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
        ];
        f.blocks[b_entry.index()].term = Terminator::BrICmpImm { ty: Ty::Ptr, op: ICmpOp::Ne, lhs: base, imm: 0, then_bb: b_hdr, else_bb: b_exit };
        f.blocks[b_hdr.index()].phis = vec![Phi { dst: cur, ty: Ty::Ptr, args: vec![(b_entry, base), (b_body, next_p)] }, Phi { dst: acc, ty: Ty::I64, args: vec![(b_entry, c0), (b_body, acc_next)] }];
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
        f.blocks[b_hdr.index()].term = Terminator::BrICmpImm { ty: Ty::Ptr, op: ICmpOp::Ne, lhs: opt_p, imm: 0, then_bb: b_body, else_bb: b_exit };
        f.blocks[b_body.index()].insts = vec![Inst::Load { dst: elem, ty: Ty::I64, ptr: opt_p, off: 0 }, Inst::IntBin { dst: acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: elem }];
        f.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
        let res_phi = f.new_val(Ty::I64);
        f.blocks[b_exit.index()].phis = vec![Phi { dst: res_phi, ty: Ty::I64, args: vec![(b_entry, c0), (b_hdr, acc)] }];
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res_phi)]);
        f.verify().expect("initial SSA valid");
        run(&mut f, 3);
        let mut lcfg = crate::OptConfig::for_mode(3);
        lcfg.vectorize = false;
        crate::loop_opt::run(&mut f, &lcfg);
        run(&mut f, 3);
        f.verify().expect("post-opt SSA valid");
        for b in &f.blocks {
            for inst in &b.insts {
                assert!(!matches!(inst, Inst::MAdd { .. } | Inst::IntUn { op: IntUnOp::Neg, .. } | Inst::IntBin { op: IntBinOp::And, .. }), "stride-40 Bitcast(I64<->Ptr) loop must eliminate MAdd/Neg/And, found {:?} in {:?}", inst, f.blocks);
            }
        }
        assert!(f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::IntBinImm { ty: Ty::Ptr, op: IntBinOp::Add, imm: 40, .. }))), "collapsed loop must step pointer with `IntBinImm(Ptr, Add, 40)`: {:?}", f.blocks);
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
            let items: [[u64; 5]; 7] = [[10, 1, 2, 3, 4], [20, 5, 6, 7, 8], [30, 9, 10, 11, 12], [40, 13, 14, 15, 16], [50, 17, 18, 19, 20], [60, 21, 22, 23, 24], [70, 25, 26, 27, 28]];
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
        let mut f = SsaFn::new(0, "_w95_span_decode_tag_eq2".into());
        let [b0, b_c1, b_c2, b_c3, b_a0, b_a1, b_a2, b_a3, b_trap, b_merge] = new_blocks(&mut f);
        let [x, t] = new_vals(&mut f, Ty::I32);
        let [k0, k1, k2, k3, tag_phi, eq2, c1_8, sel] = new_vals(&mut f, Ty::I8);
        let res64 = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I32, x)];
        f.blocks[b0.index()].insts = vec![Inst::Param { dst: x, ty: Ty::I32, reg: AbiReg::Gpr(0) }, Inst::IntBinImm { dst: t, ty: Ty::I32, op: IntBinOp::And, lhs: x, imm: 3 }];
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
        f.blocks[b_merge.index()].phis = vec![Phi { dst: tag_phi, ty: Ty::I8, args: vec![(b_a0, k0), (b_a1, k1), (b_a2, k2), (b_a3, k3)] }];
        f.blocks[b_merge.index()].insts = vec![
            Inst::ICmpImm { dst: eq2, ty: Ty::I8, op: ICmpOp::Eq, lhs: tag_phi, imm: 2 },
            Inst::Const { dst: c1_8, ty: Ty::I8, val: 1 },
            Inst::Select { dst: sel, ty: Ty::I8, cond: eq2, tval: c1_8, fval: eq2 },
            Inst::ZExt { dst: res64, dst_ty: Ty::I64, src_ty: Ty::I8, src: sel },
        ];
        f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res64)]);
        assert!(run(&mut f, 3));
        f.verify().expect("valid SSA after SpanData::decode identity switch + bool Select collapse");
        assert!(!f.blocks.iter().any(|b| matches!(b.term, Terminator::Switch {.. })), "4-arm identity switch must collapse completely: {:?}", f.blocks);
        assert!(!f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::Select { .. }))), "Select(I8, eq2, 1, eq2) must collapse to eq2: {:?}", f.blocks);
        let live_blks = f.blocks.iter().filter(|b| !matches!(b.term, Terminator::Unreachable)).count();
        assert_eq!(live_blks, 1, "entire 10-block enum-tag chain must collapse to 1 single block: {:?}", f.blocks);
        let mut f2 = SsaFn::new(1, "_w95_double_neg_select_i64".into());
        let b2 = f2.new_block();
        let (x2, is_z) = (f2.new_val(Ty::I64), f2.new_val(Ty::I8));
        let [z0, z1, out2] = new_vals(&mut f2, Ty::I64);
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
        assert!(!f2.blocks[b2.index()].insts.iter().any(|i| matches!(i, Inst::Select { .. })), "Select(I64, x == 0, 0, 1) must fold to ZExt(x != 0): {:?}", f2.blocks[b2.index()].insts);
        {
            let mut f3 = SsaFn::new(2, "_w95_all_arms_same_default".into());
            let [b0, b1, b_def, b_pad] = new_blocks(&mut f3);
            let (x, k7) = (f3.new_val(Ty::I32), f3.new_val(Ty::I64));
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
                assert_eq!(jit.call_i64(sym_hash("_w95_span_decode_tag_eq2"), x_in, 0).unwrap(), i64::from((x_in & 3) == 2), "SpanData tag mismatch for x={x_in}");
            }
            assert_eq!(jit.call_i64(sym_hash("_w95_double_neg_select_i64"), 0, 0).unwrap(), 0);
            for nz in [1i64, 7, -1, i64::MIN] { assert_eq!(jit.call_i64(sym_hash("_w95_double_neg_select_i64"), nz, 0).unwrap(), 1); }
        }
    }

    #[test]
    fn wave96_gvn_add1_of_proves_subrange_ule_and_rejects_ule_guard() {
        let build = |guard_op: ICmpOp| -> SsaFn {
            let mut f = SsaFn::new(0, "_w96_add1_ule".into());
            let [b0, b_in, b_ok, b_trap, b_out] = new_blocks(&mut f);
            let [x, len, x1, c0] = new_vals(&mut f, Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, len)];
            f.blocks[b0.index()].insts = vec![Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) }, Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) }, Inst::Const { dst: c0, ty: Ty::I64, val: 0 }];
            f.blocks[b0.index()].term = Terminator::BrICmp { ty: Ty::I64, op: guard_op, lhs: x, rhs: len, then_bb: b_in, else_bb: b_out };
            f.blocks[b_in.index()].insts = vec![Inst::IntBinImm { dst: x1, ty: Ty::I64, op: IntBinOp::Add, lhs: x, imm: 1 }];
            f.blocks[b_in.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::UGt, lhs: x1, rhs: len, then_bb: b_trap, else_bb: b_ok };
            f.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, x1)]);
            f.blocks[b_trap.index()].term = Terminator::Trap;
            f.blocks[b_out.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c0)]);
            f
        };
        let mut f_pos = build(ICmpOp::ULt);
        run(&mut f_pos, 2);
        f_pos.verify().expect("valid SSA");
        assert!(!f_pos.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)), "x <u len must eliminate (x + 1) >u len trap!" );
        let mut f_neg = build(ICmpOp::ULe);
        run(&mut f_neg, 2);
        f_neg.verify().expect("valid SSA");
        assert!(f_neg.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)), "x <=u len must NOT eliminate (x + 1) >u len trap!" );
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
            f.blocks[entry.index()].insts = vec![Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) }, Inst::Const { dst: three, ty: Ty::I64, val: 3 }];
            f.blocks[entry.index()].term = Terminator::Jump(header);
            let back = if next == Next::OwnResult { less } else { loaded };
            let h = &mut f.blocks[header.index()];
            h.phis = vec![Phi { dst: n, ty: Ty::I64, args: vec![(entry, three), (body, back)] }];
            match next {
                Next::OwnResult => { h.insts = vec![Inst::IntBinImm { dst: less, ty: Ty::I64, op: IntBinOp::Sub, lhs: n, imm: 1 }]; }
                Next::OtherPhi => { h.phis.push(Phi { dst: other, ty: Ty::I64, args: vec![(entry, three), (body, n)] }); }
                Next::BodyValue => {}
            }
            h.term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: n, imm: 0, then_bb: body, else_bb: exit };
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
    fn two_shifts_that_fill_each_other_are_a_rotation() {
        use IntBinOp::{Add, LShr, Or, Shl, Sub, Xor};
        let run = |ty: Ty, op, (a, j): (IntBinOp, u64), (b, k): (IntBinOp, u64), same: bool| {
            let mut f = SsaFn::new(0, "rotation".into());
            let entry = f.new_block();
            let [x, y, s, t, r] = std::array::from_fn(|_| f.new_val(ty));
            f.params = vec![(AbiReg::Gpr(0), ty, x), (AbiReg::Gpr(1), ty, y)];
            f.blocks[entry.index()].insts = vec![
                Inst::Param { dst: x, ty, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: y, ty, reg: AbiReg::Gpr(1) },
                Inst::IntBinImm { dst: s, ty, op: a, lhs: x, imm: j },
                Inst::IntBinImm { dst: t, ty, op: b, lhs: if same { x } else { y }, imm: k },
                Inst::IntBin { dst: r, ty, op, lhs: s, rhs: t },
            ];
            f.blocks[entry.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), ty, r)]);
            let before = f.clone();
            super::run(&mut f, 3);
            f.verify().expect("valid SSA");
            let world = crate::runcheck::World::default();
            assert_eq!(crate::runcheck::differs(&world, &before, &f, 0..40, &mut Default::default()), None);
            f.blocks[0].insts.iter().find_map(|i| match *i { Inst::IntBinImm { op: IntBinOp::Ror, imm, .. } => Some(imm), _ => None })
        };
        assert_eq!(run(Ty::I32, Or, (Shl, 7), (LShr, 25), true), Some(25));
        assert_eq!(run(Ty::I32, Xor, (LShr, 25), (Shl, 7), true), Some(25));
        assert_eq!(run(Ty::I64, Add, (Shl, 1), (LShr, 63), true), Some(63));
        assert_eq!(run(Ty::I64, Or, (Shl, 7), (LShr, 25), true), None);
        assert_eq!(run(Ty::I32, Or, (Shl, 7), (LShr, 25), false), None);
        assert_eq!(run(Ty::I32, Sub, (Shl, 7), (LShr, 25), true), None);
        assert_eq!(run(Ty::I32, Or, (LShr, 16), (LShr, 16), true), None);
        assert_eq!(run(Ty::I16, Or, (Shl, 8), (LShr, 8), true), None);
    }

    #[test]
    fn a_wide_value_xor_itself_is_a_wide_zero() {
        let mut f = SsaFn::new(0, "wide_zero".into());
        let entry = f.new_block();
        let p = f.new_val(Ty::Ptr);
        let [x, z] = new_vals(&mut f, Ty::I128);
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

    #[test]
    fn post_dom_gvn_ranges_eliminates_cse_exposed_bounds_check() {
        let mut f = SsaFn::new(0, "post_gvn_bce".into());
        let [b0, b1, b2, b3, b4] = new_blocks(&mut f);
        let [a, b_arg, idx, lim1, lim2, c0, c1] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b_arg), (AbiReg::Gpr(2), Ty::I64, idx)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: b_arg, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::IntBin { dst: lim1, ty: Ty::I64, op: IntBinOp::Add, lhs: a, rhs: b_arg },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: idx, rhs: lim1, then_bb: b1, else_bb: b4 };
        f.blocks[b1.index()].insts = vec![Inst::IntBin { dst: lim2, ty: Ty::I64, op: IntBinOp::Add, lhs: a, rhs: b_arg }];
        f.blocks[b1.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: idx, rhs: lim2, then_bb: b2, else_bb: b3 };
        f.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c1)]);
        f.blocks[b3.index()].term = Terminator::Trap;
        f.blocks[b4.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c0)]);
        f.verify().unwrap();
        run(&mut f, 2);
        f.verify().unwrap();
        let traps = f.blocks.iter().filter(|b| matches!(b.term, Terminator::Trap)).count();
        assert_eq!(traps, 0, "CSE-exposed redundant bounds check must be eliminated in gvn::run: {}", crate::dump::text(&f));
    }

    #[test]
    fn wave98_dom_gvn_param_readonly_load_cse_and_negative_cell() {
        let mut f = SsaFn::new(0, "w98_dom_gvn_ro".into());
        let [b0, b1, b2] = new_blocks(&mut f);
        let p_ro = f.new_val(Ty::Ptr);
        let [cond, v1] = new_vals(&mut f, Ty::I64);
        let p_off = f.new_val(Ty::Ptr);
        let [v2, sum] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_ro), (AbiReg::Gpr(1), Ty::I64, cond)];
        f.param_readonly.insert(p_ro);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_ro, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: v1, ty: Ty::I64, ptr: p_ro, off: 8 },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: cond, imm: 0, then_bb: b1, else_bb: b2 };
        f.blocks[b1.index()].insts = vec![Inst::Call(Box::new(crate::ir::CallInfo {
            target: CallTarget::Ext(0),
            args: vec![],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        }))];
        f.blocks[b1.index()].term = Terminator::Jump(b2);
        f.blocks[b2.index()].insts = vec![
            Inst::IntBinImm { dst: p_off, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p_ro, imm: 8 },
            Inst::Load { dst: v2, ty: Ty::I64, ptr: p_off, off: 0 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: v1, rhs: v2 },
        ];
        f.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        f.verify().unwrap();
        run(&mut f, 2);
        f.verify().unwrap();
        let total_loads: usize = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::Load { .. })).count();
        assert_eq!(total_loads, 1, "dom_gvn must CSE dominating PARAM_READONLY Load across branch + Call: {}", crate::dump::text(&f));
        let mut f_cell = SsaFn::new(0, "w98_dom_gvn_cell".into());
        let cb0 = f_cell.new_block();
        let cp = f_cell.new_val(Ty::Ptr);
        let [ca, cb, cs] = new_vals(&mut f_cell, Ty::I64);
        f_cell.params = vec![(AbiReg::Gpr(0), Ty::Ptr, cp)];
        f_cell.blocks[cb0.index()].insts = vec![
            Inst::Param { dst: cp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: ca, ty: Ty::I64, ptr: cp, off: 8 },
            Inst::Call(Box::new(crate::ir::CallInfo { target: CallTarget::Ext(0), args: vec![(AbiReg::Gpr(0), Ty::Ptr, cp)], rets: vec![], lpad: None, lpad_catch: false })),
            Inst::Load { dst: cb, ty: Ty::I64, ptr: cp, off: 8 },
            Inst::IntBin { dst: cs, ty: Ty::I64, op: IntBinOp::Add, lhs: ca, rhs: cb },
        ];
        f_cell.blocks[cb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cs)]);
        run(&mut f_cell, 2);
        let cell_loads: usize = f_cell.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::Load { .. })).count();
        assert_eq!(cell_loads, 2, "dom_gvn MUST NOT CSE non-PARAM_READONLY Load across Call!");
    }

    #[test]
    fn wave99_fold_const_terminators_and_ret_bool_vals() {
        let mut f = SsaFn::new(0, "w99_const_br_and_bool".into());
        let [b0, b_live, b_dead] = new_blocks(&mut f);
        let [c1, rv, masked] = new_vals(&mut f, Ty::I8);
        f.ret_bool_vals.insert(rv);
        f.blocks[b0.index()].insts = vec![Inst::Const { dst: c1, ty: Ty::I8, val: 1 }];
        f.blocks[b0.index()].term = Terminator::BrIf { cond: c1, then_bb: b_live, else_bb: b_dead };
        f.blocks[b_live.index()].insts = vec![
            Inst::Call(Box::new(crate::ir::CallInfo { target: CallTarget::Direct(1), args: vec![], rets: vec![(AbiReg::Gpr(0), Ty::I8, rv)], lpad: None, lpad_catch: false })),
            Inst::IntBinImm { dst: masked, ty: Ty::I8, op: IntBinOp::And, lhs: rv, imm: 1 },
        ];
        f.blocks[b_live.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, masked)]);
        f.blocks[b_dead.index()].term = Terminator::Trap;
        f.verify().unwrap();
        run(&mut f, 3);
        f.verify().unwrap();
        assert_eq!(f.blocks.len(), 1, "constant BrIf must fold and prune dead Trap block: {}", crate::dump::text(&f));
        assert!(!f.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::And, .. })), "ret_bool_vals must eliminate redundant AndImm(rv, 1): {}", crate::dump::text(&f));
    }

    #[test]
    fn wave100_option_phi_jump_thread_affine_switch_and_nonzero_shl() {
        let mut f_opt = SsaFn::new(0, "w100_opt_thread".into());
        let [b_entry, b_chk2, b_some_pred, b_none1, b_none2, b_merge, b_some, b_none, b_join] = new_blocks(&mut f_opt);
        let [x, y] = new_vals(&mut f_opt, Ty::I64);
        let [c1, c0_1, c0_2] = new_vals(&mut f_opt, Ty::I8);
        let [z1, z2] = new_vals(&mut f_opt, Ty::I64);
        let tag_phi = f_opt.new_val(Ty::I8);
        let [pay_phi, some_v, none_v, out_phi] = new_vals(&mut f_opt, Ty::I64);
        f_opt.params = vec![(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, y)];
        f_opt.blocks[b_entry.index()].insts = vec![Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) }, Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) }];
        f_opt.blocks[b_entry.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: x, imm: 0, then_bb: b_none1, else_bb: b_chk2 };
        f_opt.blocks[b_chk2.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::ULt, lhs: y, imm: 2, then_bb: b_none2, else_bb: b_some_pred };
        f_opt.blocks[b_some_pred.index()].insts = vec![Inst::Const { dst: c1, ty: Ty::I8, val: 1 }];
        f_opt.blocks[b_some_pred.index()].term = Terminator::Jump(b_merge);
        f_opt.blocks[b_none1.index()].insts = vec![Inst::Const { dst: c0_1, ty: Ty::I8, val: 0 }, Inst::Const { dst: z1, ty: Ty::I64, val: 0 }];
        f_opt.blocks[b_none1.index()].term = Terminator::Jump(b_merge);
        f_opt.blocks[b_none2.index()].insts = vec![Inst::Const { dst: c0_2, ty: Ty::I8, val: 0 }, Inst::Const { dst: z2, ty: Ty::I64, val: 0 }];
        f_opt.blocks[b_none2.index()].term = Terminator::Jump(b_merge);
        f_opt.blocks[b_merge.index()].phis = vec![
            Phi { dst: tag_phi, ty: Ty::I8, args: vec![(b_some_pred, c1), (b_none1, c0_1), (b_none2, c0_2)] },
            Phi { dst: pay_phi, ty: Ty::I64, args: vec![(b_some_pred, x), (b_none1, z1), (b_none2, z2)] },
        ];
        f_opt.blocks[b_merge.index()].term = Terminator::BrIf { cond: tag_phi, then_bb: b_some, else_bb: b_none };
        f_opt.blocks[b_some.index()].insts = vec![Inst::IntBinImm { dst: some_v, ty: Ty::I64, op: IntBinOp::Add, lhs: pay_phi, imm: 7 }];
        f_opt.blocks[b_some.index()].term = Terminator::Jump(b_join);
        f_opt.blocks[b_none.index()].insts = vec![Inst::Const { dst: none_v, ty: Ty::I64, val: 99 }];
        f_opt.blocks[b_none.index()].term = Terminator::Jump(b_join);
        f_opt.blocks[b_join.index()].phis = vec![Phi { dst: out_phi, ty: Ty::I64, args: vec![(b_some, some_v), (b_none, none_v)] }];
        f_opt.blocks[b_join.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out_phi)]);
        f_opt.verify().unwrap();
        run(&mut f_opt, 3);
        f_opt.verify().unwrap();
        assert!(!f_opt.blocks.iter().any(|b| matches!(b.term, Terminator::BrIf { .. })), "Option tag Phi BrIf must thread completely away: {}", crate::dump::text(&f_opt));
        let mut f_sw = SsaFn::new(0, "w100_affine_trap_switch".into());
        let [sw_b0, sw_def, sw_join] = new_blocks(&mut f_sw);
        let [sv, sw_phi] = new_vals(&mut f_sw, Ty::I64);
        let mut sw_cases = Vec::new();
        let mut phi_args = Vec::new();
        for k in 0..=20u64 {
            let arm = f_sw.new_block();
            let cv = f_sw.new_val(Ty::I64);
            f_sw.blocks[arm.index()].insts = vec![Inst::Const { dst: cv, ty: Ty::I64, val: k }];
            f_sw.blocks[arm.index()].term = Terminator::Jump(sw_join);
            sw_cases.push((k, arm));
            phi_args.push((arm, cv));
        }
        f_sw.params = vec![(AbiReg::Gpr(0), Ty::I64, sv)];
        f_sw.blocks[sw_b0.index()].insts = vec![Inst::Param { dst: sv, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        f_sw.blocks[sw_b0.index()].term = Terminator::Switch { val: sv, ty: Ty::I64, default: sw_def, cases: sw_cases };
        f_sw.blocks[sw_def.index()].term = Terminator::Trap;
        f_sw.blocks[sw_join.index()].phis = vec![Phi { dst: sw_phi, ty: Ty::I64, args: phi_args }];
        f_sw.blocks[sw_join.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sw_phi)]);
        f_sw.verify().unwrap();
        run(&mut f_sw, 3);
        f_sw.verify().unwrap();
        assert!(!f_sw.blocks.iter().any(|b| matches!(b.term, Terminator::Switch { .. })), "21-case affine Switch with Trap default must fold to BrICmpImm: {}", crate::dump::text(&f_sw));
        let mut f_lf = SsaFn::new(0, "w100_level_filter".into());
        let [lf_b0, lf_def, lf_join, lf_t, lf_f] = new_blocks(&mut f_lf);
        let [lv, lphi, c5, ret1, ret0] = new_vals(&mut f_lf, Ty::I64);
        let mut lf_cases = Vec::new();
        let mut lf_args = vec![(lf_def, c5)];
        for k in 0..=4u64 {
            let arm = f_lf.new_block();
            let cv = f_lf.new_val(Ty::I64);
            f_lf.blocks[arm.index()].insts = vec![Inst::Const { dst: cv, ty: Ty::I64, val: k }];
            f_lf.blocks[arm.index()].term = Terminator::Jump(lf_join);
            lf_cases.push((k, arm));
            lf_args.push((arm, cv));
        }
        f_lf.params = vec![(AbiReg::Gpr(0), Ty::I64, lv)];
        f_lf.blocks[lf_b0.index()].insts = vec![Inst::Param { dst: lv, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        f_lf.blocks[lf_b0.index()].term = Terminator::Switch { val: lv, ty: Ty::I64, default: lf_def, cases: lf_cases };
        f_lf.blocks[lf_def.index()].insts = vec![Inst::Const { dst: c5, ty: Ty::I64, val: 5 }];
        f_lf.blocks[lf_def.index()].term = Terminator::Jump(lf_join);
        f_lf.blocks[lf_join.index()].phis = vec![Phi { dst: lphi, ty: Ty::I64, args: lf_args }];
        f_lf.blocks[lf_join.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::UGt, lhs: lphi, imm: 1, then_bb: lf_t, else_bb: lf_f };
        f_lf.blocks[lf_t.index()].insts = vec![Inst::Const { dst: ret1, ty: Ty::I64, val: 1 }];
        f_lf.blocks[lf_t.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret1)]);
        f_lf.blocks[lf_f.index()].insts = vec![Inst::Const { dst: ret0, ty: Ty::I64, val: 0 }];
        f_lf.blocks[lf_f.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret0)]);
        f_lf.verify().unwrap();
        run(&mut f_lf, 3);
        f_lf.verify().unwrap();
        assert!(
            !f_lf.blocks.iter().any(|b| matches!(b.term, Terminator::Switch { .. }))
                && !f_lf.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::Select { .. })),
            "LevelFilter::from_usize > 1 must collapse directly to x > 1 with ZERO Switch/LUT/Select: {}",
            crate::dump::text(&f_lf)
        );
        let mut f_shl = SsaFn::new(0, "w100_shl_nz_and_xor".into());
        let [sb0, sb1, sb_fast, sb_slow, sb_zero] = new_blocks(&mut f_shl);
        let [n, sz] = new_vals(&mut f_shl, Ty::I64);
        let [is_z, is_nz] = new_vals(&mut f_shl, Ty::I8);
        let [r1, r2, r0] = new_vals(&mut f_shl, Ty::I64);
        f_shl.params = vec![(AbiReg::Gpr(0), Ty::I64, n)];
        f_shl.blocks[sb0.index()].insts = vec![
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: sz, ty: Ty::I64, op: IntBinOp::Shl, lhs: n, imm: 2 },
            Inst::ICmpImm { dst: is_z, ty: Ty::I64, op: ICmpOp::Eq, lhs: sz, imm: 0 },
            Inst::IntBinImm { dst: is_nz, ty: Ty::I8, op: IntBinOp::Xor, lhs: is_z, imm: 1 },
        ];
        f_shl.blocks[sb0.index()].term = Terminator::BrIf { cond: is_nz, then_bb: sb1, else_bb: sb_zero };
        f_shl.blocks[sb1.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::UGe, lhs: sz, imm: 4, then_bb: sb_fast, else_bb: sb_slow };
        f_shl.blocks[sb_fast.index()].insts = vec![Inst::Const { dst: r1, ty: Ty::I64, val: 1 }];
        f_shl.blocks[sb_fast.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r1)]);
        f_shl.blocks[sb_slow.index()].insts = vec![Inst::Const { dst: r2, ty: Ty::I64, val: 2 }];
        f_shl.blocks[sb_slow.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r2)]);
        f_shl.blocks[sb_zero.index()].insts = vec![Inst::Const { dst: r0, ty: Ty::I64, val: 0 }];
        f_shl.blocks[sb_zero.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);
        f_shl.verify().unwrap();
        run(&mut f_shl, 3);
        f_shl.verify().unwrap();
        assert!(!f_shl.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::Const { val: 2, .. })), "nonzero (n << 2) >= 4 slow branch must fold away completely: {}", crate::dump::text(&f_shl));
    }

    #[test]
    fn wave101_shifted_bit_slice_shl_mask_and_cold_tail_merge() {
        let mut f = SsaFn::new(0, "_w101_unaligned_slices".into());
        let b0 = f.new_block();
        let [x0, x1, s8] = new_vals(&mut f, Ty::I64);
        let t32 = f.new_val(Ty::I32);
        let [z32, s40] = new_vals(&mut f, Ty::I64);
        let t16 = f.new_val(Ty::I16);
        let [z16, l32, o1, s56] = new_vals(&mut f, Ty::I64);
        let t8a = f.new_val(Ty::I8);
        let [z8a, l48, o2] = new_vals(&mut f, Ty::I64);
        let t8b = f.new_val(Ty::I8);
        let [z8b, l56, res] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, x0), (AbiReg::Gpr(1), Ty::I64, x1)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: s8, ty: Ty::I64, op: IntBinOp::LShr, lhs: x0, imm: 8 },
            Inst::Trunc { dst: t32, dst_ty: Ty::I32, src_ty: Ty::I64, src: s8 },
            Inst::ZExt { dst: z32, dst_ty: Ty::I64, src_ty: Ty::I32, src: t32 },
            Inst::IntBinImm { dst: s40, ty: Ty::I64, op: IntBinOp::LShr, lhs: x0, imm: 40 },
            Inst::Trunc { dst: t16, dst_ty: Ty::I16, src_ty: Ty::I64, src: s40 },
            Inst::ZExt { dst: z16, dst_ty: Ty::I64, src_ty: Ty::I16, src: t16 },
            Inst::IntBinImm { dst: l32, ty: Ty::I64, op: IntBinOp::Shl, lhs: z16, imm: 32 },
            Inst::IntBin { dst: o1, ty: Ty::I64, op: IntBinOp::Or, lhs: z32, rhs: l32 },
            Inst::IntBinImm { dst: s56, ty: Ty::I64, op: IntBinOp::LShr, lhs: x0, imm: 56 },
            Inst::Trunc { dst: t8a, dst_ty: Ty::I8, src_ty: Ty::I64, src: s56 },
            Inst::ZExt { dst: z8a, dst_ty: Ty::I64, src_ty: Ty::I8, src: t8a },
            Inst::IntBinImm { dst: l48, ty: Ty::I64, op: IntBinOp::Shl, lhs: z8a, imm: 48 },
            Inst::IntBin { dst: o2, ty: Ty::I64, op: IntBinOp::Or, lhs: o1, rhs: l48 },
            Inst::Trunc { dst: t8b, dst_ty: Ty::I8, src_ty: Ty::I64, src: x1 },
            Inst::ZExt { dst: z8b, dst_ty: Ty::I64, src_ty: Ty::I8, src: t8b },
            Inst::IntBinImm { dst: l56, ty: Ty::I64, op: IntBinOp::Shl, lhs: z8b, imm: 56 },
            Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Or, lhs: o2, rhs: l56 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        f.verify().unwrap();
        run(&mut f, 3);
        f.verify().unwrap();
        assert!(!f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::Trunc { .. } | Inst::ZExt { .. } | Inst::IntBinImm { op: IntBinOp::And, .. })), "all Trunc/ZExt/And slices must collapse into (x0>>8)|(x1<<56): {}", crate::dump::text(&f));
        assert_eq!(f.blocks[b0.index()].insts.len(), 5, "expected 5 insts: {}", crate::dump::text(&f));
        let mut fc = SsaFn::new(0, "_w101_cold_tail_merge".into());
        let [cb0, cb1, cb2, cb3, cb_ok, t_ex1, t_ex2, t_ex3, t_p1, t_p2, t_p3] = new_blocks(&mut fc);
        let tag = fc.new_val(Ty::I64);
        fc.params = vec![(AbiReg::Gpr(0), Ty::I64, tag)];
        fc.blocks[cb0.index()].insts = vec![Inst::Param { dst: tag, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        fc.blocks[cb0.index()].term = Terminator::Switch { ty: Ty::I64, val: tag, cases: vec![(0, t_ex1), (1, t_ex2), (2, cb1), (3, cb2), (4, cb3)], default: t_ex3 };
        fc.blocks[cb1.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: tag, imm: 2, then_bb: t_p1, else_bb: cb_ok };
        fc.blocks[cb2.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: tag, imm: 3, then_bb: t_p2, else_bb: cb_ok };
        fc.blocks[cb3.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: tag, imm: 4, then_bb: t_p3, else_bb: cb_ok };
        fc.blocks[cb_ok.index()].term = Terminator::Ret(vec![]);
        for tb in [t_ex1, t_ex2, t_ex3] {
            fc.blocks[tb.index()].insts = vec![Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Ext(0),
                args: vec![],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            }))];
            fc.blocks[tb.index()].term = Terminator::Trap;
        }
        for (tb, len_val) in [(t_p1, 38u64), (t_p2, 38u64), (t_p3, 99u64)] {
            let (ga, k) = (fc.new_val(Ty::Ptr), fc.new_val(Ty::I64));
            fc.blocks[tb.index()].insts = vec![
                Inst::GlobalAddr { dst: ga, kind: GlobalKind::Rodata(0) },
                Inst::Const { dst: k, ty: Ty::I64, val: len_val },
                Inst::Call(Box::new(crate::ir::CallInfo {
                    target: CallTarget::Ext(1),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, ga), (AbiReg::Gpr(1), Ty::I64, k)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            fc.blocks[tb.index()].term = Terminator::Trap;
        }
        fc.verify().unwrap();
        assert!(merge_identical_cold_tails(&mut fc));
        fc.verify().unwrap();
        let n_traps = fc.blocks.iter().filter(|b| matches!(b.term, Terminator::Trap)).count();
        assert_eq!(n_traps, 3, "6 trap tails (3+2+1) must collapse to 3 unique tails: {}", crate::dump::text(&fc));
    }

    #[test]
    fn wave102_fold_split_word_phi_repack_and_lshr_unpack() {
        let mut f = SsaFn::new(0, "_w102_span_phi_repack".into());
        let [b0, b_call, b_merge] = new_blocks(&mut f);
        let cond = f.new_val(Ty::I8);
        let [lo1, hi1] = new_vals(&mut f, Ty::I32);
        let (x0, lo2, sh_x0) = (f.new_val(Ty::I64), f.new_val(Ty::I32), f.new_val(Ty::I64));
        let [hi2, phi_lo, phi_hi] = new_vals(&mut f, Ty::I32);
        let [z_lo, z_hi, sh_hi, packed] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I8, cond), (AbiReg::Gpr(1), Ty::I32, lo1), (AbiReg::Gpr(2), Ty::I32, hi1)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: cond, ty: Ty::I8, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: lo1, ty: Ty::I32, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: hi1, ty: Ty::I32, reg: AbiReg::Gpr(2) },
        ];
        f.blocks[b0.index()].term = Terminator::BrIf { cond, then_bb: b_call, else_bb: b_merge };
        f.blocks[b_call.index()].insts = vec![
            Inst::Call(Box::new(crate::ir::CallInfo { target: CallTarget::Ext(0), args: vec![], rets: vec![(AbiReg::Gpr(0), Ty::I64, x0)], lpad: None, lpad_catch: false })),
            Inst::Trunc { dst: lo2, dst_ty: Ty::I32, src_ty: Ty::I64, src: x0 },
            Inst::IntBinImm { dst: sh_x0, ty: Ty::I64, op: IntBinOp::LShr, lhs: x0, imm: 32 },
            Inst::Trunc { dst: hi2, dst_ty: Ty::I32, src_ty: Ty::I64, src: sh_x0 },
        ];
        f.blocks[b_call.index()].term = Terminator::Jump(b_merge);
        f.blocks[b_merge.index()].phis = vec![
            crate::ir::Phi { dst: phi_lo, ty: Ty::I32, args: vec![(b0, lo1), (b_call, lo2)] },
            crate::ir::Phi { dst: phi_hi, ty: Ty::I32, args: vec![(b0, hi1), (b_call, hi2)] },
        ];
        f.blocks[b_merge.index()].insts = vec![
            Inst::ZExt { dst: z_lo, dst_ty: Ty::I64, src_ty: Ty::I32, src: phi_lo },
            Inst::ZExt { dst: z_hi, dst_ty: Ty::I64, src_ty: Ty::I32, src: phi_hi },
            Inst::IntBinImm { dst: sh_hi, ty: Ty::I64, op: IntBinOp::Shl, lhs: z_hi, imm: 32 },
            Inst::IntBin { dst: packed, ty: Ty::I64, op: IntBinOp::Or, lhs: z_lo, rhs: sh_hi },
        ];
        f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, packed)]);
        f.verify().unwrap();
        run(&mut f, 3);
        f.verify().unwrap();
        assert_eq!(f.blocks[b_merge.index()].phis.len(), 1, "two split Phis must collapse to 1 I64 Phi: {}", crate::dump::text(&f));
        assert_eq!(f.blocks[b_merge.index()].phis[0].ty, Ty::I64);
        assert!(f.blocks[b_merge.index()].insts.is_empty(), "merge block must have ZERO repack insts: {}", crate::dump::text(&f));
        assert_eq!(f.blocks[b_call.index()].insts.len(), 1, "call block must have ONLY the Call (zero Trunc/LShr!): {}", crate::dump::text(&f));
        assert!(f.blocks[b_merge.index()].phis[0].args.iter().any(|&(p, v)| p == b_call && v == x0), "call edge must pass x0 directly without split/repack!");
        let mut f2 = SsaFn::new(0, "_w102_lshr_unpack".into());
        let u0 = f2.new_block();
        let [a, b, lo, hi, hi_sh, pk, out] = new_vals(&mut f2, Ty::I64);
        f2.params = vec![(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)];
        f2.blocks[u0.index()].insts = vec![
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: lo, ty: Ty::I64, op: IntBinOp::And, lhs: a, imm: 0xFFFF_FFFF },
            Inst::IntBinImm { dst: hi, ty: Ty::I64, op: IntBinOp::LShr, lhs: b, imm: 32 },
            Inst::IntBinImm { dst: hi_sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: hi, imm: 32 },
            Inst::IntBin { dst: pk, ty: Ty::I64, op: IntBinOp::Or, lhs: lo, rhs: hi_sh },
            Inst::IntBinImm { dst: out, ty: Ty::I64, op: IntBinOp::LShr, lhs: pk, imm: 32 },
        ];
        f2.blocks[u0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        f2.verify().unwrap();
        run(&mut f2, 3);
        f2.verify().unwrap();
        assert_eq!(f2.blocks[u0.index()].insts.len(), 3, "must fold to 2 Params + 1 LShr(b, 32): {}", crate::dump::text(&f2));
    }

    #[test]
    fn wave103_nested_select_defkind_xor_select_eq_and_same_target_bitmask_chain() {
        let mut f1 = SsaFn::new(0, "_w103_nested_select".into());
        let b0 = f1.new_block();
        let [x9, x10, z] = new_vals(&mut f1, Ty::I64);
        let c = f1.new_val(Ty::I8);
        let [s1, s2] = new_vals(&mut f1, Ty::I64);
        f1.params = vec![(AbiReg::Gpr(0), Ty::I64, x9), (AbiReg::Gpr(1), Ty::I64, x10)];
        f1.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x9, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x10, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            Inst::ICmpImm { dst: c, ty: Ty::I64, op: ICmpOp::Ne, lhs: x9, imm: 0 },
            Inst::Select { dst: s1, ty: Ty::I64, cond: c, tval: x10, fval: z },
            Inst::Select { dst: s2, ty: Ty::I64, cond: c, tval: s1, fval: z },
        ];
        f1.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s2)]);
        f1.verify().unwrap();
        run(&mut f1, 3);
        f1.verify().unwrap();
        let n_sels = f1.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Select { .. })).count();
        assert_eq!(n_sels, 1, "nested same-cond Select must collapse to 1 Select: {}", crate::dump::text(&f1));
        let mut f2 = SsaFn::new(0, "_w103_defkind_xor_select_eq".into());
        let [d0, d_t, d_f] = new_blocks(&mut f2);
        let [x, x14, z0] = new_vals(&mut f2, Ty::I64);
        let le29 = f2.new_val(Ty::I8);
        let [sel, unx, r1, r0] = new_vals(&mut f2, Ty::I64);
        f2.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
        f2.blocks[d0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: x14, ty: Ty::I64, op: IntBinOp::Xor, lhs: x, imm: 14 },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::ICmpImm { dst: le29, ty: Ty::I64, op: ICmpOp::ULe, lhs: x, imm: 29 },
            Inst::Select { dst: sel, ty: Ty::I64, cond: le29, tval: x14, fval: z0 },
            Inst::IntBinImm { dst: unx, ty: Ty::I64, op: IntBinOp::Xor, lhs: sel, imm: 14 },
        ];
        f2.blocks[d0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: unx, imm: 8, then_bb: d_t, else_bb: d_f };
        f2.blocks[d_t.index()].insts = vec![Inst::Const { dst: r1, ty: Ty::I64, val: 1 }];
        f2.blocks[d_t.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r1)]);
        f2.blocks[d_f.index()].insts = vec![Inst::Const { dst: r0, ty: Ty::I64, val: 0 }];
        f2.blocks[d_f.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);
        f2.verify().unwrap();
        run(&mut f2, 3);
        f2.verify().unwrap();
        assert!(!f2.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::Xor, .. } | Inst::Select { .. })), "Xor(Select(ULe(x,29), x^14, 0), 14) == 8 must drop both Xors and Select: {}", crate::dump::text(&f2));
        let mut f3 = SsaFn::new(0, "_w103_same_target_bitmask_chain".into());
        let [c0, c1, c2, c3, b_hit, b_miss] = new_blocks(&mut f3);
        let [k, h_ret, m_ret] = new_vals(&mut f3, Ty::I64);
        f3.params = vec![(AbiReg::Gpr(0), Ty::I64, k)];
        f3.blocks[c0.index()].insts = vec![Inst::Param { dst: k, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        f3.blocks[c0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: k, imm: 2, then_bb: b_hit, else_bb: c1 };
        f3.blocks[c1.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: k, imm: 5, then_bb: b_hit, else_bb: c2 };
        f3.blocks[c2.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: k, imm: 11, then_bb: b_hit, else_bb: c3 };
        f3.blocks[c3.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: k, imm: 19, then_bb: b_hit, else_bb: b_miss };
        f3.blocks[b_hit.index()].insts = vec![Inst::Call(Box::new(crate::ir::CallInfo {
            target: CallTarget::Ext(0), args: vec![], rets: vec![(AbiReg::Gpr(0), Ty::I64, h_ret)], lpad: None, lpad_catch: false,
        }))];
        f3.blocks[b_hit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, h_ret)]);
        f3.blocks[b_miss.index()].insts = vec![Inst::Call(Box::new(crate::ir::CallInfo {
            target: CallTarget::Ext(1), args: vec![], rets: vec![(AbiReg::Gpr(0), Ty::I64, m_ret)], lpad: None, lpad_catch: false,
        }))];
        f3.blocks[b_miss.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, m_ret)]);
        f3.verify().unwrap();
        run(&mut f3, 3);
        f3.verify().unwrap();
        let n_br = f3.blocks.iter().filter(|b| matches!(b.term, Terminator::BrICmpImm { .. } | Terminator::BrIf { .. })).count();
        assert_eq!(n_br, 2, "4-branch sparse same-target chain must collapse to 2-branch bitmask: {}", crate::dump::text(&f3));
        assert!(f3.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::IntBin { op: IntBinOp::LShr, .. })), "expected 64-bit bitmask LShr test: {}", crate::dump::text(&f3));
        let mut f4 = SsaFn::new(0, "_w103_bounded_bitmask_1branch".into());
        let [e0, e1, e2, e_hit, e_miss] = new_blocks(&mut f4);
        let [raw, tag, eh, em] = new_vals(&mut f4, Ty::I64);
        f4.params = vec![(AbiReg::Gpr(0), Ty::I64, raw)];
        f4.blocks[e0.index()].insts = vec![Inst::Param { dst: raw, ty: Ty::I64, reg: AbiReg::Gpr(0) }, Inst::IntBinImm { dst: tag, ty: Ty::I64, op: IntBinOp::And, lhs: raw, imm: 63 }];
        f4.blocks[e0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: tag, imm: 3, then_bb: e_hit, else_bb: e1 };
        f4.blocks[e1.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: tag, imm: 7, then_bb: e_hit, else_bb: e2 };
        f4.blocks[e2.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: tag, imm: 19, then_bb: e_hit, else_bb: e_miss };
        f4.blocks[e_hit.index()].insts = vec![Inst::Call(Box::new(crate::ir::CallInfo {
            target: CallTarget::Ext(0), args: vec![], rets: vec![(AbiReg::Gpr(0), Ty::I64, eh)], lpad: None, lpad_catch: false,
        }))];
        f4.blocks[e_hit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, eh)]);
        f4.blocks[e_miss.index()].insts = vec![Inst::Call(Box::new(crate::ir::CallInfo {
            target: CallTarget::Ext(1), args: vec![], rets: vec![(AbiReg::Gpr(0), Ty::I64, em)], lpad: None, lpad_catch: false,
        }))];
        f4.blocks[e_miss.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, em)]);
        f4.verify().unwrap();
        run(&mut f4, 3);
        f4.verify().unwrap();
        let n_br4 = f4.blocks.iter().filter(|b| matches!(b.term, Terminator::BrICmpImm { .. } | Terminator::BrIf { .. })).count();
        assert_eq!(n_br4, 1, "bounded <=63 sparse chain must collapse to 1 single branch: {}", crate::dump::text(&f4));
        assert!(!f4.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::Sub, .. })), "bounded <=63 bitmask must emit zero Sub: {}", crate::dump::text(&f4));
        let mut f5 = SsaFn::new(0, "_w103_defkind_neg".into());
        let n0 = f5.new_block();
        let [nx, nc14] = new_vals(&mut f5, Ty::I64);
        let (nle, nsel, neq) = (f5.new_val(Ty::I8), f5.new_val(Ty::I64), f5.new_val(Ty::I8));
        f5.params = vec![(AbiReg::Gpr(0), Ty::I64, nx)];
        f5.blocks[n0.index()].insts = vec![
            Inst::Param { dst: nx, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: nc14, ty: Ty::I64, val: 14 },
            Inst::ICmpImm { dst: nle, ty: Ty::I64, op: ICmpOp::ULe, lhs: nx, imm: 29 },
            Inst::Select { dst: nsel, ty: Ty::I64, cond: nle, tval: nx, fval: nc14 },
            Inst::ICmpImm { dst: neq, ty: Ty::I64, op: ICmpOp::Eq, lhs: nsel, imm: 14 },
        ];
        f5.blocks[n0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, neq)]);
        f5.verify().unwrap();
        run(&mut f5, 3);
        f5.verify().unwrap();
        assert!(f5.blocks[0].insts.iter().any(|i| matches!(i, Inst::Select {.. })), "k_tgt == k_else (14) must keep Select: {}", crate::dump::text(&f5));
    }

    #[test]
    fn wave104_dom_known_bits_prunes_typeflags_single_bit_tbnz_switch_and_respects_merge() {
        let mut f = SsaFn::new(0, "_w104_dom_known_bits".into());
        let [b0, b_zero, b_dead, b_live, b_bit5, b_bit5_true, b_bit5_dead] = new_blocks(&mut f);
        let [flags, m15, m05, m20, m30, or20, c1, c2, c3] = new_vals(&mut f, Ty::I64);
        let b_check20 = f.new_block();
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, flags)];
        f.blocks[b0.index()].insts = vec![Inst::Param { dst: flags, ty: Ty::I64, reg: AbiReg::Gpr(0) }, Inst::IntBinImm { dst: m15, ty: Ty::I64, op: IntBinOp::And, lhs: flags, imm: 0x15 }];
        f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: m15, imm: 0, then_bb: b_zero, else_bb: b_check20 };
        f.blocks[b_zero.index()].insts = vec![Inst::IntBinImm { dst: m05, ty: Ty::I64, op: IntBinOp::And, lhs: flags, imm: 0x05 }];
        f.blocks[b_zero.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: m05, imm: 0, then_bb: b_dead, else_bb: b_live };
        f.blocks[b_dead.index()].insts = vec![Inst::Const { dst: c1, ty: Ty::I64, val: 999 }];
        f.blocks[b_dead.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c1)]);
        f.blocks[b_live.index()].insts = vec![Inst::Const { dst: c2, ty: Ty::I64, val: 42 }];
        f.blocks[b_live.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c2)]);
        f.blocks[b_check20.index()].insts = vec![Inst::IntBinImm { dst: m20, ty: Ty::I64, op: IntBinOp::And, lhs: flags, imm: 0x20 }];
        f.blocks[b_check20.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: m20, imm: 0, then_bb: b_bit5, else_bb: b_bit5_dead };
        f.blocks[b_bit5.index()].insts = vec![
            Inst::IntBinImm { dst: m30, ty: Ty::I64, op: IntBinOp::And, lhs: flags, imm: 0x30 },
            Inst::IntBinImm { dst: or20, ty: Ty::I64, op: IntBinOp::Or, lhs: flags, imm: 0x20 },
        ];
        f.blocks[b_bit5.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: m30, imm: 0, then_bb: b_bit5_true, else_bb: b_bit5_dead };
        f.blocks[b_bit5_true.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, or20)]);
        f.blocks[b_bit5_dead.index()].insts = vec![Inst::Const { dst: c3, ty: Ty::I64, val: 7 }];
        f.blocks[b_bit5_dead.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c3)]);
        f.verify().unwrap();
        run(&mut f, 3);
        f.verify().unwrap();
        assert!(!f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::Const { val: 999, .. })), "redundant `(flags & 0x05) != 0` under `(flags & 0x15) == 0` must be pruned: {}", crate::dump::text(&f));
        assert!(!f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::Or, imm: 0x20, .. })), "redundant `flags | 0x20` under `(flags & 0x20) != 0` must fold to `flags`: {}", crate::dump::text(&f));
        let n_br = f.blocks.iter().filter(|b| matches!(b.term, Terminator::BrICmpImm { .. } | Terminator::BrIf { .. })).count();
        assert_eq!(n_br, 2, "both redundant inner bitmask branches must fold away (4 -> 2 branches): {}", crate::dump::text(&f));
        let mut f2 = SsaFn::new(0, "_w104_dom_known_bits_merge_neg".into());
        let [m0, mt, mm, mh, ml] = new_blocks(&mut f2);
        let [x, c, a1, a2, r1, r0] = new_vals(&mut f2, Ty::I64);
        f2.params = vec![(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, c)];
        f2.blocks[m0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: c, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: a1, ty: Ty::I64, op: IntBinOp::And, lhs: x, imm: 0x1 },
        ];
        f2.blocks[m0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: a1, imm: 0, then_bb: mt, else_bb: mm };
        f2.blocks[mt.index()].term = Terminator::Jump(mm);
        f2.blocks[mm.index()].insts = vec![Inst::IntBinImm { dst: a2, ty: Ty::I64, op: IntBinOp::And, lhs: x, imm: 0x1 }];
        f2.blocks[mm.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: a2, imm: 0, then_bb: mh, else_bb: ml };
        f2.blocks[mh.index()].insts = vec![Inst::Const { dst: r1, ty: Ty::I64, val: 11 }];
        f2.blocks[mh.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r1)]);
        f2.blocks[ml.index()].insts = vec![Inst::Const { dst: r0, ty: Ty::I64, val: 22 }];
        f2.blocks[ml.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);
        f2.verify().unwrap();
        run(&mut f2, 3);
        f2.verify().unwrap();
        assert!(
            f2.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::Const { val: 11, .. }))
                && f2.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::Const { val: 22, .. })),
            "merge block must preserve both outcomes (facts must NOT leak across multi-pred merge!): {}",
            crate::dump::text(&f2)
        );
    }

    #[test]
    fn wave106_branchless_multiword_partial_eq_xor_or_collapse() {
        let mut f = SsaFn::new(0, "_w106_partial_eq_3word".into());
        let [b0, b1, b2, b_eq, b_ne] = new_blocks(&mut f);
        let [a0, b0v, a1, b1v, a2, b2v, c1, c0] = new_vals(&mut f, Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::I64, a0),
            (AbiReg::Gpr(1), Ty::I64, b0v),
            (AbiReg::Gpr(2), Ty::I64, a1),
            (AbiReg::Gpr(3), Ty::I64, b1v),
            (AbiReg::Gpr(4), Ty::I64, a2),
            (AbiReg::Gpr(5), Ty::I64, b2v),
        ];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: a0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: b0v, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: a1, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: b1v, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Param { dst: a2, ty: Ty::I64, reg: AbiReg::Gpr(4) },
            Inst::Param { dst: b2v, ty: Ty::I64, reg: AbiReg::Gpr(5) },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: a0, rhs: b0v, then_bb: b1, else_bb: b_ne };
        f.blocks[b1.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: a1, rhs: b1v, then_bb: b2, else_bb: b_ne };
        f.blocks[b2.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: a2, rhs: b2v, then_bb: b_eq, else_bb: b_ne };
        f.blocks[b_eq.index()].insts = vec![Inst::Const { dst: c1, ty: Ty::I64, val: 1 }];
        f.blocks[b_eq.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c1)]);
        f.blocks[b_ne.index()].insts = vec![Inst::Const { dst: c0, ty: Ty::I64, val: 0 }];
        f.blocks[b_ne.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c0)]);
        f.verify().unwrap();
        run(&mut f, 3);
        f.verify().unwrap();
        let n_br = f.blocks.iter().filter(|b| matches!(b.term, Terminator::BrICmp { .. } | Terminator::BrICmpImm { .. } | Terminator::BrIf { .. })).count();
        assert!(n_br <= 1, "3-word PartialEq must collapse to <= 1 branch (0 after if-convert): {}", crate::dump::text(&f));
        let n_xor = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::IntBin { op: IntBinOp::Xor, .. })).count();
        let n_or = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::IntBin { op: IntBinOp::Or, .. })).count();
        assert_eq!(n_xor, 3, "expected 3 word XORs: {}", crate::dump::text(&f));
        assert_eq!(n_or, 2, "expected 2 OR reductions: {}", crate::dump::text(&f));
    }

    #[test]
    fn wave106_masked_index_bounds_check_identity_and_loop_phi_bce() {
        let mut f1 = SsaFn::new(0, "_w106_masked_len_unknown".into());
        let [b0, b_ok, b_oob] = new_blocks(&mut f1);
        let [h, len, mask, idx, c1] = new_vals(&mut f1, Ty::I64);
        f1.params = vec![(AbiReg::Gpr(0), Ty::I64, h), (AbiReg::Gpr(1), Ty::I64, len)];
        f1.blocks[b0.index()].insts = vec![
            Inst::Param { dst: h, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: mask, ty: Ty::I64, op: IntBinOp::Sub, lhs: len, imm: 1 },
            Inst::IntBin { dst: idx, ty: Ty::I64, op: IntBinOp::And, lhs: h, rhs: mask },
        ];
        f1.blocks[b0.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: idx, rhs: len, then_bb: b_ok, else_bb: b_oob };
        f1.blocks[b_ok.index()].insts = vec![Inst::Const { dst: c1, ty: Ty::I64, val: 1 }];
        f1.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, idx)]);
        f1.blocks[b_oob.index()].term = Terminator::Trap;
        f1.verify().unwrap();
        run(&mut f1, 3);
        f1.verify().unwrap();
        assert!(matches!(f1.blocks[0].term, Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs, imm: 0, .. } if lhs == len), "expected `(h & (len - 1)) <u len` to simplify to `BrICmpImm(Ne, len, 0)`: {}", crate::dump::text(&f1));
        let mut f2 = SsaFn::new(1, "_w106_swisstable_phi_bce".into());
        let [entry, pre, hdr, body, oob, exit] = new_blocks(&mut f2);
        let ptr = f2.new_val(Ty::Ptr);
        let [len2, h2, mask2, idx0, idx_phi, val, idx_inc, idx_next, z0] = new_vals(&mut f2, Ty::I64);
        f2.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr), (AbiReg::Gpr(1), Ty::I64, len2), (AbiReg::Gpr(2), Ty::I64, h2)];
        f2.blocks[entry.index()].insts = vec![
            Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len2, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: h2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ];
        f2.blocks[entry.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: len2, imm: 0, then_bb: pre, else_bb: exit };
        f2.blocks[pre.index()].insts = vec![Inst::IntBinImm { dst: mask2, ty: Ty::I64, op: IntBinOp::Sub, lhs: len2, imm: 1 }, Inst::IntBin { dst: idx0, ty: Ty::I64, op: IntBinOp::And, lhs: h2, rhs: mask2 }];
        f2.blocks[pre.index()].term = Terminator::Jump(hdr);
        f2.blocks[hdr.index()].phis = vec![Phi { dst: idx_phi, ty: Ty::I64, args: vec![(pre, idx0), (body, idx_next)] }];
        f2.blocks[hdr.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: idx_phi, rhs: len2, then_bb: body, else_bb: oob };
        f2.blocks[body.index()].insts = vec![
            Inst::LoadIdx { dst: val, ty: Ty::I64, base: ptr, idx: idx_phi, scale: 3 },
            Inst::IntBinImm { dst: idx_inc, ty: Ty::I64, op: IntBinOp::Add, lhs: idx_phi, imm: 1 },
            Inst::IntBin { dst: idx_next, ty: Ty::I64, op: IntBinOp::And, lhs: idx_inc, rhs: mask2 },
        ];
        f2.blocks[body.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: val, imm: 42, then_bb: exit, else_bb: hdr };
        f2.blocks[oob.index()].term = Terminator::Trap;
        f2.blocks[exit.index()].phis = vec![Phi { dst: f2.new_val(Ty::I64), ty: Ty::I64, args: vec![(entry, z0), (body, val)] }];
        let exit_ret = f2.blocks[exit.index()].phis[0].dst;
        f2.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, exit_ret)]);
        f2.verify().unwrap();
        run(&mut f2, 3);
        f2.verify().unwrap();
        assert!(!f2.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)), "inner-loop `(idx + 1) & (len - 1) < len` bounds check MUST be completely eliminated when `len != 0` dominates!: {}", crate::dump::text(&f2));
    }

    #[test]
    fn wave106_short_circuit_and_phi_chain_threads_struct32_eq_scan() {
        let mut f = SsaFn::new(0, "_w106_struct32_short_circuit".into());
        let [b0, b1, m1, b2, m2, b3, m3, b_hit, b_done] = new_blocks(&mut f);
        let [p_a, p_b] = new_vals(&mut f, Ty::Ptr);
        let cnt = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_a), (AbiReg::Gpr(1), Ty::Ptr, p_b), (AbiReg::Gpr(2), Ty::I64, cnt)];
        let [a0, b0v] = new_vals(&mut f, Ty::I64);
        let c0 = f.new_val(Ty::I8);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_a, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_b, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: cnt, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Load { dst: a0, ty: Ty::I64, ptr: p_a, off: 0 },
            Inst::Load { dst: b0v, ty: Ty::I64, ptr: p_b, off: 0 },
            Inst::ICmp { dst: c0, ty: Ty::I64, op: ICmpOp::Eq, lhs: a0, rhs: b0v },
        ];
        f.blocks[b0.index()].term = Terminator::BrIf { cond: c0, then_bb: b1, else_bb: m1 };
        let [a1, b1v] = new_vals(&mut f, Ty::I64);
        let c1 = f.new_val(Ty::I8);
        f.blocks[b1.index()].insts = vec![
            Inst::Load { dst: a1, ty: Ty::I64, ptr: p_a, off: 8 },
            Inst::Load { dst: b1v, ty: Ty::I64, ptr: p_b, off: 8 },
            Inst::ICmp { dst: c1, ty: Ty::I64, op: ICmpOp::Eq, lhs: a1, rhs: b1v },
        ];
        f.blocks[b1.index()].term = Terminator::Jump(m1);
        let p1 = f.new_val(Ty::I8);
        f.blocks[m1.index()].phis = vec![Phi { dst: p1, ty: Ty::I8, args: vec![(b0, c0), (b1, c1)] }];
        f.blocks[m1.index()].term = Terminator::BrIf { cond: p1, then_bb: b2, else_bb: m2 };
        let [a2, b2v] = new_vals(&mut f, Ty::I64);
        let c2 = f.new_val(Ty::I8);
        f.blocks[b2.index()].insts = vec![
            Inst::Load { dst: a2, ty: Ty::I64, ptr: p_a, off: 16 },
            Inst::Load { dst: b2v, ty: Ty::I64, ptr: p_b, off: 16 },
            Inst::ICmp { dst: c2, ty: Ty::I64, op: ICmpOp::Eq, lhs: a2, rhs: b2v },
        ];
        f.blocks[b2.index()].term = Terminator::Jump(m2);
        let p2 = f.new_val(Ty::I8);
        f.blocks[m2.index()].phis = vec![Phi { dst: p2, ty: Ty::I8, args: vec![(m1, p1), (b2, c2)] }];
        f.blocks[m2.index()].term = Terminator::BrIf { cond: p2, then_bb: b3, else_bb: m3 };
        let [a3, b3v] = new_vals(&mut f, Ty::I64);
        let c3 = f.new_val(Ty::I8);
        f.blocks[b3.index()].insts = vec![
            Inst::Load { dst: a3, ty: Ty::I64, ptr: p_a, off: 24 },
            Inst::Load { dst: b3v, ty: Ty::I64, ptr: p_b, off: 24 },
            Inst::ICmp { dst: c3, ty: Ty::I64, op: ICmpOp::Eq, lhs: a3, rhs: b3v },
        ];
        f.blocks[b3.index()].term = Terminator::Jump(m3);
        let p3 = f.new_val(Ty::I8);
        f.blocks[m3.index()].phis = vec![Phi { dst: p3, ty: Ty::I8, args: vec![(m2, p2), (b3, c3)] }];
        f.blocks[m3.index()].term = Terminator::BrIf { cond: p3, then_bb: b_hit, else_bb: b_done };
        let cnt_inc = f.new_val(Ty::I64);
        f.blocks[b_hit.index()].insts = vec![Inst::IntBinImm { dst: cnt_inc, ty: Ty::I64, op: IntBinOp::Add, lhs: cnt, imm: 1 }];
        f.blocks[b_hit.index()].term = Terminator::Jump(b_done);
        let res = f.new_val(Ty::I64);
        f.blocks[b_done.index()].phis = vec![Phi { dst: res, ty: Ty::I64, args: vec![(m3, cnt), (b_hit, cnt_inc)] }];
        f.blocks[b_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        f.verify().unwrap();
        run(&mut f, 3);
        f.verify().unwrap();
        let n_brif = f.blocks.iter().filter(|b| matches!(b.term, Terminator::BrIf { .. })).count();
        let n_sel = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::Select { .. })).count();
        let n_icmp = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::ICmp { .. })).count();
        assert_eq!(n_brif, 0, "ALL 3 intermediate `tst + b.eq` BrIf merge hops MUST vanish!: {}", crate::dump::text(&f));
        assert!(n_icmp <= n_sel, "ZERO redundant `cset eq` ICmp insts outside if-converted Select!: {}", crate::dump::text(&f) );
        assert!(f.blocks.len() <= 5, "3 intermediate Phi-merge blocks MUST be eliminated: {}", crate::dump::text(&f));
    }

    #[test]
    fn wave108_simd_v128_16b_and_32b_partial_eq_xor_or_live_jit() {
        let mut f = SsaFn::new(0, "_w108_eq32_v128".into());
        let [b0, b1, b2, b3, b_eq, b_ne] = new_blocks(&mut f);
        let [pa, pb] = new_vals(&mut f, Ty::Ptr);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pa), (AbiReg::Gpr(1), Ty::Ptr, pb)];
        f.param_word_freeze.push((pa, 0x0F)); // words 0..4 proven dereferenceable & Freeze!
        f.param_word_freeze.push((pb, 0x0F));
        let build_stage = |f: &mut SsaFn, bb: BlockId, off: i32, next_bb: BlockId| {
            let [a, b] = new_vals(f, Ty::I64);
            if bb == b0 {
                f.blocks[bb.index()].insts.push(Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) });
                f.blocks[bb.index()].insts.push(Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) });
            }
            f.blocks[bb.index()].insts.push(Inst::Load { dst: a, ty: Ty::I64, ptr: pa, off });
            f.blocks[bb.index()].insts.push(Inst::Load { dst: b, ty: Ty::I64, ptr: pb, off });
            f.blocks[bb.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: a, rhs: b, then_bb: next_bb, else_bb: b_ne };
        };
        build_stage(&mut f, b0, 0, b1);
        build_stage(&mut f, b1, 8, b2);
        build_stage(&mut f, b2, 16, b3);
        build_stage(&mut f, b3, 24, b_eq);
        let [c1, c0] = new_vals(&mut f, Ty::I64);
        f.blocks[b_eq.index()].insts = vec![Inst::Const { dst: c1, ty: Ty::I64, val: 1 }];
        f.blocks[b_eq.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c1)]);
        f.blocks[b_ne.index()].insts = vec![Inst::Const { dst: c0, ty: Ty::I64, val: 0 }];
        f.blocks[b_ne.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c0)]);
        f.verify().unwrap();
        run(&mut f, 3);
        f.verify().unwrap();
        let n_vload = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::VecLoad { .. })).count();
        let n_vany = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::VecAnyTrue { .. })).count();
        let n_sload = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::Load { .. })).count();
        assert_eq!(n_vload, 4, "32B PartialEq must emit 4 VecLoads (2×V128): {}", crate::dump::text(&f));
        assert_eq!(n_vany, 1, "32B PartialEq must emit 1 VecAnyTrue: {}", crate::dump::text(&f));
        assert_eq!(n_sload, 0, "all 8 scalar Loads must be eliminated by DCE: {}", crate::dump::text(&f));
        assert!(f.blocks.len() <= 3, "4-stage PartialEq must collapse into 1 V128 compare block: {}", crate::dump::text(&f));
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            let ctx = concorde_gpu::MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 1, blocks: 4 }).unwrap();
            m.n_funcs = 1;
            m.names = vec!["_w108_eq32_v128".into()];
            let nf = crate::emit_a64::compile_fn(&f).expect("compile_fn");
            m.native_fns = vec![Some(nf)];
            let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let eq32: extern "C" fn(*const u8, *const u8) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w108_eq32_v128")).unwrap() as usize) };
            let a = [0xA5u8; 32];
            let mut b = a;
            assert_eq!(eq32(a.as_ptr(), b.as_ptr()), 1, "equal 32B structs must return 1");
            for byte_i in 0..32 {
                b[byte_i] ^= 0x01; // single-bit flip in byte `byte_i` (bit 0!)
                assert_eq!(eq32(a.as_ptr(), b.as_ptr()), 0, "single-bit mismatch at byte {byte_i} must return 0");
                b[byte_i] ^= 0x01;
            }
        }
    }

    #[test]
    fn wave108_gvn_pre_eliminates_diamond_and_loop_backedge_partial_redundancies() {
        let mut f = SsaFn::new(0, "_w108_gvn_pre".into());
        let [b0, b1, b2, m] = new_blocks(&mut f);
        let p = f.new_val(Ty::Ptr);
        let [flag, x1, y1, y2, ym, xm, res] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I64, flag)];
        f.param_readonly.insert(p);
        f.blocks[b0.index()].insts = vec![Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) }, Inst::Param { dst: flag, ty: Ty::I64, reg: AbiReg::Gpr(1) }];
        f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: flag, imm: 0, then_bb: b1, else_bb: b2 };
        f.blocks[b1.index()].insts = vec![Inst::Load { dst: x1, ty: Ty::I64, ptr: p, off: 8 }, Inst::IntBinImm { dst: y1, ty: Ty::I64, op: IntBinOp::Add, lhs: x1, imm: 10 }];
        f.blocks[b1.index()].term = Terminator::Jump(m);
        f.blocks[b2.index()].insts = vec![Inst::Const { dst: y2, ty: Ty::I64, val: 5 }];
        f.blocks[b2.index()].term = Terminator::Jump(m);
        f.blocks[m.index()].phis = vec![crate::ir::Phi { dst: ym, ty: Ty::I64, args: vec![(b1, y1), (b2, y2)] }];
        f.blocks[m.index()].insts = vec![Inst::Load { dst: xm, ty: Ty::I64, ptr: p, off: 8 }, Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Add, lhs: ym, rhs: xm }];
        f.blocks[m.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        f.verify().unwrap();
        let (dom, preds) = DomTree::compute_with_preds(&f);
        assert!(gvn_pre(&mut f, &dom, &preds), "GVN-PRE must fire on partially-redundant diamond readonly load!");
        f.verify().unwrap();
        assert!(!f.blocks[m.index()].insts.iter().any(|i| matches!(i, Inst::Load { .. })), "merge block `m` must have ZERO redundant Load after GVN-PRE: {}", crate::dump::text(&f));
        assert_eq!(f.blocks[b2.index()].insts.iter().filter(|i| matches!(i, Inst::Load { .. })).count(), 1, "missing pred `b2` must receive the single hoisted Load: {}", crate::dump::text(&f));
    }

    #[test]
    fn wave111_two_target_control_flow_switch_range_bitmask_and_shift_mask_instcombine_live_jit() {
        let mut f_vowel = SsaFn::new(0, "_w111_vowel_sw".into());
        let [b0, bt, bf] = new_blocks(&mut f_vowel);
        let (ch, out) = (f_vowel.new_val(Ty::I8), f_vowel.new_val(Ty::Ptr));
        let [c1, c0] = new_vals(&mut f_vowel, Ty::I64);
        f_vowel.params = vec![(AbiReg::Gpr(0), Ty::I8, ch), (AbiReg::Gpr(1), Ty::Ptr, out)];
        f_vowel.blocks[b0.index()].insts = vec![Inst::Param { dst: ch, ty: Ty::I8, reg: AbiReg::Gpr(0) }, Inst::Param { dst: out, ty: Ty::Ptr, reg: AbiReg::Gpr(1) }];
        f_vowel.blocks[b0.index()].term = Terminator::Switch {
            ty: Ty::I8,
            val: ch,
            default: bf,
            cases: vec![(b'a' as u64, bt), (b'e' as u64, bt), (b'i' as u64, bt), (b'o' as u64, bt), (b'u' as u64, bt)],
        };
        f_vowel.blocks[bt.index()].insts = vec![Inst::Const { dst: c1, ty: Ty::I64, val: 1 }, Inst::Store { ty: Ty::I64, ptr: out, off: 0, val: c1 }];
        f_vowel.blocks[bt.index()].term = Terminator::Ret(vec![]);
        f_vowel.blocks[bf.index()].insts = vec![Inst::Const { dst: c0, ty: Ty::I64, val: 0 }, Inst::Store { ty: Ty::I64, ptr: out, off: 0, val: c0 }];
        f_vowel.blocks[bf.index()].term = Terminator::Ret(vec![]);
        f_vowel.verify().unwrap();
        assert!(fold_const_switches(&mut f_vowel), "2-target vowel Switch must lower to bitmask!");
        f_vowel.verify().unwrap();
        assert!(!f_vowel.blocks.iter().any(|b| matches!(b.term, Terminator::Switch { .. })), "vowel Switch must be completely eliminated:\n{}", crate::dump::text(&f_vowel));
        let mut f_rng = SsaFn::new(1, "_w111_range_sw".into());
        let [r0, rt, rf] = new_blocks(&mut f_rng);
        let (rv, ro) = (f_rng.new_val(Ty::I64), f_rng.new_val(Ty::Ptr));
        let [r7, r3] = new_vals(&mut f_rng, Ty::I64);
        f_rng.params = vec![(AbiReg::Gpr(0), Ty::I64, rv), (AbiReg::Gpr(1), Ty::Ptr, ro)];
        f_rng.blocks[r0.index()].insts = vec![Inst::Param { dst: rv, ty: Ty::I64, reg: AbiReg::Gpr(0) }, Inst::Param { dst: ro, ty: Ty::Ptr, reg: AbiReg::Gpr(1) }];
        f_rng.blocks[r0.index()].term = Terminator::Switch { ty: Ty::I64, val: rv, default: rf, cases: vec![(10, rt), (11, rt), (12, rt), (13, rt), (14, rt)] };
        f_rng.blocks[rt.index()].insts = vec![Inst::Const { dst: r7, ty: Ty::I64, val: 7 }, Inst::Store { ty: Ty::I64, ptr: ro, off: 0, val: r7 }];
        f_rng.blocks[rt.index()].term = Terminator::Ret(vec![]);
        f_rng.blocks[rf.index()].insts = vec![Inst::Const { dst: r3, ty: Ty::I64, val: 3 }, Inst::Store { ty: Ty::I64, ptr: ro, off: 0, val: r3 }];
        f_rng.blocks[rf.index()].term = Terminator::Ret(vec![]);
        f_rng.verify().unwrap();
        assert!(fold_const_switches(&mut f_rng), "2-target contiguous Switch must lower to Sub+ULe!");
        f_rng.verify().unwrap();
        assert!(matches!(f_rng.blocks[0].term, Terminator::BrICmpImm { op: ICmpOp::ULe, imm: 4, .. }), "10..=14 Switch must lower to `(v - 10) <=u 4`:\n{}", crate::dump::text(&f_rng));
        let mut f_ic = SsaFn::new(2, "_w111_ic".into());
        let ib = f_ic.new_block();
        let [x, o1, a1, sr, sl, sl56, sr56, sh40, sh70, s1, s2, s3] = new_vals(&mut f_ic, Ty::I64);
        f_ic.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
        f_ic.blocks[ib.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: o1, ty: Ty::I64, op: IntBinOp::Or, lhs: x, imm: 0xF0 },
            Inst::IntBinImm { dst: a1, ty: Ty::I64, op: IntBinOp::And, lhs: o1, imm: 0x0F },
            Inst::IntBinImm { dst: sr, ty: Ty::I64, op: IntBinOp::LShr, lhs: x, imm: 3 },
            Inst::IntBinImm { dst: sl, ty: Ty::I64, op: IntBinOp::Shl, lhs: sr, imm: 3 },
            Inst::IntBinImm { dst: sl56, ty: Ty::I64, op: IntBinOp::Shl, lhs: x, imm: 56 },
            Inst::IntBinImm { dst: sr56, ty: Ty::I64, op: IntBinOp::LShr, lhs: sl56, imm: 56 },
            Inst::IntBinImm { dst: sh40, ty: Ty::I64, op: IntBinOp::Shl, lhs: x, imm: 40 },
            Inst::IntBinImm { dst: sh70, ty: Ty::I64, op: IntBinOp::Shl, lhs: sh40, imm: 30 },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: a1, rhs: sl },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: sr56 },
            Inst::IntBin { dst: s3, ty: Ty::I64, op: IntBinOp::Add, lhs: s2, rhs: sh70 },
        ];
        f_ic.blocks[ib.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s3)]);
        f_ic.verify().unwrap();
        run(&mut f_ic, 3);
        f_ic.verify().unwrap();
        assert!(!f_ic.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::Or | IntBinOp::Shl | IntBinOp::LShr, .. })), "all Or/Shl/LShr pairs must fold to single And masks & Const(0):\n{}", crate::dump::text(&f_ic));
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            let ctx = concorde_gpu::MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 3, blocks: 8 }).unwrap();
            m.n_funcs = 3;
            m.names = vec!["_w111_vowel_sw".into(), "_w111_range_sw".into(), "_w111_ic".into()];
            m.native_fns = vec![
                Some(crate::emit_a64::compile_fn(&f_vowel).expect("compile f_vowel")),
                Some(crate::emit_a64::compile_fn(&f_rng).expect("compile f_rng")),
                Some(crate::emit_a64::compile_fn(&f_ic).expect("compile f_ic")),
            ];
            let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let fn_vowel: extern "C" fn(u8, *mut u64) = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w111_vowel_sw")).unwrap() as usize) };
            let fn_rng: extern "C" fn(u64, *mut u64) = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w111_range_sw")).unwrap() as usize) };
            let fn_ic: extern "C" fn(u64) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w111_ic")).unwrap() as usize) };
            for b in 0u8..=255 {
                let mut got = 99u64;
                fn_vowel(b, &mut got);
                let exp = u64::from(matches!(b, b'a' | b'e' | b'i' | b'o' | b'u'));
                assert_eq!(got, exp, "vowel mismatch for byte {b}");
            }
            for v in [0u64, 9, 10, 12, 14, 15, 100, u64::MAX] {
                let mut got = 99u64;
                fn_rng(v, &mut got);
                assert_eq!(got, if (10..=14).contains(&v) { 7 } else { 3 }, "range mismatch for {v}");
            }
            for x in [0u64, 1, 7, 8, 0x1234_5678_9ABC_DEF7, u64::MAX] {
                let exp = (x & 0x0F).wrapping_add(x & !7).wrapping_add(x & 0xFF);
                assert_eq!(fn_ic(x), exp, "ic mismatch for {x:#x}");
            }
        }
    }

    #[test]
    fn wave114_instcombine_involution_absorption_cancellation_and_icmp_offset_fold_live_jit() {
        let mut f = SsaFn::new(0, "_w114_alg".into());
        let b0 = f.new_block();
        let [x, y, bs1, bs2, nt1, nt2, or_xy, abs_x, xr1, xr2, xp16, xp8, diff8, xp5] = new_vals(&mut f, Ty::I64);
        let (eq12, eq12_64, eq_xor) = (f.new_val(Ty::I8), f.new_val(Ty::I64), f.new_val(Ty::I8));
        let [eq_xor_64, s1, s2, s3, s4, s5, s6] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, y)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntUn { dst: bs1, ty: Ty::I64, op: IntUnOp::Bswap, src: x },
            Inst::IntUn { dst: bs2, ty: Ty::I64, op: IntUnOp::Bswap, src: bs1 },
            Inst::IntUn { dst: nt1, ty: Ty::I64, op: IntUnOp::Not, src: y },
            Inst::IntUn { dst: nt2, ty: Ty::I64, op: IntUnOp::Not, src: nt1 },
            Inst::IntBin { dst: or_xy, ty: Ty::I64, op: IntBinOp::Or, lhs: bs2, rhs: nt2 },
            Inst::IntBin { dst: abs_x, ty: Ty::I64, op: IntBinOp::And, lhs: or_xy, rhs: x },
            Inst::IntBin { dst: xr1, ty: Ty::I64, op: IntBinOp::Xor, lhs: x, rhs: y },
            Inst::IntBin { dst: xr2, ty: Ty::I64, op: IntBinOp::Xor, lhs: xr1, rhs: y },
            Inst::IntBinImm { dst: xp16, ty: Ty::I64, op: IntBinOp::Add, lhs: x, imm: 16 },
            Inst::IntBinImm { dst: xp8, ty: Ty::I64, op: IntBinOp::Add, lhs: x, imm: 8 },
            Inst::IntBin { dst: diff8, ty: Ty::I64, op: IntBinOp::Sub, lhs: xp16, rhs: xp8 },
            Inst::IntBinImm { dst: xp5, ty: Ty::I64, op: IntBinOp::Add, lhs: x, imm: 5 },
            Inst::ICmpImm { dst: eq12, ty: Ty::I64, op: ICmpOp::Eq, lhs: xp5, imm: 12 },
            Inst::ZExt { dst: eq12_64, dst_ty: Ty::I64, src_ty: Ty::I8, src: eq12 },
            Inst::ICmpImm { dst: eq_xor, ty: Ty::I64, op: ICmpOp::Eq, lhs: xr1, imm: 0 },
            Inst::ZExt { dst: eq_xor_64, dst_ty: Ty::I64, src_ty: Ty::I8, src: eq_xor },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: abs_x, rhs: xr2 },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: diff8 },
            Inst::IntBin { dst: s3, ty: Ty::I64, op: IntBinOp::Add, lhs: s2, rhs: eq12_64 },
            Inst::IntBin { dst: s4, ty: Ty::I64, op: IntBinOp::Add, lhs: s3, rhs: eq_xor_64 },
            Inst::IntBin { dst: s5, ty: Ty::I64, op: IntBinOp::Add, lhs: s4, rhs: nt2 },
            Inst::IntBin { dst: s6, ty: Ty::I64, op: IntBinOp::Add, lhs: s5, rhs: bs2 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s6)]);
        f.verify().unwrap();
        run(&mut f, 3);
        f.verify().unwrap();
        assert!(
            !f.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntUn { .. } | Inst::IntBin { op: IntBinOp::Xor | IntBinOp::Or | IntBinOp::And | IntBinOp::Sub, .. })),
            "all involutions, absorptions, xor/sub cancellations must vanish:\n{}",
            crate::dump::text(&f)
        );
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::ICmpImm { op: ICmpOp::Eq, imm: 7, .. })), "`(x + 5) == 12` must fold to `x == 7`:\n{}", crate::dump::text(&f));
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let jit = jit_load_natives(vec![("_w114_alg", crate::emit_a64::compile_fn(&f).expect("compile f"))]);
            let fn_alg: extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w114_alg")).unwrap() as usize) };
            for (xv, yv) in [(7u64, 7u64), (7, 9), (0, 0), (u64::MAX, 12345)] {
                let exp = xv.wrapping_mul(3).wrapping_add(yv).wrapping_add(8).wrapping_add(u64::from(xv == 7)).wrapping_add(u64::from(xv == yv));
                assert_eq!(fn_alg(xv, yv), exp, "alg({xv}, {yv}) mismatch");
            }
        }
    }

    #[test]
    fn wave115_range_check_fusion_partialeq_v128_tail_and_short_circuit_ifconvert_live_jit() {
        let mut f_eq = SsaFn::new(0, "w115_rec32_eq".into());
        let [b0, b1, b2, b3, b_miss] = new_blocks(&mut f_eq);
        let [p_a, p_b] = new_vals(&mut f_eq, Ty::Ptr);
        let [a0, b0v, a1, b1v, a2, b2v, a3, b3v] = new_vals(&mut f_eq, Ty::I64);
        let [eq3, z0] = new_vals(&mut f_eq, Ty::I8);
        f_eq.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_a), (AbiReg::Gpr(1), Ty::Ptr, p_b)];
        f_eq.param_word_freeze.push((p_a, 0b1111));
        f_eq.param_word_freeze.push((p_b, 0b1111));
        f_eq.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_a, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_b, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: a0, ty: Ty::I64, ptr: p_a, off: 0 },
            Inst::Load { dst: b0v, ty: Ty::I64, ptr: p_b, off: 0 },
        ];
        f_eq.blocks[b0.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: a0, rhs: b0v, then_bb: b1, else_bb: b_miss };
        f_eq.blocks[b1.index()].insts = vec![Inst::Load { dst: a1, ty: Ty::I64, ptr: p_a, off: 8 }, Inst::Load { dst: b1v, ty: Ty::I64, ptr: p_b, off: 8 }];
        f_eq.blocks[b1.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: a1, rhs: b1v, then_bb: b2, else_bb: b_miss };
        f_eq.blocks[b2.index()].insts = vec![Inst::Load { dst: a2, ty: Ty::I64, ptr: p_a, off: 16 }, Inst::Load { dst: b2v, ty: Ty::I64, ptr: p_b, off: 16 }];
        f_eq.blocks[b2.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: a2, rhs: b2v, then_bb: b3, else_bb: b_miss };
        f_eq.blocks[b3.index()].insts = vec![
            Inst::Load { dst: a3, ty: Ty::I64, ptr: p_a, off: 24 },
            Inst::Load { dst: b3v, ty: Ty::I64, ptr: p_b, off: 24 },
            Inst::ICmp { dst: eq3, ty: Ty::I64, op: ICmpOp::Eq, lhs: a3, rhs: b3v },
        ];
        f_eq.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, eq3)]);
        f_eq.blocks[b_miss.index()].insts = vec![Inst::Const { dst: z0, ty: Ty::I8, val: 0 }];
        f_eq.blocks[b_miss.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, z0)]);
        f_eq.verify().unwrap();
        run(&mut f_eq, 3);
        f_eq.verify().unwrap();
        assert_eq!(f_eq.blocks.len(), 1, "32B PartialEq must collapse into 1 block:\n{}", crate::dump::text(&f_eq));
        let n_vloads = f_eq.blocks[0].insts.iter().filter(|i| matches!(i, Inst::VecLoad { .. })).count();
        assert_eq!(n_vloads, 4, "32B PartialEq must emit 4 VecLoad (2× V128 per ptr):\n{}", crate::dump::text(&f_eq) );
        assert!(f_eq.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecAnyTrue { .. })), "32B PartialEq must emit VecAnyTrue:\n{}", crate::dump::text(&f_eq));
        let mut f_flt = SsaFn::new(1, "w115_filter".into());
        let [h0, h1, h2, h3, h4, body, merge] = new_blocks(&mut f_flt);
        let [x, y, fl] = new_vals(&mut f_flt, Ty::I32);
        let [sum0, cnt0] = new_vals(&mut f_flt, Ty::I64);
        let [fl_m, xy] = new_vals(&mut f_flt, Ty::I32);
        let [x64, y64, prod, sum1, cnt1, sum_phi, cnt_phi, cnt_sh, out_v] = new_vals(&mut f_flt, Ty::I64);
        f_flt.params = vec![(AbiReg::Gpr(0), Ty::I32, x), (AbiReg::Gpr(1), Ty::I32, y), (AbiReg::Gpr(2), Ty::I32, fl), (AbiReg::Gpr(3), Ty::I64, sum0), (AbiReg::Gpr(4), Ty::I64, cnt0)];
        f_flt.blocks[h0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I32, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: y, ty: Ty::I32, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: fl, ty: Ty::I32, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: sum0, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Param { dst: cnt0, ty: Ty::I64, reg: AbiReg::Gpr(4) },
        ];
        f_flt.blocks[h0.index()].term = Terminator::BrICmpImm { ty: Ty::I32, op: ICmpOp::UGe, lhs: x, imm: 10, then_bb: h1, else_bb: merge };
        f_flt.blocks[h1.index()].term = Terminator::BrICmpImm { ty: Ty::I32, op: ICmpOp::ULe, lhs: x, imm: 200, then_bb: h2, else_bb: merge };
        f_flt.blocks[h2.index()].term = Terminator::BrICmpImm { ty: Ty::I32, op: ICmpOp::Ne, lhs: y, imm: 0, then_bb: h3, else_bb: merge };
        f_flt.blocks[h3.index()].insts = vec![Inst::IntBinImm { dst: fl_m, ty: Ty::I32, op: IntBinOp::And, lhs: fl, imm: 0x14 }];
        f_flt.blocks[h3.index()].term = Terminator::BrICmpImm { ty: Ty::I32, op: ICmpOp::Eq, lhs: fl_m, imm: 0x04, then_bb: h4, else_bb: merge };
        f_flt.blocks[h4.index()].insts = vec![Inst::IntBin { dst: xy, ty: Ty::I32, op: IntBinOp::Xor, lhs: x, rhs: y }];
        f_flt.blocks[h4.index()].term = Terminator::BrICmpImm { ty: Ty::I32, op: ICmpOp::UGt, lhs: xy, imm: 7, then_bb: body, else_bb: merge };
        f_flt.blocks[body.index()].insts = vec![
            Inst::ZExt { dst: x64, dst_ty: Ty::I64, src_ty: Ty::I32, src: x },
            Inst::ZExt { dst: y64, dst_ty: Ty::I64, src_ty: Ty::I32, src: y },
            Inst::IntBin { dst: prod, ty: Ty::I64, op: IntBinOp::Mul, lhs: x64, rhs: y64 },
            Inst::IntBin { dst: sum1, ty: Ty::I64, op: IntBinOp::Add, lhs: sum0, rhs: prod },
            Inst::IntBinImm { dst: cnt1, ty: Ty::I64, op: IntBinOp::Add, lhs: cnt0, imm: 1 },
        ];
        f_flt.blocks[body.index()].term = Terminator::Jump(merge);
        f_flt.blocks[merge.index()].phis = vec![
            Phi { dst: sum_phi, ty: Ty::I64, args: vec![(h0, sum0), (h1, sum0), (h2, sum0), (h3, sum0), (h4, sum0), (body, sum1)] },
            Phi { dst: cnt_phi, ty: Ty::I64, args: vec![(h0, cnt0), (h1, cnt0), (h2, cnt0), (h3, cnt0), (h4, cnt0), (body, cnt1)] },
        ];
        f_flt.blocks[merge.index()].insts = vec![
            Inst::IntBinImm { dst: cnt_sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: cnt_phi, imm: 32 },
            Inst::IntBin { dst: out_v, ty: Ty::I64, op: IntBinOp::Xor, lhs: sum_phi, rhs: cnt_sh },
        ];
        f_flt.blocks[merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out_v)]);
        f_flt.verify().unwrap();
        run(&mut f_flt, 3);
        f_flt.verify().unwrap();
        assert_eq!(f_flt.blocks.len(), 1, "5-condition short-circuit filter must collapse into 1 branchless block:\n{}", crate::dump::text(&f_flt));
        assert!(f_flt.blocks[0].insts.iter().any(|i| matches!(i, Inst::ICmpImm { op: ICmpOp::ULe, imm: 190, .. })), "`x >= 10 && x <= 200` must fuse into `(x - 10) <=u 190`:\n{}", crate::dump::text(&f_flt));
        let n_sels = f_flt.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Select { .. })).count();
        assert_eq!(n_sels, 2, "must emit exactly 2 Selects (1 per Phi, no nested csel):\n{}", crate::dump::text(&f_flt));
        let mut f_s = SsaFn::new(2, "w115_signed_rng".into());
        let sb0 = f_s.new_block();
        let sv = f_s.new_val(Ty::I32);
        let [c_lo, c_hi, c_and] = new_vals(&mut f_s, Ty::I8);
        let [v_t, v_f, s_in, s_out] = new_vals(&mut f_s, Ty::I64);
        let c_ne0 = f_s.new_val(Ty::I8);
        f_s.params = vec![(AbiReg::Gpr(0), Ty::I32, sv), (AbiReg::Gpr(1), Ty::I64, v_t), (AbiReg::Gpr(2), Ty::I64, v_f)];
        f_s.blocks[sb0.index()].insts = vec![
            Inst::Param { dst: sv, ty: Ty::I32, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: v_t, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: v_f, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::ICmpImm { dst: c_lo, ty: Ty::I32, op: ICmpOp::SGe, lhs: sv, imm: (-10i32 as u32) as u64 },
            Inst::ICmpImm { dst: c_hi, ty: Ty::I32, op: ICmpOp::SLe, lhs: sv, imm: 10 },
            Inst::IntBin { dst: c_and, ty: Ty::I8, op: IntBinOp::And, lhs: c_lo, rhs: c_hi },
            Inst::ICmpImm { dst: c_ne0, ty: Ty::I32, op: ICmpOp::Ne, lhs: sv, imm: 0 },
            Inst::Select { dst: s_in, ty: Ty::I64, cond: c_ne0, tval: v_t, fval: v_f },
            Inst::Select { dst: s_out, ty: Ty::I64, cond: c_and, tval: s_in, fval: v_f },
        ];
        f_s.blocks[sb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s_out)]);
        f_s.verify().unwrap();
        run(&mut f_s, 3);
        f_s.verify().unwrap();
        assert!(f_s.blocks[0].insts.iter().any(|i| matches!(i, Inst::ICmpImm { op: ICmpOp::ULe, imm: 20, .. })), "signed `-10 <=s s <=s 10` must fold to `(s - (-10)) <=u 20`:\n{}", crate::dump::text(&f_s));
        assert_eq!(f_s.blocks[0].insts.iter().filter(|i| matches!(i, Inst::Select { .. })).count(), 1, "nested Select(c1, Select(c2, t, f), f) must collapse to 1 Select:\n{}", crate::dump::text(&f_s));
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            let ctx = concorde_gpu::MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 3, blocks: 8 }).unwrap();
            m.n_funcs = 3;
            m.names = vec!["_w115_eq".into(), "_w115_flt".into(), "_w115_srng".into()];
            m.native_fns = vec![
                Some(crate::emit_a64::compile_fn(&f_eq).expect("compile f_eq")),
                Some(crate::emit_a64::compile_fn(&f_flt).expect("compile f_flt")),
                Some(crate::emit_a64::compile_fn(&f_s).expect("compile f_s")),
            ];
            let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let fn_eq: extern "C" fn(*const [u64; 4], *const [u64; 4]) -> u8 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w115_eq")).unwrap() as usize) };
            let fn_flt: extern "C" fn(u32, u32, u32, u64, u64) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w115_flt")).unwrap() as usize) };
            let fn_srng: extern "C" fn(i32, u64, u64) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w115_srng")).unwrap() as usize) };
            let base = [0x1111u64, 0x2222, 0x3333, 0x4444];
            assert_eq!(fn_eq(&base, &base), 1);
            for lane in 0..4 {
                let mut diff = base;
                diff[lane] ^= 1;
                assert_eq!(fn_eq(&base, &diff), 0, "lane {lane} mismatch must return 0");
            }
            for (xv, yv, fv) in [
                (10u32, 1u32, 0x04u32),
                (200, 199, 0x04),
                (9, 1, 0x04),
                (201, 1, 0x04),
                (50, 0, 0x04),
                (50, 1, 0x14),
                (10, 13, 0x04),
                (100, 5, 0xFF04),
            ] {
                let pass = xv >= 10 && xv <= 200 && yv != 0 && (fv & 0x14) == 0x04 && (xv ^ yv) > 7;
                let s = if pass { 1000u64 + (xv as u64) * (yv as u64) } else { 1000 };
                let c = if pass { 43u64 } else { 42 };
                assert_eq!(fn_flt(xv, yv, fv, 1000, 42), s ^ (c << 32), "flt({xv},{yv},{fv})");
            }
            for sv_i in [-11i32, -10, -1, 0, 1, 10, 11, i32::MIN, i32::MAX] {
                let exp = if (-10..=10).contains(&sv_i) && sv_i != 0 { 777u64 } else { 888u64 };
                assert_eq!(fn_srng(sv_i, 777, 888), exp, "srng({sv_i})");
            }
        }
    }

    #[test]
    fn wave117_fold_eq_chains_select_tail_and_preheader_addimm_v128_live_jit() {
        let mut f = SsaFn::new(0, "_w117_eq_sel_tail".into());
        let [b_pre, b0, b1, b2, b3, b_merge] = new_blocks(&mut f);
        let [pa, pb] = new_vals(&mut f, Ty::Ptr);
        let [hits, bonus] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pa), (AbiReg::Gpr(1), Ty::Ptr, pb), (AbiReg::Gpr(2), Ty::I64, hits), (AbiReg::Gpr(3), Ty::I64, bonus)];
        f.param_word_freeze.push((pa, 0b1111));
        f.param_word_freeze.push((pb, 0b1111));
        let [pb8, pb16, pb24] = new_vals(&mut f, Ty::Ptr);
        f.blocks[b_pre.index()].insts = vec![
            Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: hits, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: bonus, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::IntBinImm { dst: pb8, ty: Ty::Ptr, op: IntBinOp::Add, lhs: pb, imm: 8 },
            Inst::IntBinImm { dst: pb16, ty: Ty::Ptr, op: IntBinOp::Add, lhs: pb, imm: 16 },
            Inst::IntBinImm { dst: pb24, ty: Ty::Ptr, op: IntBinOp::Add, lhs: pb, imm: 24 },
        ];
        f.blocks[b_pre.index()].term = Terminator::Jump(b0);
        let (a0, t0) = (f.new_val(Ty::I64), f.new_val(Ty::I64));
        f.blocks[b0.index()].insts = vec![Inst::Load { dst: a0, ty: Ty::I64, ptr: pa, off: 0 }, Inst::Load { dst: t0, ty: Ty::I64, ptr: pb, off: 0 }];
        f.blocks[b0.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: a0, rhs: t0, then_bb: b1, else_bb: b_merge };
        let (a1, t1) = (f.new_val(Ty::I64), f.new_val(Ty::I64));
        f.blocks[b1.index()].insts = vec![Inst::Load { dst: a1, ty: Ty::I64, ptr: pa, off: 8 }, Inst::Load { dst: t1, ty: Ty::I64, ptr: pb8, off: 0 }];
        f.blocks[b1.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: a1, rhs: t1, then_bb: b2, else_bb: b_merge };
        let (a2, t2) = (f.new_val(Ty::I64), f.new_val(Ty::I64));
        f.blocks[b2.index()].insts = vec![Inst::Load { dst: a2, ty: Ty::I64, ptr: pa, off: 16 }, Inst::Load { dst: t2, ty: Ty::I64, ptr: pb16, off: 0 }];
        f.blocks[b2.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: a2, rhs: t2, then_bb: b3, else_bb: b_merge };
        let (a3, t3, eq3, hit_v, sel_v) = (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I8), f.new_val(Ty::I64), f.new_val(Ty::I64));
        f.blocks[b3.index()].insts = vec![
            Inst::Load { dst: a3, ty: Ty::I64, ptr: pa, off: 24 },
            Inst::Load { dst: t3, ty: Ty::I64, ptr: pb24, off: 0 },
            Inst::ICmp { dst: eq3, ty: Ty::I64, op: ICmpOp::Eq, lhs: a3, rhs: t3 },
            Inst::IntBin { dst: hit_v, ty: Ty::I64, op: IntBinOp::Add, lhs: hits, rhs: bonus },
            Inst::Select { dst: sel_v, ty: Ty::I64, cond: eq3, tval: hit_v, fval: hits },
        ];
        f.blocks[b3.index()].term = Terminator::Jump(b_merge);
        let res_phi = f.new_val(Ty::I64);
        f.blocks[b_merge.index()].phis = vec![Phi { dst: res_phi, ty: Ty::I64, args: vec![(b0, hits), (b1, hits), (b2, hits), (b3, sel_v)] }];
        f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res_phi)]);
        f.verify().unwrap();
        run(&mut f, 3);
        crate::sccp::run(&mut f);
        run(&mut f, 3);
        f.verify().unwrap();
        let n_vloads: usize = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::VecLoad { .. })).count();
        let has_any_true = f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::VecAnyTrue { .. }));
        assert!(n_vloads >= 4 && has_any_true, "4-field Select-tail eq chain with preheader AddImm ptrs must lower to 2× V128 (4 VecLoad + VecAnyTrue):\n{}", crate::dump::text(&f));
        assert_eq!(f.blocks.len(), 1, "all 4 eq blocks must collapse into 1 branchless block:\n{}", crate::dump::text(&f));
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let jit = jit_load_natives(vec![("_w117_eq_sel_tail", crate::emit_a64::compile_fn(&f).expect("compile _w117_eq_sel_tail"))]);
            let f_jit: extern "C" fn(*const [u64; 4], *const [u64; 4], u64, u64) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w117_eq_sel_tail")).unwrap() as usize) };
            let a = [0x1111u64, 0x2222, 0x3333, 0x4444];
            assert_eq!(f_jit(&a, &a, 100, 77), 177);
            for lane in 0..4 {
                let mut b = a;
                b[lane] ^= 1;
                assert_eq!(f_jit(&a, &b, 100, 77), 100, "lane {lane} mismatch must return miss_val 100");
            }
        }
    }

    /// Wave 119 (#B): Dominating `Switch`, `BrICmp`, and `BrIf(And/Or)` branch-correlated value narrowing
    /// eliminates redundant null/`Option`-tag checks (`BrICmpImm(Eq, x, 0)`, `Switch(0 -> None)`) and executes
    /// bit-exact on Apple Silicon `MAP_JIT`!
    #[test]
    fn wave119_branch_correlated_switch_bricmp_brif_nonzero_narrowing_live_jit() {
        let mut f = SsaFn::new(0, "_w119_branch_narrow".into());
        let [b_entry, b_nz, b_cmp, b_gt, b_or, b_ok, b_ret, b_zero, b_trap] = new_blocks(&mut f);
        let [tag, a, b] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, tag), (AbiReg::Gpr(1), Ty::I64, a), (AbiReg::Gpr(2), Ty::I64, b)];
        f.blocks[b_entry.index()].insts = vec![
            Inst::Param { dst: tag, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        ];
        f.blocks[b_entry.index()].term = Terminator::Switch { ty: Ty::I64, val: tag, cases: vec![(0, b_zero)], default: b_nz };
        f.blocks[b_nz.index()].term = Terminator::Switch { ty: Ty::I64, val: tag, cases: vec![(0, b_trap)], default: b_cmp };
        f.blocks[b_cmp.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::UGt, lhs: a, rhs: b, then_bb: b_gt, else_bb: b_zero };
        f.blocks[b_gt.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: a, imm: 0, then_bb: b_trap, else_bb: b_or };
        let [c1, c2, cor] = new_vals(&mut f, Ty::I8);
        f.blocks[b_or.index()].insts = vec![
            Inst::ICmpImm { dst: c1, ty: Ty::I64, op: ICmpOp::Eq, lhs: b, imm: 0 },
            Inst::ICmpImm { dst: c2, ty: Ty::I64, op: ICmpOp::Eq, lhs: tag, imm: 0 },
            Inst::IntBin { dst: cor, ty: Ty::I8, op: IntBinOp::Or, lhs: c1, rhs: c2 },
        ];
        f.blocks[b_or.index()].term = Terminator::BrIf { cond: cor, then_bb: b_zero, else_bb: b_ok };
        f.blocks[b_ok.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: b, imm: 0, then_bb: b_trap, else_bb: b_ret };
        let [s1, s2] = new_vals(&mut f, Ty::I64);
        f.blocks[b_ret.index()].insts = vec![Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: tag, rhs: a }, Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: b }];
        f.blocks[b_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s2)]);
        let z = f.new_val(Ty::I64);
        f.blocks[b_zero.index()].insts = vec![Inst::Const { dst: z, ty: Ty::I64, val: 0 }];
        f.blocks[b_zero.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z)]);
        f.blocks[b_trap.index()].term = Terminator::Trap;
        f.verify().unwrap();
        run(&mut f, 3);
        f.verify().unwrap();
        let has_trap = f.blocks.iter().any(|blk| matches!(blk.term, Terminator::Trap));
        assert!(!has_trap, "all 3 redundant null/Option-tag Trap branches must be eliminated via Switch/BrICmp/BrIf narrowing:\n{}", crate::dump::text(&f));
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let jit = jit_load_natives(vec![("_w119_branch_narrow", crate::emit_a64::compile_fn(&f).expect("compile _w119_branch_narrow"))]);
            let f_jit: extern "C" fn(u64, u64, u64) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w119_branch_narrow")).unwrap() as usize) };
            assert_eq!(f_jit(0, 10, 5), 0);
            assert_eq!(f_jit(3, 5, 10), 0);
            assert_eq!(f_jit(3, 10, 0), 0);
            assert_eq!(f_jit(3, 10, 5), 18);
            assert_eq!(f_jit(7, 100, 42), 149);
        }
    }

    /// Wave 120 (#B, `#2852` §3): Exact `struct32_eq_scan` shape where field 0 (`a == ta`, with `ta` loaded locally)
    /// precedes an already-folded 5-inst 3-field block (`((b^tb)|(c^tc)|(d^td)) == 0`, with `tb/tc/td` hoisted to
    /// preheader and `b1.index() < b0.index()`). `fold_eq_chains_to_xor_or` (RPO + 12-inst cap) MUST fold field 0
    /// together with fields 1..3, and `vectorize_eq_xor_or_to_v128` (mixed local+hoisted `PtrVsRegs`) MUST emit
    /// `2× V128` (`VecLoad(0) + VecLoad(16) + VecXor + VecOr + VecAnyTrue`) directly — verified live on Apple Silicon!
    #[test]
    fn wave120_struct32_field0_folds_with_pre_folded_bcd_into_2x_v128_live_jit() {
        let mut f = SsaFn::new(0, "_w120_struct32_f0_v128".into());
        let b_pre = f.new_block();
        let [b_bcd, b_a, b_hit, b_merge] = new_blocks(&mut f);
        let [elem, tgt] = new_vals(&mut f, Ty::Ptr);
        let base_hits = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, elem), (AbiReg::Gpr(1), Ty::Ptr, tgt), (AbiReg::Gpr(2), Ty::I64, base_hits)];
        let [tb, tc, td] = new_vals(&mut f, Ty::I64);
        f.blocks[b_pre.index()].insts = vec![
            Inst::Param { dst: elem, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: tgt, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: base_hits, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Load { dst: tb, ty: Ty::I64, ptr: tgt, off: 8 },
            Inst::Load { dst: tc, ty: Ty::I64, ptr: tgt, off: 16 },
            Inst::Load { dst: td, ty: Ty::I64, ptr: tgt, off: 24 },
        ];
        f.blocks[b_pre.index()].term = Terminator::Jump(b_a);
        let [ea, eb, ec, ed, ta] = new_vals(&mut f, Ty::I64);
        f.blocks[b_a.index()].insts = vec![
            Inst::Load { dst: ea, ty: Ty::I64, ptr: elem, off: 0 },
            Inst::Load { dst: eb, ty: Ty::I64, ptr: elem, off: 8 },
            Inst::Load { dst: ec, ty: Ty::I64, ptr: elem, off: 16 },
            Inst::Load { dst: ed, ty: Ty::I64, ptr: elem, off: 24 },
            Inst::Load { dst: ta, ty: Ty::I64, ptr: tgt, off: 0 },
        ];
        f.blocks[b_a.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: ea, rhs: ta, then_bb: b_bcd, else_bb: b_merge };
        let [xb, xc, xd, o1, o2] = new_vals(&mut f, Ty::I64);
        f.blocks[b_bcd.index()].insts = vec![
            Inst::IntBin { dst: xb, ty: Ty::I64, op: IntBinOp::Xor, lhs: eb, rhs: tb },
            Inst::IntBin { dst: xc, ty: Ty::I64, op: IntBinOp::Xor, lhs: ec, rhs: tc },
            Inst::IntBin { dst: xd, ty: Ty::I64, op: IntBinOp::Xor, lhs: ed, rhs: td },
            Inst::IntBin { dst: o1, ty: Ty::I64, op: IntBinOp::Or, lhs: xb, rhs: xc },
            Inst::IntBin { dst: o2, ty: Ty::I64, op: IntBinOp::Or, lhs: o1, rhs: xd },
        ];
        f.blocks[b_bcd.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: o2, imm: 0, then_bb: b_hit, else_bb: b_merge };
        let hits_plus = f.new_val(Ty::I64);
        f.blocks[b_hit.index()].insts = vec![Inst::IntBinImm { dst: hits_plus, ty: Ty::I64, op: IntBinOp::Add, lhs: base_hits, imm: 1 }];
        f.blocks[b_hit.index()].term = Terminator::Jump(b_merge);
        let res = f.new_val(Ty::I64);
        f.blocks[b_merge.index()].phis = vec![Phi { dst: res, ty: Ty::I64, args: vec![(b_a, base_hits), (b_bcd, base_hits), (b_hit, hits_plus)] }];
        f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        f.verify().unwrap();
        assert!(fold_eq_chains_and_v128(&mut f));
        f.verify().unwrap();
        let n_vloads: usize = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::VecLoad {.. })).count();
        let has_any_true = f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::VecAnyTrue { .. }));
        let has_scalar_bricmp = f.blocks.iter().any(|b| matches!(b.term, Terminator::BrICmp { .. }));
        assert!(n_vloads >= 2 && has_any_true && !has_scalar_bricmp, "field 0 must fold with 5-inst bcd into 2× V128 (VecLoad×2 + VecAnyTrue, 0 scalar BrICmp):\n{}", crate::dump::text(&f));
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let jit = jit_load_natives(vec![("_w120_struct32_f0_v128", crate::emit_a64::compile_fn(&f).expect("compile _w120_struct32_f0_v128"))]);
            let f_jit: extern "C" fn(*const [u64; 4], *const [u64; 4], u64) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w120_struct32_f0_v128")).unwrap() as usize) };
            let a = [11u64, 22, 33, 44];
            assert_eq!(f_jit(&a, &a, 100), 101);
            for lane in 0..4 {
                let mut b = a;
                b[lane] ^= 1;
                assert_eq!(f_jit(&a, &b, 100), 100, "lane {lane} mismatch must return 100");
            }
        }
    }

    /// Wave 122 (`#2925` §2): Two-operand known-bits & range-disjoint `ICmp`/`BrICmp` folding,
    /// known-zero `SExt -> ZExt` & `ZExt(Trunc)` elimination, AND `Add(x, ZExt(ICmp))` / `Select(Xor(c, 1), x, x+1)`
    /// canonicalization into `Select(c, x+1, x)` (ARM64 `csinc` / x86_64 `adc`) — verified live on Apple Silicon!
    #[test]
    fn wave122_known_bits_icmp2_zext_sext_and_select_csinc_canon_live_jit() {
        let mut f = SsaFn::new(0, "_w122_kb_csinc".into());
        let [b0, b_ok, b_trap] = new_blocks(&mut f);
        let [x, y, acc] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, y), (AbiReg::Gpr(2), Ty::I64, acc)];
        let [even_x, odd_y, lo, hi] = new_vals(&mut f, Ty::I64);
        let eq_disj = f.new_val(Ty::I8);
        let [eq_z, low8] = new_vals(&mut f, Ty::I64);
        let (t8, z8, cmp_gt) = (f.new_val(Ty::I8), f.new_val(Ty::I64), f.new_val(Ty::I8));
        let [cmp_z, acc1, acc2, acc3] = new_vals(&mut f, Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: acc, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::IntBinImm { dst: even_x, ty: Ty::I64, op: IntBinOp::And, lhs: x, imm: !1u64 },
            Inst::IntBinImm { dst: odd_y, ty: Ty::I64, op: IntBinOp::Or, lhs: y, imm: 1u64 },
            Inst::IntBinImm { dst: lo, ty: Ty::I64, op: IntBinOp::And, lhs: x, imm: 7 },
            Inst::IntBinImm { dst: hi, ty: Ty::I64, op: IntBinOp::Or, lhs: y, imm: 8 },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: even_x, rhs: odd_y, then_bb: b_trap, else_bb: b_ok };
        f.blocks[b_ok.index()].insts = vec![
            Inst::ICmp { dst: eq_disj, ty: Ty::I64, op: ICmpOp::Eq, lhs: lo, rhs: hi },
            Inst::ZExt { dst: eq_z, dst_ty: Ty::I64, src_ty: Ty::I8, src: eq_disj },
            Inst::IntBinImm { dst: low8, ty: Ty::I64, op: IntBinOp::And, lhs: x, imm: 0x7F },
            Inst::Trunc { dst: t8, dst_ty: Ty::I8, src_ty: Ty::I64, src: low8 },
            Inst::SExt { dst: z8, dst_ty: Ty::I64, src_ty: Ty::I8, src: t8 },
            Inst::ICmp { dst: cmp_gt, ty: Ty::I64, op: ICmpOp::UGt, lhs: x, rhs: y },
            Inst::ZExt { dst: cmp_z, dst_ty: Ty::I64, src_ty: Ty::I8, src: cmp_gt },
            Inst::IntBin { dst: acc1, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: cmp_z },
            Inst::IntBin { dst: acc2, ty: Ty::I64, op: IntBinOp::Add, lhs: acc1, rhs: z8 },
            Inst::IntBin { dst: acc3, ty: Ty::I64, op: IntBinOp::Add, lhs: acc2, rhs: eq_z },
        ];
        f.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc3)]);
        f.blocks[b_trap.index()].term = Terminator::Trap;
        f.verify().unwrap();
        run(&mut f, 3);
        crate::sccp::run(&mut f);
        run(&mut f, 3);
        f.verify().unwrap();
        assert!(!f.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)), "range-disjoint BrICmp(ULt, x&7, y|8) must fold away Trap:\n{}", crate::dump::text(&f));
        assert!(!f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::SExt { .. } | Inst::ZExt { .. })), "known-zero SExt(Trunc(x&0x7F)) and Add(acc, ZExt(ICmp)) must both eliminate SExt/ZExt:\n{}", crate::dump::text(&f));
        assert!(f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::Select { .. })), "Add(acc, ZExt(ICmp)) must canonicalize to Select(ICmp, acc+1, acc) for csinc/adc:\n{}", crate::dump::text(&f));
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let jit = jit_load_natives(vec![("_w122_kb_csinc", crate::emit_a64::compile_fn(&f).expect("compile _w122_kb_csinc"))]);
            let f_jit: extern "C" fn(u64, u64, u64) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w122_kb_csinc")).unwrap() as usize) };
            assert_eq!(f_jit(10, 5, 100), 100 + 1 + 10);
            assert_eq!(f_jit(5, 10, 100), 100 + 0 + 5);
            assert_eq!(f_jit(0x1FF, 0x100, 50), 50 + 1 + 0x7F);
        }
    }

    /// Wave 126 (`#3083` §8): Exact `known_bits_add`/`known_bits_sub`/`AShr`/`URem`/`SExt`/`Clz`/`StackAddr`
    /// alignment propagation in `prune_dom_known_bits` + live ARM64 `MAP_JIT`!
    #[test]
    fn wave126_exact_known_bits_add_sub_ashr_sext_urem_clz_stack_align_live_jit() {
        let mut f = SsaFn::new(0, "_w126_kb_exact".into());
        let [b0, b_ok, b_trap] = new_blocks(&mut f);
        let [x, y] = new_vals(&mut f, Ty::I64);
        f.params.extend([(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, y)]);
        let slot = f.new_slot(32, 16, 0);
        let [sp, sp8] = new_vals(&mut f, Ty::Ptr);
        let [sp8_i, misalign, x6, y6, sum6, sum_ovf, rem5, rem_hi, clz_x, clz_hi, bad1, bad2, bad3, out1, out2] = new_vals(&mut f, Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, reg: AbiReg::Gpr(0), ty: Ty::I64 },
            Inst::Param { dst: y, reg: AbiReg::Gpr(1), ty: Ty::I64 },
            Inst::StackAddr { dst: sp, slot, off: 0 },
            Inst::IntBinImm { dst: sp8, ty: Ty::Ptr, op: IntBinOp::Add, lhs: sp, imm: 8 },
            Inst::Bitcast { dst: sp8_i, dst_ty: Ty::I64, src: sp8 },
            Inst::IntBinImm { dst: misalign, ty: Ty::I64, op: IntBinOp::And, lhs: sp8_i, imm: 7 },
            Inst::IntBinImm { dst: x6, ty: Ty::I64, op: IntBinOp::And, lhs: x, imm: 0x3F },
            Inst::IntBinImm { dst: y6, ty: Ty::I64, op: IntBinOp::And, lhs: y, imm: 0x3F },
            Inst::IntBin { dst: sum6, ty: Ty::I64, op: IntBinOp::Add, lhs: x6, rhs: y6 },
            Inst::IntBinImm { dst: sum_ovf, ty: Ty::I64, op: IntBinOp::And, lhs: sum6, imm: 0x80 },
            Inst::IntBinImm { dst: rem5, ty: Ty::I64, op: IntBinOp::URem, lhs: x, imm: 5 },
            Inst::IntBinImm { dst: rem_hi, ty: Ty::I64, op: IntBinOp::And, lhs: rem5, imm: !7u64 },
            Inst::IntUn { dst: clz_x, ty: Ty::I64, op: IntUnOp::Clz, src: x },
            Inst::IntBinImm { dst: clz_hi, ty: Ty::I64, op: IntBinOp::And, lhs: clz_x, imm: !0x7Fu64 },
            Inst::IntBin { dst: bad1, ty: Ty::I64, op: IntBinOp::Or, lhs: misalign, rhs: sum_ovf },
            Inst::IntBin { dst: bad2, ty: Ty::I64, op: IntBinOp::Or, lhs: bad1, rhs: rem_hi },
            Inst::IntBin { dst: bad3, ty: Ty::I64, op: IntBinOp::Or, lhs: bad2, rhs: clz_hi },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmpImm { op: ICmpOp::Ne, ty: Ty::I64, lhs: bad3, imm: 0, then_bb: b_trap, else_bb: b_ok };
        f.blocks[b_ok.index()].insts = vec![Inst::IntBin { dst: out1, ty: Ty::I64, op: IntBinOp::Add, lhs: sum6, rhs: rem5 }, Inst::IntBin { dst: out2, ty: Ty::I64, op: IntBinOp::Add, lhs: out1, rhs: clz_x }];
        f.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out2)]);
        f.blocks[b_trap.index()].term = Terminator::Trap;
        f.verify().unwrap();
        run(&mut f, 3);
        crate::sccp::run(&mut f);
        run(&mut f, 3);
        f.verify().unwrap();
        assert!(!f.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)), "all 4 exact known-bits invariants must fold `bad3 == 0` and eliminate Trap:\n{}", crate::dump::text(&f));
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let jit = jit_load_natives(vec![("_w126_kb_exact", crate::emit_a64::compile_fn(&f).expect("compile _w126_kb_exact"))]);
            let f_jit: extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w126_kb_exact")).unwrap() as usize) };
            for (a, b) in [(0u64, 0u64), (17, 63), (0x1234_5678, 0xFFFF), (u64::MAX, u64::MAX)] {
                let want = (a & 0x3F) + (b & 0x3F) + (a % 5) + (a.leading_zeros() as u64);
                assert_eq!(f_jit(a, b), want, "a={a} b={b}");
            }
        }
    }

    /// Wave 127 (`#3186 §3`): `fold_split_word_phi_repack` (and all other `gvn` block-tail push passes)
    /// must NEVER append instructions after an unwinding `Inst::Call(lpad: Some(..))`, preserving `SsaFn::verify()`!
    #[test]
    fn wave127_gvn_never_pushes_insts_after_unwinding_call_in_pred_or_head() {
        let mut f = SsaFn::new(0, "_w127_split_phi_unw_pred".into());
        let [b0, b_unw, b_split, b_merge, b_lp] = new_blocks(&mut f);
        let [cond, x64] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, cond), (AbiReg::Gpr(1), Ty::I64, x64)];
        f.blocks[b0.index()].insts = vec![Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(0) }, Inst::Param { dst: x64, ty: Ty::I64, reg: AbiReg::Gpr(1) }];
        f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: cond, imm: 0, then_bb: b_unw, else_bb: b_split };
        let [lo1, hi1] = new_vals(&mut f, Ty::I32);
        f.blocks[b_unw.index()].insts = vec![Inst::Call(Box::new(crate::ir::CallInfo {
            target: CallTarget::Ext(0),
            args: vec![(AbiReg::Gpr(0), Ty::I64, x64)],
            rets: vec![(AbiReg::Gpr(0), Ty::I32, lo1), (AbiReg::Gpr(1), Ty::I32, hi1)],
            lpad: Some(b_lp),
            lpad_catch: false,
        }))];
        f.blocks[b_unw.index()].term = Terminator::Jump(b_merge);
        let (lo2, hi2_64, hi2) = (f.new_val(Ty::I32), f.new_val(Ty::I64), f.new_val(Ty::I32));
        f.blocks[b_split.index()].insts = vec![
            Inst::Trunc { dst: lo2, dst_ty: Ty::I32, src_ty: Ty::I64, src: x64 },
            Inst::IntBinImm { dst: hi2_64, ty: Ty::I64, op: IntBinOp::LShr, lhs: x64, imm: 32 },
            Inst::Trunc { dst: hi2, dst_ty: Ty::I32, src_ty: Ty::I64, src: hi2_64 },
        ];
        f.blocks[b_split.index()].term = Terminator::Jump(b_merge);
        let [phi_lo, phi_hi] = new_vals(&mut f, Ty::I32);
        let [zlo, zhi, sh, packed] = new_vals(&mut f, Ty::I64);
        f.blocks[b_merge.index()].phis = vec![Phi { dst: phi_lo, ty: Ty::I32, args: vec![(b_unw, lo1), (b_split, lo2)] }, Phi { dst: phi_hi, ty: Ty::I32, args: vec![(b_unw, hi1), (b_split, hi2)] }];
        f.blocks[b_merge.index()].insts = vec![
            Inst::ZExt { dst: zlo, dst_ty: Ty::I64, src_ty: Ty::I32, src: phi_lo },
            Inst::ZExt { dst: zhi, dst_ty: Ty::I64, src_ty: Ty::I32, src: phi_hi },
            Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: zhi, imm: 32 },
            Inst::IntBin { dst: packed, ty: Ty::I64, op: IntBinOp::Or, lhs: zlo, rhs: sh },
        ];
        f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, packed)]);
        f.blocks[b_lp.index()].term = Terminator::Trap;
        f.verify().unwrap();
        run(&mut f, 3);
        f.verify().unwrap();
    }

    #[test]
    fn i128_instcombine_guards_64bit_masks_and_sroa_u64_max_plus_one_live_jit() {
        let mut f_ir = SsaFn::new(0, "_i128_instcombine_guards".into());
        let b0 = f_ir.new_block();
        let p = f_ir.new_val(Ty::Ptr);
        let [x, hi_shr, hi_only, lo_mask, mul_mask, or_mask, and_zero, mul_zero] = new_vals(&mut f_ir, Ty::I128);
        f_ir.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p)];
        f_ir.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: x, ty: Ty::I128, ptr: p, off: 0 },
            Inst::IntBinImm { dst: hi_shr, ty: Ty::I128, op: IntBinOp::LShr, lhs: x, imm: 64 },
            Inst::IntBinImm { dst: hi_only, ty: Ty::I128, op: IntBinOp::Shl, lhs: hi_shr, imm: 64 },
            Inst::IntBinImm { dst: lo_mask, ty: Ty::I128, op: IntBinOp::And, lhs: x, imm: u64::MAX },
            Inst::IntBinImm { dst: mul_mask, ty: Ty::I128, op: IntBinOp::Mul, lhs: x, imm: u64::MAX },
            Inst::IntBinImm { dst: or_mask, ty: Ty::I128, op: IntBinOp::Or, lhs: x, imm: u64::MAX },
            Inst::IntBinImm { dst: and_zero, ty: Ty::I128, op: IntBinOp::And, lhs: x, imm: 0 },
            Inst::IntBinImm { dst: mul_zero, ty: Ty::I128, op: IntBinOp::Mul, lhs: x, imm: 0 },
            Inst::Store { ty: Ty::I128, ptr: p, off: 16, val: hi_only },
            Inst::Store { ty: Ty::I128, ptr: p, off: 32, val: lo_mask },
            Inst::Store { ty: Ty::I128, ptr: p, off: 48, val: mul_mask },
            Inst::Store { ty: Ty::I128, ptr: p, off: 64, val: or_mask },
            Inst::Store { ty: Ty::I128, ptr: p, off: 80, val: and_zero },
            Inst::Store { ty: Ty::I128, ptr: p, off: 96, val: mul_zero },
        ];
        f_ir.blocks[b0.index()].term = Terminator::Ret(vec![]);
        f_ir.verify().unwrap();
        run(&mut f_ir, 3);
        f_ir.verify().unwrap();
        let insts = &f_ir.blocks[b0.index()].insts;
        assert!(!insts.iter().any(|i| matches!(i, Inst::Const { ty: Ty::I128, .. })), "must never emit illegal Inst::Const for Ty::I128:\n{}", crate::dump::text(&f_ir));
        assert!(!insts.iter().any(|i| matches!(i, Inst::IntUn { ty: Ty::I128, op: IntUnOp::Neg, .. })), "Mul(I128, x, u64::MAX) must NOT fold to Neg(x):\n{}", crate::dump::text(&f_ir));
        assert!(!insts.iter().any(|i| matches!(i, Inst::Store { off: 16 | 32, val, .. } if *val == x)), "Shl(LShr(x, 64), 64) and And(x, u64::MAX) must NOT collapse to x:\n{}", crate::dump::text(&f_ir));
        assert!(insts.iter().any(|i| matches!(i, Inst::Const128 { lo: 0, hi: 0, .. })), "And/Mul by 0 on Ty::I128 must fold to Inst::Const128(0, 0):\n{}", crate::dump::text(&f_ir));
        let mut f = SsaFn::new(0, "_i128_sroa_gvn_u64_max_plus_one".into());
        let slot = f.new_slot(16, 16, 0);
        let [b_ent, b_err, b_ok, b_ret] = new_blocks(&mut f);
        let [a_lo, a_add] = new_vals(&mut f, Ty::I64);
        let [z_lo, z_add, sum] = new_vals(&mut f, Ty::I128);
        let [ld_lo, ld_hi] = new_vals(&mut f, Ty::I64);
        let (rebuilt, k_max64, z_max, ovf) = (f.new_val(Ty::I128), f.new_val(Ty::I64), f.new_val(Ty::I128), f.new_val(Ty::I8));
        let [c1, c0, phi_ovf, hi_sh, packed] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, a_lo), (AbiReg::Gpr(1), Ty::I64, a_add)];
        f.blocks[b_ent.index()].insts = vec![
            Inst::Param { dst: a_lo, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: a_add, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::ZExt { dst: z_lo, dst_ty: Ty::I128, src_ty: Ty::I64, src: a_lo },
            Inst::ZExt { dst: z_add, dst_ty: Ty::I128, src_ty: Ty::I64, src: a_add },
            Inst::IntBin { dst: sum, ty: Ty::I128, op: IntBinOp::Add, lhs: z_lo, rhs: z_add },
            Inst::SlotStore { ty: Ty::I128, slot, off: 0, val: sum },
            Inst::SlotLoad { dst: ld_lo, ty: Ty::I64, slot, off: 0 },
            Inst::SlotLoad { dst: ld_hi, ty: Ty::I64, slot, off: 8 },
            Inst::SlotStore { ty: Ty::I64, slot, off: 0, val: ld_lo },
            Inst::SlotStore { ty: Ty::I64, slot, off: 8, val: ld_hi },
            Inst::SlotLoad { dst: rebuilt, ty: Ty::I128, slot, off: 0 },
            Inst::Const { dst: k_max64, ty: Ty::I64, val: u64::MAX },
            Inst::ZExt { dst: z_max, dst_ty: Ty::I128, src_ty: Ty::I64, src: k_max64 },
            Inst::ICmp { dst: ovf, ty: Ty::I128, op: ICmpOp::ULt, lhs: z_max, rhs: rebuilt },
        ];
        f.blocks[b_ent.index()].term = Terminator::BrIf { cond: ovf, then_bb: b_err, else_bb: b_ok };
        f.blocks[b_err.index()].insts = vec![Inst::Const { dst: c1, ty: Ty::I64, val: 1 }];
        f.blocks[b_err.index()].term = Terminator::Jump(b_ret);
        f.blocks[b_ok.index()].insts = vec![Inst::Const { dst: c0, ty: Ty::I64, val: 0 }];
        f.blocks[b_ok.index()].term = Terminator::Jump(b_ret);
        f.blocks[b_ret.index()].phis = vec![Phi { dst: phi_ovf, ty: Ty::I64, args: vec![(b_err, c1), (b_ok, c0)] }];
        f.blocks[b_ret.index()].insts = vec![
            Inst::IntBinImm { dst: hi_sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: ld_hi, imm: 1 },
            Inst::IntBin { dst: packed, ty: Ty::I64, op: IntBinOp::Or, lhs: hi_sh, rhs: phi_ovf },
        ];
        f.blocks[b_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, packed)]);
        f.verify().unwrap();
        crate::sroa::run(&mut f);
        crate::mem2reg::run(&mut f);
        run(&mut f, 3);
        run(&mut f, 3);
        f.verify().unwrap();
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::opcodes::{OP_RET, TY_I64};
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;
            let nf = crate::emit_a64::compile_fn(&f).expect("compile _i128_sroa_gvn_u64_max_plus_one");
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 1, blocks: 4 }).unwrap();
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I64, 0, 0, 0, 0);
            fb.finish();
            m.names = vec!["_i128_sroa_gvn_u64_max_plus_one".into()];
            m.native_fns = vec![Some(nf)];
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            assert_eq!(jit.call_i64(sym_hash("_i128_sroa_gvn_u64_max_plus_one"), u64::MAX as i64, 1).unwrap(), 3 );
            assert_eq!(jit.call_i64(sym_hash("_i128_sroa_gvn_u64_max_plus_one"), u64::MAX as i64, 0).unwrap(), 0 );
            assert_eq!(jit.call_i64(sym_hash("_i128_sroa_gvn_u64_max_plus_one"), u64::MAX as i64, 42).unwrap(), 3 );
            assert_eq!(jit.call_i64(sym_hash("_i128_sroa_gvn_u64_max_plus_one"), 0, 0).unwrap(), 0);
        }
    }

    /// Wave 128: `tracing::LevelFilter::current()` double-`Select` chain
    /// (`t1 = Select(x <= 4, x, -1); t2 = Select(t1 != -1, t1, 5); t2 <= 1` / `t2 > 1`)
    /// must collapse directly to a single `ICmpImm(ULe, x, 1)` / `BrICmpImm(ULe, x, 1)` with ZERO `Select`s!
    #[test]
    fn wave128_tracing_level_filter_select_chain_collapses_to_single_cmp() {
        let mut f = SsaFn::new(0, "w128_tracing".into());
        let [b0, b_slow, b_fast] = new_blocks(&mut f);
        let x = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, x));
        let [k_neg1, k_5] = new_vals(&mut f, Ty::I64);
        let (c1, t1, c2, t2) = (f.new_val(Ty::I8), f.new_val(Ty::I64), f.new_val(Ty::I8), f.new_val(Ty::I64));
        let c3 = f.new_val(Ty::I8);
        let [r_slow, r_fast] = new_vals(&mut f, Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: k_neg1, ty: Ty::I64, val: u64::MAX },
            Inst::Const { dst: k_5, ty: Ty::I64, val: 5 },
            Inst::ICmpImm { dst: c1, ty: Ty::I64, op: ICmpOp::ULe, lhs: x, imm: 4 },
            Inst::Select { dst: t1, ty: Ty::I64, cond: c1, tval: x, fval: k_neg1 },
            Inst::ICmpImm { dst: c2, ty: Ty::I64, op: ICmpOp::Ne, lhs: t1, imm: u64::MAX },
            Inst::Select { dst: t2, ty: Ty::I64, cond: c2, tval: t1, fval: k_5 },
            Inst::ICmpImm { dst: c3, ty: Ty::I64, op: ICmpOp::ULe, lhs: t2, imm: 1 },
        ];
        f.blocks[b0.index()].term = Terminator::BrIf { cond: c3, then_bb: b_slow, else_bb: b_fast };
        f.blocks[b_slow.index()].insts = vec![Inst::Const { dst: r_slow, ty: Ty::I64, val: 1 }];
        f.blocks[b_slow.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_slow)]);
        f.blocks[b_fast.index()].insts = vec![Inst::Const { dst: r_fast, ty: Ty::I64, val: 0 }];
        f.blocks[b_fast.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_fast)]);
        assert!(run(&mut f, 3));
        f.verify().unwrap();
        let all_insts: Vec<&Inst> = f.blocks.iter().flat_map(|b| &b.insts).collect();
        assert!(!all_insts.iter().any(|i| matches!(i, Inst::Select { .. })), "tracing double-Select chain must have ZERO Selects left:\n{}", crate::dump::text(&f));
        assert!(
            matches!(
                f.blocks[0].term,
                Terminator::BrICmpImm { op: ICmpOp::ULe, lhs, imm: 1, .. } if lhs == x
            ) || all_insts.iter().any(|i| matches!(
                i,
                Inst::ICmpImm { op: ICmpOp::ULe, lhs, imm: 1, .. } if *lhs == x
            )),
            "must collapse directly to `x <=u 1`:\n{}",
            crate::dump::text(&f)
        );
        let mut f2 = SsaFn::new(1, "w128_tracing_ugt".into());
        let [b0, b_fast, b_slow] = new_blocks(&mut f2);
        let x = f2.new_val(Ty::I64);
        f2.params.push((AbiReg::Gpr(0), Ty::I64, x));
        let [k_neg1, k_5] = new_vals(&mut f2, Ty::I64);
        let (c1, t1, c2) = (f2.new_val(Ty::I8), f2.new_val(Ty::I64), f2.new_val(Ty::I8));
        let [t2, r0, r1] = new_vals(&mut f2, Ty::I64);
        f2.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: k_neg1, ty: Ty::I64, val: u64::MAX },
            Inst::Const { dst: k_5, ty: Ty::I64, val: 5 },
            Inst::ICmpImm { dst: c1, ty: Ty::I64, op: ICmpOp::ULe, lhs: x, imm: 4 },
            Inst::Select { dst: t1, ty: Ty::I64, cond: c1, tval: x, fval: k_neg1 },
            Inst::ICmpImm { dst: c2, ty: Ty::I64, op: ICmpOp::Ne, lhs: t1, imm: u64::MAX },
            Inst::Select { dst: t2, ty: Ty::I64, cond: c2, tval: t1, fval: k_5 },
        ];
        f2.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::UGt, lhs: t2, imm: 1, then_bb: b_fast, else_bb: b_slow };
        f2.blocks[b_fast.index()].insts = vec![Inst::Const { dst: r0, ty: Ty::I64, val: 0 }];
        f2.blocks[b_fast.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);
        f2.blocks[b_slow.index()].insts = vec![Inst::Const { dst: r1, ty: Ty::I64, val: 1 }];
        f2.blocks[b_slow.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r1)]);
        assert!(run(&mut f2, 3));
        f2.verify().unwrap();
        assert!(!f2.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::Select { .. })), "BrICmpImm UGt tracing chain must have ZERO Selects:\n{}", crate::dump::text(&f2));
    }

    /// Wave 130: `split_packed_i64_phi` splits an inlined `(i32, u32)` packed `I64` Phi into
    /// separate `I32` Phis (`miniz_oxide::HuffmanTable::lookup`), and `IntOvf(SubU, I8, x, 1)`
    /// lowers to `Sub + ICmpImm(Eq, 0)` with zero `IntOvf` ops remaining.
    #[test]
    fn wave130_split_packed_i64_phi_and_u8_sat_sub_live_jit() {
        let mut f = SsaFn::new(0, "_w130_split_packed_phi".into());
        let [b0, b_fast, b_slow, b_join] = new_blocks(&mut f);
        let [sym_in, slow_sym, slow_len] = new_vals(&mut f, Ty::I32);
        let [fast_len, sym_out, len_out, res] = new_vals(&mut f, Ty::I32);
        let [fz_lo, fz_hi, f_sh, f_pk, sz_lo, sz_hi, s_sh, s_pk, phi_pk, hi64] =
            new_vals(&mut f, Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::I32, sym_in),
            (AbiReg::Gpr(1), Ty::I32, slow_sym),
            (AbiReg::Gpr(2), Ty::I32, slow_len),
        ];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: sym_in, ty: Ty::I32, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: slow_sym, ty: Ty::I32, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: slow_len, ty: Ty::I32, reg: AbiReg::Gpr(2) },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I32,
            op: ICmpOp::SGe,
            lhs: sym_in,
            imm: 0,
            then_bb: b_fast,
            else_bb: b_slow,
        };
        f.blocks[b_fast.index()].insts = vec![
            Inst::IntBinImm { dst: fast_len, ty: Ty::I32, op: IntBinOp::LShr, lhs: sym_in, imm: 9 },
            Inst::ZExt { dst: fz_lo, dst_ty: Ty::I64, src_ty: Ty::I32, src: sym_in },
            Inst::ZExt { dst: fz_hi, dst_ty: Ty::I64, src_ty: Ty::I32, src: fast_len },
            Inst::IntBinImm { dst: f_sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: fz_hi, imm: 32 },
            Inst::IntBin { dst: f_pk, ty: Ty::I64, op: IntBinOp::Or, lhs: fz_lo, rhs: f_sh },
        ];
        f.blocks[b_fast.index()].term = Terminator::Jump(b_join);
        f.blocks[b_slow.index()].insts = vec![
            Inst::ZExt { dst: sz_lo, dst_ty: Ty::I64, src_ty: Ty::I32, src: slow_sym },
            Inst::ZExt { dst: sz_hi, dst_ty: Ty::I64, src_ty: Ty::I32, src: slow_len },
            Inst::IntBinImm { dst: s_sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: sz_hi, imm: 32 },
            Inst::IntBin { dst: s_pk, ty: Ty::I64, op: IntBinOp::Or, lhs: sz_lo, rhs: s_sh },
        ];
        f.blocks[b_slow.index()].term = Terminator::Jump(b_join);
        f.blocks[b_join.index()].phis = vec![Phi {
            dst: phi_pk,
            ty: Ty::I64,
            args: vec![(b_fast, f_pk), (b_slow, s_pk)],
        }];
        f.blocks[b_join.index()].insts = vec![
            Inst::Trunc { dst: sym_out, dst_ty: Ty::I32, src_ty: Ty::I64, src: phi_pk },
            Inst::IntBinImm { dst: hi64, ty: Ty::I64, op: IntBinOp::LShr, lhs: phi_pk, imm: 32 },
            Inst::Trunc { dst: len_out, dst_ty: Ty::I32, src_ty: Ty::I64, src: hi64 },
            Inst::IntBin { dst: res, ty: Ty::I32, op: IntBinOp::Add, lhs: sym_out, rhs: len_out },
        ];
        f.blocks[b_join.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, res)]);
        assert!(run(&mut f, 3));
        f.verify().unwrap();
        let has_pack_or = f.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(
                i,
                Inst::IntBin { ty: Ty::I64, op: IntBinOp::Or, .. }
                    | Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::Shl | IntBinOp::LShr, .. }
            )
        });
        assert!(!has_pack_or, "packed (i32, u32) Phi must split into I32 Phis");

        let mut f_sat = SsaFn::new(1, "_w130_u8_sat_sub1".into());
        let sb0 = f_sat.new_block();
        let [sx, sc0, sc1, sdiff, sovf, sout] = new_vals(&mut f_sat, Ty::I8);
        f_sat.params = vec![(AbiReg::Gpr(0), Ty::I8, sx)];
        f_sat.blocks[sb0.index()].insts = vec![
            Inst::Param { dst: sx, ty: Ty::I8, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: sc0, ty: Ty::I8, val: 0 },
            Inst::Const { dst: sc1, ty: Ty::I8, val: 1 },
            Inst::IntOvf {
                dst_val: sdiff,
                dst_ovf: sovf,
                ty: Ty::I8,
                op: OvfOp::SubU,
                lhs: sx,
                rhs: sc1,
            },
            Inst::Select { dst: sout, ty: Ty::I8, cond: sovf, tval: sc0, fval: sdiff },
        ];
        f_sat.blocks[sb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, sout)]);
        assert!(run(&mut f_sat, 3));
        f_sat.verify().unwrap();
        let has_ovf = f_sat.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntOvf { .. }));
        assert!(!has_ovf, "I8 IntOvf(SubU, x, 1) must fold away");

        // Part 3: `LShr(I64, ZExt(I32, w), 32)` -> `0` (`foldhash` `(u32, u32)` hot lookup).
        let mut f_zshr = SsaFn::new(2, "_w130_lshr_zext_zero".into());
        let zb0 = f_zshr.new_block();
        let zw = f_zshr.new_val(Ty::I32);
        let [zseed, zx, zhi, zout] = new_vals(&mut f_zshr, Ty::I64);
        f_zshr.params = vec![(AbiReg::Gpr(0), Ty::I32, zw), (AbiReg::Gpr(1), Ty::I64, zseed)];
        f_zshr.blocks[zb0.index()].insts = vec![
            Inst::Param { dst: zw, ty: Ty::I32, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: zseed, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::ZExt { dst: zx, dst_ty: Ty::I64, src_ty: Ty::I32, src: zw },
            Inst::IntBinImm { dst: zhi, ty: Ty::I64, op: IntBinOp::LShr, lhs: zx, imm: 32 },
            Inst::IntBin { dst: zout, ty: Ty::I64, op: IntBinOp::Xor, lhs: zhi, rhs: zseed },
        ];
        f_zshr.blocks[zb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, zout)]);
        assert!(run(&mut f_zshr, 3));
        f_zshr.verify().unwrap();
        let has_lshr_or_xor = f_zshr.blocks[0].insts.iter().any(|i| {
            matches!(i, Inst::IntBinImm { op: IntBinOp::LShr, .. } | Inst::IntBin { .. })
        });
        assert!(!has_lshr_or_xor, "LShr(ZExt(I32), 32) ^ seed must fold straight to seed");

        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::patch::sym_hash;
            let nf = crate::emit_a64::compile_fn(&f).expect("compile _w130_split_packed_phi");
            let nf_sat = crate::emit_a64::compile_fn(&f_sat).expect("compile _w130_u8_sat_sub1");
            let jit = jit_load_natives(vec![
                ("_w130_split_packed_phi", nf),
                ("_w130_u8_sat_sub1", nf_sat),
            ]);
            let addr = jit.fn_addr(sym_hash("_w130_split_packed_phi")).unwrap() as usize;
            let fun: extern "C" fn(i32, i32, i32) -> i32 = unsafe { std::mem::transmute(addr) };
            let sat_addr = jit.fn_addr(sym_hash("_w130_u8_sat_sub1")).unwrap() as usize;
            let sat: extern "C" fn(u8) -> u8 = unsafe { std::mem::transmute(sat_addr) };
            assert_eq!(fun((5 << 9) | 65, 100, 12), ((5 << 9) | 65) + 5);
            assert_eq!(fun(-1, 200, 13), 213);
            for x in 0..=255u8 {
                assert_eq!(sat(x), x.saturating_sub(1));
            }
        }
    }

    #[test]
    fn wave132_deflate_sub_add_imm_cancel_and_xor_select_collapse() {
        // Part 1: `(x + 8) - x == 8` (`slice[pos..pos+8].try_into().unwrap()` in `flate2`/`miniz_oxide`!).
        let mut f_sub = SsaFn::new(0, "_w132_sub_add_imm".into());
        let b0 = f_sub.new_block();
        let b_ok = f_sub.new_block();
        let b_panic = f_sub.new_block();
        let [x, xp8, diff, c42] = new_vals(&mut f_sub, Ty::I64);
        f_sub.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
        f_sub.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: xp8, ty: Ty::I64, op: IntBinOp::Add, lhs: x, imm: 8 },
            Inst::IntBin { dst: diff, ty: Ty::I64, op: IntBinOp::Sub, lhs: xp8, rhs: x },
        ];
        f_sub.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: diff,
            imm: 8,
            then_bb: b_ok,
            else_bb: b_panic,
        };
        f_sub.blocks[b_ok.index()].insts = vec![Inst::Const { dst: c42, ty: Ty::I64, val: 42 }];
        f_sub.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c42)]);
        f_sub.blocks[b_panic.index()].term = Terminator::Trap;
        assert!(run(&mut f_sub, 3));
        f_sub.verify().unwrap();
        let has_sub = f_sub.blocks[0].insts.iter().any(|i| {
            matches!(i, Inst::IntBin { op: IntBinOp::Sub, .. } | Inst::IntBinImm { op: IntBinOp::Add, .. })
        });
        assert!(!has_sub, "(x + 8) - x must fold directly to constant 8!");

        // Part 2: `x ^ Select(x > 0x8000, x ^ 0x8000, 0)` -> `Select(x > 0x8000, 0x8000, x)`!
        let mut f_xor = SsaFn::new(1, "_w132_xor_select_min".into());
        let xb0 = f_xor.new_block();
        let [xv, x_xor, cz, sel, out] = new_vals(&mut f_xor, Ty::I64);
        let cmp = f_xor.new_val(Ty::I8);
        f_xor.params = vec![(AbiReg::Gpr(0), Ty::I64, xv)];
        f_xor.blocks[xb0.index()].insts = vec![
            Inst::Param { dst: xv, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: cz, ty: Ty::I64, val: 0 },
            Inst::ICmpImm { dst: cmp, ty: Ty::I64, op: ICmpOp::UGt, lhs: xv, imm: 0x8000 },
            Inst::IntBinImm { dst: x_xor, ty: Ty::I64, op: IntBinOp::Xor, lhs: xv, imm: 0x8000 },
            Inst::Select { dst: sel, ty: Ty::I64, cond: cmp, tval: x_xor, fval: cz },
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Xor, lhs: xv, rhs: sel },
        ];
        f_xor.blocks[xb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        assert!(run(&mut f_xor, 3));
        f_xor.verify().unwrap();
        let has_xor = f_xor.blocks[0].insts.iter().any(|i| {
            matches!(i, Inst::IntBin { op: IntBinOp::Xor, .. } | Inst::IntBinImm { op: IntBinOp::Xor, .. })
        });
        assert!(!has_xor, "x ^ Select(cond, x ^ 0x8000, 0) must collapse both XORs into Select!");

        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::patch::sym_hash;
            let nf = crate::emit_a64::compile_fn(&f_xor).expect("compile _w132_xor_select_min");
            let jit = jit_load_natives(vec![("_w132_xor_select_min", nf)]);
            let addr = jit.fn_addr(sym_hash("_w132_xor_select_min")).unwrap() as usize;
            let fun: extern "C" fn(u64) -> u64 = unsafe { std::mem::transmute(addr) };
            for v in [0u64, 1, 0x7fff, 0x8000, 0x8001, 0x1_0000, u64::MAX] {
                assert_eq!(fun(v), v.min(0x8000));
            }
        }
    }

    #[test]
    fn wave133_select_on_const_phi_and_bitcast_sub_load_fold_live_jit() {
        // Part 1 (`miniz_oxide` Huffman fallback `slice.get(i).copied().unwrap_or(0x7fff)`):
        // `tag = Phi(b_hit: 1, b_miss: 0); val = Phi(b_hit: loaded, b_miss: prev);
        //  c = ICmpImm(Eq, tag, 0); res = Select(c, 0x7fff, val)` -> `res = Phi(b_hit: loaded, b_miss: 0x7fff)`!
        let mut f_sel = SsaFn::new(0, "_w133_sel_const_phi".into());
        let [b0, b_hit, b_merge] = new_blocks(&mut f_sel);
        let ptr = f_sel.new_val(Ty::Ptr);
        let idx = f_sel.new_val(Ty::I64);
        let [c1, c0, c7fff, prev, ld, tag_p, val_p, res] = new_vals(&mut f_sel, Ty::I16);
        let cmp = f_sel.new_val(Ty::I8);
        let out = f_sel.new_val(Ty::I64);
        f_sel.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, ptr),
            (AbiReg::Gpr(1), Ty::I64, idx),
            (AbiReg::Gpr(2), Ty::I16, prev),
        ];
        f_sel.blocks[b0.index()].insts = vec![
            Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: prev, ty: Ty::I16, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: c1, ty: Ty::I16, val: 1 },
            Inst::Const { dst: c0, ty: Ty::I16, val: 0 },
            Inst::Const { dst: c7fff, ty: Ty::I16, val: 0x7fff },
        ];
        f_sel.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::UGe,
            lhs: idx,
            imm: 4,
            then_bb: b_merge,
            else_bb: b_hit,
        };
        f_sel.blocks[b_hit.index()].insts = vec![
            Inst::LoadIdx { dst: ld, ty: Ty::I16, base: ptr, idx, scale: 1 },
        ];
        f_sel.blocks[b_hit.index()].term = Terminator::Jump(b_merge);
        f_sel.blocks[b_merge.index()].phis = vec![
            Phi { dst: tag_p, ty: Ty::I16, args: vec![(b_hit, c1), (b0, c0)] },
            Phi { dst: val_p, ty: Ty::I16, args: vec![(b_hit, ld), (b0, prev)] },
        ];
        f_sel.blocks[b_merge.index()].insts = vec![
            Inst::ICmpImm { dst: cmp, ty: Ty::I16, op: ICmpOp::Eq, lhs: tag_p, imm: 0 },
            Inst::Select { dst: res, ty: Ty::I16, cond: cmp, tval: c7fff, fval: val_p },
            Inst::ZExt { dst: out, dst_ty: Ty::I64, src_ty: Ty::I16, src: res },
        ];
        f_sel.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        assert!(run(&mut f_sel, 3));
        f_sel.verify().unwrap();
        let has_sel = f_sel.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::Select { .. })));
        assert!(!has_sel, "Select on constant-armed tag Phi must collapse into a direct Phi!");
        assert_eq!(f_sel.blocks[b_merge.index()].phis.len(), 1, "dead tag and payload Phis must DCE away!");

        // Part 2 (`hashbrown` `Sub(I64, base, 16) -> Bitcast(Ptr) -> Load(0)` + `Add(Ptr, base, -8) -> Load(0)`):
        let mut f_mem = SsaFn::new(1, "_w133_bitcast_sub_load".into());
        let mb0 = f_mem.new_block();
        let [base, sub16, k, v, sum] = new_vals(&mut f_mem, Ty::I64);
        let [p16, p8] = new_vals(&mut f_mem, Ty::Ptr);
        f_mem.params = vec![(AbiReg::Gpr(0), Ty::I64, base)];
        f_mem.blocks[mb0.index()].insts = vec![
            Inst::Param { dst: base, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: sub16, ty: Ty::I64, op: IntBinOp::Sub, lhs: base, imm: 16 },
            Inst::Bitcast { dst: p16, dst_ty: Ty::Ptr, src: sub16 },
            Inst::Load { dst: k, ty: Ty::I64, ptr: p16, off: 0 },
            Inst::IntBinImm { dst: p8, ty: Ty::Ptr, op: IntBinOp::Add, lhs: base, imm: (-8i64) as u64 },
            Inst::Load { dst: v, ty: Ty::I64, ptr: p8, off: 0 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: k, rhs: v },
        ];
        f_mem.blocks[mb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        assert!(run(&mut f_mem, 3));
        f_mem.verify().unwrap();
        let has_addr_arith = f_mem.blocks[0].insts.iter().any(|i| {
            matches!(i, Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, .. } | Inst::Bitcast { .. })
        });
        assert!(!has_addr_arith, "Sub(16)+Bitcast and Add(-8) must fold into Load offsets -16 and -8!");

        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::patch::sym_hash;
            let nf_sel = crate::emit_a64::compile_fn(&f_sel).expect("compile _w133_sel_const_phi");
            let nf_mem = crate::emit_a64::compile_fn(&f_mem).expect("compile _w133_bitcast_sub_load");
            let jit = jit_load_natives(vec![
                ("_w133_sel_const_phi", nf_sel),
                ("_w133_bitcast_sub_load", nf_mem),
            ]);
            let a_sel = jit.fn_addr(sym_hash("_w133_sel_const_phi")).unwrap() as usize;
            let fn_sel: extern "C" fn(*const u16, u64, u16) -> u64 = unsafe { std::mem::transmute(a_sel) };
            let tbl = [11u16, 22, 33, 44];
            assert_eq!(fn_sel(tbl.as_ptr(), 0, 999), 11);
            assert_eq!(fn_sel(tbl.as_ptr(), 3, 999), 44);
            assert_eq!(fn_sel(tbl.as_ptr(), 4, 999), 0x7fff);
            assert_eq!(fn_sel(tbl.as_ptr(), 100, 999), 0x7fff);

            let a_mem = jit.fn_addr(sym_hash("_w133_bitcast_sub_load")).unwrap() as usize;
            let fn_mem: extern "C" fn(u64) -> u64 = unsafe { std::mem::transmute(a_mem) };
            let pair = [1234u64, 5678u64];
            let end_ptr = unsafe { pair.as_ptr().add(2) as u64 };
            assert_eq!(fn_mem(end_ptr), 1234 + 5678);
        }
    }

    #[test]
    fn wave134_deflate_urange_bce_and_ptr_sub_add_cancel_live_jit() {
        // Part 1 (`miniz_oxide::compress_normal::find_match`):
        // Dominating `(best_len - 1) <u 0x102` + `idx = (pos & 0x7fff) + best_len - 1`
        // proves `idx <= 0x8100 < 0x8102` -> dead bounds check MUST fold to unconditional Jump!
        let mut f_bce = SsaFn::new(0, "_w134_urange_bce".into());
        let [b0, b_in, b_ok, b_panic, b_exit] = new_blocks(&mut f_bce);
        let [pos, best_len, len_m1, masked, sum, idx, c0] = new_vals(&mut f_bce, Ty::I64);
        f_bce.params = vec![(AbiReg::Gpr(0), Ty::I64, pos), (AbiReg::Gpr(1), Ty::I64, best_len)];
        f_bce.blocks[b0.index()].insts = vec![
            Inst::Param { dst: pos, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: best_len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: len_m1, ty: Ty::I64, op: IntBinOp::Sub, lhs: best_len, imm: 1 },
        ];
        f_bce.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::UGe,
            lhs: len_m1,
            imm: 0x102,
            then_bb: b_exit,
            else_bb: b_in,
        };
        f_bce.blocks[b_in.index()].insts = vec![
            Inst::IntBinImm { dst: masked, ty: Ty::I64, op: IntBinOp::And, lhs: pos, imm: 0x7fff },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: masked, rhs: best_len },
            Inst::IntBinImm { dst: idx, ty: Ty::I64, op: IntBinOp::Sub, lhs: sum, imm: 1 },
        ];
        f_bce.blocks[b_in.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::UGe,
            lhs: idx,
            imm: 0x8102,
            then_bb: b_panic,
            else_bb: b_ok,
        };
        f_bce.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, idx)]);
        f_bce.blocks[b_panic.index()].term = Terminator::Trap;
        f_bce.blocks[b_exit.index()].insts = vec![Inst::Const { dst: c0, ty: Ty::I64, val: 0 }];
        f_bce.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c0)]);
        assert!(run(&mut f_bce, 3));
        f_bce.verify().unwrap();
        let has_trap = f_bce.blocks.iter().any(|b| matches!(b.term, Terminator::Trap));
        assert!(!has_trap, "provably dead bounds check `idx >= 0x8102` must be eliminated!");

        // Negative soundness guard: if bound is `0x8100` (too tight: `0x7fff + 0x102 - 1 = 0x8100 >= 0x8100`!),
        // the panic branch MUST NOT be eliminated!
        let mut f_neg = SsaFn::new(1, "_w134_urange_neg".into());
        let [nb0, nb_in, nb_ok, nb_panic, nb_exit] = new_blocks(&mut f_neg);
        let [npos, nlen, nm1, nmask, nsum, nidx, nc0] = new_vals(&mut f_neg, Ty::I64);
        f_neg.params = vec![(AbiReg::Gpr(0), Ty::I64, npos), (AbiReg::Gpr(1), Ty::I64, nlen)];
        f_neg.blocks[nb0.index()].insts = vec![
            Inst::Param { dst: npos, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: nlen, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: nm1, ty: Ty::I64, op: IntBinOp::Sub, lhs: nlen, imm: 1 },
        ];
        f_neg.blocks[nb0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::UGe,
            lhs: nm1,
            imm: 0x102,
            then_bb: nb_exit,
            else_bb: nb_in,
        };
        f_neg.blocks[nb_in.index()].insts = vec![
            Inst::IntBinImm { dst: nmask, ty: Ty::I64, op: IntBinOp::And, lhs: npos, imm: 0x7fff },
            Inst::IntBin { dst: nsum, ty: Ty::I64, op: IntBinOp::Add, lhs: nmask, rhs: nlen },
            Inst::IntBinImm { dst: nidx, ty: Ty::I64, op: IntBinOp::Sub, lhs: nsum, imm: 1 },
        ];
        f_neg.blocks[nb_in.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::UGe,
            lhs: nidx,
            imm: 0x8100,
            then_bb: nb_panic,
            else_bb: nb_ok,
        };
        f_neg.blocks[nb_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, nidx)]);
        f_neg.blocks[nb_panic.index()].term = Terminator::Trap;
        f_neg.blocks[nb_exit.index()].insts = vec![Inst::Const { dst: nc0, ty: Ty::I64, val: 0 }];
        f_neg.blocks[nb_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, nc0)]);
        run(&mut f_neg, 3);
        f_neg.verify().unwrap();
        assert!(
            f_neg.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "exact boundary `0x8100 >= 0x8100` is reachable and MUST keep Trap!"
        );

        // Part 2 (`encoding_rs` `Zip<ChunksExact>::len()`):
        // `Sub(I64, Bitcast(PtrIdx(base, n, 4)), Bitcast(base))` -> `Shl(n, 4)`!
        let mut f_zip = SsaFn::new(2, "_w134_zip_ptr_sub".into());
        let zb0 = f_zip.new_block();
        let [base, end_p] = new_vals(&mut f_zip, Ty::Ptr);
        let [n, end_i, base_i, diff] = new_vals(&mut f_zip, Ty::I64);
        f_zip.params = vec![(AbiReg::Gpr(0), Ty::Ptr, base), (AbiReg::Gpr(1), Ty::I64, n)];
        f_zip.blocks[zb0.index()].insts = vec![
            Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::PtrIdx { dst: end_p, base, idx: n, scale: 4 },
            Inst::Bitcast { dst: end_i, dst_ty: Ty::I64, src: end_p },
            Inst::Bitcast { dst: base_i, dst_ty: Ty::I64, src: base },
            Inst::IntBin { dst: diff, ty: Ty::I64, op: IntBinOp::Sub, lhs: end_i, rhs: base_i },
        ];
        f_zip.blocks[zb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, diff)]);
        assert!(run(&mut f_zip, 3));
        f_zip.verify().unwrap();
        let has_sub_or_ptridx = f_zip.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, Inst::IntBin { op: IntBinOp::Sub, .. } | Inst::PtrIdx { .. }));
        assert!(!has_sub_or_ptridx, "Bitcast(PtrIdx(base, n, 4)) - Bitcast(base) must fold to n << 4!");

        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::patch::sym_hash;
            let nf_bce = crate::emit_a64::compile_fn(&f_bce).expect("compile _w134_urange_bce");
            let nf_zip = crate::emit_a64::compile_fn(&f_zip).expect("compile _w134_zip_ptr_sub");
            let jit = jit_load_natives(vec![
                ("_w134_urange_bce", nf_bce),
                ("_w134_zip_ptr_sub", nf_zip),
            ]);
            let fb: extern "C" fn(u64, u64) -> u64 = unsafe {
                std::mem::transmute(jit.fn_addr(sym_hash("_w134_urange_bce")).unwrap() as usize)
            };
            assert_eq!(fb(0x7fff, 0x102), 0x8100);
            assert_eq!(fb(0x7fff, 0), 0);
            assert_eq!(fb(0x7fff, 0x103), 0);
            let fz: extern "C" fn(u64, u64) -> u64 = unsafe {
                std::mem::transmute(jit.fn_addr(sym_hash("_w134_zip_ptr_sub")).unwrap() as usize)
            };
            assert_eq!(fz(0x1000_0000, 17), 17 << 4);
        }
    }

    #[test]
    fn wave135_dom_select_forwarding_and_soundness_guard() {
        let mut f = SsaFn::new(0, "_w135_dom_select_fwd".into());
        let [b0, ok_bb, err_bb] = new_blocks(&mut f);
        let [x, v_lo, v_hi, z0, s_lo, s_hi, sum] = new_vals(&mut f, Ty::I64);
        let ok = f.new_val(Ty::I8);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::I64, x),
            (AbiReg::Gpr(1), Ty::I64, v_lo),
            (AbiReg::Gpr(2), Ty::I64, v_hi),
        ];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: v_lo, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: v_hi, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::ICmpImm { dst: ok, ty: Ty::I64, op: ICmpOp::Ne, lhs: x, imm: 0 },
            Inst::Select { dst: s_lo, ty: Ty::I64, cond: ok, tval: v_lo, fval: z0 },
            Inst::Select { dst: s_hi, ty: Ty::I64, cond: ok, tval: v_hi, fval: z0 },
        ];
        f.blocks[b0.index()].term = Terminator::BrIf { cond: ok, then_bb: ok_bb, else_bb: err_bb };
        f.blocks[ok_bb.index()].insts = vec![
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: s_lo, rhs: s_hi },
        ];
        f.blocks[ok_bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        f.blocks[err_bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s_lo)]);

        assert!(run(&mut f, 3));
        f.verify().unwrap();
        let any_select = f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::Select { .. })));
        assert!(!any_select, "dominated BrIf(ok) must eliminate both Option Selects!\n{}", crate::dump::text(&f));

        // Negative guard: `Select` used in a post-branch MERGE block MUST NOT be folded!
        let mut f_neg = SsaFn::new(1, "_w135_dom_select_merge_neg".into());
        let [mb0, m_t, m_f, m_join] = new_blocks(&mut f_neg);
        let [mx, ma, mb, msel, m_add, m_c1] = new_vals(&mut f_neg, Ty::I64);
        let mok = f_neg.new_val(Ty::I8);
        f_neg.params = vec![
            (AbiReg::Gpr(0), Ty::I64, mx),
            (AbiReg::Gpr(1), Ty::I64, ma),
            (AbiReg::Gpr(2), Ty::I64, mb),
        ];
        f_neg.blocks[mb0.index()].insts = vec![
            Inst::Param { dst: mx, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: ma, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: mb, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::ICmpImm { dst: mok, ty: Ty::I64, op: ICmpOp::Ne, lhs: mx, imm: 0 },
            Inst::Select { dst: msel, ty: Ty::I64, cond: mok, tval: ma, fval: mb },
        ];
        f_neg.blocks[mb0.index()].term = Terminator::BrIf { cond: mok, then_bb: m_t, else_bb: m_f };
        f_neg.blocks[m_t.index()].insts = vec![Inst::Const { dst: m_c1, ty: Ty::I64, val: 1 }];
        f_neg.blocks[m_t.index()].term = Terminator::Jump(m_join);
        f_neg.blocks[m_f.index()].term = Terminator::Jump(m_join);
        let m_phi = f_neg.new_val(Ty::I64);
        f_neg.blocks[m_join.index()].phis = vec![Phi {
            dst: m_phi,
            ty: Ty::I64,
            args: vec![(m_t, m_c1), (m_f, mb)],
        }];
        f_neg.blocks[m_join.index()].insts = vec![
            Inst::IntBin { dst: m_add, ty: Ty::I64, op: IntBinOp::Add, lhs: msel, rhs: m_phi },
        ];
        f_neg.blocks[m_join.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, m_add)]);
        run(&mut f_neg, 3);
        f_neg.verify().unwrap();

        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::patch::sym_hash;
            let nf_pos = crate::emit_a64::compile_fn(&f).expect("compile _w135_dom_select_fwd");
            let nf_neg = crate::emit_a64::compile_fn(&f_neg).expect("compile _w135_dom_select_merge_neg");
            let jit = jit_load_natives(vec![
                ("_w135_dom_select_fwd", nf_pos),
                ("_w135_dom_select_merge_neg", nf_neg),
            ]);
            let fp: extern "C" fn(u64, u64, u64) -> u64 = unsafe {
                std::mem::transmute(jit.fn_addr(sym_hash("_w135_dom_select_fwd")).unwrap() as usize)
            };
            assert_eq!(fp(1, 10, 20), 30);
            assert_eq!(fp(0, 10, 20), 0);
            let fn_: extern "C" fn(u64, u64, u64) -> u64 = unsafe {
                std::mem::transmute(jit.fn_addr(sym_hash("_w135_dom_select_merge_neg")).unwrap() as usize)
            };
            assert_eq!(fn_(1, 10, 20), 11);
            assert_eq!(fn_(0, 10, 20), 40);
        }
    }

    #[test]
    fn wave135_entry_block_backedge_never_inherits_single_pred_edge_facts() {
        // Wave 135 (`#4191`/`#4192` `tokio::runtime::task::id::Id::next`):
        // Entry block `bb0` has `preds[0] == [bb1]` (a single backedge!) PLUS the implicit function-entry edge.
        // `gvn` (`prune_dom_branches`, `block_nz`, `intra_nz`) MUST NEVER assume `bb1 -> bb0` (`v == 0`) dominates
        // `bb0`, which would fold `BrICmpImm(Eq, v, 0, bb0, bb_ret)` into an unconditional infinite loop!
        // Use a 0-param entry block (matching `Id::next()` where `bb0` has no `Inst::Param`, so `simplify_cfg`
        // can legitimately turn `bb0` itself into a loop header with `preds[0] == [b1]`).
        static W135_ENTRY_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
        let addr = (&W135_ENTRY_COUNTER as *const std::sync::atomic::AtomicU64) as u64;
        let mut f = SsaFn::new(0, "_w135_entry_backedge_guard".into());
        let [b0, b1, b_ret] = new_blocks(&mut f);
        let p = f.new_val(Ty::Ptr);
        let [addr_v, c1, cur, next] = new_vals(&mut f, Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::Const { dst: addr_v, ty: Ty::I64, val: addr },
            Inst::Bitcast { dst: p, dst_ty: Ty::Ptr, src: addr_v },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
        ];
        f.blocks[b0.index()].term = Terminator::Jump(b1);
        f.blocks[b1.index()].insts = vec![
            Inst::Load { dst: cur, ty: Ty::I64, ptr: p, off: 0 },
            Inst::IntBin { dst: next, ty: Ty::I64, op: IntBinOp::Add, lhs: cur, rhs: c1 },
            Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: next },
        ];
        f.blocks[b1.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: next,
            imm: 0,
            then_bb: b0,
            else_bb: b_ret,
        };
        f.blocks[b_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, next)]);

        run(&mut f, 3);
        f.verify().unwrap();
        assert!(
            f.blocks.iter().any(|b| matches!(b.term, Terminator::Ret(_))),
            "entry-block backedge MUST NOT fold exit branch into an infinite loop!\n{}",
            crate::dump::text(&f)
        );

        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::patch::sym_hash;
            use std::sync::atomic::Ordering;
            W135_ENTRY_COUNTER.store(u64::MAX, Ordering::SeqCst);
            let nf = crate::emit_a64::compile_fn(&f).expect("compile _w135_entry_backedge_guard");
            let jit = jit_load_natives(vec![("_w135_entry_backedge_guard", nf)]);
            let fun: extern "C" fn() -> u64 = unsafe {
                std::mem::transmute(jit.fn_addr(sym_hash("_w135_entry_backedge_guard")).unwrap() as usize)
            };
            // First iter wraps u64::MAX + 1 -> 0 -> loops back to bb0 -> second iter returns 1!
            assert_eq!(fun(), 1);
            assert_eq!(W135_ENTRY_COUNTER.load(Ordering::SeqCst), 1);
            assert_eq!(fun(), 2);
        }
    }

    #[test]
    fn wave135_vec_insert_extract_identity_reassembly_folds_to_source_vec() {
        // Positive 1: `VecInsert(I64, VecInsert(I64, VecConst(0,0), 0, VecExtract(v, 0)), 1, VecExtract(v, 1)) -> v`
        // Positive 2: `VecInsert(I64, VecSplat(I64, VecExtract(v, 0)), 1, VecExtract(v, 1)) -> v`
        // Positive 3: `VecInsert(I64, v, 0, VecExtract(v, 0)) -> v`
        let mut f = SsaFn::new(0, "_w135_vec_reassembly_id".into());
        let b0 = f.new_block();
        let [pin, pout] = new_vals(&mut f, Ty::Ptr);
        let [v, z, t0, t1, sp, t2, t3, sum] = new_vals(&mut f, Ty::V128);
        let [e0, e1] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pin), (AbiReg::Gpr(1), Ty::Ptr, pout)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: pin, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pout, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::VecLoad { dst: v, ptr: pin, off: 0 },
            Inst::VecExtract { dst: e0, dst_ty: Ty::I64, elem: VecElem::I64, vec: v, lane: 0 },
            Inst::VecExtract { dst: e1, dst_ty: Ty::I64, elem: VecElem::I64, vec: v, lane: 1 },
            Inst::VecConst { dst: z, lo: 0, hi: 0 },
            Inst::VecInsert { dst: t0, elem: VecElem::I64, vec: z, lane: 0, val: e0 },
            Inst::VecInsert { dst: t1, elem: VecElem::I64, vec: t0, lane: 1, val: e1 },
            Inst::VecSplat { dst: sp, elem: VecElem::I64, src: e0 },
            Inst::VecInsert { dst: t2, elem: VecElem::I64, vec: sp, lane: 1, val: e1 },
            Inst::VecInsert { dst: t3, elem: VecElem::I64, vec: t2, lane: 0, val: e0 },
            Inst::VecBin { dst: sum, elem: VecElem::I8, op: VecBinOp::Add, lhs: t1, rhs: t3 },
            Inst::VecStore { ptr: pout, off: 0, val: sum },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![]);
        assert!(run(&mut f, 3));
        f.verify().unwrap();
        let has_ins_or_ext = f.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, Inst::VecInsert { .. } | Inst::VecExtract { .. } | Inst::VecSplat { .. }));
        assert!(
            !has_ins_or_ext,
            "identity 2-lane VecInsert/VecExtract/VecSplat reassembly must fold completely to v!\n{}",
            crate::dump::text(&f)
        );

        // Negative guard: swapped lanes `(lane 1 into 0, lane 0 into 1)` MUST NOT fold to `v`!
        let mut f_swap = SsaFn::new(1, "_w135_vec_swap_lanes_neg".into());
        let sb0 = f_swap.new_block();
        let [spin, spout] = new_vals(&mut f_swap, Ty::Ptr);
        let [sv, sz, st0, st1] = new_vals(&mut f_swap, Ty::V128);
        let [se0, se1] = new_vals(&mut f_swap, Ty::I64);
        f_swap.params = vec![(AbiReg::Gpr(0), Ty::Ptr, spin), (AbiReg::Gpr(1), Ty::Ptr, spout)];
        f_swap.blocks[sb0.index()].insts = vec![
            Inst::Param { dst: spin, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: spout, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::VecLoad { dst: sv, ptr: spin, off: 0 },
            Inst::VecExtract { dst: se0, dst_ty: Ty::I64, elem: VecElem::I64, vec: sv, lane: 0 },
            Inst::VecExtract { dst: se1, dst_ty: Ty::I64, elem: VecElem::I64, vec: sv, lane: 1 },
            Inst::VecConst { dst: sz, lo: 0, hi: 0 },
            Inst::VecInsert { dst: st0, elem: VecElem::I64, vec: sz, lane: 0, val: se1 },
            Inst::VecInsert { dst: st1, elem: VecElem::I64, vec: st0, lane: 1, val: se0 },
            Inst::VecStore { ptr: spout, off: 0, val: st1 },
        ];
        f_swap.blocks[sb0.index()].term = Terminator::Ret(vec![]);
        run(&mut f_swap, 3);
        f_swap.verify().unwrap();
        assert!(
            f_swap.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecInsert { .. })),
            "lane-swapping VecInsert must NOT fold to identity!"
        );

        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::patch::sym_hash;
            let nf_id = crate::emit_a64::compile_fn(&f).expect("compile _w135_vec_reassembly_id");
            let nf_sw = crate::emit_a64::compile_fn(&f_swap).expect("compile _w135_vec_swap_lanes_neg");
            let jit = jit_load_natives(vec![
                ("_w135_vec_reassembly_id", nf_id),
                ("_w135_vec_swap_lanes_neg", nf_sw),
            ]);
            let fid: extern "C" fn(*const u8, *mut u8) = unsafe {
                std::mem::transmute(jit.fn_addr(sym_hash("_w135_vec_reassembly_id")).unwrap() as usize)
            };
            let fsw: extern "C" fn(*const u8, *mut u8) = unsafe {
                std::mem::transmute(jit.fn_addr(sym_hash("_w135_vec_swap_lanes_neg")).unwrap() as usize)
            };
            let inp: [u8; 16] = std::array::from_fn(|i| (i as u8) + 1);
            let mut out = [0u8; 16];
            fid(inp.as_ptr(), out.as_mut_ptr());
            for i in 0..16 {
                assert_eq!(out[i], inp[i].wrapping_add(inp[i]));
            }
            fsw(inp.as_ptr(), out.as_mut_ptr());
            assert_eq!(&out[..8], &inp[8..]);
            assert_eq!(&out[8..], &inp[..8]);
        }
    }

    #[test]
    fn wave136_vec_instcombine_and_cse_with_jit() {
        // Exercises VecSplat(Const)->VecConst, VecBin constant/self/identity folds, VecUn(Not(Not(v)))->v,
        // VecBsl(0, t, f)->f, VecExtract(VecConst)->Const, and dom_gvn CSE on VecTbl + VecExtract!
        let mut f = SsaFn::new(0, "_w136_vec_ic_cse".into());
        let b0 = f.new_block();
        let [pin, ptbl, pout] = new_vals(&mut f, Ty::Ptr);
        let [v, tbl, c0, c1, c_all, v_xor_self, v_or_0, v_and_all, v_n1, v_n2, v_bsl, t1, t2, sum] =
            new_vals(&mut f, Ty::V128);
        let [k_b, k_ff, e1, e2, ex_c, ret_v] = new_vals(&mut f, Ty::I64);
        let [k8, k8_ff] = new_vals(&mut f, Ty::I8);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, pin),
            (AbiReg::Gpr(1), Ty::Ptr, ptbl),
            (AbiReg::Gpr(2), Ty::Ptr, pout),
        ];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: pin, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: ptbl, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: pout, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::VecLoad { dst: v, ptr: pin, off: 0 },
            Inst::VecLoad { dst: tbl, ptr: ptbl, off: 0 },
            Inst::Const { dst: k8, ty: Ty::I8, val: 0x0F },
            Inst::Const { dst: k8_ff, ty: Ty::I8, val: 0xFF },
            Inst::VecSplat { dst: c0, elem: VecElem::I8, src: k8 },
            Inst::VecSplat { dst: c_all, elem: VecElem::I8, src: k8_ff },
            Inst::VecBin { dst: v_xor_self, elem: VecElem::I8, op: VecBinOp::Xor, lhs: v, rhs: v },
            Inst::VecBin { dst: v_or_0, elem: VecElem::I8, op: VecBinOp::Or, lhs: v, rhs: v_xor_self },
            Inst::VecBin { dst: v_and_all, elem: VecElem::I8, op: VecBinOp::And, lhs: v_or_0, rhs: c_all },
            Inst::VecUn { dst: v_n1, elem: VecElem::I8, op: VecUnOp::Not, src: v_and_all },
            Inst::VecUn { dst: v_n2, elem: VecElem::I8, op: VecUnOp::Not, src: v_n1 },
            Inst::VecBsl { dst: v_bsl, mask: v_xor_self, tval: c_all, fval: v_n2 },
            Inst::VecBin { dst: c1, elem: VecElem::I8, op: VecBinOp::And, lhs: v_bsl, rhs: c0 },
            Inst::VecTbl { dst: t1, table: tbl, idx: c1 },
            Inst::VecTbl { dst: t2, table: tbl, idx: c1 },
            Inst::VecBin { dst: sum, elem: VecElem::I8, op: VecBinOp::Add, lhs: t1, rhs: t2 },
            Inst::VecStore { ptr: pout, off: 0, val: sum },
            Inst::VecExtract { dst: e1, dst_ty: Ty::I64, elem: VecElem::I64, vec: sum, lane: 0 },
            Inst::VecExtract { dst: e2, dst_ty: Ty::I64, elem: VecElem::I64, vec: sum, lane: 0 },
            Inst::VecExtract { dst: ex_c, dst_ty: Ty::I64, elem: VecElem::I64, vec: c0, lane: 1 },
            Inst::IntBin { dst: k_b, ty: Ty::I64, op: IntBinOp::Xor, lhs: e1, rhs: e2 },
            Inst::IntBin { dst: k_ff, ty: Ty::I64, op: IntBinOp::Add, lhs: k_b, rhs: ex_c },
            Inst::Copy { dst: ret_v, ty: Ty::I64, src: k_ff },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret_v)]);

        assert!(run(&mut f, 3));
        f.verify().unwrap();
        assert_eq!(
            f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::VecTbl { .. })).count(),
            1,
            "duplicate VecTbl must be CSE'd!\n{}",
            crate::dump::text(&f)
        );
        assert_eq!(
            f.blocks[0].insts.iter().filter(|i| matches!(i, Inst::VecExtract { .. })).count(),
            1,
            "duplicate VecExtract(sum, 0) must CSE to 1 while VecExtract(VecConst) folds!\n{}",
            crate::dump::text(&f)
        );
        assert!(
            !f.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::VecSplat { .. } | Inst::VecUn { .. } | Inst::VecBsl { .. })),
            "VecSplat(const), Not(Not(v)), and VecBsl(0) must all fold!\n{}",
            crate::dump::text(&f)
        );
        // Round 2 folds `Xor(e1, e1) -> 0` exposed by `VecExtract` CSE and DCEs `e1`!
        assert!(run(&mut f, 3));
        f.verify().unwrap();
        assert!(
            !f.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecExtract { .. })),
            "CSE-exposed Xor(e1, e1) -> 0 must allow DCE to remove the remaining VecExtract!\n{}",
            crate::dump::text(&f)
        );

        // Negative guard: `F32` `CmEq(v, v)` MUST NOT fold to all-ones (NaN != NaN!).
        let mut f_nan = SsaFn::new(1, "_w136_vec_f32_nan_neg".into());
        let nb0 = f_nan.new_block();
        let [npin, npout] = new_vals(&mut f_nan, Ty::Ptr);
        let [nv, ncmp] = new_vals(&mut f_nan, Ty::V128);
        f_nan.params = vec![(AbiReg::Gpr(0), Ty::Ptr, npin), (AbiReg::Gpr(1), Ty::Ptr, npout)];
        f_nan.blocks[nb0.index()].insts = vec![
            Inst::Param { dst: npin, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: npout, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::VecLoad { dst: nv, ptr: npin, off: 0 },
            Inst::VecBin { dst: ncmp, elem: VecElem::F32, op: VecBinOp::CmEq, lhs: nv, rhs: nv },
            Inst::VecStore { ptr: npout, off: 0, val: ncmp },
        ];
        f_nan.blocks[nb0.index()].term = Terminator::Ret(vec![]);
        run(&mut f_nan, 3);
        f_nan.verify().unwrap();
        assert!(
            f_nan.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecBin { op: VecBinOp::CmEq, .. })),
            "F32 CmEq(v, v) must NOT fold to all-ones because of NaN!"
        );

        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::patch::sym_hash;
            let nf = crate::emit_a64::compile_fn(&f).expect("compile _w136_vec_ic_cse");
            let jit = jit_load_natives(vec![("_w136_vec_ic_cse", nf)]);
            let fun: extern "C" fn(*const u8, *const u8, *mut u8) -> u64 = unsafe {
                std::mem::transmute(jit.fn_addr(sym_hash("_w136_vec_ic_cse")).unwrap() as usize)
            };
            let inp: [u8; 16] = std::array::from_fn(|i| (i as u8) + 0xA0);
            let tbl_b: [u8; 16] = std::array::from_fn(|i| (i as u8) * 3 + 1);
            let mut out = [0u8; 16];
            let got = fun(inp.as_ptr(), tbl_b.as_ptr(), out.as_mut_ptr());
            assert_eq!(got, 0x0F0F_0F0F_0F0F_0F0Fu64);
            for i in 0..16 {
                let want = tbl_b[(inp[i] & 0x0F) as usize].wrapping_mul(2);
                assert_eq!(out[i], want);
            }
        }
    }
}
