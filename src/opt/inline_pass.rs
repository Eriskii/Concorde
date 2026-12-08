//! Bitset/bit-width utilities and Pass O0A/O0C parallel small-leaf inliner (1:1 mirror of `defs.metal` + `inline_pass.metal`).

use super::analysis::insn_def;
use super::{
    OPT_MAX_FN_INSNS, OPT_MAX_INLINE_ACYCLIC_CALLEE, OPT_MAX_INLINE_CALLEE, OPT_MAX_INLINE_FN_INSNS, OPT_TRE_SLACK,
    OptFnMeta,
};
use crate::bytecode::*;

#[inline]
pub(super) fn fits_i32(v: i64) -> bool {
    v >= i32::MIN as i64 && v <= i32::MAX as i64
}

#[inline]
pub(super) fn is_bit(bits: &[u32], idx: usize) -> bool {
    ((bits[idx >> 5] >> (idx & 31)) & 1) != 0
}

#[inline]
pub(super) fn set_bit(bits: &mut [u32], idx: usize) {
    bits[idx >> 5] |= 1u32 << (idx & 31);
}

#[inline]
pub(super) fn clr_bit(bits: &mut [u32], idx: usize) {
    bits[idx >> 5] &= !(1u32 << (idx & 31));
}

#[inline]
pub(super) fn pow2_shift(u: u64) -> u32 {
    if u < 2 || (u & (u - 1)) != 0 {
        return 0;
    }
    let mut k = 0u32;
    let mut t = u;
    while (t & 1) == 0 && k < 63 {
        t >>= 1;
        k += 1;
    }
    k
}

#[inline]
pub(super) fn low_mask_bits(u: u64) -> u32 {
    if u == 0 || u == u64::MAX {
        return 0;
    }
    let p = u + 1;
    if (p & u) != 0 {
        return 0;
    }
    let mut k = 0u32;
    let mut t = p;
    while (t & 1) == 0 && k < 63 {
        t >>= 1;
        k += 1;
    }
    k
}

#[inline]
pub(super) fn val_bit_width(v: i64) -> u8 {
    if v < 0 {
        return 64;
    }
    let mut u = v as u64;
    if u == 0 {
        return 1;
    }
    let mut bits = 0u8;
    while u != 0 && bits < 64 {
        u >>= 1;
        bits += 1;
    }
    bits
}

#[inline]
pub fn find_fn_by_pc(fn_metas: &[OptFnMeta], target_pc: u32) -> Option<usize> {
    let mut lo = 0usize;
    let mut hi = fn_metas.len();
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if fn_metas[mid].old_pc < target_pc {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo < fn_metas.len() && fn_metas[lo].old_pc == target_pc { Some(lo) } else { None }
}

/// Returns expanded body length (`clen + early_OP_RET_count`, > 0) if call to `cid` at `call_pc`
/// inside `fid` is eligible for inlining:
/// - `cid != fid`: any leaf function `<= OPT_MAX_INLINE_CALLEE` (32) insns (including multi-return!)
#[inline]
fn inline_callee_body_len(
    in_code: &[u64],
    fn_metas: &[OptFnMeta],
    fid: usize,
    cid: usize,
    call_pc: usize,
    caller_len: usize,
    peeled_self: bool,
) -> usize {
    let _ = (call_pc, caller_len, peeled_self);
    let cm = fn_metas[cid];
    let clen = cm.old_len as usize;
    if cid == fid || clen == 0 || clen > OPT_MAX_INLINE_ACYCLIC_CALLEE || cm.param_count > 8 || cm.old_max_regs > 48 {
        return 0;
    }
    let cbase = cm.old_pc as usize;
    let mut early_rets = 0usize;
    let mut has_backedge = false;
    for i in 0..clen {
        let (op, _a, _b, _c, imm) = decode_insn(in_code[cbase + i]);
        if matches!(op, OP_CALL | OP_EXTERN_CALL | OP_ALLOCA | OP_RODATA_ADDR) {
            return 0;
        }
        if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
            let t = (i as i32) + imm;
            if t < 0 || (t as usize) > clen {
                return 0;
            }
            if imm <= 0 {
                has_backedge = true;
            }
        }
        if i + 1 < clen {
            if op == OP_RET {
                early_rets += 1;
            }
        } else if !matches!(op, OP_RET | OP_RET_VOID) {
            return 0;
        }
    }
    if has_backedge && clen > OPT_MAX_INLINE_CALLEE {
        return 0;
    }
    clen + early_rets
}

#[inline]
pub(super) fn scan_max_reg_plus1(code: &[u64], base: usize, len: usize, param_count: u32) -> u32 {
    let mut m = param_count.max(1);
    for pc in 0..len {
        let (op, a, b, c, imm) = decode_insn(code[base + pc]);
        let (a_u, b_u, c_u) = (a as u32, b as u32, c as u32);
        match op {
            OP_NOP | OP_JMP | OP_RET_VOID | OP_TRAP => {}
            OP_LOAD_IMM | OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_TBZ | OP_RET | OP_ALLOCA | OP_RODATA_ADDR => {
                m = m.max(a_u + 1);
            }
            OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_STORE64 | OP_LOAD8 | OP_ADD_IMM
            | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC | OP_I64_TO_F64
            | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK
            | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT | OP_UDIV_IMM | OP_UMOD_IMM => {
                m = m.max(a_u + 1).max(b_u + 1);
            }
            OP_STORE8 => {
                m = m.max(a_u + 1);
                if c == 0 {
                    m = m.max(b_u + 1);
                }
            }
            OP_BOUNDS_CHK => {
                m = m.max(a_u + 1);
                if c == 0 {
                    m = m.max(b_u + 1);
                }
            }
            OP_CMP_JZ => {
                m = m.max(a_u + 1);
                if (c & CMP_FLAG_IMM8) == 0 {
                    m = m.max(b_u + 1);
                }
            }
            OP_STORE_IDX64 | OP_STORE_IDX8 => {
                m = m.max(a_u + 1).max(b_u + 1);
                if imm == 0 {
                    m = m.max(c_u + 1);
                }
            }
            OP_CALL | OP_EXTERN_CALL => {
                m = m.max(a_u + 1);
                if c_u > 0 {
                    m = m.max(b_u + c_u);
                }
            }
            OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => {
                let d_u = (imm as u32) & 0xFF;
                m = m.max(a_u + 1).max(b_u + 1).max(c_u + 1).max(d_u + 1);
            }
            OP_CMP_SELECT => {
                let u = imm as u32;
                let lhs_u = u & 0xFF;
                let rhs_u = (u >> 8) & 0xFF;
                let fl = ((u >> 16) & 0xFF) as u8;
                m = m.max(a_u + 1).max(b_u + 1).max(c_u + 1).max(lhs_u + 1);
                if (fl & CMP_FLAG_IMM8) == 0 {
                    m = m.max(rhs_u + 1);
                }
            }
            _ => {
                m = m.max(a_u + 1).max(b_u + 1).max(c_u + 1);
            }
        }
    }
    m
}

#[inline]
fn callee_ro_param_mask(in_code: &[u64], cbase: usize, clen: usize, argc: u32) -> u32 {
    if argc == 0 {
        return 0;
    }
    let mut mask = if argc >= 32 { u32::MAX } else { (1u32 << argc) - 1 };
    for ci in 0..clen {
        let cw = in_code[cbase + ci];
        let (cop, ca, cb, cc, _) = decode_insn(cw);
        if let Some(def_r) = insn_def(cw) {
            if (def_r as u32) < argc && (def_r as u32) < 32 {
                mask &= !(1u32 << def_r);
            }
        } else if cop == OP_LOAD_HI32 && (ca as u32) < argc && (ca as u32) < 32 {
            mask &= !(1u32 << ca);
        } else if cop == OP_LDP64 {
            if (ca as u32) < argc && (ca as u32) < 32 {
                mask &= !(1u32 << ca);
            }
            if (cc as u32) < argc && (cc as u32) < 32 {
                mask &= !(1u32 << cc);
            }
        }
        if (cop == OP_CALL || cop == OP_EXTERN_CALL) && cc >= 2 && (cb as u32) < argc {
            return 0;
        }
    }
    mask
}

#[inline]
fn inline_copy_count(argc: u32, ro_mask: u32) -> usize {
    let mut cnt = 0usize;
    for k in 0..argc {
        if k >= 32 || (ro_mask & (1u32 << k)) == 0 {
            cnt += 1;
        }
    }
    cnt
}

#[inline]
fn inline_map_reg(r: u8, reg_off: u8, arg_base: u8, argc: u32, ro_mask: u32) -> u8 {
    if (r as u32) < argc && (r as u32) < 32 && (ro_mask & (1u32 << r)) != 0 {
        arg_base.wrapping_add(r)
    } else {
        r.wrapping_add(reg_off)
    }
}
fn offset_insn_regs(w: u64, reg_off: u8, arg_base: u8, argc: u32, ro_mask: u32) -> u64 {
    let (op, a, b, c, imm) = decode_insn(w);
    let ma = inline_map_reg(a, reg_off, arg_base, argc, ro_mask);
    let mb = inline_map_reg(b, reg_off, arg_base, argc, ro_mask);
    let mc = inline_map_reg(c, reg_off, arg_base, argc, ro_mask);
    match op {
        OP_NOP | OP_JMP | OP_RET_VOID | OP_TRAP => w,
        OP_LOAD_IMM | OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_TBZ | OP_RET | OP_ALLOCA | OP_RODATA_ADDR => {
            encode_insn(op, ma, b, c, imm)
        }
        OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_STORE64 | OP_LOAD8 | OP_ADD_IMM
        | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC | OP_I64_TO_F64
        | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK
        | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT | OP_UDIV_IMM | OP_UMOD_IMM => {
            encode_insn(op, ma, mb, c, imm)
        }
        OP_STORE8 | OP_BOUNDS_CHK => encode_insn(op, ma, if c == 0 { mb } else { b }, c, imm),
        OP_CMP_JZ => encode_insn(op, ma, if (c & CMP_FLAG_IMM8) == 0 { mb } else { b }, c, imm),
        OP_STORE_IDX64 | OP_STORE_IDX8 => encode_insn(op, ma, mb, if imm == 0 { mc } else { c }, imm),
        OP_CALL | OP_EXTERN_CALL => encode_insn(op, ma, if c > 0 { mb } else { b }, c, imm),
        OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => {
            let md = inline_map_reg((imm as u32 & 0xFF) as u8, reg_off, arg_base, argc, ro_mask);
            encode_insn(op, ma, mb, mc, md as i32)
        }
        OP_CMP_SELECT => {
            let u = imm as u32;
            let fl = ((u >> 16) & 0xFF) as u8;
            let ml = inline_map_reg((u & 0xFF) as u8, reg_off, arg_base, argc, ro_mask);
            let rhs = ((u >> 8) & 0xFF) as u8;
            let mr =
                if (fl & CMP_FLAG_IMM8) == 0 { inline_map_reg(rhs, reg_off, arg_base, argc, ro_mask) } else { rhs };
            let packed = (ml as i32) | ((mr as i32) << 8) | ((fl as i32) << 16);
            encode_insn(op, ma, mb, mc, packed)
        }
        _ => encode_insn(op, ma, mb, mc, imm),
    }
}
pub(super) fn shift_regs_ge(w: u64, thresh: u8) -> u64 {
    let (op, a, b, c, imm) = decode_insn(w);
    let sa = if a >= thresh { a.wrapping_add(1) } else { a };
    let sb = if b >= thresh { b.wrapping_add(1) } else { b };
    let sc = if c >= thresh { c.wrapping_add(1) } else { c };
    match op {
        OP_NOP | OP_JMP | OP_RET_VOID | OP_TRAP => w,
        OP_LOAD_IMM | OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_TBZ | OP_RET | OP_ALLOCA | OP_RODATA_ADDR => {
            encode_insn(op, sa, b, c, imm)
        }
        OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_STORE64 | OP_LOAD8 | OP_ADD_IMM
        | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC | OP_I64_TO_F64
        | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK
        | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT | OP_UDIV_IMM | OP_UMOD_IMM => {
            encode_insn(op, sa, sb, c, imm)
        }
        OP_STORE8 | OP_BOUNDS_CHK => encode_insn(op, sa, if c == 0 { sb } else { b }, c, imm),
        OP_CMP_JZ => encode_insn(op, sa, if (c & CMP_FLAG_IMM8) == 0 { sb } else { b }, c, imm),
        OP_STORE_IDX64 | OP_STORE_IDX8 => encode_insn(op, sa, sb, if imm == 0 { sc } else { c }, imm),
        OP_CALL | OP_EXTERN_CALL => encode_insn(op, sa, if c > 0 { sb } else { b }, c, imm),
        OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => {
            let d = (imm as u32 & 0xFF) as u8;
            let sd = if d >= thresh { d.wrapping_add(1) } else { d };
            encode_insn(op, sa, sb, sc, sd as i32)
        }
        OP_CMP_SELECT => {
            let u = imm as u32;
            let fl = ((u >> 16) & 0xFF) as u8;
            let l = (u & 0xFF) as u8;
            let sl = if l >= thresh { l.wrapping_add(1) } else { l };
            let r = ((u >> 8) & 0xFF) as u8;
            let sr = if (fl & CMP_FLAG_IMM8) == 0 && r >= thresh { r.wrapping_add(1) } else { r };
            let packed = (sl as i32) | ((sr as i32) << 8) | ((fl as i32) << 16);
            encode_insn(op, sa, sb, sc, packed)
        }
        _ => encode_insn(op, sa, sb, sc, imm),
    }
}

pub fn measure_inline_one_fn(in_code: &[u64], fn_metas: &[OptFnMeta], fid: usize) -> (u32, u32) {
    let fn_m = fn_metas[fid];
    let n = fn_m.old_len as usize;
    if n == 0 || n > OPT_MAX_INLINE_FN_INSNS {
        return (fn_m.old_len, fn_m.old_len + OPT_TRE_SLACK as u32);
    }
    let caller_base_reg = scan_max_reg_plus1(in_code, fn_m.old_pc as usize, n, fn_m.param_count.max(fn_m.old_max_regs));
    let mut out_len = 0usize;
    let mut peeled_self = false;
    for pc in 0..n {
        let w = in_code[fn_m.old_pc as usize + pc];
        let (op, _a, _b, c, imm) = decode_insn(w);
        let mut did_inline = false;
        if op == OP_CALL {
            if let Some(cid) = find_fn_by_pc(fn_metas, imm as u32) {
                let body_len = inline_callee_body_len(in_code, fn_metas, fid, cid, pc, n, peeled_self);
                if body_len > 0 {
                    let cm = fn_metas[cid];
                    let argc = c as u32;
                    let callee_regs = scan_max_reg_plus1(
                        in_code,
                        cm.old_pc as usize,
                        cm.old_len as usize,
                        cm.param_count.max(cm.old_max_regs),
                    );
                    let ro_mask = callee_ro_param_mask(in_code, cm.old_pc as usize, cm.old_len as usize, argc);
                    let site_len = inline_copy_count(argc, ro_mask) + body_len;
                    let rem_orig = n - pc - 1;
                    if argc == cm.param_count
                        && caller_base_reg + callee_regs <= 240
                        && out_len + site_len + rem_orig <= OPT_MAX_INLINE_FN_INSNS
                    {
                        out_len += site_len;
                        did_inline = true;
                        if cid == fid {
                            peeled_self = true;
                        }
                    }
                }
            }
        }
        if !did_inline {
            out_len += 1;
        }
    }
    (out_len as u32, (out_len + OPT_TRE_SLACK) as u32)
}

/// Returns true iff at least one call site in `in_code` is eligible for leaf inlining in another round.
pub fn has_inlineable_leaf_call(in_code: &[u64], fn_metas: &[OptFnMeta]) -> bool {
    for fid in 0..fn_metas.len() {
        let fn_m = fn_metas[fid];
        let n = fn_m.old_len as usize;
        if n == 0 || n > OPT_MAX_INLINE_FN_INSNS {
            continue;
        }
        let caller_base_reg =
            scan_max_reg_plus1(in_code, fn_m.old_pc as usize, n, fn_m.param_count.max(fn_m.old_max_regs));
        for pc in 0..n {
            let (op, _a, _b, c, imm) = decode_insn(in_code[fn_m.old_pc as usize + pc]);
            if op != OP_CALL {
                continue;
            }
            if let Some(cid) = find_fn_by_pc(fn_metas, imm as u32) {
                let body_len = inline_callee_body_len(in_code, fn_metas, fid, cid, pc, n, false);
                if body_len > 0 {
                    let cm = fn_metas[cid];
                    let argc = c as u32;
                    let callee_regs = scan_max_reg_plus1(
                        in_code,
                        cm.old_pc as usize,
                        cm.old_len as usize,
                        cm.param_count.max(cm.old_max_regs),
                    );
                    let ro_mask = callee_ro_param_mask(in_code, cm.old_pc as usize, cm.old_len as usize, argc);
                    let site_len = inline_copy_count(argc, ro_mask) + body_len;
                    if argc == cm.param_count
                        && caller_base_reg + callee_regs <= 240
                        && n - 1 + site_len <= OPT_MAX_INLINE_FN_INSNS
                    {
                        return true;
                    }
                }
            }
        }
    }
    false
}

pub fn expand_inline_one_fn(
    in_code: &[u64],
    fn_metas: &[OptFnMeta],
    exp_lens: &[u32],
    exp_pcs: &[u32],
    exp_code: &mut [u64],
    fid: usize,
) -> OptFnMeta {
    let fn_m = fn_metas[fid];
    let n = fn_m.old_len as usize;
    let out_base = exp_pcs[fid] as usize;
    let out_len_expected = exp_lens[fid] as usize;

    if n == 0 || n > OPT_MAX_INLINE_FN_INSNS {
        for pc in 0..n {
            let mut w = in_code[fn_m.old_pc as usize + pc];
            if (w & 0xFF) as u8 == OP_CALL {
                if let Some(cid) = find_fn_by_pc(fn_metas, (w >> 32) as u32) {
                    w = (w & 0xFFFF_FFFF) | ((exp_pcs[cid] as u64) << 32);
                }
            }
            exp_code[out_base + pc] = w;
        }
        return OptFnMeta {
            old_pc: exp_pcs[fid],
            old_len: fn_m.old_len,
            param_count: fn_m.param_count,
            old_max_regs: fn_m.old_max_regs,
        };
    }

    let caller_base_reg = scan_max_reg_plus1(in_code, fn_m.old_pc as usize, n, fn_m.param_count.max(fn_m.old_max_regs));

    let mut old_to_exp = [0u16; OPT_MAX_FN_INSNS];
    let mut cur = 0usize;
    let mut out_max_regs = caller_base_reg;
    let mut peeled_self = false;
    for pc in 0..n {
        old_to_exp[pc] = cur as u16;
        let w = in_code[fn_m.old_pc as usize + pc];
        let (op, _a, _b, c, imm) = decode_insn(w);
        let mut did_inline = false;
        if op == OP_CALL {
            if let Some(cid) = find_fn_by_pc(fn_metas, imm as u32) {
                let body_len = inline_callee_body_len(in_code, fn_metas, fid, cid, pc, n, peeled_self);
                if body_len > 0 {
                    let cm = fn_metas[cid];
                    let argc = c as u32;
                    let callee_regs = scan_max_reg_plus1(
                        in_code,
                        cm.old_pc as usize,
                        cm.old_len as usize,
                        cm.param_count.max(cm.old_max_regs),
                    );
                    let ro_mask = callee_ro_param_mask(in_code, cm.old_pc as usize, cm.old_len as usize, argc);
                    let site_len = inline_copy_count(argc, ro_mask) + body_len;
                    let rem_orig = n - pc - 1;
                    if argc == cm.param_count
                        && caller_base_reg + callee_regs <= 240
                        && cur + site_len + rem_orig <= OPT_MAX_INLINE_FN_INSNS
                    {
                        cur += site_len;
                        out_max_regs = out_max_regs.max(caller_base_reg + callee_regs);
                        did_inline = true;
                        if cid == fid {
                            peeled_self = true;
                        }
                    }
                }
            }
        }
        if !did_inline {
            cur += 1;
        }
    }

    cur = 0;
    peeled_self = false;
    let mut callee_map = [0u16; OPT_MAX_INLINE_ACYCLIC_CALLEE];
    for pc in 0..n {
        let mut w = in_code[fn_m.old_pc as usize + pc];
        let (op, a, b, c, imm) = decode_insn(w);
        let mut did_inline = false;
        if op == OP_CALL {
            if let Some(cid) = find_fn_by_pc(fn_metas, imm as u32) {
                let body_len = inline_callee_body_len(in_code, fn_metas, fid, cid, pc, n, peeled_self);
                if body_len > 0 {
                    let cm = fn_metas[cid];
                    let argc = c as u32;
                    let callee_regs = scan_max_reg_plus1(
                        in_code,
                        cm.old_pc as usize,
                        cm.old_len as usize,
                        cm.param_count.max(cm.old_max_regs),
                    );
                    let ro_mask = callee_ro_param_mask(in_code, cm.old_pc as usize, cm.old_len as usize, argc);
                    let site_len = inline_copy_count(argc, ro_mask) + body_len;
                    let rem_orig = n - pc - 1;
                    if argc == cm.param_count
                        && caller_base_reg + callee_regs <= 240
                        && cur + site_len + rem_orig <= OPT_MAX_INLINE_FN_INSNS
                    {
                        let reg_off = caller_base_reg as u8;
                        let clen = cm.old_len as usize;
                        let cbase = cm.old_pc as usize;
                        let mut cm_pos = 0usize;
                        for ci in 0..clen {
                            callee_map[ci] = cm_pos as u16;
                            let cop = (in_code[cbase + ci] & 0xFF) as u8;
                            cm_pos += if ci + 1 < clen && cop == OP_RET { 2 } else { 1 };
                        }
                        let inline_end = cur + site_len;
                        for k in 0..(argc as u8) {
                            if (k as u32) >= 32 || (ro_mask & (1u32 << k)) == 0 {
                                exp_code[out_base + cur] = encode_insn(OP_MOV, reg_off + k, b + k, 0, 0);
                                cur += 1;
                            }
                        }
                        let body_start = cur;
                        for ci in 0..(clen - 1) {
                            let cw = in_code[cbase + ci];
                            let (cop, ca, _cb, _cc, cimm) = decode_insn(cw);
                            if cop == OP_RET {
                                let ma = inline_map_reg(ca, reg_off, b, argc, ro_mask);
                                exp_code[out_base + cur] = encode_insn(OP_MOV, a, ma, 0, 0);
                                cur += 1;
                                exp_code[out_base + cur] =
                                    encode_insn(OP_JMP, 0, 0, 0, (inline_end as i32) - (cur as i32));
                                cur += 1;
                            } else if cop == OP_RET_VOID {
                                exp_code[out_base + cur] =
                                    encode_insn(OP_JMP, 0, 0, 0, (inline_end as i32) - (cur as i32));
                                cur += 1;
                            } else {
                                let mut ow = offset_insn_regs(cw, reg_off, b, argc, ro_mask);
                                if matches!(cop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
                                    let ot = (ci as i32) + cimm;
                                    let nt = if ot >= 0 && (ot as usize) < clen {
                                        body_start + (callee_map[ot as usize] as usize)
                                    } else {
                                        inline_end
                                    };
                                    let (oop, oa, ob, oc, _) = decode_insn(ow);
                                    ow = encode_insn(oop, oa, ob, oc, (nt as i32) - (cur as i32));
                                } else if cop == OP_CALL {
                                    ow = (ow & 0xFFFF_FFFF) | ((exp_pcs[cid] as u64) << 32);
                                }
                                exp_code[out_base + cur] = ow;
                                cur += 1;
                            }
                        }
                        let last_w = in_code[cbase + clen - 1];
                        let (lop, la, _, _, _) = decode_insn(last_w);
                        exp_code[out_base + cur] = if lop == OP_RET {
                            let ma = inline_map_reg(la, reg_off, b, argc, ro_mask);
                            encode_insn(OP_MOV, a, ma, 0, 0)
                        } else {
                            encode_insn(OP_NOP, 0, 0, 0, 0)
                        };
                        cur += 1;
                        did_inline = true;
                        if cid == fid {
                            peeled_self = true;
                        }
                    }
                }
            }
        }
        if !did_inline {
            if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
                let old_t = (pc as i32) + imm;
                let new_t = if old_t >= 0 && (old_t as usize) < n {
                    old_to_exp[old_t as usize] as usize
                } else {
                    out_len_expected
                };
                let new_rel = (new_t as i32) - (cur as i32);
                w = encode_insn(op, a, b, c, new_rel);
            } else if op == OP_CALL {
                if let Some(cid) = find_fn_by_pc(fn_metas, imm as u32) {
                    w = (w & 0xFFFF_FFFF) | ((exp_pcs[cid] as u64) << 32);
                }
            }
            exp_code[out_base + cur] = w;
            cur += 1;
        }
    }

    OptFnMeta {
        old_pc: exp_pcs[fid],
        old_len: cur as u32,
        param_count: fn_m.param_count,
        old_max_regs: out_max_regs.min(256),
    }
}
