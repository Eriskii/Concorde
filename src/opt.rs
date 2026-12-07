//! GPU-parallel MIR inliner, peephole, strength-reduction, rotate-fusion, dominating
//! bounds-check elimination, tail-recursion elimination, compare-branch fusion, DCE, and
//! register compaction optimizer (`src/shaders/opt.metal` + exact 1:1 Rust CPU reference mirror).
//!
//! 5-pass GPU pipeline:
//!   0A. `opt_measure_inline` (1 GPU thread / function): measures expanded length (+8 TRE headroom)
//!       after inlining eligible small single-exit leaf callees (<= 32 insns).
//!   0B. `encode_scan_u32`: hardware-SIMD exclusive prefix sum over expanded capacities.
//!   0C. `opt_expand_inline` (1 GPU thread / function): splices small leaf callees inline.
//!   1.  `opt_optimize_functions` (1 GPU thread / function): 3 iters of copy/const prop & folding,
//!       strength reduction (`OP_SHL_IMM`/`OP_SHR_IMM`/`OP_LSHR_IMM`/`OP_AND_MASK`), zero-hi-bits
//!       redundant mask elim, 32/64-bit `OP_ROR_IMM` fusion, `OP_LOAD_IDX8`/`OP_STORE_IDX8` fusion,
//!       dominating unsigned `OP_CMP_JZ` bounds-check elimination, `CMP + JZ/JNZ -> OP_CMP_JZ`,
//!       single-use `MOV` folding, DCE, NOP compaction, direct + associative-accumulator TRE,
//!       and pinned-aware dense register compaction.
//!   2.  `encode_scan_u32`: hardware-SIMD exclusive prefix sum -> dense final PC per function.
//!   3.  `opt_pack_and_patch_calls` (1 GPU thread / function): packs final bytecode & patches calls.

use std::collections::HashMap;

use crate::bytecode::*;
use crate::compiler::{CompiledFn, CompiledProgram};
use crate::metal::MetalContext;
use crate::scan;

pub const OPT_SHADER_SRC: &str = include_str!("shaders/opt.metal");
pub const OPT_KERNELS: &[&str] =
    &["opt_measure_inline", "opt_expand_inline", "opt_optimize_functions", "opt_pack_and_patch_calls"];

const OPT_MAX_FN_INSNS: usize = 2048;
const OPT_MAX_INLINE_CALLEE: usize = 32;
const OPT_MAX_INLINE_FN_INSNS: usize = 1900;
const OPT_TRE_SLACK: usize = 8;
const OPT_TRACK_REGS: usize = 64;

/// Per-function GPU metadata uploaded to optimizer kernels (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OptFnMeta {
    pub old_pc: u32,
    pub old_len: u32,
    pub param_count: u32,
    pub old_max_regs: u32,
}

const _: () = {
    assert!(std::mem::size_of::<OptFnMeta>() == 16);
};

/// Optimize a `CompiledProgram` completely on the Metal GPU using `OPT_KERNELS` + `SCAN_KERNELS`.
pub fn optimize_on_ctx(ctx: &MetalContext, prog: &CompiledProgram) -> Result<(CompiledProgram, f64), String> {
    let num_fns = prog.functions.len();
    let total_in = prog.code.len();
    if num_fns == 0 || total_in == 0 {
        return Ok((prog.clone(), 0.0));
    }

    let mut order: Vec<usize> = (0..num_fns).collect();
    order.sort_by_key(|&i| prog.functions[i].pc);

    let metas: Vec<OptFnMeta> = order
        .iter()
        .map(|&idx| {
            let f = &prog.functions[idx];
            OptFnMeta { old_pc: f.pc, old_len: f.code_len, param_count: f.param_count, old_max_regs: f.max_regs }
        })
        .collect();

    let num_fns_u32 = num_fns as u32;
    let in_code_buf = ctx.upload_slice(&prog.code)?;
    let meta_buf = ctx.upload_slice(&metas)?;
    let exp_lens_buf = ctx.alloc_buffer::<u32>(num_fns)?;
    let exp_caps_buf = ctx.alloc_buffer::<u32>(num_fns)?;
    let exp_pcs_buf = ctx.alloc_buffer::<u32>(num_fns)?;

    // Batch 0: Pass O0A (measure inlined lens + TRE headroom) + Pass O0B (SIMD prefix sum).
    let batch0 = ctx.begin_batch()?;
    batch0.bind_pipeline(ctx.pipeline("opt_measure_inline"));
    batch0.set_buffer(0, &in_code_buf);
    batch0.set_buffer(1, &meta_buf);
    batch0.set_buffer(2, &exp_lens_buf);
    batch0.set_buffer(3, &exp_caps_buf);
    batch0.set_bytes(4, &num_fns_u32);
    batch0.dispatch_threads(num_fns, SCAN_TG_SIZE);

    let exp_scan_scratch = scan::encode_scan_u32(ctx, &batch0, &exp_caps_buf, &exp_pcs_buf, num_fns)?;
    let gpu_ms_0 = batch0.commit_and_wait()?;

    let total_exp = (scan::scan_u32_total(&exp_scan_scratch) as usize).max(1);
    let exp_code_buf = ctx.alloc_buffer::<u64>(total_exp)?;
    let exp_metas_buf = ctx.alloc_buffer::<OptFnMeta>(num_fns)?;
    let scratch_buf = ctx.alloc_buffer::<u64>(total_exp)?;
    let new_lens_buf = ctx.alloc_buffer::<u32>(num_fns)?;
    let new_max_regs_buf = ctx.alloc_buffer::<u32>(num_fns)?;
    let new_pcs_buf = ctx.alloc_buffer::<u32>(num_fns)?;

    // Batch 1: Pass O0C (expand inline) + Pass O1 (parallel optimize + TRE) + Pass O2 (SIMD prefix sum).
    let batch1 = ctx.begin_batch()?;
    batch1.bind_pipeline(ctx.pipeline("opt_expand_inline"));
    batch1.set_buffer(0, &in_code_buf);
    batch1.set_buffer(1, &meta_buf);
    batch1.set_buffer(2, &exp_lens_buf);
    batch1.set_buffer(3, &exp_pcs_buf);
    batch1.set_buffer(4, &exp_code_buf);
    batch1.set_buffer(5, &exp_metas_buf);
    batch1.set_bytes(6, &num_fns_u32);
    batch1.dispatch_threads(num_fns, SCAN_TG_SIZE);

    batch1.bind_pipeline(ctx.pipeline("opt_optimize_functions"));
    batch1.set_buffer(0, &exp_code_buf);
    batch1.set_buffer(1, &exp_metas_buf);
    batch1.set_buffer(2, &scratch_buf);
    batch1.set_buffer(3, &new_lens_buf);
    batch1.set_buffer(4, &new_max_regs_buf);
    batch1.set_bytes(5, &num_fns_u32);
    batch1.dispatch_threads(num_fns, SCAN_TG_SIZE);

    let scan_scratch = scan::encode_scan_u32(ctx, &batch1, &new_lens_buf, &new_pcs_buf, num_fns)?;
    let gpu_ms_1 = batch1.commit_and_wait()?;

    let total_out = scan::scan_u32_total(&scan_scratch) as usize;
    let out_code_buf = ctx.alloc_buffer::<u64>(total_out.max(1))?;

    // Batch 2: Pass O3 (parallel pack & OP_CALL relocation).
    let batch2 = ctx.begin_batch()?;
    batch2.bind_pipeline(ctx.pipeline("opt_pack_and_patch_calls"));
    batch2.set_buffer(0, &scratch_buf);
    batch2.set_buffer(1, &exp_metas_buf);
    batch2.set_buffer(2, &new_lens_buf);
    batch2.set_buffer(3, &new_pcs_buf);
    batch2.set_buffer(4, &out_code_buf);
    batch2.set_bytes(5, &num_fns_u32);
    batch2.dispatch_threads(num_fns, SCAN_TG_SIZE);
    let gpu_ms_2 = batch2.commit_and_wait()?;

    let out_code = out_code_buf.as_slice()[..total_out].to_vec();
    let new_lens = new_lens_buf.as_slice();
    let new_pcs = new_pcs_buf.as_slice();
    let new_max_regs = new_max_regs_buf.as_slice();

    let mut functions = Vec::with_capacity(num_fns);
    let mut fn_by_name = HashMap::with_capacity(num_fns);
    for (sorted_i, &orig_idx) in order.iter().enumerate() {
        let orig = &prog.functions[orig_idx];
        fn_by_name.insert(orig.name.clone(), sorted_i);
        functions.push(CompiledFn {
            name: orig.name.clone(),
            fn_id: orig.fn_id,
            pc: new_pcs[sorted_i],
            code_len: new_lens[sorted_i],
            param_count: orig.param_count,
            max_regs: new_max_regs[sorted_i],
        });
    }

    let mut timings = prog.timings.clone();
    timings.total_insns = total_out;
    Ok((
        CompiledProgram { code: out_code, rodata: prog.rodata.clone(), functions, fn_by_name, timings },
        gpu_ms_0 + gpu_ms_1 + gpu_ms_2,
    ))
}

/// Exact 1:1 CPU reference mirror of `src/shaders/opt.metal` for offline execution & differential verification.
pub fn optimize_cpu_reference(prog: &CompiledProgram) -> CompiledProgram {
    let num_fns = prog.functions.len();
    let total_in = prog.code.len();
    if num_fns == 0 || total_in == 0 {
        return prog.clone();
    }

    let mut order: Vec<usize> = (0..num_fns).collect();
    order.sort_by_key(|&i| prog.functions[i].pc);

    let metas: Vec<OptFnMeta> = order
        .iter()
        .map(|&idx| {
            let f = &prog.functions[idx];
            OptFnMeta { old_pc: f.pc, old_len: f.code_len, param_count: f.param_count, old_max_regs: f.max_regs }
        })
        .collect();

    // Pass O0A: Measure expanded lens + TRE headroom
    let mut exp_lens = vec![0u32; num_fns];
    let mut exp_caps = vec![0u32; num_fns];
    for fid in 0..num_fns {
        let (el, ec) = cpu_ref::measure_inline_one_fn(&prog.code, &metas, fid);
        exp_lens[fid] = el;
        exp_caps[fid] = ec;
    }

    // Pass O0B: Exclusive prefix sum over exp_caps
    let mut exp_pcs = vec![0u32; num_fns];
    let mut exp_acc = 0u32;
    for fid in 0..num_fns {
        exp_pcs[fid] = exp_acc;
        exp_acc += exp_caps[fid];
    }

    // Pass O0C: Expand small leaf callees inline
    let mut exp_code = vec![0u64; (exp_acc as usize).max(1)];
    let mut exp_metas = vec![OptFnMeta::default(); num_fns];
    for fid in 0..num_fns {
        exp_metas[fid] = cpu_ref::expand_inline_one_fn(&prog.code, &metas, &exp_lens, &exp_pcs, &mut exp_code, fid);
    }

    // Pass O1: Optimize each function independently
    let mut scratch_code = exp_code;
    let mut new_lens = vec![0u32; num_fns];
    let mut new_max_regs = vec![0u32; num_fns];
    for fid in 0..num_fns {
        let (nl, nmr) = cpu_ref::optimize_one_fn(&mut scratch_code, exp_metas[fid]);
        new_lens[fid] = nl;
        new_max_regs[fid] = nmr;
    }

    // Pass O2: Exclusive prefix sum over new_lens
    let mut new_pcs = vec![0u32; num_fns];
    let mut acc = 0u32;
    for fid in 0..num_fns {
        new_pcs[fid] = acc;
        acc += new_lens[fid];
    }
    let total_out = acc as usize;

    // Pass O3: Pack & patch calls
    let mut out_code = vec![0u64; total_out];
    for fid in 0..num_fns {
        let src_base = exp_metas[fid].old_pc as usize;
        let dst_base = new_pcs[fid] as usize;
        let len = new_lens[fid] as usize;
        for i in 0..len {
            let mut w = scratch_code[src_base + i];
            if (w & 0xFF) as u8 == OP_CALL {
                let old_target = (w >> 32) as u32;
                if let Some(cid) = cpu_ref::find_fn_by_pc(&exp_metas, old_target) {
                    w = (w & 0xFFFF_FFFF) | ((new_pcs[cid] as u64) << 32);
                }
            }
            out_code[dst_base + i] = w;
        }
    }

    let mut functions = Vec::with_capacity(num_fns);
    let mut fn_by_name = HashMap::with_capacity(num_fns);
    for (sorted_i, &orig_idx) in order.iter().enumerate() {
        let orig = &prog.functions[orig_idx];
        fn_by_name.insert(orig.name.clone(), sorted_i);
        functions.push(CompiledFn {
            name: orig.name.clone(),
            fn_id: orig.fn_id,
            pc: new_pcs[sorted_i],
            code_len: new_lens[sorted_i],
            param_count: orig.param_count,
            max_regs: new_max_regs[sorted_i],
        });
    }

    let mut timings = prog.timings.clone();
    timings.total_insns = total_out;
    CompiledProgram { code: out_code, rodata: prog.rodata.clone(), functions, fn_by_name, timings }
}

mod cpu_ref {
    use super::{
        OPT_MAX_FN_INSNS, OPT_MAX_INLINE_CALLEE, OPT_MAX_INLINE_FN_INSNS, OPT_TRACK_REGS, OPT_TRE_SLACK, OptFnMeta,
    };
    use crate::bytecode::*;

    #[inline]
    fn fits_i32(v: i64) -> bool {
        v >= i32::MIN as i64 && v <= i32::MAX as i64
    }

    #[inline]
    fn is_bit(bits: &[u32], idx: usize) -> bool {
        ((bits[idx >> 5] >> (idx & 31)) & 1) != 0
    }

    #[inline]
    fn set_bit(bits: &mut [u32], idx: usize) {
        bits[idx >> 5] |= 1u32 << (idx & 31);
    }

    #[inline]
    fn clr_bit(bits: &mut [u32], idx: usize) {
        bits[idx >> 5] &= !(1u32 << (idx & 31));
    }

    #[inline]
    fn pow2_shift(u: u64) -> u32 {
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
    fn low_mask_bits(u: u64) -> u32 {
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
    fn val_bit_width(v: i64) -> u8 {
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

    #[inline]
    fn is_inline_leaf(in_code: &[u64], fn_metas: &[OptFnMeta], cid: usize) -> bool {
        let cm = fn_metas[cid];
        let clen = cm.old_len as usize;
        if clen == 0 || clen > OPT_MAX_INLINE_CALLEE || cm.param_count > 8 || cm.old_max_regs > 48 {
            return false;
        }
        let cbase = cm.old_pc as usize;
        for i in 0..clen {
            let op = (in_code[cbase + i] & 0xFF) as u8;
            if matches!(op, OP_CALL | OP_EXTERN_CALL | OP_ALLOCA | OP_RODATA_ADDR) {
                return false;
            }
            if i + 1 < clen {
                if matches!(op, OP_RET | OP_RET_VOID) {
                    return false;
                }
            } else if !matches!(op, OP_RET | OP_RET_VOID) {
                return false;
            }
        }
        true
    }

    #[inline]
    fn scan_max_reg_plus1(code: &[u64], base: usize, len: usize, param_count: u32) -> u32 {
        let mut m = param_count.max(1);
        for pc in 0..len {
            let (op, a, b, c, imm) = decode_insn(code[base + pc]);
            let (a_u, b_u, c_u) = (a as u32, b as u32, c as u32);
            match op {
                OP_NOP | OP_JMP | OP_RET_VOID | OP_TRAP => {}
                OP_LOAD_IMM | OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_RET | OP_ALLOCA | OP_RODATA_ADDR => {
                    m = m.max(a_u + 1);
                }
                OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_STORE64 | OP_LOAD8
                | OP_STORE8 | OP_ADD_IMM | OP_FNEG | OP_FSQRT | OP_FABS | OP_I64_TO_F64 | OP_U64_TO_F64
                | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM => {
                    m = m.max(a_u + 1).max(b_u + 1);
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
                OP_STORE_IDX8 => {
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
                _ => {
                    m = m.max(a_u + 1).max(b_u + 1).max(c_u + 1);
                }
            }
        }
        m
    }

    #[inline]
    fn offset_insn_regs(w: u64, reg_off: u8) -> u64 {
        let (op, a, b, c, imm) = decode_insn(w);
        match op {
            OP_NOP | OP_JMP | OP_RET_VOID | OP_TRAP => w,
            OP_LOAD_IMM | OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_RET | OP_ALLOCA | OP_RODATA_ADDR => {
                encode_insn(op, a.wrapping_add(reg_off), b, c, imm)
            }
            OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_STORE64 | OP_LOAD8 | OP_STORE8
            | OP_ADD_IMM | OP_FNEG | OP_FSQRT | OP_FABS | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64
            | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM => {
                encode_insn(op, a.wrapping_add(reg_off), b.wrapping_add(reg_off), c, imm)
            }
            OP_BOUNDS_CHK => {
                encode_insn(op, a.wrapping_add(reg_off), if c == 0 { b.wrapping_add(reg_off) } else { b }, c, imm)
            }
            OP_CMP_JZ => encode_insn(
                op,
                a.wrapping_add(reg_off),
                if (c & CMP_FLAG_IMM8) == 0 { b.wrapping_add(reg_off) } else { b },
                c,
                imm,
            ),
            OP_STORE_IDX8 => encode_insn(
                op,
                a.wrapping_add(reg_off),
                b.wrapping_add(reg_off),
                if imm == 0 { c.wrapping_add(reg_off) } else { c },
                imm,
            ),
            _ => encode_insn(op, a.wrapping_add(reg_off), b.wrapping_add(reg_off), c.wrapping_add(reg_off), imm),
        }
    }

    #[inline]
    fn shift_regs_ge(w: u64, thresh: u8) -> u64 {
        let (op, a, b, c, imm) = decode_insn(w);
        let sa = if a >= thresh { a.wrapping_add(1) } else { a };
        let sb = if b >= thresh { b.wrapping_add(1) } else { b };
        let sc = if c >= thresh { c.wrapping_add(1) } else { c };
        match op {
            OP_NOP | OP_JMP | OP_RET_VOID | OP_TRAP => w,
            OP_LOAD_IMM | OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_RET | OP_ALLOCA | OP_RODATA_ADDR => {
                encode_insn(op, sa, b, c, imm)
            }
            OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_STORE64 | OP_LOAD8 | OP_STORE8
            | OP_ADD_IMM | OP_FNEG | OP_FSQRT | OP_FABS | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64
            | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM => {
                encode_insn(op, sa, sb, c, imm)
            }
            OP_BOUNDS_CHK => encode_insn(op, sa, if c == 0 { sb } else { b }, c, imm),
            OP_CMP_JZ => encode_insn(op, sa, if (c & CMP_FLAG_IMM8) == 0 { sb } else { b }, c, imm),
            OP_STORE_IDX8 => encode_insn(op, sa, sb, if imm == 0 { sc } else { c }, imm),
            OP_CALL | OP_EXTERN_CALL => encode_insn(op, sa, if c > 0 { sb } else { b }, c, imm),
            _ => encode_insn(op, sa, sb, sc, imm),
        }
    }

    pub fn measure_inline_one_fn(in_code: &[u64], fn_metas: &[OptFnMeta], fid: usize) -> (u32, u32) {
        let fn_m = fn_metas[fid];
        let n = fn_m.old_len as usize;
        if n == 0 || n > OPT_MAX_INLINE_FN_INSNS {
            return (fn_m.old_len, fn_m.old_len + OPT_TRE_SLACK as u32);
        }
        let caller_base_reg =
            scan_max_reg_plus1(in_code, fn_m.old_pc as usize, n, fn_m.param_count.max(fn_m.old_max_regs));
        let mut out_len = 0usize;
        for pc in 0..n {
            let w = in_code[fn_m.old_pc as usize + pc];
            let (op, _a, _b, c, imm) = decode_insn(w);
            let mut did_inline = false;
            if op == OP_CALL {
                if let Some(cid) = find_fn_by_pc(fn_metas, imm as u32) {
                    if cid != fid && is_inline_leaf(in_code, fn_metas, cid) {
                        let cm = fn_metas[cid];
                        let argc = c as u32;
                        let callee_regs = scan_max_reg_plus1(
                            in_code,
                            cm.old_pc as usize,
                            cm.old_len as usize,
                            cm.param_count.max(cm.old_max_regs),
                        );
                        let site_len = (argc + cm.old_len) as usize;
                        let rem_orig = n - pc - 1;
                        if argc == cm.param_count
                            && caller_base_reg + callee_regs <= 240
                            && out_len + site_len + rem_orig <= OPT_MAX_INLINE_FN_INSNS
                        {
                            out_len += site_len;
                            did_inline = true;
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

        let caller_base_reg =
            scan_max_reg_plus1(in_code, fn_m.old_pc as usize, n, fn_m.param_count.max(fn_m.old_max_regs));

        let mut old_to_exp = [0u16; OPT_MAX_FN_INSNS];
        let mut cur = 0usize;
        let mut out_max_regs = caller_base_reg;
        for pc in 0..n {
            old_to_exp[pc] = cur as u16;
            let w = in_code[fn_m.old_pc as usize + pc];
            let (op, _a, _b, c, imm) = decode_insn(w);
            let mut did_inline = false;
            if op == OP_CALL {
                if let Some(cid) = find_fn_by_pc(fn_metas, imm as u32) {
                    if cid != fid && is_inline_leaf(in_code, fn_metas, cid) {
                        let cm = fn_metas[cid];
                        let argc = c as u32;
                        let callee_regs = scan_max_reg_plus1(
                            in_code,
                            cm.old_pc as usize,
                            cm.old_len as usize,
                            cm.param_count.max(cm.old_max_regs),
                        );
                        let site_len = (argc + cm.old_len) as usize;
                        let rem_orig = n - pc - 1;
                        if argc == cm.param_count
                            && caller_base_reg + callee_regs <= 240
                            && cur + site_len + rem_orig <= OPT_MAX_INLINE_FN_INSNS
                        {
                            cur += site_len;
                            out_max_regs = out_max_regs.max(caller_base_reg + callee_regs);
                            did_inline = true;
                        }
                    }
                }
            }
            if !did_inline {
                cur += 1;
            }
        }

        cur = 0;
        for pc in 0..n {
            let mut w = in_code[fn_m.old_pc as usize + pc];
            let (op, a, b, c, imm) = decode_insn(w);
            let mut did_inline = false;
            if op == OP_CALL {
                if let Some(cid) = find_fn_by_pc(fn_metas, imm as u32) {
                    if cid != fid && is_inline_leaf(in_code, fn_metas, cid) {
                        let cm = fn_metas[cid];
                        let argc = c as u32;
                        let callee_regs = scan_max_reg_plus1(
                            in_code,
                            cm.old_pc as usize,
                            cm.old_len as usize,
                            cm.param_count.max(cm.old_max_regs),
                        );
                        let site_len = (argc + cm.old_len) as usize;
                        let rem_orig = n - pc - 1;
                        if argc == cm.param_count
                            && caller_base_reg + callee_regs <= 240
                            && cur + site_len + rem_orig <= OPT_MAX_INLINE_FN_INSNS
                        {
                            let reg_off = caller_base_reg as u8;
                            for k in 0..(argc as u8) {
                                exp_code[out_base + cur] = encode_insn(OP_MOV, reg_off + k, b + k, 0, 0);
                                cur += 1;
                            }
                            let clen = cm.old_len as usize;
                            for ci in 0..(clen - 1) {
                                exp_code[out_base + cur] = offset_insn_regs(in_code[cm.old_pc as usize + ci], reg_off);
                                cur += 1;
                            }
                            let last_w = in_code[cm.old_pc as usize + clen - 1];
                            let (lop, la, _, _, _) = decode_insn(last_w);
                            exp_code[out_base + cur] = if lop == OP_RET {
                                encode_insn(OP_MOV, a, la.wrapping_add(reg_off), 0, 0)
                            } else {
                                encode_insn(OP_NOP, 0, 0, 0, 0)
                            };
                            cur += 1;
                            did_inline = true;
                        }
                    }
                }
            }
            if !did_inline {
                if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) {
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

    #[inline]
    fn insn_reads(word: u64, r: u8) -> bool {
        let (op, a, b, c, imm) = decode_insn(word);
        match op {
            OP_NOP | OP_LOAD_IMM | OP_JMP | OP_RET_VOID | OP_ALLOCA | OP_RODATA_ADDR | OP_TRAP => false,
            OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_RET => a == r,
            OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_LOAD8 | OP_ADD_IMM | OP_FNEG
            | OP_FSQRT | OP_FABS | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM
            | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM => b == r,
            OP_STORE64 | OP_STORE8 => a == r || b == r,
            OP_BOUNDS_CHK => a == r || (c == 0 && b == r),
            OP_CMP_JZ => a == r || ((c & CMP_FLAG_IMM8) == 0 && b == r),
            OP_STORE_IDX64 => a == r || b == r || c == r,
            OP_STORE_IDX8 => a == r || b == r || (imm == 0 && c == r),
            OP_CALL | OP_EXTERN_CALL => c > 0 && (r as u32) >= (b as u32) && (r as u32) < (b as u32) + (c as u32),
            _ => b == r || c == r,
        }
    }

    #[inline]
    fn insn_def(word: u64) -> Option<u8> {
        let (op, a, _b, _c, _imm) = decode_insn(word);
        match op {
            OP_LOAD_IMM | OP_MOV | OP_ADD | OP_SUB | OP_MUL | OP_DIV | OP_MOD | OP_BIT_AND | OP_BIT_OR | OP_BIT_XOR
            | OP_SHL | OP_SHR | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_EQ | OP_NE | OP_LT | OP_LE | OP_GT
            | OP_GE | OP_CALL | OP_ALLOCA | OP_LOAD64 | OP_LOAD_IDX64 | OP_ADD_IMM | OP_EXTERN_CALL | OP_LOAD8
            | OP_RODATA_ADDR | OP_UDIV | OP_UMOD | OP_LSHR | OP_ULT | OP_ULE | OP_UGT | OP_UGE | OP_FADD | OP_FSUB
            | OP_FMUL | OP_FDIV | OP_FNEG | OP_FSQRT | OP_FABS | OP_FEQ | OP_FNE | OP_FLT | OP_FLE | OP_FGT
            | OP_FGE | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM
            | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM | OP_LOAD_IDX8 => Some(a),
            _ => None,
        }
    }

    #[inline]
    fn is_pure_def(op: u8) -> bool {
        matches!(
            op,
            OP_LOAD_IMM
                | OP_LOAD_HI32
                | OP_MOV
                | OP_ADD
                | OP_SUB
                | OP_MUL
                | OP_BIT_AND
                | OP_BIT_OR
                | OP_BIT_XOR
                | OP_SHL
                | OP_SHR
                | OP_NEG
                | OP_NOT
                | OP_BIT_NOT
                | OP_BOOL_NORM
                | OP_EQ
                | OP_NE
                | OP_LT
                | OP_LE
                | OP_GT
                | OP_GE
                | OP_ADD_IMM
                | OP_RODATA_ADDR
                | OP_LSHR
                | OP_ULT
                | OP_ULE
                | OP_UGT
                | OP_UGE
                | OP_FADD
                | OP_FSUB
                | OP_FMUL
                | OP_FDIV
                | OP_FNEG
                | OP_FSQRT
                | OP_FABS
                | OP_FEQ
                | OP_FNE
                | OP_FLT
                | OP_FLE
                | OP_FGT
                | OP_FGE
                | OP_I64_TO_F64
                | OP_U64_TO_F64
                | OP_F64_TO_I64
                | OP_F64_TO_U64
                | OP_SHL_IMM
                | OP_SHR_IMM
                | OP_LSHR_IMM
                | OP_AND_MASK
                | OP_ROR_IMM
        )
    }

    fn is_dead_straight(
        code: &[u64],
        base: usize,
        n: usize,
        leader_bits: &[u32; 64],
        start_pc: usize,
        reg: u8,
    ) -> bool {
        let limit = n.min(start_pc + 32);
        for q in start_pc..limit {
            if q > start_pc && is_bit(leader_bits, q) {
                return false;
            }
            let w = code[base + q];
            let op = (w & 0xFF) as u8;
            if op == OP_NOP {
                continue;
            }
            if insn_reads(w, reg) {
                return false;
            }
            if matches!(op, OP_RET | OP_RET_VOID | OP_TRAP) {
                return true;
            }
            if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) {
                return false;
            }
            if insn_def(w) == Some(reg) {
                return true;
            }
        }
        limit >= n
    }

    fn is_dead_from(code: &[u64], base: usize, n: usize, leader_bits: &[u32; 64], start_pc: usize, reg: u8) -> bool {
        let limit = n.min(start_pc + 128);
        for q in start_pc..limit {
            if q > start_pc && is_bit(leader_bits, q) {
                return false;
            }
            let w = code[base + q];
            let op = (w & 0xFF) as u8;
            if op == OP_NOP {
                continue;
            }
            if insn_reads(w, reg) {
                return false;
            }
            if matches!(op, OP_RET | OP_RET_VOID | OP_TRAP) {
                return true;
            }
            if op == OP_JMP {
                let imm = (w >> 32) as u32 as i32;
                let t = (q as i32) + imm;
                if t >= 0 && (t as usize) < n {
                    return is_dead_straight(code, base, n, leader_bits, t as usize, reg);
                }
                return false;
            }
            if matches!(op, OP_JZ | OP_JNZ | OP_CMP_JZ) {
                let imm = (w >> 32) as u32 as i32;
                let t = (q as i32) + imm;
                if t > q as i32 && (t as usize) < n && q + 1 < n {
                    return is_dead_straight(code, base, n, leader_bits, q + 1, reg)
                        && is_dead_straight(code, base, n, leader_bits, t as usize, reg);
                }
                return false;
            }
            if insn_def(w) == Some(reg) {
                return true;
            }
        }
        limit >= n
    }

    #[inline]
    fn cmp_op_to_cond(op: u8) -> u8 {
        match op {
            OP_EQ => CMP_COND_EQ,
            OP_NE => CMP_COND_NE,
            OP_LT => CMP_COND_LT,
            OP_GE => CMP_COND_GE,
            OP_LE => CMP_COND_LE,
            OP_GT => CMP_COND_GT,
            OP_ULT => CMP_COND_LT | CMP_FLAG_UNSIGNED,
            OP_UGE => CMP_COND_GE | CMP_FLAG_UNSIGNED,
            OP_ULE => CMP_COND_LE | CMP_FLAG_UNSIGNED,
            _ => CMP_COND_GT | CMP_FLAG_UNSIGNED,
        }
    }

    #[inline]
    fn swap_cmp_cond(cond: u8) -> u8 {
        let uns = cond & CMP_FLAG_UNSIGNED;
        match cond & 7 {
            CMP_COND_LT => CMP_COND_GT | uns,
            CMP_COND_GT => CMP_COND_LT | uns,
            CMP_COND_LE => CMP_COND_GE | uns,
            CMP_COND_GE => CMP_COND_LE | uns,
            _ => cond,
        }
    }

    #[inline]
    fn fcmp_op_to_cond(op: u8) -> u8 {
        match op {
            OP_FEQ => CMP_COND_EQ,
            OP_FNE => CMP_COND_NE,
            OP_FLT => CMP_COND_LT,
            OP_FGE => CMP_COND_GE,
            OP_FLE => CMP_COND_LE,
            _ => CMP_COND_GT,
        }
    }

    const OPT_LD_SLOTS: usize = 8;
    const OPT_CHK_SLOTS: usize = 8;

    #[derive(Clone, Copy)]
    struct OptMemState {
        add_imm_bits: [u32; 2],
        add_imm_src: [u8; OPT_TRACK_REGS],
        add_imm_off: [i32; OPT_TRACK_REGS],
        add_imm_src_mod: [u16; OPT_TRACK_REGS],
        ld_valid: u32,
        ld_next: u32,
        ld_base: [u8; OPT_LD_SLOTS],
        ld_off: [i32; OPT_LD_SLOTS],
        ld_reg: [u8; OPT_LD_SLOTS],
        ld_is8: [u8; OPT_LD_SLOTS],
        chk_valid: u32,
        chk_next: u32,
        chk_idx: [u8; OPT_CHK_SLOTS],
        chk_len_reg: [u8; OPT_CHK_SLOTS],
        chk_len_imm: [i32; OPT_CHK_SLOTS],
        chk_is_const: [u8; OPT_CHK_SLOTS],
    }

    impl OptMemState {
        fn new() -> Self {
            Self {
                add_imm_bits: [0; 2],
                add_imm_src: [0; OPT_TRACK_REGS],
                add_imm_off: [0; OPT_TRACK_REGS],
                add_imm_src_mod: [0; OPT_TRACK_REGS],
                ld_valid: 0,
                ld_next: 0,
                ld_base: [0; OPT_LD_SLOTS],
                ld_off: [0; OPT_LD_SLOTS],
                ld_reg: [0; OPT_LD_SLOTS],
                ld_is8: [0; OPT_LD_SLOTS],
                chk_valid: 0,
                chk_next: 0,
                chk_idx: [0; OPT_CHK_SLOTS],
                chk_len_reg: [0; OPT_CHK_SLOTS],
                chk_len_imm: [0; OPT_CHK_SLOTS],
                chk_is_const: [0; OPT_CHK_SLOTS],
            }
        }

        #[inline]
        fn clear_on_target(&mut self) {
            self.ld_valid = 0;
            self.chk_valid = 0;
        }

        #[inline]
        fn clear_on_leader(&mut self) {
            self.add_imm_bits = [0; 2];
        }

        #[inline]
        fn clear_all(&mut self) {
            self.add_imm_bits = [0; 2];
            self.ld_valid = 0;
            self.ld_next = 0;
            self.chk_valid = 0;
            self.chk_next = 0;
        }

        #[inline]
        fn clear_loads(&mut self) {
            self.ld_valid = 0;
        }

        #[inline]
        fn invalidate_reg(&mut self, reg: u8) {
            let ru = reg as usize;
            if ru < OPT_TRACK_REGS {
                clr_bit(&mut self.add_imm_bits, ru);
            }
            for s in 0..OPT_LD_SLOTS {
                if (self.ld_valid & (1u32 << s)) != 0 && (self.ld_base[s] == reg || self.ld_reg[s] == reg) {
                    self.ld_valid &= !(1u32 << s);
                }
            }
            for s in 0..OPT_CHK_SLOTS {
                if (self.chk_valid & (1u32 << s)) != 0
                    && (self.chk_idx[s] == reg || (self.chk_is_const[s] == 0 && self.chk_len_reg[s] == reg))
                {
                    self.chk_valid &= !(1u32 << s);
                }
            }
        }

        #[inline]
        fn lookup_load(&self, base: u8, off: i32, is8: u8) -> Option<u8> {
            for s in 0..OPT_LD_SLOTS {
                if (self.ld_valid & (1u32 << s)) != 0
                    && self.ld_base[s] == base
                    && self.ld_off[s] == off
                    && self.ld_is8[s] == is8
                {
                    return Some(self.ld_reg[s]);
                }
            }
            None
        }

        #[inline]
        fn record_load(&mut self, base: u8, off: i32, reg: u8, is8: u8) {
            let mut slot = (self.ld_next & 7) as usize;
            for s in 0..OPT_LD_SLOTS {
                if (self.ld_valid & (1u32 << s)) == 0 {
                    slot = s;
                    break;
                }
            }
            self.ld_base[slot] = base;
            self.ld_off[slot] = off;
            self.ld_reg[slot] = reg;
            self.ld_is8[slot] = is8;
            self.ld_valid |= 1u32 << slot;
            self.ld_next = ((slot as u32) + 1) & 7;
        }

        #[inline]
        fn has_chk(&self, idx: u8, len_reg: u8, len_imm: i32, is_const: u8) -> bool {
            for s in 0..OPT_CHK_SLOTS {
                if (self.chk_valid & (1u32 << s)) != 0 && self.chk_idx[s] == idx {
                    if is_const != 0 {
                        if self.chk_is_const[s] != 0 && self.chk_len_imm[s] >= 0 && self.chk_len_imm[s] <= len_imm {
                            return true;
                        }
                    } else if self.chk_is_const[s] == 0 && self.chk_len_reg[s] == len_reg {
                        return true;
                    }
                }
            }
            false
        }

        #[inline]
        fn record_chk(&mut self, idx: u8, len_reg: u8, len_imm: i32, is_const: u8) {
            if self.has_chk(idx, len_reg, len_imm, is_const) {
                return;
            }
            let mut slot = (self.chk_next & 7) as usize;
            for s in 0..OPT_CHK_SLOTS {
                if (self.chk_valid & (1u32 << s)) == 0 {
                    slot = s;
                    break;
                }
            }
            self.chk_idx[slot] = idx;
            self.chk_len_reg[slot] = len_reg;
            self.chk_len_imm[slot] = len_imm;
            self.chk_is_const[slot] = is_const;
            self.chk_valid |= 1u32 << slot;
            self.chk_next = ((slot as u32) + 1) & 7;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn invalidate_reg(
        const_bits: &mut [u32; 2],
        copy_bits: &mut [u32; 2],
        copy_src: &[u8; OPT_TRACK_REGS],
        ub_bits: &mut [u32; 2],
        zero_hi: &mut [u8; OPT_TRACK_REGS],
        shift_kind: &mut [u8; OPT_TRACK_REGS],
        add_bits: &mut [u32; 2],
        last_mod_pc: &mut [u16; OPT_TRACK_REGS],
        mem: &mut OptMemState,
        reg: u8,
        mod_stamp: u16,
    ) {
        let ru = reg as usize;
        if ru < OPT_TRACK_REGS {
            clr_bit(const_bits, ru);
            clr_bit(copy_bits, ru);
            clr_bit(ub_bits, ru);
            clr_bit(add_bits, ru);
            zero_hi[ru] = 0;
            shift_kind[ru] = 0;
            last_mod_pc[ru] = mod_stamp;
        }
        mem.invalidate_reg(reg);
        for k in 0..OPT_TRACK_REGS {
            if is_bit(copy_bits, k) && copy_src[k] == reg {
                clr_bit(copy_bits, k);
            }
        }
    }

    #[inline]
    fn resolve_copy(copy_bits: &[u32; 2], copy_src: &[u8; OPT_TRACK_REGS], r: u8) -> u8 {
        let ru = r as usize;
        if ru < OPT_TRACK_REGS && is_bit(copy_bits, ru) { copy_src[ru] } else { r }
    }

    fn count_uses(code: &[u64], base: usize, n: usize, leader_bits: &[u32; 64], use_cnt: &mut [u16; 256]) {
        use_cnt.fill(0);
        for pc in 0..n {
            let (op, a, b, c, imm) = decode_insn(code[base + pc]);
            let mut inc = |r: u8| {
                let slot = &mut use_cnt[r as usize];
                if *slot < 65000 {
                    *slot += 1;
                }
            };
            match op {
                OP_NOP | OP_LOAD_IMM | OP_JMP | OP_RET_VOID | OP_ALLOCA | OP_RODATA_ADDR | OP_TRAP => {}
                OP_LOAD_HI32 => {
                    let paired = pc > 0 && !is_bit(leader_bits, pc) && {
                        let (pop, pa, _, _, _) = decode_insn(code[base + pc - 1]);
                        pop == OP_LOAD_IMM && pa == a
                    };
                    if !paired {
                        inc(a);
                    }
                }
                OP_JZ | OP_JNZ | OP_RET => inc(a),
                OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_LOAD8 | OP_ADD_IMM | OP_FNEG
                | OP_FSQRT | OP_FABS | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM
                | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM => inc(b),
                OP_STORE64 | OP_STORE8 => {
                    inc(a);
                    inc(b);
                }
                OP_BOUNDS_CHK => {
                    inc(a);
                    if c == 0 {
                        inc(b);
                    }
                }
                OP_CMP_JZ => {
                    inc(a);
                    if (c & CMP_FLAG_IMM8) == 0 {
                        inc(b);
                    }
                }
                OP_STORE_IDX64 => {
                    inc(a);
                    inc(b);
                    inc(c);
                }
                OP_STORE_IDX8 => {
                    inc(a);
                    inc(b);
                    if imm == 0 {
                        inc(c);
                    }
                }
                OP_CALL | OP_EXTERN_CALL => {
                    for k in 0..(c as usize) {
                        if (b as usize) + k < 256 {
                            inc((b as usize + k) as u8);
                        }
                    }
                }
                _ => {
                    inc(b);
                    inc(c);
                }
            }
        }
    }

    pub fn optimize_one_fn(scratch_code: &mut [u64], fn_meta: OptFnMeta) -> (u32, u32) {
        let base = fn_meta.old_pc as usize;
        let n = fn_meta.old_len as usize;
        if n == 0 || n > OPT_MAX_FN_INSNS {
            return (fn_meta.old_len, fn_meta.old_max_regs);
        }

        // 1. Mark basic-block leaders & actual branch targets.
        let mut leader_bits = [0u32; 64];
        let mut target_bits = [0u32; 64];
        set_bit(&mut leader_bits, 0);
        set_bit(&mut target_bits, 0);
        for pc in 0..n {
            let (op, _a, _b, _c, imm) = decode_insn(scratch_code[base + pc]);
            if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) {
                let t = (pc as i32) + imm;
                if t >= 0 && (t as usize) < n {
                    set_bit(&mut leader_bits, t as usize);
                    set_bit(&mut target_bits, t as usize);
                }
                if pc + 1 < n {
                    set_bit(&mut leader_bits, pc + 1);
                }
            }
        }

        // 1b. Whole-function single-def non-negative constant registers.
        let mut single_const_bits = [0u32; 2];
        let mut single_const_val = [0u64; OPT_TRACK_REGS];
        let mut def_cnt = [0u8; OPT_TRACK_REGS];
        for r in 0..OPT_TRACK_REGS {
            def_cnt[r] = if (r as u32) < fn_meta.param_count { 2 } else { 0 };
        }
        for pc in 0..n {
            let w = scratch_code[base + pc];
            let (op, a, _, _, imm) = decode_insn(w);
            if op == OP_LOAD_HI32 {
                if (a as usize) < OPT_TRACK_REGS {
                    def_cnt[a as usize] = 2;
                    clr_bit(&mut single_const_bits, a as usize);
                }
                continue;
            }
            if let Some(dr) = insn_def(w) {
                let dru = dr as usize;
                if dru < OPT_TRACK_REGS {
                    if def_cnt[dru] == 0 && op == OP_LOAD_IMM && imm >= 0 {
                        def_cnt[dru] = 1;
                        set_bit(&mut single_const_bits, dru);
                        single_const_val[dru] = imm as u64;
                    } else {
                        def_cnt[dru] = 2;
                        clr_bit(&mut single_const_bits, dru);
                    }
                }
            }
        }

        // 2. Run 3 optimization iterations.
        let mut const_val = [0i64; OPT_TRACK_REGS];
        let mut copy_src = [0u8; OPT_TRACK_REGS];
        let mut ub_excl = [0u64; OPT_TRACK_REGS];
        let mut zero_hi = [0u8; OPT_TRACK_REGS];
        let mut shift_kind = [0u8; OPT_TRACK_REGS];
        let mut shift_src = [0u8; OPT_TRACK_REGS];
        let mut shift_amt = [0u8; OPT_TRACK_REGS];
        let mut shift_src_mod = [0u16; OPT_TRACK_REGS];
        let mut add_lhs = [0u8; OPT_TRACK_REGS];
        let mut add_rhs = [0u8; OPT_TRACK_REGS];
        let mut add_lhs_mod = [0u16; OPT_TRACK_REGS];
        let mut add_rhs_mod = [0u16; OPT_TRACK_REGS];
        let mut last_mod_pc = [0u16; OPT_TRACK_REGS];
        let mut use_cnt = [0u16; 256];

        let mut mem = OptMemState::new();
        for _iter in 0..3 {
            count_uses(scratch_code, base, n, &leader_bits, &mut use_cnt);
            let mut const_bits = [0u32; 2];
            let mut copy_bits = [0u32; 2];
            let mut ub_bits = [0u32; 2];
            let mut add_bits = [0u32; 2];
            zero_hi.fill(0);
            shift_kind.fill(0);
            last_mod_pc.fill(0);
            mem.clear_all();

            let mut pc = 0usize;
            while pc < n {
                if is_bit(&target_bits, pc) {
                    ub_bits = [0; 2];
                    mem.clear_on_target();
                }
                if is_bit(&leader_bits, pc) {
                    const_bits = [0; 2];
                    copy_bits = [0; 2];
                    add_bits = [0; 2];
                    zero_hi.fill(0);
                    shift_kind.fill(0);
                    last_mod_pc.fill(0);
                    mem.clear_on_leader();
                }

                let mut w = scratch_code[base + pc];
                let (op, mut a, mut b, mut c, mut imm) = decode_insn(w);
                if op == OP_NOP {
                    pc += 1;
                    continue;
                }
                let mod_stamp = (pc + 1) as u16;

                // 2a. Copy propagation into non-CALL scalar operands.
                let mut changed_ops = false;
                match op {
                    OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_LOAD8 | OP_ADD_IMM
                    | OP_FNEG | OP_FSQRT | OP_FABS | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64
                    | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM => {
                        let nb = resolve_copy(&copy_bits, &copy_src, b);
                        if nb != b {
                            b = nb;
                            changed_ops = true;
                        }
                    }
                    OP_STORE64 | OP_STORE8 => {
                        let na = resolve_copy(&copy_bits, &copy_src, a);
                        let nb = resolve_copy(&copy_bits, &copy_src, b);
                        if na != a || nb != b {
                            a = na;
                            b = nb;
                            changed_ops = true;
                        }
                    }
                    OP_STORE_IDX64 => {
                        let na = resolve_copy(&copy_bits, &copy_src, a);
                        let nb = resolve_copy(&copy_bits, &copy_src, b);
                        let nc = resolve_copy(&copy_bits, &copy_src, c);
                        if na != a || nb != b || nc != c {
                            a = na;
                            b = nb;
                            c = nc;
                            changed_ops = true;
                        }
                    }
                    OP_STORE_IDX8 => {
                        let na = resolve_copy(&copy_bits, &copy_src, a);
                        let nb = resolve_copy(&copy_bits, &copy_src, b);
                        let nc = if imm == 0 { resolve_copy(&copy_bits, &copy_src, c) } else { c };
                        if na != a || nb != b || nc != c {
                            a = na;
                            b = nb;
                            c = nc;
                            changed_ops = true;
                        }
                    }
                    OP_BOUNDS_CHK => {
                        let na = resolve_copy(&copy_bits, &copy_src, a);
                        let nb = if c == 0 { resolve_copy(&copy_bits, &copy_src, b) } else { b };
                        if na != a || nb != b {
                            a = na;
                            b = nb;
                            changed_ops = true;
                        }
                    }
                    OP_CMP_JZ => {
                        let na = resolve_copy(&copy_bits, &copy_src, a);
                        let nb = if (c & CMP_FLAG_IMM8) == 0 { resolve_copy(&copy_bits, &copy_src, b) } else { b };
                        if na != a || nb != b {
                            a = na;
                            b = nb;
                            changed_ops = true;
                        }
                    }
                    OP_JZ | OP_JNZ | OP_RET => {
                        let na = resolve_copy(&copy_bits, &copy_src, a);
                        if na != a {
                            a = na;
                            changed_ops = true;
                        }
                    }
                    _ if (op >= OP_ADD && op <= OP_SHR)
                        || (op >= OP_EQ && op <= OP_GE)
                        || op == OP_LOAD_IDX64
                        || op == OP_LOAD_IDX8
                        || (op >= OP_UDIV && op <= OP_FDIV)
                        || (op >= OP_FEQ && op <= OP_FGE) =>
                    {
                        let nb = resolve_copy(&copy_bits, &copy_src, b);
                        let nc = resolve_copy(&copy_bits, &copy_src, c);
                        if nb != b || nc != c {
                            b = nb;
                            c = nc;
                            changed_ops = true;
                        }
                    }
                    _ => {}
                }
                if changed_ops {
                    w = encode_insn(op, a, b, c, imm);
                    scratch_code[base + pc] = w;
                }

                // 2b. Constant folding, strength reduction, ROR/IDX8 fusion, BCE, CMP_JZ fusion.
                if op == OP_LOAD_IMM {
                    let mut v = imm as i64;
                    invalidate_reg(
                        &mut const_bits,
                        &mut copy_bits,
                        &copy_src,
                        &mut ub_bits,
                        &mut zero_hi,
                        &mut shift_kind,
                        &mut add_bits,
                        &mut last_mod_pc,
                        &mut mem,
                        a,
                        mod_stamp,
                    );
                    if pc + 1 < n && !is_bit(&leader_bits, pc + 1) {
                        let (nop, na, _, _, nimm) = decode_insn(scratch_code[base + pc + 1]);
                        if nop == OP_LOAD_HI32 && na == a {
                            let lo32 = (imm as u32) as u64;
                            let hi32 = (nimm as u32) as u64;
                            v = (lo32 | (hi32 << 32)) as i64;
                            if (a as usize) < OPT_TRACK_REGS {
                                set_bit(&mut const_bits, a as usize);
                                const_val[a as usize] = v;
                                zero_hi[a as usize] = val_bit_width(v);
                                last_mod_pc[a as usize] = (pc + 2) as u16;
                            }
                            pc += 2;
                            continue;
                        }
                    }
                    if (a as usize) < OPT_TRACK_REGS {
                        set_bit(&mut const_bits, a as usize);
                        const_val[a as usize] = v;
                        zero_hi[a as usize] = val_bit_width(v);
                    }
                    pc += 1;
                    continue;
                }

                if op == OP_LOAD_HI32 {
                    invalidate_reg(
                        &mut const_bits,
                        &mut copy_bits,
                        &copy_src,
                        &mut ub_bits,
                        &mut zero_hi,
                        &mut shift_kind,
                        &mut add_bits,
                        &mut last_mod_pc,
                        &mut mem,
                        a,
                        mod_stamp,
                    );
                    if imm == 0 && (a as usize) < OPT_TRACK_REGS {
                        zero_hi[a as usize] = 32;
                    }
                    pc += 1;
                    continue;
                }

                if op == OP_MOV {
                    if a == b {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        pc += 1;
                        continue;
                    }
                    let bu = b as usize;
                    let au = a as usize;
                    let b_const = bu < OPT_TRACK_REGS && is_bit(&const_bits, bu);
                    let bv = if b_const { const_val[bu] } else { 0 };
                    let b_zh = if bu < OPT_TRACK_REGS { zero_hi[bu] } else { 0 };
                    let b_sk = if bu < OPT_TRACK_REGS { shift_kind[bu] } else { 0 };
                    let b_ss = if bu < OPT_TRACK_REGS { shift_src[bu] } else { 0 };
                    let b_sa = if bu < OPT_TRACK_REGS { shift_amt[bu] } else { 0 };
                    let b_sm = if bu < OPT_TRACK_REGS { shift_src_mod[bu] } else { 0 };
                    let b_ub = bu < OPT_TRACK_REGS && is_bit(&ub_bits, bu);
                    let b_ube = if b_ub { ub_excl[bu] } else { 0 };
                    invalidate_reg(
                        &mut const_bits,
                        &mut copy_bits,
                        &copy_src,
                        &mut ub_bits,
                        &mut zero_hi,
                        &mut shift_kind,
                        &mut add_bits,
                        &mut last_mod_pc,
                        &mut mem,
                        a,
                        mod_stamp,
                    );
                    if b_const {
                        if fits_i32(bv) {
                            scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, bv as i32);
                        }
                        if au < OPT_TRACK_REGS {
                            set_bit(&mut const_bits, au);
                            const_val[au] = bv;
                            zero_hi[au] = val_bit_width(bv);
                        }
                    } else if au < OPT_TRACK_REGS {
                        if bu < OPT_TRACK_REGS {
                            set_bit(&mut copy_bits, au);
                            copy_src[au] = b;
                        }
                        zero_hi[au] = b_zh;
                        if b_sk != 0 {
                            shift_kind[au] = b_sk;
                            shift_src[au] = b_ss;
                            shift_amt[au] = b_sa;
                            shift_src_mod[au] = b_sm;
                        }
                        if b_ub {
                            set_bit(&mut ub_bits, au);
                            ub_excl[au] = b_ube;
                        }
                    }
                    pc += 1;
                    continue;
                }

                if op == OP_ADD_IMM {
                    let bu = b as usize;
                    let au = a as usize;
                    let b_const = bu < OPT_TRACK_REGS && is_bit(&const_bits, bu);
                    let bv = if b_const { const_val[bu] } else { 0 };
                    let b_mod = if bu < OPT_TRACK_REGS { last_mod_pc[bu] } else { 0 };
                    let b_has_ai = !b_const
                        && bu < OPT_TRACK_REGS
                        && is_bit(&mem.add_imm_bits, bu)
                        && (mem.add_imm_src[bu] as usize) < OPT_TRACK_REGS
                        && last_mod_pc[mem.add_imm_src[bu] as usize] == mem.add_imm_src_mod[bu];
                    let (ai_src, ai_off, ai_mod) = if b_has_ai {
                        (mem.add_imm_src[bu], (mem.add_imm_off[bu] as i64) + (imm as i64), mem.add_imm_src_mod[bu])
                    } else {
                        (b, imm as i64, b_mod)
                    };
                    invalidate_reg(
                        &mut const_bits,
                        &mut copy_bits,
                        &copy_src,
                        &mut ub_bits,
                        &mut zero_hi,
                        &mut shift_kind,
                        &mut add_bits,
                        &mut last_mod_pc,
                        &mut mem,
                        a,
                        mod_stamp,
                    );
                    if b_const {
                        let rv = bv.wrapping_add(imm as i64);
                        if fits_i32(rv) {
                            scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, rv as i32);
                            if au < OPT_TRACK_REGS {
                                set_bit(&mut const_bits, au);
                                const_val[au] = rv;
                                zero_hi[au] = val_bit_width(rv);
                            }
                        }
                    } else if imm == 0 {
                        if a == b {
                            scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        } else {
                            scratch_code[base + pc] = encode_insn(OP_MOV, a, b, 0, 0);
                            if au < OPT_TRACK_REGS && bu < OPT_TRACK_REGS {
                                set_bit(&mut copy_bits, au);
                                copy_src[au] = b;
                            }
                        }
                    } else if au < OPT_TRACK_REGS
                        && (ai_src as usize) < OPT_TRACK_REGS
                        && a != ai_src
                        && fits_i32(ai_off)
                    {
                        set_bit(&mut mem.add_imm_bits, au);
                        mem.add_imm_src[au] = ai_src;
                        mem.add_imm_off[au] = ai_off as i32;
                        mem.add_imm_src_mod[au] = ai_mod;
                    }
                    pc += 1;
                    continue;
                }

                if matches!(op, OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM) {
                    let bu = b as usize;
                    let au = a as usize;
                    let b_const = bu < OPT_TRACK_REGS && is_bit(&const_bits, bu);
                    let bv = if b_const { const_val[bu] } else { 0 };
                    let b_zh = if bu < OPT_TRACK_REGS { zero_hi[bu] } else { 0 };
                    let b_sk = if bu < OPT_TRACK_REGS { shift_kind[bu] } else { 0 };
                    let b_ss = if bu < OPT_TRACK_REGS { shift_src[bu] } else { 0 };
                    let b_sa = if bu < OPT_TRACK_REGS { shift_amt[bu] } else { 0 };
                    let b_sm = if bu < OPT_TRACK_REGS { shift_src_mod[bu] } else { 0 };
                    let b_mod = if bu < OPT_TRACK_REGS { last_mod_pc[bu] } else { 0 };
                    invalidate_reg(
                        &mut const_bits,
                        &mut copy_bits,
                        &copy_src,
                        &mut ub_bits,
                        &mut zero_hi,
                        &mut shift_kind,
                        &mut add_bits,
                        &mut last_mod_pc,
                        &mut mem,
                        a,
                        mod_stamp,
                    );

                    let uimm = imm as u32;
                    if b_const {
                        let bu64 = bv as u64;
                        let rv = match op {
                            OP_SHL_IMM => (bu64 << (uimm & 63)) as i64,
                            OP_SHR_IMM => bv >> (uimm & 63),
                            OP_LSHR_IMM => (bu64 >> (uimm & 63)) as i64,
                            OP_AND_MASK => {
                                let k = uimm.clamp(1, 63);
                                (bu64 & ((1u64 << k) - 1)) as i64
                            }
                            _ => {
                                if c != 0 {
                                    ((bu64 as u32).rotate_right(uimm & 31)) as u64 as i64
                                } else {
                                    (bu64.rotate_right(uimm & 63)) as i64
                                }
                            }
                        };
                        if fits_i32(rv) {
                            scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, rv as i32);
                            if au < OPT_TRACK_REGS {
                                set_bit(&mut const_bits, au);
                                const_val[au] = rv;
                                zero_hi[au] = val_bit_width(rv);
                            }
                            pc += 1;
                            continue;
                        }
                    }

                    match op {
                        OP_AND_MASK => {
                            let k = uimm.clamp(1, 63);
                            if b_zh != 0 && (b_zh as u32) <= k {
                                if a == b {
                                    scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                                } else {
                                    scratch_code[base + pc] = encode_insn(OP_MOV, a, b, 0, 0);
                                    if au < OPT_TRACK_REGS && bu < OPT_TRACK_REGS {
                                        set_bit(&mut copy_bits, au);
                                        copy_src[au] = b;
                                    }
                                }
                                if au < OPT_TRACK_REGS {
                                    zero_hi[au] = b_zh;
                                    if b_sk != 0 {
                                        shift_kind[au] = b_sk;
                                        shift_src[au] = b_ss;
                                        shift_amt[au] = b_sa;
                                        shift_src_mod[au] = b_sm;
                                    }
                                }
                            } else if au < OPT_TRACK_REGS {
                                zero_hi[au] = k as u8;
                                if k == 32 && b_sk == 3 && b_ss != a {
                                    shift_kind[au] = 4;
                                    shift_src[au] = b_ss;
                                    shift_amt[au] = b_sa;
                                    shift_src_mod[au] = b_sm;
                                } else if k == 32 && bu < OPT_TRACK_REGS && a != b {
                                    shift_kind[au] = 5;
                                    shift_src[au] = b;
                                    shift_amt[au] = 0;
                                    shift_src_mod[au] = b_mod;
                                }
                            }
                        }
                        OP_SHL_IMM => {
                            let s = uimm & 63;
                            if au < OPT_TRACK_REGS && s > 0 && bu < OPT_TRACK_REGS && a != b {
                                shift_kind[au] = 3;
                                shift_src[au] = b;
                                shift_amt[au] = s as u8;
                                shift_src_mod[au] = b_mod;
                            }
                        }
                        OP_LSHR_IMM => {
                            let s = uimm & 63;
                            if au < OPT_TRACK_REGS {
                                if b_zh != 0 {
                                    zero_hi[au] = if (b_zh as u32) > s { (b_zh as u32 - s) as u8 } else { 1 };
                                } else if s > 0 {
                                    zero_hi[au] = (64 - s) as u8;
                                }
                                if s > 0 && bu < OPT_TRACK_REGS && a != b {
                                    shift_kind[au] = 1;
                                    shift_src[au] = b;
                                    shift_amt[au] = s as u8;
                                    shift_src_mod[au] = b_mod;
                                }
                            }
                        }
                        OP_SHR_IMM => {
                            let s = uimm & 63;
                            if au < OPT_TRACK_REGS && b_zh != 0 && b_zh < 64 {
                                zero_hi[au] = if (b_zh as u32) > s { (b_zh as u32 - s) as u8 } else { 1 };
                                if s > 0 && b_zh <= 32 && bu < OPT_TRACK_REGS && a != b {
                                    shift_kind[au] = 2;
                                    shift_src[au] = b;
                                    shift_amt[au] = s as u8;
                                    shift_src_mod[au] = b_mod;
                                }
                            }
                        }
                        OP_ROR_IMM => {
                            if c != 0 {
                                if b_sk == 5 && (b_ss as usize) < OPT_TRACK_REGS && last_mod_pc[b_ss as usize] == b_sm {
                                    scratch_code[base + pc] = encode_insn(OP_ROR_IMM, a, b_ss, c, imm);
                                }
                                if au < OPT_TRACK_REGS {
                                    zero_hi[au] = 32;
                                }
                            }
                        }
                        _ => {}
                    }
                    pc += 1;
                    continue;
                }

                if matches!(op, OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM) {
                    let b_const = (b as usize) < OPT_TRACK_REGS && is_bit(&const_bits, b as usize);
                    let bv = if b_const { const_val[b as usize] } else { 0 };
                    invalidate_reg(
                        &mut const_bits,
                        &mut copy_bits,
                        &copy_src,
                        &mut ub_bits,
                        &mut zero_hi,
                        &mut shift_kind,
                        &mut add_bits,
                        &mut last_mod_pc,
                        &mut mem,
                        a,
                        mod_stamp,
                    );
                    if b_const {
                        let rv = match op {
                            OP_NEG => bv.wrapping_neg(),
                            OP_NOT => i64::from(bv == 0),
                            OP_BIT_NOT => !bv,
                            _ => i64::from(bv != 0),
                        };
                        if fits_i32(rv) {
                            scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, rv as i32);
                            if (a as usize) < OPT_TRACK_REGS {
                                set_bit(&mut const_bits, a as usize);
                                const_val[a as usize] = rv;
                                zero_hi[a as usize] = val_bit_width(rv);
                            }
                        }
                    } else if matches!(op, OP_NOT | OP_BOOL_NORM) && (a as usize) < OPT_TRACK_REGS {
                        zero_hi[a as usize] = 1;
                    }
                    pc += 1;
                    continue;
                }

                if (op >= OP_ADD && op <= OP_SHR) || (op >= OP_UDIV && op <= OP_LSHR) {
                    let au = a as usize;
                    let bu = b as usize;
                    let cu = c as usize;
                    let bc = bu < OPT_TRACK_REGS && is_bit(&const_bits, bu);
                    let cc = cu < OPT_TRACK_REGS && is_bit(&const_bits, cu);
                    let bv = if bc { const_val[bu] } else { 0 };
                    let cv = if cc { const_val[cu] } else { 0 };
                    let b_zh = if bu < OPT_TRACK_REGS { zero_hi[bu] } else { 0 };
                    let c_zh = if cu < OPT_TRACK_REGS { zero_hi[cu] } else { 0 };
                    let b_sk = if bu < OPT_TRACK_REGS { shift_kind[bu] } else { 0 };
                    let c_sk = if cu < OPT_TRACK_REGS { shift_kind[cu] } else { 0 };
                    let b_ss = if bu < OPT_TRACK_REGS { shift_src[bu] } else { 0 };
                    let c_ss = if cu < OPT_TRACK_REGS { shift_src[cu] } else { 0 };
                    let b_sa = if bu < OPT_TRACK_REGS { shift_amt[bu] } else { 0 };
                    let c_sa = if cu < OPT_TRACK_REGS { shift_amt[cu] } else { 0 };
                    let b_sm = if bu < OPT_TRACK_REGS { shift_src_mod[bu] } else { 0 };
                    let c_sm = if cu < OPT_TRACK_REGS { shift_src_mod[cu] } else { 0 };
                    let b_mod = if bu < OPT_TRACK_REGS { last_mod_pc[bu] } else { 0 };
                    let c_mod = if cu < OPT_TRACK_REGS { last_mod_pc[cu] } else { 0 };

                    let mut fused_ror = false;
                    let mut ror_src = 0u8;
                    let mut ror_amt = 0i32;
                    let mut ror_is32 = 0u8;
                    if op == OP_BIT_OR && b_sk != 0 && c_sk != 0 {
                        let pair = if (b_sk == 1 || b_sk == 2) && (c_sk == 3 || c_sk == 4) {
                            Some((b_sk, b_ss, b_sa, b_sm, c_sk, c_ss, c_sa, c_sm))
                        } else if (c_sk == 1 || c_sk == 2) && (b_sk == 3 || b_sk == 4) {
                            Some((c_sk, c_ss, c_sa, c_sm, b_sk, b_ss, b_sa, b_sm))
                        } else {
                            None
                        };
                        if let Some((rk, r_s, r_a, r_m, lk, l_s, l_a, l_m)) = pair {
                            let rsu = r_s as usize;
                            if r_s == l_s && rsu < OPT_TRACK_REGS && last_mod_pc[rsu] == r_m && last_mod_pc[rsu] == l_m
                            {
                                if rk == 1 && lk == 3 && (r_a as u32) + (l_a as u32) == 64 {
                                    fused_ror = true;
                                    ror_src = r_s;
                                    ror_amt = r_a as i32;
                                    ror_is32 = 0;
                                } else if (rk == 1 || rk == 2)
                                    && lk == 4
                                    && (r_a as u32) + (l_a as u32) == 32
                                    && zero_hi[rsu] != 0
                                    && zero_hi[rsu] <= 32
                                {
                                    fused_ror = true;
                                    ror_src = r_s;
                                    if shift_kind[rsu] == 5 {
                                        let orig = shift_src[rsu] as usize;
                                        if orig < OPT_TRACK_REGS && last_mod_pc[orig] == shift_src_mod[rsu] {
                                            ror_src = orig as u8;
                                        }
                                    }
                                    ror_amt = r_a as i32;
                                    ror_is32 = 1;
                                }
                            }
                        }
                    }

                    invalidate_reg(
                        &mut const_bits,
                        &mut copy_bits,
                        &copy_src,
                        &mut ub_bits,
                        &mut zero_hi,
                        &mut shift_kind,
                        &mut add_bits,
                        &mut last_mod_pc,
                        &mut mem,
                        a,
                        mod_stamp,
                    );

                    if fused_ror {
                        scratch_code[base + pc] = encode_insn(OP_ROR_IMM, a, ror_src, ror_is32, ror_amt);
                        if ror_is32 != 0 && au < OPT_TRACK_REGS {
                            zero_hi[au] = 32;
                        }
                        pc += 1;
                        continue;
                    }

                    if bc && cc {
                        let mut ok = true;
                        let bu64 = bv as u64;
                        let cu64 = cv as u64;
                        let rv = match op {
                            OP_ADD => bv.wrapping_add(cv),
                            OP_SUB => bv.wrapping_sub(cv),
                            OP_MUL => bv.wrapping_mul(cv),
                            OP_DIV => {
                                if cv == 0 || (bv == i64::MIN && cv == -1) {
                                    ok = false;
                                    0
                                } else {
                                    bv / cv
                                }
                            }
                            OP_MOD => {
                                if cv == 0 || (bv == i64::MIN && cv == -1) {
                                    ok = false;
                                    0
                                } else {
                                    bv % cv
                                }
                            }
                            OP_UDIV => {
                                if cu64 == 0 {
                                    ok = false;
                                    0
                                } else {
                                    (bu64 / cu64) as i64
                                }
                            }
                            OP_UMOD => {
                                if cu64 == 0 {
                                    ok = false;
                                    0
                                } else {
                                    (bu64 % cu64) as i64
                                }
                            }
                            OP_BIT_AND => bv & cv,
                            OP_BIT_OR => bv | cv,
                            OP_BIT_XOR => bv ^ cv,
                            OP_SHL => (bu64 << ((cu64 as u32) & 63)) as i64,
                            OP_LSHR => (bu64 >> ((cu64 as u32) & 63)) as i64,
                            _ => bv >> ((cu64 as u32) & 63),
                        };
                        if ok && fits_i32(rv) {
                            scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, rv as i32);
                            if au < OPT_TRACK_REGS {
                                set_bit(&mut const_bits, au);
                                const_val[au] = rv;
                                zero_hi[au] = val_bit_width(rv);
                            }
                            pc += 1;
                            continue;
                        }
                    }

                    match op {
                        OP_ADD => {
                            if cc && cv == 0 {
                                scratch_code[base + pc] = if a == b {
                                    encode_insn(OP_NOP, 0, 0, 0, 0)
                                } else {
                                    encode_insn(OP_MOV, a, b, 0, 0)
                                };
                            } else if bc && bv == 0 {
                                scratch_code[base + pc] = if a == c {
                                    encode_insn(OP_NOP, 0, 0, 0, 0)
                                } else {
                                    encode_insn(OP_MOV, a, c, 0, 0)
                                };
                            } else if cc && fits_i32(cv) {
                                scratch_code[base + pc] = encode_insn(OP_ADD_IMM, a, b, 0, cv as i32);
                            } else if bc && fits_i32(bv) {
                                scratch_code[base + pc] = encode_insn(OP_ADD_IMM, a, c, 0, bv as i32);
                            } else if au < OPT_TRACK_REGS
                                && bu < OPT_TRACK_REGS
                                && cu < OPT_TRACK_REGS
                                && a != b
                                && a != c
                            {
                                set_bit(&mut add_bits, au);
                                add_lhs[au] = b;
                                add_rhs[au] = c;
                                add_lhs_mod[au] = b_mod;
                                add_rhs_mod[au] = c_mod;
                            }
                        }
                        OP_SUB => {
                            if cc && cv == 0 {
                                scratch_code[base + pc] = if a == b {
                                    encode_insn(OP_NOP, 0, 0, 0, 0)
                                } else {
                                    encode_insn(OP_MOV, a, b, 0, 0)
                                };
                            } else if cc && cv > i32::MIN as i64 && cv <= i32::MAX as i64 {
                                scratch_code[base + pc] = encode_insn(OP_ADD_IMM, a, b, 0, (-cv) as i32);
                            }
                        }
                        OP_MUL => {
                            if (cc && cv == 0) || (bc && bv == 0) {
                                scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, 0);
                                if au < OPT_TRACK_REGS {
                                    set_bit(&mut const_bits, au);
                                    const_val[au] = 0;
                                    zero_hi[au] = 1;
                                }
                            } else if cc && cv == 1 {
                                scratch_code[base + pc] = if a == b {
                                    encode_insn(OP_NOP, 0, 0, 0, 0)
                                } else {
                                    encode_insn(OP_MOV, a, b, 0, 0)
                                };
                            } else if bc && bv == 1 {
                                scratch_code[base + pc] = if a == c {
                                    encode_insn(OP_NOP, 0, 0, 0, 0)
                                } else {
                                    encode_insn(OP_MOV, a, c, 0, 0)
                                };
                            } else if cc && pow2_shift(cv as u64) != 0 {
                                let k = pow2_shift(cv as u64);
                                scratch_code[base + pc] = encode_insn(OP_SHL_IMM, a, b, 0, k as i32);
                            } else if bc && pow2_shift(bv as u64) != 0 {
                                let k = pow2_shift(bv as u64);
                                scratch_code[base + pc] = encode_insn(OP_SHL_IMM, a, c, 0, k as i32);
                            }
                        }
                        OP_DIV | OP_UDIV => {
                            if cc && cv == 1 {
                                scratch_code[base + pc] = if a == b {
                                    encode_insn(OP_NOP, 0, 0, 0, 0)
                                } else {
                                    encode_insn(OP_MOV, a, b, 0, 0)
                                };
                            } else if op == OP_UDIV && cc && pow2_shift(cv as u64) != 0 {
                                let k = pow2_shift(cv as u64);
                                scratch_code[base + pc] = encode_insn(OP_LSHR_IMM, a, b, 0, k as i32);
                                if au < OPT_TRACK_REGS {
                                    zero_hi[au] = (64 - k) as u8;
                                }
                            }
                        }
                        OP_UMOD => {
                            if cc && pow2_shift(cv as u64) != 0 {
                                let k = pow2_shift(cv as u64);
                                scratch_code[base + pc] = encode_insn(OP_AND_MASK, a, b, 0, k as i32);
                                if au < OPT_TRACK_REGS {
                                    zero_hi[au] = k as u8;
                                }
                            }
                        }
                        OP_BIT_AND => {
                            if (cc && cv == 0) || (bc && bv == 0) {
                                scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, 0);
                                if au < OPT_TRACK_REGS {
                                    set_bit(&mut const_bits, au);
                                    const_val[au] = 0;
                                    zero_hi[au] = 1;
                                }
                            } else if cc && cv == -1 {
                                scratch_code[base + pc] = if a == b {
                                    encode_insn(OP_NOP, 0, 0, 0, 0)
                                } else {
                                    encode_insn(OP_MOV, a, b, 0, 0)
                                };
                            } else if bc && bv == -1 {
                                scratch_code[base + pc] = if a == c {
                                    encode_insn(OP_NOP, 0, 0, 0, 0)
                                } else {
                                    encode_insn(OP_MOV, a, c, 0, 0)
                                };
                            } else if cc && low_mask_bits(cv as u64) != 0 {
                                let k = low_mask_bits(cv as u64);
                                if b_zh != 0 && (b_zh as u32) <= k {
                                    scratch_code[base + pc] = if a == b {
                                        encode_insn(OP_NOP, 0, 0, 0, 0)
                                    } else {
                                        encode_insn(OP_MOV, a, b, 0, 0)
                                    };
                                    if au < OPT_TRACK_REGS {
                                        zero_hi[au] = b_zh;
                                        if a != b && bu < OPT_TRACK_REGS {
                                            set_bit(&mut copy_bits, au);
                                            copy_src[au] = b;
                                        }
                                    }
                                } else {
                                    scratch_code[base + pc] = encode_insn(OP_AND_MASK, a, b, 0, k as i32);
                                    if au < OPT_TRACK_REGS {
                                        zero_hi[au] = k as u8;
                                        if k == 32 && b_sk == 3 && b_ss != a {
                                            shift_kind[au] = 4;
                                            shift_src[au] = b_ss;
                                            shift_amt[au] = b_sa;
                                            shift_src_mod[au] = b_sm;
                                        } else if k == 32 && bu < OPT_TRACK_REGS && a != b {
                                            shift_kind[au] = 5;
                                            shift_src[au] = b;
                                            shift_amt[au] = 0;
                                            shift_src_mod[au] = b_mod;
                                        }
                                    }
                                }
                            } else if bc && low_mask_bits(bv as u64) != 0 {
                                let k = low_mask_bits(bv as u64);
                                if c_zh != 0 && (c_zh as u32) <= k {
                                    scratch_code[base + pc] = if a == c {
                                        encode_insn(OP_NOP, 0, 0, 0, 0)
                                    } else {
                                        encode_insn(OP_MOV, a, c, 0, 0)
                                    };
                                    if au < OPT_TRACK_REGS {
                                        zero_hi[au] = c_zh;
                                        if a != c && cu < OPT_TRACK_REGS {
                                            set_bit(&mut copy_bits, au);
                                            copy_src[au] = c;
                                        }
                                    }
                                } else {
                                    scratch_code[base + pc] = encode_insn(OP_AND_MASK, a, c, 0, k as i32);
                                    if au < OPT_TRACK_REGS {
                                        zero_hi[au] = k as u8;
                                        if k == 32 && c_sk == 3 && c_ss != a {
                                            shift_kind[au] = 4;
                                            shift_src[au] = c_ss;
                                            shift_amt[au] = c_sa;
                                            shift_src_mod[au] = c_sm;
                                        } else if k == 32 && cu < OPT_TRACK_REGS && a != c {
                                            shift_kind[au] = 5;
                                            shift_src[au] = c;
                                            shift_amt[au] = 0;
                                            shift_src_mod[au] = c_mod;
                                        }
                                    }
                                }
                            } else if au < OPT_TRACK_REGS && b_zh != 0 && c_zh != 0 {
                                zero_hi[au] = b_zh.min(c_zh);
                            }
                        }
                        OP_BIT_OR | OP_BIT_XOR => {
                            if cc && cv == 0 {
                                scratch_code[base + pc] = if a == b {
                                    encode_insn(OP_NOP, 0, 0, 0, 0)
                                } else {
                                    encode_insn(OP_MOV, a, b, 0, 0)
                                };
                                if au < OPT_TRACK_REGS {
                                    zero_hi[au] = b_zh;
                                }
                            } else if bc && bv == 0 {
                                scratch_code[base + pc] = if a == c {
                                    encode_insn(OP_NOP, 0, 0, 0, 0)
                                } else {
                                    encode_insn(OP_MOV, a, c, 0, 0)
                                };
                                if au < OPT_TRACK_REGS {
                                    zero_hi[au] = c_zh;
                                }
                            } else if au < OPT_TRACK_REGS && b_zh != 0 && c_zh != 0 {
                                zero_hi[au] = b_zh.max(c_zh);
                            }
                        }
                        OP_SHL | OP_SHR | OP_LSHR => {
                            if cc {
                                let s = (cv as u64 as u32) & 63;
                                if s == 0 {
                                    scratch_code[base + pc] = if a == b {
                                        encode_insn(OP_NOP, 0, 0, 0, 0)
                                    } else {
                                        encode_insn(OP_MOV, a, b, 0, 0)
                                    };
                                    if au < OPT_TRACK_REGS {
                                        zero_hi[au] = b_zh;
                                    }
                                } else {
                                    let iop = match op {
                                        OP_SHL => OP_SHL_IMM,
                                        OP_SHR => OP_SHR_IMM,
                                        _ => OP_LSHR_IMM,
                                    };
                                    scratch_code[base + pc] = encode_insn(iop, a, b, 0, s as i32);
                                    if au < OPT_TRACK_REGS {
                                        if iop == OP_SHL_IMM && bu < OPT_TRACK_REGS && a != b {
                                            shift_kind[au] = 3;
                                            shift_src[au] = b;
                                            shift_amt[au] = s as u8;
                                            shift_src_mod[au] = b_mod;
                                        } else if iop == OP_LSHR_IMM {
                                            zero_hi[au] = if b_zh != 0 {
                                                if (b_zh as u32) > s { (b_zh as u32 - s) as u8 } else { 1 }
                                            } else {
                                                (64 - s) as u8
                                            };
                                            if bu < OPT_TRACK_REGS && a != b {
                                                shift_kind[au] = 1;
                                                shift_src[au] = b;
                                                shift_amt[au] = s as u8;
                                                shift_src_mod[au] = b_mod;
                                            }
                                        } else if iop == OP_SHR_IMM && b_zh != 0 && b_zh < 64 {
                                            zero_hi[au] = if (b_zh as u32) > s { (b_zh as u32 - s) as u8 } else { 1 };
                                            if b_zh <= 32 && bu < OPT_TRACK_REGS && a != b {
                                                shift_kind[au] = 2;
                                                shift_src[au] = b;
                                                shift_amt[au] = s as u8;
                                                shift_src_mod[au] = b_mod;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    pc += 1;
                    continue;
                }

                if op == OP_LOAD64 {
                    let bu = b as usize;
                    if bu < OPT_TRACK_REGS
                        && is_bit(&mem.add_imm_bits, bu)
                        && (mem.add_imm_src[bu] as usize) < OPT_TRACK_REGS
                        && last_mod_pc[mem.add_imm_src[bu] as usize] == mem.add_imm_src_mod[bu]
                    {
                        let new_off = (imm as i64) + (mem.add_imm_off[bu] as i64);
                        if (0..32768).contains(&new_off) && (new_off & 7) == 0 {
                            b = mem.add_imm_src[bu];
                            imm = new_off as i32;
                            scratch_code[base + pc] = encode_insn(OP_LOAD64, a, b, 0, imm);
                        }
                    }
                    if let Some(prev_r) = mem.lookup_load(b, imm, 0) {
                        if prev_r == a {
                            scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        } else {
                            let pu = prev_r as usize;
                            let p_const = pu < OPT_TRACK_REGS && is_bit(&const_bits, pu);
                            let pv = if p_const { const_val[pu] } else { 0 };
                            let p_zh = if pu < OPT_TRACK_REGS { zero_hi[pu] } else { 0 };
                            scratch_code[base + pc] = encode_insn(OP_MOV, a, prev_r, 0, 0);
                            invalidate_reg(
                                &mut const_bits,
                                &mut copy_bits,
                                &copy_src,
                                &mut ub_bits,
                                &mut zero_hi,
                                &mut shift_kind,
                                &mut add_bits,
                                &mut last_mod_pc,
                                &mut mem,
                                a,
                                mod_stamp,
                            );
                            let au = a as usize;
                            if au < OPT_TRACK_REGS {
                                if p_const {
                                    set_bit(&mut const_bits, au);
                                    const_val[au] = pv;
                                    zero_hi[au] = val_bit_width(pv);
                                } else if pu < OPT_TRACK_REGS {
                                    set_bit(&mut copy_bits, au);
                                    copy_src[au] = prev_r;
                                    zero_hi[au] = p_zh;
                                }
                            }
                        }
                        pc += 1;
                        continue;
                    }
                    invalidate_reg(
                        &mut const_bits,
                        &mut copy_bits,
                        &copy_src,
                        &mut ub_bits,
                        &mut zero_hi,
                        &mut shift_kind,
                        &mut add_bits,
                        &mut last_mod_pc,
                        &mut mem,
                        a,
                        mod_stamp,
                    );
                    if a != b {
                        mem.record_load(b, imm, a, 0);
                    }
                    pc += 1;
                    continue;
                }

                if op == OP_STORE64 {
                    let au = a as usize;
                    if au < OPT_TRACK_REGS
                        && is_bit(&mem.add_imm_bits, au)
                        && (mem.add_imm_src[au] as usize) < OPT_TRACK_REGS
                        && last_mod_pc[mem.add_imm_src[au] as usize] == mem.add_imm_src_mod[au]
                    {
                        let new_off = (imm as i64) + (mem.add_imm_off[au] as i64);
                        if (0..32768).contains(&new_off) && (new_off & 7) == 0 {
                            a = mem.add_imm_src[au];
                            imm = new_off as i32;
                            scratch_code[base + pc] = encode_insn(OP_STORE64, a, b, 0, imm);
                        }
                    }
                    mem.clear_loads();
                    mem.record_load(a, imm, b, 0);
                    pc += 1;
                    continue;
                }

                if op == OP_LOAD8 {
                    let mut fused_idx8 = false;
                    let bu = b as usize;
                    if imm == 0 && bu < OPT_TRACK_REGS && is_bit(&add_bits, bu) {
                        let lhs = add_lhs[bu] as usize;
                        let rhs = add_rhs[bu] as usize;
                        if lhs < OPT_TRACK_REGS
                            && rhs < OPT_TRACK_REGS
                            && last_mod_pc[lhs] == add_lhs_mod[bu]
                            && last_mod_pc[rhs] == add_rhs_mod[bu]
                        {
                            scratch_code[base + pc] = encode_insn(OP_LOAD_IDX8, a, lhs as u8, rhs as u8, 0);
                            fused_idx8 = true;
                        }
                    }
                    if !fused_idx8 {
                        if bu < OPT_TRACK_REGS
                            && is_bit(&mem.add_imm_bits, bu)
                            && (mem.add_imm_src[bu] as usize) < OPT_TRACK_REGS
                            && last_mod_pc[mem.add_imm_src[bu] as usize] == mem.add_imm_src_mod[bu]
                        {
                            let new_off = (imm as i64) + (mem.add_imm_off[bu] as i64);
                            if (0..4096).contains(&new_off) {
                                b = mem.add_imm_src[bu];
                                imm = new_off as i32;
                                scratch_code[base + pc] = encode_insn(OP_LOAD8, a, b, 0, imm);
                            }
                        }
                        if let Some(prev_r) = mem.lookup_load(b, imm, 1) {
                            if prev_r == a {
                                scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                            } else {
                                let pu = prev_r as usize;
                                let p_const = pu < OPT_TRACK_REGS && is_bit(&const_bits, pu);
                                let pv = if p_const { const_val[pu] & 0xFF } else { 0 };
                                scratch_code[base + pc] = encode_insn(OP_MOV, a, prev_r, 0, 0);
                                invalidate_reg(
                                    &mut const_bits,
                                    &mut copy_bits,
                                    &copy_src,
                                    &mut ub_bits,
                                    &mut zero_hi,
                                    &mut shift_kind,
                                    &mut add_bits,
                                    &mut last_mod_pc,
                                    &mut mem,
                                    a,
                                    mod_stamp,
                                );
                                let au = a as usize;
                                if au < OPT_TRACK_REGS {
                                    if p_const {
                                        set_bit(&mut const_bits, au);
                                        const_val[au] = pv;
                                        zero_hi[au] = val_bit_width(pv);
                                    } else {
                                        if pu < OPT_TRACK_REGS {
                                            set_bit(&mut copy_bits, au);
                                            copy_src[au] = prev_r;
                                        }
                                        zero_hi[au] = 8;
                                    }
                                }
                            }
                            pc += 1;
                            continue;
                        }
                    }
                    invalidate_reg(
                        &mut const_bits,
                        &mut copy_bits,
                        &copy_src,
                        &mut ub_bits,
                        &mut zero_hi,
                        &mut shift_kind,
                        &mut add_bits,
                        &mut last_mod_pc,
                        &mut mem,
                        a,
                        mod_stamp,
                    );
                    if (a as usize) < OPT_TRACK_REGS {
                        zero_hi[a as usize] = 8;
                    }
                    if !fused_idx8 && a != b {
                        mem.record_load(b, imm, a, 1);
                    }
                    pc += 1;
                    continue;
                }

                if op == OP_STORE8 {
                    let mut fused_idx8 = false;
                    let au = a as usize;
                    if imm == 0 && au < OPT_TRACK_REGS && is_bit(&add_bits, au) {
                        let lhs = add_lhs[au] as usize;
                        let rhs = add_rhs[au] as usize;
                        if lhs < OPT_TRACK_REGS
                            && rhs < OPT_TRACK_REGS
                            && last_mod_pc[lhs] == add_lhs_mod[au]
                            && last_mod_pc[rhs] == add_rhs_mod[au]
                        {
                            let b_zero = (b as usize) < OPT_TRACK_REGS
                                && is_bit(&const_bits, b as usize)
                                && const_val[b as usize] == 0;
                            scratch_code[base + pc] = encode_insn(
                                OP_STORE_IDX8,
                                lhs as u8,
                                rhs as u8,
                                if b_zero { 0 } else { b },
                                i32::from(b_zero),
                            );
                            fused_idx8 = true;
                        }
                    }
                    if !fused_idx8
                        && au < OPT_TRACK_REGS
                        && is_bit(&mem.add_imm_bits, au)
                        && (mem.add_imm_src[au] as usize) < OPT_TRACK_REGS
                        && last_mod_pc[mem.add_imm_src[au] as usize] == mem.add_imm_src_mod[au]
                    {
                        let new_off = (imm as i64) + (mem.add_imm_off[au] as i64);
                        if (0..4096).contains(&new_off) {
                            a = mem.add_imm_src[au];
                            imm = new_off as i32;
                            scratch_code[base + pc] = encode_insn(OP_STORE8, a, b, 0, imm);
                        }
                    }
                    mem.clear_loads();
                    if !fused_idx8
                        && (b as usize) < OPT_TRACK_REGS
                        && zero_hi[b as usize] > 0
                        && zero_hi[b as usize] <= 8
                    {
                        mem.record_load(a, imm, b, 1);
                    }
                    pc += 1;
                    continue;
                }

                if op == OP_STORE_IDX64 || op == OP_STORE_IDX8 {
                    mem.clear_loads();
                    pc += 1;
                    continue;
                }

                if op == OP_LOAD_IDX8 {
                    invalidate_reg(
                        &mut const_bits,
                        &mut copy_bits,
                        &copy_src,
                        &mut ub_bits,
                        &mut zero_hi,
                        &mut shift_kind,
                        &mut add_bits,
                        &mut last_mod_pc,
                        &mut mem,
                        a,
                        mod_stamp,
                    );
                    if (a as usize) < OPT_TRACK_REGS {
                        zero_hi[a as usize] = 8;
                    }
                    pc += 1;
                    continue;
                }

                if op == OP_CMP_JZ {
                    if (c & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ)) == 0 && (c & CMP_FLAG_UNSIGNED) != 0 {
                        let cc_k = c & 7;
                        if cc_k == CMP_COND_LT && (c & CMP_FLAG_IMM8) == 0 {
                            mem.record_chk(a, b, 0, 0);
                        }
                        if (a as usize) < OPT_TRACK_REGS && (cc_k == CMP_COND_LT || cc_k == CMP_COND_LE) {
                            let kval = if (c & CMP_FLAG_IMM8) != 0 {
                                Some(b as u64)
                            } else if (b as usize) < OPT_TRACK_REGS
                                && is_bit(&const_bits, b as usize)
                                && const_val[b as usize] >= 0
                            {
                                Some(const_val[b as usize] as u64)
                            } else if (b as usize) < OPT_TRACK_REGS && is_bit(&single_const_bits, b as usize) {
                                Some(single_const_val[b as usize])
                            } else {
                                None
                            };
                            if let Some(k) = kval {
                                if k < 0x7FFF_FFFF {
                                    let excl = if cc_k == CMP_COND_LT { k } else { k + 1 };
                                    if !is_bit(&ub_bits, a as usize) || excl < ub_excl[a as usize] {
                                        set_bit(&mut ub_bits, a as usize);
                                        ub_excl[a as usize] = excl;
                                    }
                                }
                            }
                        }
                    }
                    pc += 1;
                    continue;
                }

                if (op >= OP_EQ && op <= OP_GE) || (op >= OP_ULT && op <= OP_UGE) {
                    let bc = (b as usize) < OPT_TRACK_REGS && is_bit(&const_bits, b as usize);
                    let cc = (c as usize) < OPT_TRACK_REGS && is_bit(&const_bits, c as usize);
                    let bv = if bc { const_val[b as usize] } else { 0 };
                    let cv = if cc { const_val[c as usize] } else { 0 };

                    let mut next_pc = pc + 1;
                    while next_pc < n
                        && (scratch_code[base + next_pc] & 0xFF) as u8 == OP_NOP
                        && !is_bit(&leader_bits, next_pc)
                    {
                        next_pc += 1;
                    }
                    if next_pc < n && !is_bit(&leader_bits, next_pc) {
                        let (nop, na, _, _, jrel) = decode_insn(scratch_code[base + next_pc]);
                        if (nop == OP_JZ || nop == OP_JNZ) && na == a {
                            let jtgt = (next_pc as i32) + jrel;
                            let dead_after = use_cnt[a as usize] == 1
                                || (jtgt >= 0
                                    && (jtgt as usize) < n
                                    && is_dead_from(scratch_code, base, n, &leader_bits, next_pc + 1, a)
                                    && is_dead_from(scratch_code, base, n, &leader_bits, jtgt as usize, a));
                            if dead_after {
                                let mut cond = cmp_op_to_cond(op);
                                if nop == OP_JNZ {
                                    cond ^= 1;
                                }
                                let (f_a, f_b, f_c) = if cc && (0..=255).contains(&cv) {
                                    (b, cv as u8, cond | CMP_FLAG_IMM8)
                                } else if bc && (0..=255).contains(&bv) {
                                    (c, bv as u8, swap_cmp_cond(cond) | CMP_FLAG_IMM8)
                                } else {
                                    (b, c, cond)
                                };
                                scratch_code[base + next_pc] = encode_insn(OP_CMP_JZ, f_a, f_b, f_c, jrel);
                                scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                                invalidate_reg(
                                    &mut const_bits,
                                    &mut copy_bits,
                                    &copy_src,
                                    &mut ub_bits,
                                    &mut zero_hi,
                                    &mut shift_kind,
                                    &mut add_bits,
                                    &mut last_mod_pc,
                                    &mut mem,
                                    a,
                                    mod_stamp,
                                );
                                if (f_c & CMP_FLAG_UNSIGNED) != 0 {
                                    let cc_k = f_c & 7;
                                    if cc_k == CMP_COND_LT && (f_c & CMP_FLAG_IMM8) == 0 {
                                        mem.record_chk(f_a, f_b, 0, 0);
                                    }
                                    if (f_a as usize) < OPT_TRACK_REGS && (cc_k == CMP_COND_LT || cc_k == CMP_COND_LE) {
                                        let kval = if (f_c & CMP_FLAG_IMM8) != 0 {
                                            Some(f_b as u64)
                                        } else if (f_b as usize) < OPT_TRACK_REGS
                                            && is_bit(&const_bits, f_b as usize)
                                            && const_val[f_b as usize] >= 0
                                        {
                                            Some(const_val[f_b as usize] as u64)
                                        } else if (f_b as usize) < OPT_TRACK_REGS
                                            && is_bit(&single_const_bits, f_b as usize)
                                        {
                                            Some(single_const_val[f_b as usize])
                                        } else {
                                            None
                                        };
                                        if let Some(k) = kval {
                                            if k < 0x7FFF_FFFF {
                                                let excl = if cc_k == CMP_COND_LT { k } else { k + 1 };
                                                if !is_bit(&ub_bits, f_a as usize) || excl < ub_excl[f_a as usize] {
                                                    set_bit(&mut ub_bits, f_a as usize);
                                                    ub_excl[f_a as usize] = excl;
                                                }
                                            }
                                        }
                                    }
                                }
                                pc = next_pc + 1;
                                continue;
                            }
                        }
                    }

                    invalidate_reg(
                        &mut const_bits,
                        &mut copy_bits,
                        &copy_src,
                        &mut ub_bits,
                        &mut zero_hi,
                        &mut shift_kind,
                        &mut add_bits,
                        &mut last_mod_pc,
                        &mut mem,
                        a,
                        mod_stamp,
                    );
                    if bc && cc {
                        let bu = bv as u64;
                        let cu = cv as u64;
                        let rv = match op {
                            OP_EQ => i64::from(bv == cv),
                            OP_NE => i64::from(bv != cv),
                            OP_LT => i64::from(bv < cv),
                            OP_LE => i64::from(bv <= cv),
                            OP_GT => i64::from(bv > cv),
                            OP_GE => i64::from(bv >= cv),
                            OP_ULT => i64::from(bu < cu),
                            OP_ULE => i64::from(bu <= cu),
                            OP_UGT => i64::from(bu > cu),
                            _ => i64::from(bu >= cu),
                        };
                        scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, rv as i32);
                        if (a as usize) < OPT_TRACK_REGS {
                            set_bit(&mut const_bits, a as usize);
                            const_val[a as usize] = rv;
                            zero_hi[a as usize] = 1;
                        }
                    } else if (a as usize) < OPT_TRACK_REGS {
                        zero_hi[a as usize] = 1;
                    }
                    pc += 1;
                    continue;
                }

                if (OP_FEQ..=OP_FGE).contains(&op) {
                    let mut next_pc = pc + 1;
                    while next_pc < n
                        && (scratch_code[base + next_pc] & 0xFF) as u8 == OP_NOP
                        && !is_bit(&leader_bits, next_pc)
                    {
                        next_pc += 1;
                    }
                    if next_pc < n && !is_bit(&leader_bits, next_pc) {
                        let (nop, na, _, _, jrel) = decode_insn(scratch_code[base + next_pc]);
                        if (nop == OP_JZ || nop == OP_JNZ) && na == a {
                            let jtgt = (next_pc as i32) + jrel;
                            let dead_after = use_cnt[a as usize] == 1
                                || (jtgt >= 0
                                    && (jtgt as usize) < n
                                    && is_dead_from(scratch_code, base, n, &leader_bits, next_pc + 1, a)
                                    && is_dead_from(scratch_code, base, n, &leader_bits, jtgt as usize, a));
                            if dead_after {
                                let fcond =
                                    fcmp_op_to_cond(op) | CMP_FLAG_FLOAT | if nop == OP_JNZ { CMP_FLAG_JNZ } else { 0 };
                                scratch_code[base + next_pc] = encode_insn(OP_CMP_JZ, b, c, fcond, jrel);
                                scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                                invalidate_reg(
                                    &mut const_bits,
                                    &mut copy_bits,
                                    &copy_src,
                                    &mut ub_bits,
                                    &mut zero_hi,
                                    &mut shift_kind,
                                    &mut add_bits,
                                    &mut last_mod_pc,
                                    &mut mem,
                                    a,
                                    mod_stamp,
                                );
                                pc = next_pc + 1;
                                continue;
                            }
                        }
                    }
                    invalidate_reg(
                        &mut const_bits,
                        &mut copy_bits,
                        &copy_src,
                        &mut ub_bits,
                        &mut zero_hi,
                        &mut shift_kind,
                        &mut add_bits,
                        &mut last_mod_pc,
                        &mut mem,
                        a,
                        mod_stamp,
                    );
                    if (a as usize) < OPT_TRACK_REGS {
                        zero_hi[a as usize] = 1;
                    }
                    pc += 1;
                    continue;
                }

                if op == OP_BOUNDS_CHK {
                    let ac = (a as usize) < OPT_TRACK_REGS && is_bit(&const_bits, a as usize);
                    let av = if ac { const_val[a as usize] } else { 0 };
                    let lc = c != 0 || ((b as usize) < OPT_TRACK_REGS && is_bit(&const_bits, b as usize));
                    let lv = if c != 0 {
                        imm as i64
                    } else if lc {
                        const_val[b as usize]
                    } else {
                        0
                    };
                    let eff_const = c != 0 || (lc && lv >= 0 && lv <= i32::MAX as i64);
                    let eff_imm = if c != 0 { imm } else { lv as i32 };
                    if ac && lc && av >= 0 && lv > av {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                    } else if lc
                        && lv > 0
                        && (a as usize) < OPT_TRACK_REGS
                        && is_bit(&ub_bits, a as usize)
                        && ub_excl[a as usize] <= (lv as u64)
                    {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                    } else if mem.has_chk(a, b, eff_imm, u8::from(eff_const)) {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                    } else {
                        if c == 0 && lc && lv >= 0 && lv <= i32::MAX as i64 {
                            scratch_code[base + pc] = encode_insn(OP_BOUNDS_CHK, a, 0, 1, lv as i32);
                        }
                        if !eff_const || eff_imm >= 0 {
                            mem.record_chk(a, b, eff_imm, u8::from(eff_const));
                        }
                    }
                    pc += 1;
                    continue;
                }

                if op == OP_CALL || op == OP_EXTERN_CALL {
                    const_bits = [0; 2];
                    copy_bits = [0; 2];
                    ub_bits = [0; 2];
                    add_bits = [0; 2];
                    zero_hi.fill(0);
                    shift_kind.fill(0);
                    last_mod_pc.fill(0);
                    mem.clear_all();
                    pc += 1;
                    continue;
                }

                if matches!(op, OP_JMP | OP_RET | OP_RET_VOID | OP_TRAP) {
                    ub_bits = [0; 2];
                    mem.clear_on_target();
                    pc += 1;
                    continue;
                }

                if let Some(def_r) = insn_def(w) {
                    invalidate_reg(
                        &mut const_bits,
                        &mut copy_bits,
                        &copy_src,
                        &mut ub_bits,
                        &mut zero_hi,
                        &mut shift_kind,
                        &mut add_bits,
                        &mut last_mod_pc,
                        &mut mem,
                        def_r,
                        mod_stamp,
                    );
                }
                pc += 1;
            }

            // 2c. Single-use temp-MOV destination folding & dead pure-op elimination.
            count_uses(scratch_code, base, n, &leader_bits, &mut use_cnt);
            let mut pc = 0usize;
            while pc < n {
                let w = scratch_code[base + pc];
                let op = (w & 0xFF) as u8;
                if op == OP_NOP {
                    pc += 1;
                    continue;
                }

                if let Some(def_r) = insn_def(w) {
                    let mut next_pc = pc + 1;
                    while next_pc < n
                        && (scratch_code[base + next_pc] & 0xFF) as u8 == OP_NOP
                        && !is_bit(&leader_bits, next_pc)
                    {
                        next_pc += 1;
                    }
                    if next_pc < n && !is_bit(&leader_bits, next_pc) {
                        let (nop, na, nb, _, _) = decode_insn(scratch_code[base + next_pc]);
                        if nop == OP_MOV && nb == def_r && na != def_r {
                            let dead_t = use_cnt[def_r as usize] == 1
                                || is_dead_from(scratch_code, base, n, &leader_bits, next_pc + 1, def_r);
                            if dead_t {
                                let rewritten = (w & !0xFF00) | ((na as u64) << 8);
                                scratch_code[base + pc] = rewritten;
                                scratch_code[base + next_pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                                pc += 1;
                                continue;
                            }
                        }
                    }
                }

                if is_pure_def(op) {
                    let r = ((w >> 8) & 0xFF) as u8;
                    if op == OP_LOAD_IMM && pc + 1 < n && !is_bit(&leader_bits, pc + 1) {
                        let (nop, na, _, _, _) = decode_insn(scratch_code[base + pc + 1]);
                        if nop == OP_LOAD_HI32 && na == r {
                            if use_cnt[r as usize] == 0 || is_dead_from(scratch_code, base, n, &leader_bits, pc + 2, r)
                            {
                                scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                                scratch_code[base + pc + 1] = encode_insn(OP_NOP, 0, 0, 0, 0);
                            }
                            pc += 2;
                            continue;
                        }
                    }
                    if use_cnt[r as usize] == 0 || is_dead_from(scratch_code, base, n, &leader_bits, pc + 1, r) {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                    }
                }
                pc += 1;
            }
        }

        // 3. Compact OP_NOPs, remap relative jumps, and compute tight `max_regs`.
        let mut old_to_new = [0u16; OPT_MAX_FN_INSNS];
        let mut live = 0usize;
        for pc in 0..n {
            old_to_new[pc] = live as u16;
            if (scratch_code[base + pc] & 0xFF) as u8 != OP_NOP {
                live += 1;
            }
        }
        if live == 0 {
            scratch_code[base] = encode_insn(OP_RET_VOID, 0, 0, 0, 0);
            return (1, fn_meta.param_count.max(1));
        }

        let mut has_alloca = false;
        let mut out_pc = 0usize;
        for pc in 0..n {
            let mut w = scratch_code[base + pc];
            let (op, a, b, c, imm) = decode_insn(w);
            if op == OP_NOP {
                continue;
            }
            if op == OP_ALLOCA {
                has_alloca = true;
            }
            if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) {
                let old_t = (pc as i32) + imm;
                let new_t = if old_t >= 0 && (old_t as usize) < n { old_to_new[old_t as usize] as usize } else { live };
                let new_rel = (new_t as i32) - (out_pc as i32);
                w = encode_insn(op, a, b, c, new_rel);
            }
            scratch_code[base + out_pc] = w;
            out_pc += 1;
        }
        let mut max_reg_plus1 = scan_max_reg_plus1(scratch_code, base, live, fn_meta.param_count);

        // 3b. Tail-Recursion Elimination (only when no OP_ALLOCA).
        let scratch_cap = n + OPT_TRE_SLACK;
        let mut did_tre = false;
        if !has_alloca && fn_meta.param_count <= 4 && live >= 3 {
            let mut tail_idx: Option<(usize, u8)> = None;
            if live >= 2 {
                let (cop, ca, _, cc, cimm) = decode_insn(scratch_code[base + live - 2]);
                if cop == OP_CALL && (cimm as u32) == (base as u32) && (cc as u32) == fn_meta.param_count {
                    let (lop, la, _, _, _) = decode_insn(scratch_code[base + live - 1]);
                    if lop == OP_RET_VOID || (lop == OP_RET && la == ca) {
                        tail_idx = Some((live - 2, lop));
                    }
                }
            }
            if let Some((tidx, tail_lop)) = tail_idx {
                let (_, _, arg_base, _, _) = decode_insn(scratch_code[base + tidx]);
                let argc = fn_meta.param_count as usize;
                if (arg_base as usize) >= argc || arg_base == 0 {
                    let mut ret_targeted = false;
                    for pc in 0..live {
                        let (op, _, _, _, imm) = decode_insn(scratch_code[base + pc]);
                        if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) && (pc as i32) + imm == (tidx + 1) as i32 {
                            ret_targeted = true;
                            break;
                        }
                    }
                    if !ret_targeted && tidx + argc + 1 <= scratch_cap {
                        let mut wp = tidx;
                        for k in 0..(argc as u8) {
                            if arg_base + k != k {
                                scratch_code[base + wp] = encode_insn(OP_MOV, k, arg_base + k, 0, 0);
                                wp += 1;
                            }
                        }
                        scratch_code[base + wp] = encode_insn(OP_JMP, 0, 0, 0, -(wp as i32));
                        live = wp + 1;
                        did_tre = true;
                    } else if ret_targeted && tail_lop == OP_RET_VOID && tidx + argc + 2 <= scratch_cap {
                        let mut wp = tidx;
                        for k in 0..(argc as u8) {
                            if arg_base + k != k {
                                scratch_code[base + wp] = encode_insn(OP_MOV, k, arg_base + k, 0, 0);
                                wp += 1;
                            }
                        }
                        scratch_code[base + wp] = encode_insn(OP_JMP, 0, 0, 0, -(wp as i32));
                        let new_ret_pc = wp + 1;
                        scratch_code[base + new_ret_pc] = encode_insn(OP_RET_VOID, 0, 0, 0, 0);
                        for pc in 0..tidx {
                            let (op, a, b, c, imm) = decode_insn(scratch_code[base + pc]);
                            if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ)
                                && (pc as i32) + imm == (tidx + 1) as i32
                            {
                                scratch_code[base + pc] = encode_insn(op, a, b, c, (new_ret_pc as i32) - (pc as i32));
                            }
                        }
                        live = new_ret_pc + 1;
                        did_tre = true;
                    }
                }
            } else if live >= 6
                && live <= 64
                && fn_meta.param_count >= 1
                && live + (fn_meta.param_count as usize) + 3 <= scratch_cap
                && max_reg_plus1 < 254
            {
                let (op0, a0, b0, c0, imm0) = decode_insn(scratch_code[base]);
                let (op1, a1, _, _, _) = decode_insn(scratch_code[base + 1]);
                let (cop, ca, cb, cc, cimm) = decode_insn(scratch_code[base + live - 3]);
                let (aop, oa, ob, oc, _) = decode_insn(scratch_code[base + live - 2]);
                let (rop, ra, _, _, _) = decode_insn(scratch_code[base + live - 1]);
                let assoc_ok = matches!(aop, OP_ADD | OP_MUL | OP_BIT_OR | OP_BIT_XOR);
                let p_lim = fn_meta.param_count as u8;
                let head_ok = op0 == OP_CMP_JZ
                    && imm0 == 2
                    && a0 < p_lim
                    && ((c0 & CMP_FLAG_IMM8) != 0 || b0 < p_lim)
                    && op1 == OP_RET
                    && a1 < p_lim;
                let tail_ok = cop == OP_CALL
                    && (cimm as u32) == (base as u32)
                    && cc == p_lim
                    && (cb >= p_lim || cb == 0)
                    && assoc_ok
                    && rop == OP_RET
                    && ra == oa;
                let r_other = if tail_ok {
                    if ob == ca && oc != ca {
                        Some(oc)
                    } else if oc == ca && ob != ca {
                        Some(ob)
                    } else {
                        None
                    }
                } else {
                    None
                };
                if head_ok && tail_ok {
                    if let Some(ro) = r_other {
                        let mut body_ok = true;
                        for pc in 2..(live - 1) {
                            let (op, _, b, c, imm) = decode_insn(scratch_code[base + pc]);
                            if matches!(op, OP_RET | OP_RET_VOID) {
                                body_ok = false;
                                break;
                            }
                            if matches!(op, OP_CALL | OP_EXTERN_CALL) && c > 0 && b < p_lim {
                                body_ok = false;
                                break;
                            }
                            if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) {
                                let t = (pc as i32) + imm;
                                if t <= 2 || t >= (live as i32) - 2 {
                                    body_ok = false;
                                    break;
                                }
                            }
                        }
                        if body_ok {
                            let body_len = (live - 3) - 2;
                            let mut tmp_body = [0u64; 64];
                            for k in 0..body_len {
                                tmp_body[k] = shift_regs_ge(scratch_code[base + 2 + k], p_lim);
                            }
                            let r_acc = p_lim;
                            let r_other_s = if ro >= p_lim { ro + 1 } else { ro };
                            let id_val = if aop == OP_MUL { 1 } else { 0 };
                            scratch_code[base + 2] = encode_insn(OP_LOAD_IMM, r_acc, 0, 0, id_val);
                            for k in 0..body_len {
                                scratch_code[base + 3 + k] = tmp_body[k];
                            }
                            let mut wp = 3 + body_len;
                            let arg_base = if cb >= p_lim { cb + 1 } else { cb };
                            if r_other_s >= p_lim {
                                for k in 0..p_lim {
                                    if arg_base + k != k {
                                        scratch_code[base + wp] = encode_insn(OP_MOV, k, arg_base + k, 0, 0);
                                        wp += 1;
                                    }
                                }
                                scratch_code[base + wp] = encode_insn(aop, r_acc, r_acc, r_other_s, 0);
                                wp += 1;
                            } else {
                                scratch_code[base + wp] = encode_insn(aop, r_acc, r_acc, r_other_s, 0);
                                wp += 1;
                                for k in 0..p_lim {
                                    if arg_base + k != k {
                                        scratch_code[base + wp] = encode_insn(OP_MOV, k, arg_base + k, 0, 0);
                                        wp += 1;
                                    }
                                }
                            }
                            scratch_code[base + wp] = encode_insn(OP_CMP_JZ, a0, b0, c0, 3 - (wp as i32));
                            wp += 1;
                            scratch_code[base + wp] = encode_insn(aop, r_acc, a1, r_acc, 0);
                            wp += 1;
                            scratch_code[base + wp] = encode_insn(OP_RET, r_acc, 0, 0, 0);
                            wp += 1;
                            live = wp;
                            max_reg_plus1 += 1;
                            did_tre = true;
                        }
                    }
                }
            }
        }

        // 3c. Post-TRE local copy-prop + dead-MOV + adjacent temp-MOV folding & re-compaction.
        if did_tre && live <= OPT_MAX_FN_INSNS {
            leader_bits.fill(0);
            set_bit(&mut leader_bits, 0);
            for pc in 0..live {
                let (op, _, _, _, imm) = decode_insn(scratch_code[base + pc]);
                if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) {
                    let t = (pc as i32) + imm;
                    if t >= 0 && (t as usize) < live {
                        set_bit(&mut leader_bits, t as usize);
                    }
                    if pc + 1 < live {
                        set_bit(&mut leader_bits, pc + 1);
                    }
                }
            }
            let mut copy_bits = [0u32; 2];
            for pc in 0..live {
                if is_bit(&leader_bits, pc) {
                    copy_bits = [0; 2];
                }
                let w = scratch_code[base + pc];
                let (op, a, b, _, _) = decode_insn(w);
                if op == OP_NOP {
                    continue;
                }
                if op == OP_MOV {
                    let rb = resolve_copy(&copy_bits, &copy_src, b);
                    if a == rb {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                    } else {
                        scratch_code[base + pc] = encode_insn(OP_MOV, a, rb, 0, 0);
                        if (a as usize) < OPT_TRACK_REGS {
                            clr_bit(&mut copy_bits, a as usize);
                        }
                        for k in 0..OPT_TRACK_REGS {
                            if is_bit(&copy_bits, k) && copy_src[k] == a {
                                clr_bit(&mut copy_bits, k);
                            }
                        }
                        if (a as usize) < OPT_TRACK_REGS && (rb as usize) < OPT_TRACK_REGS {
                            set_bit(&mut copy_bits, a as usize);
                            copy_src[a as usize] = rb;
                        }
                    }
                } else if op == OP_CALL || op == OP_EXTERN_CALL {
                    copy_bits = [0; 2];
                } else if let Some(dr) = insn_def(w) {
                    if (dr as usize) < OPT_TRACK_REGS {
                        clr_bit(&mut copy_bits, dr as usize);
                    }
                    for k in 0..OPT_TRACK_REGS {
                        if is_bit(&copy_bits, k) && copy_src[k] == dr {
                            clr_bit(&mut copy_bits, k);
                        }
                    }
                }
            }
            count_uses(scratch_code, base, live, &leader_bits, &mut use_cnt);
            for pc in 0..live {
                let w = scratch_code[base + pc];
                let (op, r, _, _, _) = decode_insn(w);
                if op != OP_MOV {
                    continue;
                }
                let mut dead =
                    use_cnt[r as usize] == 0 || is_dead_from(scratch_code, base, live, &leader_bits, pc + 1, r);
                if !dead && (r as u32) >= fn_meta.param_count {
                    for q in (pc + 1)..live {
                        if q > pc + 1 && is_bit(&leader_bits, q) {
                            break;
                        }
                        let qw = scratch_code[base + q];
                        let (qop, _, _, _, qimm) = decode_insn(qw);
                        if qop == OP_NOP {
                            continue;
                        }
                        if insn_reads(qw, r) {
                            break;
                        }
                        if qop == OP_JMP && (q as i32) + qimm == 0 {
                            dead = true;
                            break;
                        }
                        if matches!(qop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_RET | OP_RET_VOID) {
                            break;
                        }
                        if insn_def(qw) == Some(r) {
                            dead = true;
                            break;
                        }
                    }
                }
                if dead {
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                }
            }
            count_uses(scratch_code, base, live, &leader_bits, &mut use_cnt);
            for pc in 0..live {
                let w = scratch_code[base + pc];
                let op = (w & 0xFF) as u8;
                if op == OP_NOP {
                    continue;
                }
                if let Some(def_r) = insn_def(w) {
                    let mut next_pc = pc + 1;
                    while next_pc < live
                        && (scratch_code[base + next_pc] & 0xFF) as u8 == OP_NOP
                        && !is_bit(&leader_bits, next_pc)
                    {
                        next_pc += 1;
                    }
                    if next_pc < live && !is_bit(&leader_bits, next_pc) {
                        let (nop, na, nb, _, _) = decode_insn(scratch_code[base + next_pc]);
                        if nop == OP_MOV && nb == def_r && na != def_r {
                            let mut dead_t = use_cnt[def_r as usize] == 1
                                || is_dead_from(scratch_code, base, live, &leader_bits, next_pc + 1, def_r);
                            if !dead_t && (def_r as u32) >= fn_meta.param_count {
                                for q in (next_pc + 1)..live {
                                    if q > next_pc + 1 && is_bit(&leader_bits, q) {
                                        break;
                                    }
                                    let qw = scratch_code[base + q];
                                    let (qop, _, _, _, qimm) = decode_insn(qw);
                                    if qop == OP_NOP {
                                        continue;
                                    }
                                    if insn_reads(qw, def_r) {
                                        break;
                                    }
                                    if qop == OP_JMP && (q as i32) + qimm == 0 {
                                        dead_t = true;
                                        break;
                                    }
                                    if matches!(qop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_RET | OP_RET_VOID) {
                                        break;
                                    }
                                    if insn_def(qw) == Some(def_r) {
                                        dead_t = true;
                                        break;
                                    }
                                }
                            }
                            if dead_t {
                                scratch_code[base + pc] = (w & !0xFF00) | ((na as u64) << 8);
                                scratch_code[base + next_pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                            }
                        }
                    }
                }
            }
            let mut live2 = 0usize;
            for pc in 0..live {
                old_to_new[pc] = live2 as u16;
                if (scratch_code[base + pc] & 0xFF) as u8 != OP_NOP {
                    live2 += 1;
                }
            }
            let mut out2 = 0usize;
            for pc in 0..live {
                let mut w = scratch_code[base + pc];
                let (op, a, b, c, imm) = decode_insn(w);
                if op == OP_NOP {
                    continue;
                }
                if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) {
                    let old_t = (pc as i32) + imm;
                    let new_t =
                        if old_t >= 0 && (old_t as usize) < live { old_to_new[old_t as usize] as usize } else { live2 };
                    w = encode_insn(op, a, b, c, (new_t as i32) - (out2 as i32));
                }
                scratch_code[base + out2] = w;
                out2 += 1;
            }
            live = live2;
            max_reg_plus1 = scan_max_reg_plus1(scratch_code, base, live, fn_meta.param_count);
        }

        // 4. Pinned-aware dense register compaction (1:1 mirror of opt.metal).
        let mut pinned_bits = [0u32; 8];
        let mut used_bits = [0u32; 8];
        for r in 0..(fn_meta.param_count as usize).min(256) {
            set_bit(&mut pinned_bits, r);
            set_bit(&mut used_bits, r);
        }
        for pc in 0..live {
            let (op, a, b, c, imm) = decode_insn(scratch_code[base + pc]);
            if op == OP_CALL || op == OP_EXTERN_CALL {
                for k in 0..(c as usize) {
                    if (b as usize) + k < 256 {
                        set_bit(&mut pinned_bits, (b as usize) + k);
                        set_bit(&mut used_bits, (b as usize) + k);
                    }
                }
            }
            match op {
                OP_JMP | OP_RET_VOID | OP_TRAP => {}
                OP_LOAD_IMM | OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_RET | OP_ALLOCA | OP_RODATA_ADDR => {
                    set_bit(&mut used_bits, a as usize);
                }
                OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_STORE64 | OP_LOAD8
                | OP_STORE8 | OP_ADD_IMM | OP_FNEG | OP_FSQRT | OP_FABS | OP_I64_TO_F64 | OP_U64_TO_F64
                | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM => {
                    set_bit(&mut used_bits, a as usize);
                    set_bit(&mut used_bits, b as usize);
                }
                OP_BOUNDS_CHK => {
                    set_bit(&mut used_bits, a as usize);
                    if c == 0 {
                        set_bit(&mut used_bits, b as usize);
                    }
                }
                OP_CMP_JZ => {
                    set_bit(&mut used_bits, a as usize);
                    if (c & CMP_FLAG_IMM8) == 0 {
                        set_bit(&mut used_bits, b as usize);
                    }
                }
                OP_STORE_IDX8 => {
                    set_bit(&mut used_bits, a as usize);
                    set_bit(&mut used_bits, b as usize);
                    if imm == 0 {
                        set_bit(&mut used_bits, c as usize);
                    }
                }
                OP_CALL | OP_EXTERN_CALL => {
                    set_bit(&mut used_bits, a as usize);
                }
                _ => {
                    set_bit(&mut used_bits, a as usize);
                    set_bit(&mut used_bits, b as usize);
                    set_bit(&mut used_bits, c as usize);
                }
            }
        }

        let mut remap = [0u8; 256];
        let mut next_free = 0usize;
        let mut compact_max_plus1 = fn_meta.param_count.max(1);
        for r in 0..256usize {
            if !is_bit(&used_bits, r) {
                remap[r] = r as u8;
            } else if is_bit(&pinned_bits, r) {
                remap[r] = r as u8;
                compact_max_plus1 = compact_max_plus1.max((r + 1) as u32);
            } else {
                while next_free < 256 && is_bit(&pinned_bits, next_free) {
                    next_free += 1;
                }
                let nr = if next_free < r { next_free } else { r };
                set_bit(&mut pinned_bits, nr);
                if nr == next_free {
                    next_free += 1;
                }
                remap[r] = nr as u8;
                compact_max_plus1 = compact_max_plus1.max((nr + 1) as u32);
            }
        }

        if compact_max_plus1 < max_reg_plus1 {
            for pc in 0..live {
                let (op, mut a, mut b, mut c, imm) = decode_insn(scratch_code[base + pc]);
                match op {
                    OP_JMP | OP_RET_VOID | OP_TRAP => {}
                    OP_LOAD_IMM | OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_RET | OP_ALLOCA | OP_RODATA_ADDR => {
                        a = remap[a as usize];
                    }
                    OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_STORE64 | OP_LOAD8
                    | OP_STORE8 | OP_ADD_IMM | OP_FNEG | OP_FSQRT | OP_FABS | OP_I64_TO_F64 | OP_U64_TO_F64
                    | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK
                    | OP_ROR_IMM => {
                        a = remap[a as usize];
                        b = remap[b as usize];
                    }
                    OP_BOUNDS_CHK => {
                        a = remap[a as usize];
                        if c == 0 {
                            b = remap[b as usize];
                        }
                    }
                    OP_CMP_JZ => {
                        a = remap[a as usize];
                        if (c & CMP_FLAG_IMM8) == 0 {
                            b = remap[b as usize];
                        }
                    }
                    OP_STORE_IDX8 => {
                        a = remap[a as usize];
                        b = remap[b as usize];
                        if imm == 0 {
                            c = remap[c as usize];
                        }
                    }
                    OP_CALL | OP_EXTERN_CALL => {
                        a = remap[a as usize];
                    }
                    _ => {
                        a = remap[a as usize];
                        b = remap[b as usize];
                        c = remap[c as usize];
                    }
                }
                scratch_code[base + pc] = encode_insn(op, a, b, c, imm);
            }
            max_reg_plus1 = compact_max_plus1;
        }

        (live as u32, max_reg_plus1.min(256))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arm64::Arm64Backend;
    use crate::compiler::CompileTimings;
    use crate::vm;

    fn make_prog(fns: Vec<(&str, u32, u32, Vec<u64>)>) -> CompiledProgram {
        let mut code = Vec::new();
        let mut functions = Vec::new();
        let mut fn_by_name = HashMap::new();
        for (fid, (name, params, max_regs, insns)) in fns.into_iter().enumerate() {
            let pc = code.len() as u32;
            let len = insns.len() as u32;
            code.extend(insns);
            fn_by_name.insert(name.to_string(), fid);
            functions.push(CompiledFn {
                name: name.to_string(),
                fn_id: fid as u32,
                pc,
                code_len: len,
                param_count: params,
                max_regs,
            });
        }
        let total_insns = code.len();
        let num_fns = functions.len();
        CompiledProgram {
            code,
            rodata: Vec::new(),
            functions,
            fn_by_name,
            timings: CompileTimings {
                upload_ms: 0.0,
                lex_gpu_ms: 0.0,
                lex_wall_ms: 0.0,
                index_gpu_ms: 0.0,
                index_wall_ms: 0.0,
                codegen_gpu_ms: 0.0,
                codegen_wall_ms: 0.0,
                pack_gpu_ms: 0.0,
                pack_wall_ms: 0.0,
                total_gpu_ms: 0.0,
                total_wall_ms: 0.0,
                src_bytes: 0,
                num_tokens: 0,
                num_fns,
                total_insns,
            },
        }
    }

    #[test]
    fn test_opt_shader_agx_safety_and_exports() {
        assert!(!OPT_SHADER_SRC.contains("nullptr"), "opt.metal must never use nullptr");
        assert!(OPT_SHADER_SRC.contains("kernel void opt_measure_inline"));
        assert!(OPT_SHADER_SRC.contains("kernel void opt_expand_inline"));
        assert!(OPT_SHADER_SRC.contains("kernel void opt_optimize_functions"));
        assert!(OPT_SHADER_SRC.contains("kernel void opt_pack_and_patch_calls"));
        assert!(!OPT_SHADER_SRC.contains("k--"), "opt.metal must not use backwards k-- loops");
    }

    #[test]
    fn test_opt_fib_tre_fuses_cmp_jz_add_imm_and_matches_vm_and_jit() {
        let fib_code = vec![
            encode_insn(OP_LOAD_IMM, 1, 0, 0, 2),
            encode_insn(OP_LT, 1, 0, 1, 0),
            encode_insn(OP_JZ, 1, 0, 0, 2),
            encode_insn(OP_RET, 0, 0, 0, 0),
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 1),
            encode_insn(OP_SUB, 2, 0, 2, 0),
            encode_insn(OP_CALL, 1, 2, 1, 0),
            encode_insn(OP_LOAD_IMM, 3, 0, 0, 2),
            encode_insn(OP_SUB, 3, 0, 3, 0),
            encode_insn(OP_CALL, 2, 3, 1, 0),
            encode_insn(OP_ADD, 1, 1, 2, 0),
            encode_insn(OP_RET, 1, 0, 0, 0),
        ];
        let prog = make_prog(vec![("fib", 1, 8, fib_code)]);
        let opt = optimize_cpu_reference(&prog);

        let call_count = opt.code.iter().filter(|&&w| (w & 0xFF) as u8 == OP_CALL).count();
        assert_eq!(call_count, 1, "expected TRE to eliminate tail fib(n-2) call:\n{}", vm::disassemble(&opt));
        assert!(opt.code.iter().any(|&w| (w & 0xFF) as u8 == OP_CMP_JZ), "expected OP_CMP_JZ fusion");
        assert!(opt.code.iter().any(|&w| (w & 0xFF) as u8 == OP_ADD_IMM), "expected OP_ADD_IMM fusion");

        let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
        for n in [0, 1, 2, 3, 5, 10, 20] {
            let expected = vm::execute(&prog, "fib", &[n]).unwrap();
            let got_vm = vm::execute(&opt, "fib", &[n]).unwrap();
            let got_jit = jit.call("fib", &[n]).unwrap();
            assert_eq!(got_vm, expected, "VM mismatch at fib({})", n);
            assert_eq!(got_jit, expected, "ARM64 JIT mismatch at fib({})", n);
        }
    }

    #[test]
    fn test_opt_inline_const_fold_bounds_elim_and_ror_fusion() {
        // helper(x): computes (3 * 4 + 5) + x + 0 = 17 + x
        let helper = vec![
            encode_insn(OP_LOAD_IMM, 1, 0, 0, 3),
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 4),
            encode_insn(OP_MUL, 3, 1, 2, 0),
            encode_insn(OP_LOAD_IMM, 4, 0, 0, 5),
            encode_insn(OP_ADD, 5, 3, 4, 0),
            encode_insn(OP_ADD, 6, 5, 0, 0),
            encode_insn(OP_LOAD_IMM, 7, 0, 0, 0),
            encode_insn(OP_ADD, 8, 6, 7, 0),
            encode_insn(OP_MOV, 1, 8, 0, 0),
            encode_insn(OP_RET, 1, 0, 0, 0),
        ];
        // caller(x): calls helper(x) with constant-index bounds check eliminated -> inlined to ADD_IMM + RET!
        let caller = vec![
            encode_insn(OP_LOAD_IMM, 1, 0, 0, 2),
            encode_insn(OP_BOUNDS_CHK, 1, 0, 1, 16),
            encode_insn(OP_MOV, 2, 0, 0, 0),
            encode_insn(OP_CALL, 3, 2, 1, 0),
            encode_insn(OP_MOV, 1, 3, 0, 0),
            encode_insn(OP_RET, 1, 0, 0, 0),
        ];
        let prog = make_prog(vec![("helper", 1, 10, helper), ("caller", 1, 8, caller)]);
        let opt = optimize_cpu_reference(&prog);

        assert!(opt.functions[0].code_len <= 2, "helper should fold down to ADD_IMM + RET:\n{}", vm::disassemble(&opt));
        assert!(
            opt.functions[1].code_len <= 2,
            "caller should inline helper & fold to ADD_IMM + RET:\n{}",
            vm::disassemble(&opt)
        );
        assert!(!opt.code.iter().any(|&w| (w & 0xFF) as u8 == OP_BOUNDS_CHK), "const bounds check must be eliminated");
        assert!(!opt.code.iter().any(|&w| (w & 0xFF) as u8 == OP_CALL), "small leaf helper must be inlined");

        let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
        for x in [-10, 0, 25, 1000] {
            assert_eq!(vm::execute(&opt, "caller", &[x]).unwrap(), x + 17);
            assert_eq!(jit.call("caller", &[x]).unwrap(), x + 17);
        }
    }

    #[test]
    fn test_opt_m8_direct_tco_gcd_and_void_guarded() {
        // 1. gcd(a, b): if b == 0 { return a; } gcd(b, a % b)
        let gcd = vec![
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),
            encode_insn(OP_EQ, 2, 1, 2, 0),
            encode_insn(OP_JZ, 2, 0, 0, 2),
            encode_insn(OP_RET, 0, 0, 0, 0),
            encode_insn(OP_MOV, 3, 1, 0, 0),
            encode_insn(OP_MOD, 4, 0, 1, 0),
            encode_insn(OP_CALL, 2, 3, 2, 0),
            encode_insn(OP_RET, 2, 0, 0, 0),
        ];
        // 2. count_down(n): if n > 0 { count_down(n - 1); }  (branch targets trailing OP_RET_VOID!)
        let count_down = vec![
            encode_insn(OP_LOAD_IMM, 1, 0, 0, 0),
            encode_insn(OP_GT, 1, 0, 1, 0),
            encode_insn(OP_JZ, 1, 0, 0, 4), // jumps directly to OP_RET_VOID at pc 6
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 1),
            encode_insn(OP_SUB, 2, 0, 2, 0),
            encode_insn(OP_CALL, 1, 2, 1, 8), // self pc = 8
            encode_insn(OP_RET_VOID, 0, 0, 0, 0),
        ];
        let prog = make_prog(vec![("gcd", 2, 6, gcd), ("count_down", 1, 4, count_down)]);
        let opt = optimize_cpu_reference(&prog);

        assert!(
            !opt.code.iter().any(|&w| (w & 0xFF) as u8 == OP_CALL),
            "both tail calls must be eliminated:\n{}",
            vm::disassemble(&opt)
        );
        let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
        for (a, b) in [(48, 18), (1071, 462), (17, 13), (100, 0)] {
            let expected = vm::execute(&prog, "gcd", &[a, b]).unwrap();
            assert_eq!(vm::execute(&opt, "gcd", &[a, b]).unwrap(), expected);
            assert_eq!(jit.call("gcd", &[a, b]).unwrap(), expected);
        }
        // Deep recursion count_down(100_000) would overflow stack without TCO; succeeds instantly as a loop!
        assert_eq!(jit.call("count_down", &[100_000]).unwrap(), 0);
    }

    #[test]
    fn test_opt_m8_ror32_and_mask_bypass_and_dead_hi32() {
        // rotr32(x, 7) with redundant & 0xFFFF_FFFF masks (matches SHA-256 pattern):
        //   v = x & 0xFFFF_FFFF
        //   r = ((v >> 7) | ((v << 25) & 0xFFFF_FFFF)) & 0xFFFF_FFFF
        let code = vec![
            encode_insn(OP_LOAD_IMM, 1, 0, 0, -1),
            encode_insn(OP_LOAD_HI32, 1, 0, 0, 0),
            encode_insn(OP_BIT_AND, 2, 0, 1, 0), // v = x & 0xFFFF_FFFF
            encode_insn(OP_LOAD_IMM, 3, 0, 0, 7),
            encode_insn(OP_SHR, 4, 2, 3, 0), // v >> 7
            encode_insn(OP_LOAD_IMM, 5, 0, 0, 25),
            encode_insn(OP_SHL, 6, 2, 5, 0), // v << 25
            encode_insn(OP_LOAD_IMM, 7, 0, 0, -1),
            encode_insn(OP_LOAD_HI32, 7, 0, 0, 0),
            encode_insn(OP_BIT_AND, 6, 6, 7, 0), // (v << 25) & 0xFFFF_FFFF
            encode_insn(OP_BIT_OR, 4, 4, 6, 0),  // fuse -> OP_ROR_IMM r4, r0, c=1, imm=7 (bypassing r2!)
            encode_insn(OP_LOAD_IMM, 8, 0, 0, -1),
            encode_insn(OP_LOAD_HI32, 8, 0, 0, 0),
            encode_insn(OP_BIT_AND, 4, 4, 8, 0), // redundant mask eliminated via zero_hi[r4] == 32!
            encode_insn(OP_RET, 4, 0, 0, 0),
        ];
        let prog = make_prog(vec![("rotr32_7", 1, 10, code)]);
        let opt = optimize_cpu_reference(&prog);

        assert!(
            opt.code
                .iter()
                .any(|&w| (w & 0xFF) as u8 == OP_ROR_IMM && ((w >> 24) & 0xFF) == 1 && (w >> 32) as i32 == 7),
            "expected 32-bit OP_ROR_IMM(7):\n{}",
            vm::disassemble(&opt)
        );
        assert!(
            !opt.code.iter().any(|&w| (w & 0xFF) as u8 == OP_LOAD_HI32),
            "dead 0xFFFF_FFFF 64-bit masks must be eliminated:\n{}",
            vm::disassemble(&opt)
        );
        assert!(
            opt.functions[0].code_len <= 2,
            "entire rotr32_7 must collapse to OP_ROR_IMM + OP_RET:\n{}",
            vm::disassemble(&opt)
        );

        let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
        for x in [0i64, 1, 0x1234_5678, -1, 0xDEAD_BEEF_CAFE_BABEu64 as i64] {
            let expected = ((x as u32).rotate_right(7) as u64) as i64;
            assert_eq!(vm::execute(&opt, "rotr32_7", &[x]).unwrap(), expected);
            assert_eq!(jit.call("rotr32_7", &[x]).unwrap(), expected);
        }
    }

    #[test]
    fn test_opt_m8_dominating_guard_bce_and_idx8_zero_store() {
        // Sieve-like byte-array loop:
        //   r1 = alloca(32); r2 = 0; while r2 <=u 31 { bounds_chk(r2 < 32); *(u8*)(r1 + r2) = 0; r2 += 1; }
        let code = vec![
            encode_insn(OP_ALLOCA, 1, 0, 0, 32),
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),
            encode_insn(OP_LOAD_IMM, 3, 0, 0, 31),
            encode_insn(OP_ULE, 3, 2, 3, 0),
            encode_insn(OP_JZ, 3, 0, 0, 8), // -> pc 12 (RET)
            encode_insn(OP_BOUNDS_CHK, 2, 0, 1, 32),
            encode_insn(OP_ADD, 4, 1, 2, 0),
            encode_insn(OP_LOAD_IMM, 5, 0, 0, 0),
            encode_insn(OP_STORE8, 4, 5, 0, 0),
            encode_insn(OP_LOAD_IMM, 6, 0, 0, 1),
            encode_insn(OP_ADD, 2, 2, 6, 0),
            encode_insn(OP_JMP, 0, 0, 0, -9), // -> pc 2
            encode_insn(OP_RET, 2, 0, 0, 0),
        ];
        let prog = make_prog(vec![("zero_buf", 0, 8, code)]);
        let opt = optimize_cpu_reference(&prog);

        assert!(
            !opt.code.iter().any(|&w| (w & 0xFF) as u8 == OP_BOUNDS_CHK),
            "dominating unsigned loop guard must eliminate OP_BOUNDS_CHK:\n{}",
            vm::disassemble(&opt)
        );
        assert!(
            opt.code.iter().any(|&w| (w & 0xFF) as u8 == OP_STORE_IDX8 && (w >> 32) as i32 == 1),
            "zero byte store must fuse to OP_STORE_IDX8(imm=1 -> WZR):\n{}",
            vm::disassemble(&opt)
        );
        let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
        assert_eq!(vm::execute(&opt, "zero_buf", &[]).unwrap(), 32);
        assert_eq!(jit.call("zero_buf", &[]).unwrap(), 32);
    }

    #[test]
    fn test_opt_m10_load_store_fwd_add_imm_fold_dynamic_bce_and_fcmp_jz() {
        // 1. Store-to-load & redundant load forwarding + chained OP_ADD_IMM offset folding
        let fwd_code = vec![
            encode_insn(OP_ALLOCA, 2, 0, 0, 32),
            encode_insn(OP_ADD_IMM, 3, 2, 0, 8),
            encode_insn(OP_ADD_IMM, 4, 3, 0, 8), // r4 = r2 + 16
            encode_insn(OP_STORE64, 4, 0, 0, 0), // *(r2 + 16) = r0
            encode_insn(OP_LOAD64, 5, 2, 0, 16), // must fold & forward directly from r0!
            encode_insn(OP_LOAD64, 6, 4, 0, 0),  // must also forward from r0!
            encode_insn(OP_ADD, 7, 5, 6, 0),
            // Unmasked STORE8 must NOT forward unmasked >255 value!
            encode_insn(OP_STORE8, 2, 1, 0, 0),
            encode_insn(OP_LOAD8, 8, 2, 0, 0),
            encode_insn(OP_ADD, 0, 7, 8, 0),
            encode_insn(OP_RET, 0, 0, 0, 0),
        ];

        // 2. Dynamic-register unsigned `idx < len` loop guard BCE + duplicate BCE elimination
        let bce_code = vec![
            encode_insn(OP_ALLOCA, 1, 0, 0, 64),    // data buffer (8 i64s)
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),   // idx = 0
            encode_insn(OP_ULT, 3, 2, 0, 0),        // idx <u r0 (dynamic len)
            encode_insn(OP_JZ, 3, 0, 0, 6),         // -> pc 9 (RET)
            encode_insn(OP_BOUNDS_CHK, 2, 0, 0, 0), // dominated by `idx <u r0` -> ELIMINATED!
            encode_insn(OP_STORE_IDX64, 1, 2, 2, 0),
            encode_insn(OP_BOUNDS_CHK, 2, 0, 0, 0), // duplicate -> ALSO ELIMINATED!
            encode_insn(OP_ADD_IMM, 2, 2, 0, 1),
            encode_insn(OP_JMP, 0, 0, 0, -6), // -> pc 2
            encode_insn(OP_RET, 2, 0, 0, 0),
        ];

        // 3. Float comparison + JZ / JNZ -> OP_CMP_JZ (CMP_FLAG_FLOAT) with NaN exactness
        let fcmp_code = vec![
            encode_insn(OP_FLT, 2, 0, 1, 0),
            encode_insn(OP_JZ, 2, 0, 0, 3), // -> pc 4
            encode_insn(OP_LOAD_IMM, 3, 0, 0, 10),
            encode_insn(OP_RET, 3, 0, 0, 0),
            encode_insn(OP_FGT, 2, 0, 1, 0),
            encode_insn(OP_JNZ, 2, 0, 0, 3), // -> pc 8
            encode_insn(OP_LOAD_IMM, 3, 0, 0, 20),
            encode_insn(OP_RET, 3, 0, 0, 0),
            encode_insn(OP_LOAD_IMM, 3, 0, 0, 30),
            encode_insn(OP_RET, 3, 0, 0, 0),
        ];

        let prog = make_prog(vec![
            ("fwd_mem", 2, 10, fwd_code),
            ("dyn_bce", 1, 5, bce_code),
            ("fcmp_branch", 2, 5, fcmp_code),
        ]);
        let opt = optimize_cpu_reference(&prog);

        // Check fwd_mem eliminated all OP_LOAD64s and OP_ADD_IMMs (kept OP_LOAD8 for unmasked r1!)
        let f0 = &opt.functions[0];
        let s0 = &opt.code[f0.pc as usize..(f0.pc + f0.code_len) as usize];
        assert!(
            !s0.iter().any(|&w| (w & 0xFF) as u8 == OP_LOAD64),
            "redundant LOAD64s must forward:\n{}",
            vm::disassemble(&opt)
        );
        assert!(
            !s0.iter().any(|&w| (w & 0xFF) as u8 == OP_ADD_IMM),
            "chained ADD_IMM must fold:\n{}",
            vm::disassemble(&opt)
        );
        assert!(
            s0.iter().any(|&w| (w & 0xFF) as u8 == OP_LOAD8),
            "unmasked STORE8 must NOT forward to LOAD8:\n{}",
            vm::disassemble(&opt)
        );

        // Check dyn_bce eliminated BOTH dynamic OP_BOUNDS_CHK instructions!
        let f1 = &opt.functions[1];
        let s1 = &opt.code[f1.pc as usize..(f1.pc + f1.code_len) as usize];
        assert!(
            !s1.iter().any(|&w| (w & 0xFF) as u8 == OP_BOUNDS_CHK),
            "dynamic unsigned <u guard must eliminate BCE:\n{}",
            vm::disassemble(&opt)
        );

        // Check fcmp_branch fused BOTH OP_FLT+JZ and OP_FGT+JNZ into OP_CMP_JZ(CMP_FLAG_FLOAT)!
        let f2 = &opt.functions[2];
        let s2 = &opt.code[f2.pc as usize..(f2.pc + f2.code_len) as usize];
        let fcmp_jz_cnt =
            s2.iter().filter(|&&w| (w & 0xFF) as u8 == OP_CMP_JZ && (((w >> 24) as u8) & CMP_FLAG_FLOAT) != 0).count();
        assert_eq!(fcmp_jz_cnt, 2, "expected 2 fused float OP_CMP_JZ insns:\n{}", vm::disassemble(&opt));

        let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
        // Verify unmasked r1 = 0x1234 truncates to 0x34 via LOAD8!
        assert_eq!(vm::execute(&opt, "fwd_mem", &[100, 0x1234]).unwrap(), 200 + 0x34);
        assert_eq!(jit.call("fwd_mem", &[100, 0x1234]).unwrap(), 200 + 0x34);
        assert_eq!(vm::execute(&opt, "dyn_bce", &[8]).unwrap(), 8);
        assert_eq!(jit.call("dyn_bce", &[8]).unwrap(), 8);
        for (a, b, exp) in [
            (1.0f64, 2.0, 10),
            (3.0, 2.0, 30),
            (2.0, 2.0, 20),
            (f64::NAN, 1.0, 20),
            (1.0, f64::NAN, 20),
            (f64::NAN, f64::NAN, 20),
        ] {
            let ab = a.to_bits() as i64;
            let bb = b.to_bits() as i64;
            assert_eq!(vm::execute(&prog, "fcmp_branch", &[ab, bb]).unwrap(), exp);
            assert_eq!(vm::execute(&opt, "fcmp_branch", &[ab, bb]).unwrap(), exp);
            assert_eq!(jit.call("fcmp_branch", &[ab, bb]).unwrap(), exp);
        }
    }
}
