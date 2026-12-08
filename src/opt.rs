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
        if cid == fid || clen == 0 || clen > OPT_MAX_INLINE_CALLEE || cm.param_count > 8 || cm.old_max_regs > 48 {
            return 0;
        }
        let cbase = cm.old_pc as usize;
        let mut early_rets = 0usize;
        for i in 0..clen {
            let (op, _a, _b, _c, imm) = decode_insn(in_code[cbase + i]);
            if matches!(op, OP_CALL | OP_EXTERN_CALL | OP_ALLOCA | OP_RODATA_ADDR) {
                return 0;
            }
            if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) {
                let t = (i as i32) + imm;
                if t < 0 || (t as usize) > clen {
                    return 0;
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
        clen + early_rets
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
                | OP_STORE8 | OP_ADD_IMM | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND
                | OP_FTRUNC | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM
                | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT => {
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

    #[inline]
    fn offset_insn_regs(w: u64, reg_off: u8, arg_base: u8, argc: u32, ro_mask: u32) -> u64 {
        let (op, a, b, c, imm) = decode_insn(w);
        let ma = inline_map_reg(a, reg_off, arg_base, argc, ro_mask);
        let mb = inline_map_reg(b, reg_off, arg_base, argc, ro_mask);
        let mc = inline_map_reg(c, reg_off, arg_base, argc, ro_mask);
        match op {
            OP_NOP | OP_JMP | OP_RET_VOID | OP_TRAP => w,
            OP_LOAD_IMM | OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_RET | OP_ALLOCA | OP_RODATA_ADDR => {
                encode_insn(op, ma, b, c, imm)
            }
            OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_STORE64 | OP_LOAD8 | OP_STORE8
            | OP_ADD_IMM | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC
            | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM
            | OP_AND_MASK | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT => encode_insn(op, ma, mb, c, imm),
            OP_BOUNDS_CHK => encode_insn(op, ma, if c == 0 { mb } else { b }, c, imm),
            OP_CMP_JZ => encode_insn(op, ma, if (c & CMP_FLAG_IMM8) == 0 { mb } else { b }, c, imm),
            OP_STORE_IDX8 => encode_insn(op, ma, mb, if imm == 0 { mc } else { c }, imm),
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
            | OP_ADD_IMM | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC
            | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM
            | OP_AND_MASK | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT => encode_insn(op, sa, sb, c, imm),
            OP_BOUNDS_CHK => encode_insn(op, sa, if c == 0 { sb } else { b }, c, imm),
            OP_CMP_JZ => encode_insn(op, sa, if (c & CMP_FLAG_IMM8) == 0 { sb } else { b }, c, imm),
            OP_STORE_IDX8 => encode_insn(op, sa, sb, if imm == 0 { sc } else { c }, imm),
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
        let caller_base_reg =
            scan_max_reg_plus1(in_code, fn_m.old_pc as usize, n, fn_m.param_count.max(fn_m.old_max_regs));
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
        let mut callee_map = [0u16; OPT_MAX_INLINE_CALLEE];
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
                                    if matches!(cop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) {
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
            | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC | OP_I64_TO_F64 | OP_U64_TO_F64
            | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM
            | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT => b == r,
            OP_STORE64 | OP_STORE8 => a == r || b == r,
            OP_BOUNDS_CHK => a == r || (c == 0 && b == r),
            OP_CMP_JZ => a == r || ((c & CMP_FLAG_IMM8) == 0 && b == r),
            OP_STORE_IDX64 => a == r || b == r || c == r,
            OP_STORE_IDX8 => a == r || b == r || (imm == 0 && c == r),
            OP_CALL | OP_EXTERN_CALL => c > 0 && (r as u32) >= (b as u32) && (r as u32) < (b as u32) + (c as u32),
            OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => b == r || c == r || ((imm as u32 & 0xFF) as u8) == r,
            OP_CMP_SELECT => {
                let u = imm as u32;
                let fl = ((u >> 16) & 0xFF) as u8;
                b == r
                    || c == r
                    || ((u & 0xFF) as u8) == r
                    || ((fl & CMP_FLAG_IMM8) == 0 && (((u >> 8) & 0xFF) as u8) == r)
            }
            _ => b == r || c == r,
        }
    }

    #[inline]
    fn replace_reg_reads(word: u64, old_r: u8, new_r: u8) -> u64 {
        let (op, mut a, mut b, mut c, mut imm) = decode_insn(word);
        match op {
            OP_NOP | OP_LOAD_IMM | OP_JMP | OP_RET_VOID | OP_ALLOCA | OP_RODATA_ADDR | OP_TRAP | OP_CALL
            | OP_EXTERN_CALL => return word,
            OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_RET => {
                if a == old_r {
                    a = new_r;
                }
            }
            OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_LOAD8 | OP_ADD_IMM | OP_FNEG
            | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC | OP_I64_TO_F64 | OP_U64_TO_F64
            | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM
            | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT => {
                if b == old_r {
                    b = new_r;
                }
            }
            OP_STORE64 | OP_STORE8 => {
                if a == old_r {
                    a = new_r;
                }
                if b == old_r {
                    b = new_r;
                }
            }
            OP_BOUNDS_CHK => {
                if a == old_r {
                    a = new_r;
                }
                if c == 0 && b == old_r {
                    b = new_r;
                }
            }
            OP_CMP_JZ => {
                if a == old_r {
                    a = new_r;
                }
                if (c & CMP_FLAG_IMM8) == 0 && b == old_r {
                    b = new_r;
                }
            }
            OP_STORE_IDX64 => {
                if a == old_r {
                    a = new_r;
                }
                if b == old_r {
                    b = new_r;
                }
                if c == old_r {
                    c = new_r;
                }
            }
            OP_STORE_IDX8 => {
                if a == old_r {
                    a = new_r;
                }
                if b == old_r {
                    b = new_r;
                }
                if imm == 0 && c == old_r {
                    c = new_r;
                }
            }
            OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => {
                if b == old_r {
                    b = new_r;
                }
                if c == old_r {
                    c = new_r;
                }
                if ((imm as u32 & 0xFF) as u8) == old_r {
                    imm = new_r as i32;
                }
            }
            OP_CMP_SELECT => {
                let u = imm as u32;
                let mut ql = (u & 0xFF) as u8;
                let mut qr = ((u >> 8) & 0xFF) as u8;
                let qfl = ((u >> 16) & 0xFF) as u8;
                if b == old_r {
                    b = new_r;
                }
                if c == old_r {
                    c = new_r;
                }
                if ql == old_r {
                    ql = new_r;
                }
                if (qfl & CMP_FLAG_IMM8) == 0 && qr == old_r {
                    qr = new_r;
                }
                imm = (ql as i32) | ((qr as i32) << 8) | ((qfl as i32) << 16);
            }
            _ => {
                if b == old_r {
                    b = new_r;
                }
                if c == old_r {
                    c = new_r;
                }
            }
        }
        encode_insn(op, a, b, c, imm)
    }

    #[inline]
    fn insn_def(word: u64) -> Option<u8> {
        let (op, a, _b, _c, _imm) = decode_insn(word);
        match op {
            OP_LOAD_IMM | OP_MOV | OP_ADD | OP_SUB | OP_MUL | OP_DIV | OP_MOD | OP_BIT_AND | OP_BIT_OR | OP_BIT_XOR
            | OP_SHL | OP_SHR | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_EQ | OP_NE | OP_LT | OP_LE | OP_GT
            | OP_GE | OP_CALL | OP_ALLOCA | OP_LOAD64 | OP_LOAD_IDX64 | OP_ADD_IMM | OP_EXTERN_CALL | OP_LOAD8
            | OP_RODATA_ADDR | OP_UDIV | OP_UMOD | OP_LSHR | OP_ULT | OP_ULE | OP_UGT | OP_UGE | OP_FADD | OP_FSUB
            | OP_FMUL | OP_FDIV | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC
            | OP_FEQ | OP_FNE | OP_FLT | OP_FLE | OP_FGT | OP_FGE | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64
            | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM | OP_CLZ | OP_CTZ
            | OP_BSWAP | OP_POPCNT | OP_LOAD_IDX8 | OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT | OP_CMP_SELECT => Some(a),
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
                | OP_FFLOOR
                | OP_FCEIL
                | OP_FROUND
                | OP_FTRUNC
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
                | OP_CLZ
                | OP_CTZ
                | OP_BSWAP
                | OP_POPCNT
                | OP_MADD
                | OP_MSUB
                | OP_FMADD
                | OP_SELECT
                | OP_CMP_SELECT
        )
    }

    fn is_dead_from(code: &[u64], base: usize, n: usize, _leader_bits: &[u32; 64], start_pc: usize, reg: u8) -> bool {
        if start_pc >= n {
            return true;
        }
        let mut stack = [0u16; 24];
        let mut seen = [0u16; 24];
        let mut sp = 1usize;
        let mut seen_cnt = 1usize;
        stack[0] = start_pc as u16;
        seen[0] = start_pc as u16;
        let mut steps = 0usize;
        while sp > 0 {
            sp -= 1;
            let mut q = stack[sp] as usize;
            while q < n {
                steps += 1;
                if steps > 384 {
                    return false;
                }
                let w = code[base + q];
                let op = (w & 0xFF) as u8;
                if op == OP_NOP {
                    q += 1;
                    continue;
                }
                if insn_reads(w, reg) {
                    return false;
                }
                if matches!(op, OP_RET | OP_RET_VOID | OP_TRAP) {
                    break;
                }
                if op == OP_JMP {
                    let imm = (w >> 32) as u32 as i32;
                    let t = (q as i32) + imm;
                    if t >= 0 && (t as usize) < n {
                        let tu = t as u16;
                        let mut dup = false;
                        for i in 0..seen_cnt {
                            if seen[i] == tu {
                                dup = true;
                                break;
                            }
                        }
                        if dup {
                            break;
                        }
                        if seen_cnt >= 24 {
                            return false;
                        }
                        seen[seen_cnt] = tu;
                        seen_cnt += 1;
                        q = tu as usize;
                        continue;
                    }
                    return false;
                }
                if matches!(op, OP_JZ | OP_JNZ | OP_CMP_JZ) {
                    let imm = (w >> 32) as u32 as i32;
                    let t = (q as i32) + imm;
                    if t >= 0 && (t as usize) < n && q + 1 < n {
                        let tu = t as u16;
                        let mut dup = false;
                        for i in 0..seen_cnt {
                            if seen[i] == tu {
                                dup = true;
                                break;
                            }
                        }
                        if !dup {
                            if seen_cnt >= 24 || sp >= 24 {
                                return false;
                            }
                            seen[seen_cnt] = tu;
                            seen_cnt += 1;
                            stack[sp] = tu;
                            sp += 1;
                        }
                        q += 1;
                        continue;
                    }
                    return false;
                }
                if insn_def(w) == Some(reg) {
                    break;
                }
                q += 1;
            }
        }
        true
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
    fn try_cmp_jz_imm(cond: u8, cv: i64) -> Option<(u8, u8)> {
        if (0..=255).contains(&cv) {
            return Some((cv as u8, cond | CMP_FLAG_IMM8));
        }
        if cv == 256 {
            let cc = cond & 7;
            let flags = cond & !7;
            if cc == CMP_COND_LT {
                return Some((255, flags | CMP_COND_LE | CMP_FLAG_IMM8));
            }
            if cc == CMP_COND_GE {
                return Some((255, flags | CMP_COND_GT | CMP_FLAG_IMM8));
            }
        }
        if (cv & 0xFFF) == 0 && cv >= 4096 && (cv >> 12) <= 255 {
            return Some(((cv >> 12) as u8, cond | CMP_FLAG_IMM8 | CMP_FLAG_IMM_SH12));
        }
        None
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
        ld_idx: [u8; OPT_LD_SLOTS],
        ld_off: [i32; OPT_LD_SLOTS],
        ld_reg: [u8; OPT_LD_SLOTS],
        ld_is8: [u8; OPT_LD_SLOTS],
        chk_valid: u32,
        chk_next: u32,
        chk_idx: [u8; OPT_CHK_SLOTS],
        chk_idx_off: [i32; OPT_CHK_SLOTS],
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
                ld_idx: [0xFF; OPT_LD_SLOTS],
                ld_off: [0; OPT_LD_SLOTS],
                ld_reg: [0; OPT_LD_SLOTS],
                ld_is8: [0; OPT_LD_SLOTS],
                chk_valid: 0,
                chk_next: 0,
                chk_idx: [0; OPT_CHK_SLOTS],
                chk_idx_off: [0; OPT_CHK_SLOTS],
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
        fn resolve_sym_idx(&self, last_mod_pc: &[u16; OPT_TRACK_REGS], r: u8) -> (u8, i32) {
            let ru = r as usize;
            if ru < OPT_TRACK_REGS
                && is_bit(&self.add_imm_bits, ru)
                && (self.add_imm_src[ru] as usize) < OPT_TRACK_REGS
                && last_mod_pc[self.add_imm_src[ru] as usize] == self.add_imm_src_mod[ru]
            {
                (self.add_imm_src[ru], self.add_imm_off[ru])
            } else {
                (r, 0)
            }
        }

        #[inline]
        fn invalidate_reg(&mut self, reg: u8) {
            let ru = reg as usize;
            if ru < OPT_TRACK_REGS {
                clr_bit(&mut self.add_imm_bits, ru);
            }
            for s in 0..OPT_LD_SLOTS {
                if (self.ld_valid & (1u32 << s)) != 0
                    && (self.ld_base[s] == reg
                        || self.ld_reg[s] == reg
                        || (self.ld_is8[s] >= 2 && self.ld_idx[s] == reg))
                {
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
        fn lookup_load(&self, base: u8, idx: u8, off: i32, is8: u8) -> Option<u8> {
            for s in 0..OPT_LD_SLOTS {
                if (self.ld_valid & (1u32 << s)) != 0
                    && self.ld_base[s] == base
                    && self.ld_idx[s] == idx
                    && self.ld_off[s] == off
                    && self.ld_is8[s] == is8
                {
                    return Some(self.ld_reg[s]);
                }
            }
            None
        }

        #[inline]
        fn record_load(&mut self, base: u8, idx: u8, off: i32, reg: u8, is8: u8) {
            let mut slot = (self.ld_next & 7) as usize;
            for s in 0..OPT_LD_SLOTS {
                if (self.ld_valid & (1u32 << s)) == 0 {
                    slot = s;
                    break;
                }
            }
            self.ld_base[slot] = base;
            self.ld_idx[slot] = idx;
            self.ld_off[slot] = off;
            self.ld_reg[slot] = reg;
            self.ld_is8[slot] = is8;
            self.ld_valid |= 1u32 << slot;
            self.ld_next = ((slot as u32) + 1) & 7;
        }

        #[inline]
        fn has_chk(&self, idx: u8, idx_off: i32, len_reg: u8, len_imm: i32, is_const: u8) -> bool {
            for s in 0..OPT_CHK_SLOTS {
                if (self.chk_valid & (1u32 << s)) != 0 && self.chk_idx[s] == idx && self.chk_idx_off[s] == idx_off {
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
        fn record_chk(&mut self, idx: u8, idx_off: i32, len_reg: u8, len_imm: i32, is_const: u8) {
            if self.has_chk(idx, idx_off, len_reg, len_imm, is_const) {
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
            self.chk_idx_off[slot] = idx_off;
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
                | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC | OP_I64_TO_F64 | OP_U64_TO_F64
                | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM
                | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT => inc(b),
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
                OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => {
                    inc(b);
                    inc(c);
                    inc((imm as u32 & 0xFF) as u8);
                }
                OP_CMP_SELECT => {
                    let u = imm as u32;
                    let fl = ((u >> 16) & 0xFF) as u8;
                    inc(b);
                    inc(c);
                    inc((u & 0xFF) as u8);
                    if (fl & CMP_FLAG_IMM8) == 0 {
                        inc(((u >> 8) & 0xFF) as u8);
                    }
                }
                _ => {
                    inc(b);
                    inc(c);
                }
            }
        }
    }

    #[derive(Clone, Copy)]
    struct SelectMatch {
        dst: u8,
        true_v: u8,
        false_v: u8,
        t_pc: usize,
        jmp_pc: usize, // usize::MAX for 1-arm guarded MOV
        fv_pc: usize,  // usize::MAX for 1-arm guarded MOV
        m_pc: usize,
    }

    #[inline]
    fn match_select_diamond(
        code: &[u64],
        base: usize,
        n: usize,
        target_bits: &[u32; 64],
        jpc: usize,
    ) -> Option<SelectMatch> {
        let (jop, _ja, _, _, jimm) = decode_insn(code[base + jpc]);
        if jop != OP_JZ && jop != OP_JNZ {
            return None;
        }
        let tgt = (jpc as i32) + jimm;
        if tgt <= (jpc as i32) || (tgt as usize) > n {
            return None;
        }
        let tgt_u = tgt as usize;
        let mut t_pc = jpc + 1;
        while t_pc < tgt_u && ((code[base + t_pc] & 0xFF) as u8) == OP_NOP && !is_bit(target_bits, t_pc) {
            t_pc += 1;
        }
        if t_pc >= tgt_u || is_bit(target_bits, t_pc) {
            return None;
        }
        let (top, ta, tb, _, _) = decode_insn(code[base + t_pc]);
        if top == OP_RET {
            // Tail-return select diamond: `JZ/JNZ cond -> tgt_u; RET ta; [dead JMP]; tgt_u: RET fa`
            for q in (t_pc + 1)..tgt_u {
                let qop = (code[base + q] & 0xFF) as u8;
                if (qop != OP_NOP && qop != OP_JMP) || is_bit(target_bits, q) {
                    return None;
                }
            }
            if tgt_u >= n {
                return None;
            }
            let mut fv_pc = tgt_u;
            while fv_pc < n
                && ((code[base + fv_pc] & 0xFF) as u8) == OP_NOP
                && (fv_pc == tgt_u || !is_bit(target_bits, fv_pc))
            {
                fv_pc += 1;
            }
            if fv_pc >= n || (fv_pc != tgt_u && is_bit(target_bits, fv_pc)) {
                return None;
            }
            let (fop, fa, _, _, _) = decode_insn(code[base + fv_pc]);
            if fop != OP_RET {
                return None;
            }
            let mut sole_pred = true;
            for q in 0..n {
                if q == jpc {
                    continue;
                }
                let (qop, _, _, _, qimm) = decode_insn(code[base + q]);
                if matches!(qop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) && (q as i32) + qimm == tgt {
                    sole_pred = false;
                    break;
                }
            }
            let (true_v, false_v) = if jop == OP_JZ { (ta, fa) } else { (fa, ta) };
            return Some(SelectMatch {
                dst: true_v,
                true_v,
                false_v,
                t_pc,
                jmp_pc: usize::MAX - 1, // sentinel: tail-return select
                fv_pc: if sole_pred { fv_pc } else { usize::MAX },
                m_pc: if sole_pred { fv_pc + 1 } else { tgt_u },
            });
        }
        if top != OP_MOV {
            return None;
        }
        let mut p2 = t_pc + 1;
        while p2 < tgt_u && ((code[base + p2] & 0xFF) as u8) == OP_NOP && !is_bit(target_bits, p2) {
            p2 += 1;
        }
        if p2 == tgt_u {
            // 1-arm guarded MOV: `JZ/JNZ cond -> tgt_u; MOV dst, v_t`
            let (true_v, false_v) = if jop == OP_JZ { (tb, ta) } else { (ta, tb) };
            return Some(SelectMatch {
                dst: ta,
                true_v,
                false_v,
                t_pc,
                jmp_pc: usize::MAX,
                fv_pc: usize::MAX,
                m_pc: tgt_u,
            });
        }
        if is_bit(target_bits, p2) || tgt_u >= n {
            return None;
        }
        let (j2op, _, _, _, j2imm) = decode_insn(code[base + p2]);
        if j2op != OP_JMP {
            return None;
        }
        let m_i = (p2 as i32) + j2imm;
        if m_i <= tgt || (m_i as usize) > n {
            return None;
        }
        let m_u = m_i as usize;
        for q in (p2 + 1)..tgt_u {
            if ((code[base + q] & 0xFF) as u8) != OP_NOP || is_bit(target_bits, q) {
                return None;
            }
        }
        // Ensure no other branch in the function jumps directly into the `else` arm `tgt_u`.
        for q in 0..n {
            if q == jpc {
                continue;
            }
            let (qop, _, _, _, qimm) = decode_insn(code[base + q]);
            if matches!(qop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) && (q as i32) + qimm == tgt {
                return None;
            }
        }
        let mut fv_pc = tgt_u;
        while fv_pc < m_u
            && ((code[base + fv_pc] & 0xFF) as u8) == OP_NOP
            && (fv_pc == tgt_u || !is_bit(target_bits, fv_pc))
        {
            fv_pc += 1;
        }
        if fv_pc >= m_u || (fv_pc != tgt_u && is_bit(target_bits, fv_pc)) {
            return None;
        }
        let (fop, fa, fb, _, _) = decode_insn(code[base + fv_pc]);
        if fop != OP_MOV || fa != ta {
            return None;
        }
        for q in (fv_pc + 1)..m_u {
            if ((code[base + q] & 0xFF) as u8) != OP_NOP || is_bit(target_bits, q) {
                return None;
            }
        }
        let (true_v, false_v) = if jop == OP_JZ { (tb, fb) } else { (fb, tb) };
        Some(SelectMatch { dst: ta, true_v, false_v, t_pc, jmp_pc: p2, fv_pc, m_pc: m_u })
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
        for iter_idx in 0..3 {
            // 2a-pre (once after iter 0 copy-prop & inlined-arg cleanup): Read-only fat-pointer
            // slice-header parameter promotion (`LOAD64 [param + 0/8]` -> register-held ptr/len).
            if iter_idx == 1 && fn_meta.param_count > 0 {
                let mut block0_end = n;
                let mut has_call_24a = false;
                let mut backedge_to_0 = false;
                for pc in 0..n {
                    let (op, _, _, _, imm) = decode_insn(scratch_code[base + pc]);
                    if op == OP_CALL || op == OP_EXTERN_CALL {
                        has_call_24a = true;
                        break;
                    }
                    if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) {
                        if pc + 1 < block0_end {
                            block0_end = pc + 1;
                        }
                        let t = (pc as i32) + imm;
                        if t == 0 {
                            backedge_to_0 = true;
                        } else if t > 0 && (t as usize) < block0_end {
                            block0_end = t as usize;
                        }
                    } else if matches!(op, OP_RET | OP_RET_VOID | OP_TRAP) {
                        if pc + 1 < block0_end {
                            block0_end = pc + 1;
                        }
                    }
                }
                if !has_call_24a && !backedge_to_0 && block0_end >= 2 {
                    let mut max_reg_24a = scan_max_reg_plus1(scratch_code, base, n, fn_meta.param_count) as usize;
                    let p_lim = (fn_meta.param_count as usize).min(8);
                    for p_u in 0..p_lim {
                        let p = p_u as u8;
                        let mut p_ok = true;
                        let mut n_ld0 = 0u32;
                        let mut n_ld8 = 0u32;
                        let mut first_pc0 = usize::MAX;
                        let mut first_pc8 = usize::MAX;
                        let mut used_as_slice = false;
                        let mut last_ptr_reg = 255u8;
                        let mut last_len_reg = 255u8;
                        for pc in 0..n {
                            let w = scratch_code[base + pc];
                            let (op, a, b, c, imm) = decode_insn(w);
                            if op == OP_NOP {
                                continue;
                            }
                            if insn_def(w) == Some(p) || (op == OP_LOAD_HI32 && a == p) {
                                p_ok = false;
                                break;
                            }
                            if insn_reads(w, p) {
                                if op == OP_LOAD64 && b == p && a != p && (imm == 0 || imm == 8) {
                                    if imm == 0 {
                                        n_ld0 += 1;
                                        if pc < block0_end && first_pc0 == usize::MAX {
                                            first_pc0 = pc;
                                        }
                                        last_ptr_reg = a;
                                    } else {
                                        n_ld8 += 1;
                                        if pc < block0_end && first_pc8 == usize::MAX {
                                            first_pc8 = pc;
                                        }
                                        last_len_reg = a;
                                    }
                                } else {
                                    p_ok = false;
                                    break;
                                }
                            } else {
                                if last_ptr_reg != 255 {
                                    if (matches!(op, OP_LOAD_IDX64 | OP_LOAD_IDX8) && b == last_ptr_reg)
                                        || (matches!(op, OP_STORE_IDX64 | OP_STORE_IDX8) && a == last_ptr_reg)
                                    {
                                        used_as_slice = true;
                                    }
                                    if insn_def(w) == Some(last_ptr_reg) {
                                        last_ptr_reg = 255;
                                    }
                                }
                                if last_len_reg != 255 {
                                    if op == OP_BOUNDS_CHK && c == 0 && b == last_len_reg {
                                        used_as_slice = true;
                                    }
                                    if insn_def(w) == Some(last_len_reg) {
                                        last_len_reg = 255;
                                    }
                                }
                            }
                        }
                        if !p_ok || !used_as_slice || n_ld0 == 0 || n_ld8 == 0 || (n_ld0 + n_ld8) < 3 {
                            continue;
                        }
                        let mut slots = [(usize::MAX, 0i32); 2];
                        let mut slot_cnt = 0usize;
                        if first_pc0 < block0_end && n_ld0 >= 2 {
                            slots[slot_cnt] = (first_pc0, 0);
                            slot_cnt += 1;
                        }
                        if first_pc8 < block0_end && n_ld8 >= 2 {
                            slots[slot_cnt] = (first_pc8, 8);
                            slot_cnt += 1;
                        }
                        if slot_cnt == 2 && slots[1].0 < slots[0].0 {
                            slots.swap(0, 1);
                        }
                        for si in 0..slot_cnt {
                            let (pc_first, off) = slots[si];
                            let (fop, d_first, fb, _, fimm) = decode_insn(scratch_code[base + pc_first]);
                            if fop != OP_LOAD64 || fb != p || fimm != off {
                                continue;
                            }
                            let mut r_hold = 255u8;
                            // Case 1: `d_first` is already single-def in `0..n` and never read before `pc_first`.
                            if (d_first as u32) >= fn_meta.param_count && (d_first as usize) < OPT_TRACK_REGS {
                                let mut single_ok = true;
                                for q in 0..n {
                                    if q == pc_first {
                                        continue;
                                    }
                                    let qw = scratch_code[base + q];
                                    let (qop, qa, _, _, _) = decode_insn(qw);
                                    if insn_def(qw) == Some(d_first) || (qop == OP_LOAD_HI32 && qa == d_first) {
                                        single_ok = false;
                                        break;
                                    }
                                    if q < pc_first && insn_reads(qw, d_first) {
                                        single_ok = false;
                                        break;
                                    }
                                }
                                if single_ok {
                                    r_hold = d_first;
                                }
                            }
                            // Case 2: `d_first` is redefined inside block 0 -> allocate a fresh tracked reg.
                            if r_hold == 255 && max_reg_24a < OPT_TRACK_REGS {
                                let mut redef_pc = usize::MAX;
                                for q in (pc_first + 1)..block0_end {
                                    let qw = scratch_code[base + q];
                                    let (qop, qa, _, _, _) = decode_insn(qw);
                                    if qop == OP_LOAD_HI32 && qa == d_first {
                                        redef_pc = usize::MAX;
                                        break;
                                    }
                                    if insn_def(qw) == Some(d_first) {
                                        redef_pc = q;
                                        break;
                                    }
                                }
                                if redef_pc != usize::MAX {
                                    r_hold = max_reg_24a as u8;
                                    max_reg_24a += 1;
                                    scratch_code[base + pc_first] = encode_insn(OP_LOAD64, r_hold, p, 0, off);
                                    for q in (pc_first + 1)..=redef_pc {
                                        scratch_code[base + q] =
                                            replace_reg_reads(scratch_code[base + q], d_first, r_hold);
                                    }
                                }
                            }
                            if r_hold != 255 {
                                for pc in (pc_first + 1)..n {
                                    let (op, a, b, _, imm) = decode_insn(scratch_code[base + pc]);
                                    if op == OP_LOAD64 && b == p && imm == off {
                                        scratch_code[base + pc] = encode_insn(OP_MOV, a, r_hold, 0, 0);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            count_uses(scratch_code, base, n, &leader_bits, &mut use_cnt);
            let mut const_bits = [0u32; 2];
            let mut copy_bits = [0u32; 2];
            let mut ub_bits = [0u32; 2];
            let mut add_bits = [0u32; 2];
            zero_hi.fill(0);
            shift_kind.fill(0);
            last_mod_pc.fill(0);
            mem.clear_all();
            let mut last_mul_pc = u32::MAX;
            let mut last_mul_dst = 0u8;
            let mut last_mul_b = 0u8;
            let mut last_mul_c = 0u8;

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
                    last_mul_pc = u32::MAX;
                }

                let mut w = scratch_code[base + pc];
                let (op, mut a, mut b, mut c, mut imm) = decode_insn(w);
                if op == OP_NOP {
                    pc += 1;
                    continue;
                }
                let prev_mul_pc = last_mul_pc;
                let prev_mul_dst = last_mul_dst;
                let prev_mul_b = last_mul_b;
                let prev_mul_c = last_mul_c;
                last_mul_pc = u32::MAX;
                let mod_stamp = (pc + 1) as u16;

                // 2a. Copy propagation into non-CALL scalar operands.
                let mut changed_ops = false;
                match op {
                    OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_LOAD8 | OP_ADD_IMM
                    | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC | OP_I64_TO_F64
                    | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM
                    | OP_AND_MASK | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT => {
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
                    OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => {
                        let d = (imm as u32 & 0xFF) as u8;
                        let nb = resolve_copy(&copy_bits, &copy_src, b);
                        let nc = resolve_copy(&copy_bits, &copy_src, c);
                        let nd = resolve_copy(&copy_bits, &copy_src, d);
                        if nb != b || nc != c || nd != d {
                            b = nb;
                            c = nc;
                            imm = nd as i32;
                            changed_ops = true;
                        }
                    }
                    OP_CMP_SELECT => {
                        let u = imm as u32;
                        let lhs = (u & 0xFF) as u8;
                        let rhs = ((u >> 8) & 0xFF) as u8;
                        let fl = ((u >> 16) & 0xFF) as u8;
                        let nb = resolve_copy(&copy_bits, &copy_src, b);
                        let nc = resolve_copy(&copy_bits, &copy_src, c);
                        let nl = resolve_copy(&copy_bits, &copy_src, lhs);
                        let nr = if (fl & CMP_FLAG_IMM8) == 0 { resolve_copy(&copy_bits, &copy_src, rhs) } else { rhs };
                        if nb != b || nc != c || nl != lhs || nr != rhs {
                            b = nb;
                            c = nc;
                            imm = (nl as i32) | ((nr as i32) << 8) | ((fl as i32) << 16);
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
                    } else {
                        if b_has_ai && (-4095..=4095).contains(&ai_off) {
                            if ai_off == 0 {
                                if a == ai_src {
                                    scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                                } else {
                                    scratch_code[base + pc] = encode_insn(OP_MOV, a, ai_src, 0, 0);
                                    if au < OPT_TRACK_REGS && (ai_src as usize) < OPT_TRACK_REGS {
                                        set_bit(&mut copy_bits, au);
                                        copy_src[au] = ai_src;
                                    }
                                }
                                pc += 1;
                                continue;
                            } else {
                                scratch_code[base + pc] = encode_insn(OP_ADD_IMM, a, ai_src, 0, ai_off as i32);
                            }
                        }
                        if au < OPT_TRACK_REGS && (ai_src as usize) < OPT_TRACK_REGS && a != ai_src && fits_i32(ai_off)
                        {
                            set_bit(&mut mem.add_imm_bits, au);
                            mem.add_imm_src[au] = ai_src;
                            mem.add_imm_off[au] = ai_off as i32;
                            mem.add_imm_src_mod[au] = ai_mod;
                        }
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

                if matches!(op, OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT) {
                    let bu = b as usize;
                    let au = a as usize;
                    let b_const = bu < OPT_TRACK_REGS && is_bit(&const_bits, bu);
                    let bv = if b_const { const_val[bu] } else { 0 };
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
                        let bu64 = bv as u64;
                        let rv = match op {
                            OP_CLZ => {
                                if c != 0 {
                                    (bu64 as u32).leading_zeros() as i64
                                } else {
                                    bu64.leading_zeros() as i64
                                }
                            }
                            OP_CTZ => {
                                if c != 0 {
                                    (bu64 as u32).trailing_zeros() as i64
                                } else {
                                    bu64.trailing_zeros() as i64
                                }
                            }
                            OP_BSWAP => {
                                if c != 0 {
                                    (bu64 as u32).swap_bytes() as u64 as i64
                                } else {
                                    bu64.swap_bytes() as i64
                                }
                            }
                            _ => {
                                if c != 0 {
                                    (bu64 as u32).count_ones() as i64
                                } else {
                                    bu64.count_ones() as i64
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
                    if au < OPT_TRACK_REGS {
                        if op == OP_BSWAP {
                            if c != 0 {
                                zero_hi[au] = 32;
                            }
                        } else {
                            zero_hi[au] = 7; // 0..=64 fits in 7 bits
                        }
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
                            } else if prev_mul_pc != u32::MAX
                                && ((b == prev_mul_dst && c != prev_mul_dst)
                                    || (c == prev_mul_dst && b != prev_mul_dst))
                                && (a == prev_mul_dst
                                    || is_dead_from(scratch_code, base, n, &leader_bits, pc + 1, prev_mul_dst))
                            {
                                let acc = if b == prev_mul_dst { c } else { b };
                                scratch_code[base + prev_mul_pc as usize] = encode_insn(OP_NOP, 0, 0, 0, 0);
                                scratch_code[base + pc] = encode_insn(OP_MADD, a, prev_mul_b, prev_mul_c, acc as i32);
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
                            } else if prev_mul_pc != u32::MAX
                                && c == prev_mul_dst
                                && b != prev_mul_dst
                                && (a == prev_mul_dst
                                    || is_dead_from(scratch_code, base, n, &leader_bits, pc + 1, prev_mul_dst))
                            {
                                scratch_code[base + prev_mul_pc as usize] = encode_insn(OP_NOP, 0, 0, 0, 0);
                                scratch_code[base + pc] = encode_insn(OP_MSUB, a, prev_mul_b, prev_mul_c, b as i32);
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
                            } else {
                                last_mul_pc = pc as u32;
                                last_mul_dst = a;
                                last_mul_b = b;
                                last_mul_c = c;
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
                    if let Some(prev_r) = mem.lookup_load(b, 0xFF, imm, 0) {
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
                        mem.record_load(b, 0xFF, imm, a, 0);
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
                    mem.record_load(a, 0xFF, imm, b, 0);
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
                        if let Some(prev_r) = mem.lookup_load(b, 0xFF, imm, 1) {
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
                        mem.record_load(b, 0xFF, imm, a, 1);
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
                        mem.record_load(a, 0xFF, imm, b, 1);
                    }
                    pc += 1;
                    continue;
                }

                if op == OP_STORE_IDX64 || op == OP_STORE_IDX8 {
                    mem.clear_loads();
                    pc += 1;
                    continue;
                }

                if op == OP_LOAD_IDX64 || op == OP_LOAD_IDX8 {
                    let kind = if op == OP_LOAD_IDX64 { 2u8 } else { 3u8 };
                    let (sym_i, sym_off) = mem.resolve_sym_idx(&last_mod_pc, c);
                    if let Some(prev_r) = mem.lookup_load(b, sym_i, sym_off, kind) {
                        if prev_r == a {
                            scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        } else {
                            let pu = prev_r as usize;
                            let p_const = pu < OPT_TRACK_REGS && is_bit(&const_bits, pu);
                            let pv =
                                if p_const { if kind == 3 { const_val[pu] & 0xFF } else { const_val[pu] } } else { 0 };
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
                                } else {
                                    if pu < OPT_TRACK_REGS {
                                        set_bit(&mut copy_bits, au);
                                        copy_src[au] = prev_r;
                                    }
                                    zero_hi[au] = if kind == 3 { 8 } else { p_zh };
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
                    if kind == 3 && (a as usize) < OPT_TRACK_REGS {
                        zero_hi[a as usize] = 8;
                    }
                    if a != b && a != sym_i {
                        mem.record_load(b, sym_i, sym_off, a, kind);
                    }
                    pc += 1;
                    continue;
                }

                if op == OP_CMP_JZ {
                    // Branchless if-conversion: `CMP_JZ !(a != #0 | a == #0) -> tgt` wrapping a single
                    // `ADD_IMM rd, rd, ±1` (ignoring intervening OP_NOPs) becomes `BOOL_NORM/NOT; ADD/SUB`!
                    if imm >= 2
                        && (pc as i32) + imm <= n as i32
                        && (c & CMP_FLAG_FLOAT) == 0
                        && (c & CMP_FLAG_IMM8) != 0
                        && (c & CMP_FLAG_IMM_SH12) == 0
                        && b == 0
                        && ((c & 7) == CMP_COND_NE || (c & 7) == CMP_COND_EQ)
                    {
                        let tgt = ((pc as i32) + imm) as usize;
                        let mut body_pc = pc + 1;
                        while body_pc < tgt
                            && (scratch_code[base + body_pc] & 0xFF) as u8 == OP_NOP
                            && !is_bit(&target_bits, body_pc)
                        {
                            body_pc += 1;
                        }
                        let mut tail_all_nop = body_pc < tgt && !is_bit(&target_bits, body_pc);
                        if tail_all_nop {
                            for q in (body_pc + 1)..tgt {
                                if (scratch_code[base + q] & 0xFF) as u8 != OP_NOP || is_bit(&target_bits, q) {
                                    tail_all_nop = false;
                                    break;
                                }
                            }
                        }
                        if tail_all_nop {
                            let (nop, na, nb, _, nimm) = decode_insn(scratch_code[base + body_pc]);
                            if nop == OP_ADD_IMM
                                && na == nb
                                && na != a
                                && (nimm == 1 || nimm == -1)
                                && (use_cnt[a as usize] == 1
                                    || is_dead_from(scratch_code, base, n, &leader_bits, tgt, a))
                            {
                                let inc_nz = ((c & 7) == CMP_COND_NE) != ((c & CMP_FLAG_JNZ) != 0);
                                let a_is_bool = (a as usize) < OPT_TRACK_REGS && zero_hi[a as usize] == 1;
                                if inc_nz {
                                    scratch_code[base + pc] = if a_is_bool {
                                        encode_insn(OP_NOP, 0, 0, 0, 0)
                                    } else {
                                        encode_insn(OP_BOOL_NORM, a, a, 0, 0)
                                    };
                                } else {
                                    scratch_code[base + pc] = encode_insn(OP_NOT, a, a, 0, 0);
                                }
                                scratch_code[base + body_pc] =
                                    encode_insn(if nimm == 1 { OP_ADD } else { OP_SUB }, na, na, a, 0);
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
                                    na,
                                    (body_pc + 1) as u16,
                                );
                                pc = tgt;
                                continue;
                            }
                        }
                    }
                    if (c & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ)) == 0 && (c & CMP_FLAG_UNSIGNED) != 0 {
                        let cc_k = c & 7;
                        if cc_k == CMP_COND_LT && (c & CMP_FLAG_IMM8) == 0 {
                            mem.record_chk(a, 0, b, 0, 0);
                        }
                        if (a as usize) < OPT_TRACK_REGS && (cc_k == CMP_COND_LT || cc_k == CMP_COND_LE) {
                            let kval = if (c & CMP_FLAG_IMM8) != 0 {
                                Some(if (c & CMP_FLAG_IMM_SH12) != 0 { (b as u64) << 12 } else { b as u64 })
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
                        if (nop == OP_JZ || nop == OP_JNZ)
                            && na == a
                            && match_select_diamond(scratch_code, base, n, &target_bits, next_pc).is_none()
                        {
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
                                let (f_a, f_b, f_c) =
                                    if let Some((ib, fc)) = if cc { try_cmp_jz_imm(cond, cv) } else { None } {
                                        (b, ib, fc)
                                    } else if let Some((ib, fc)) =
                                        if bc { try_cmp_jz_imm(swap_cmp_cond(cond), bv) } else { None }
                                    {
                                        (c, ib, fc)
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
                                        mem.record_chk(f_a, 0, f_b, 0, 0);
                                    }
                                    if (f_a as usize) < OPT_TRACK_REGS && (cc_k == CMP_COND_LT || cc_k == CMP_COND_LE) {
                                        let kval = if (f_c & CMP_FLAG_IMM8) != 0 {
                                            Some(if (f_c & CMP_FLAG_IMM_SH12) != 0 {
                                                (f_b as u64) << 12
                                            } else {
                                                f_b as u64
                                            })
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
                        } else if nop == OP_SELECT && !(bc && cc) {
                            let (_, sa, sb, sc, simm) = decode_insn(scratch_code[base + next_pc]);
                            let scond = (simm as u32 & 0xFF) as u8;
                            if scond == a && sb != a && sc != a {
                                let dead_after = use_cnt[a as usize] == 1
                                    || (next_pc + 1 < n
                                        && is_dead_from(scratch_code, base, n, &leader_bits, next_pc + 1, a));
                                if dead_after {
                                    let cond = cmp_op_to_cond(op);
                                    let (f_lhs, f_rhs, f_fl) =
                                        if let Some((ib, fc)) = if cc { try_cmp_jz_imm(cond, cv) } else { None } {
                                            (b, ib, fc)
                                        } else if let Some((ib, fc)) =
                                            if bc { try_cmp_jz_imm(swap_cmp_cond(cond), bv) } else { None }
                                        {
                                            (c, ib, fc)
                                        } else {
                                            (b, c, cond)
                                        };
                                    let packed = (f_lhs as i32) | ((f_rhs as i32) << 8) | ((f_fl as i32) << 16);
                                    scratch_code[base + next_pc] = encode_insn(OP_CMP_SELECT, sa, sb, sc, packed);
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
                                    pc = next_pc;
                                    continue;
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
                        if (nop == OP_JZ || nop == OP_JNZ)
                            && na == a
                            && match_select_diamond(scratch_code, base, n, &target_bits, next_pc).is_none()
                        {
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
                        } else if nop == OP_SELECT {
                            let (_, sa, sb, sc, simm) = decode_insn(scratch_code[base + next_pc]);
                            let scond = (simm as u32 & 0xFF) as u8;
                            if scond == a && sb != a && sc != a {
                                let dead_after = use_cnt[a as usize] == 1
                                    || (next_pc + 1 < n
                                        && is_dead_from(scratch_code, base, n, &leader_bits, next_pc + 1, a));
                                if dead_after {
                                    let ffl = fcmp_op_to_cond(op) | CMP_FLAG_FLOAT;
                                    let packed = (b as i32) | ((c as i32) << 8) | ((ffl as i32) << 16);
                                    scratch_code[base + next_pc] = encode_insn(OP_CMP_SELECT, sa, sb, sc, packed);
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
                                    pc = next_pc;
                                    continue;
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
                    if (a as usize) < OPT_TRACK_REGS {
                        zero_hi[a as usize] = 1;
                    }
                    pc += 1;
                    continue;
                }

                if op == OP_JZ || op == OP_JNZ {
                    if let Some(sm) = match_select_diamond(scratch_code, base, n, &target_bits, pc) {
                        let tv = resolve_copy(&copy_bits, &copy_src, sm.true_v);
                        let fv = resolve_copy(&copy_bits, &copy_src, sm.false_v);
                        let cond_const = (a as usize) < OPT_TRACK_REGS && is_bit(&const_bits, a as usize);
                        if sm.jmp_pc == usize::MAX - 1 {
                            // Tail-return select: `OP_SELECT dst, tv, fv, a; OP_RET dst`
                            let (sel_w, ret_r) = if tv == fv {
                                (encode_insn(OP_NOP, 0, 0, 0, 0), tv)
                            } else if cond_const {
                                let chosen = if const_val[a as usize] != 0 { tv } else { fv };
                                (encode_insn(OP_NOP, 0, 0, 0, 0), chosen)
                            } else {
                                (encode_insn(OP_SELECT, tv, tv, fv, a as i32), tv)
                            };
                            scratch_code[base + pc] = sel_w;
                            scratch_code[base + sm.t_pc] = encode_insn(OP_RET, ret_r, 0, 0, 0);
                            let clear_end = if sm.fv_pc != usize::MAX { sm.fv_pc + 1 } else { sm.m_pc };
                            for q in (sm.t_pc + 1)..clear_end {
                                scratch_code[base + q] = encode_insn(OP_NOP, 0, 0, 0, 0);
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
                                ret_r,
                                mod_stamp,
                            );
                            pc = sm.m_pc;
                            continue;
                        }
                        let sel_w = if tv == fv {
                            if sm.dst == tv {
                                encode_insn(OP_NOP, 0, 0, 0, 0)
                            } else {
                                encode_insn(OP_MOV, sm.dst, tv, 0, 0)
                            }
                        } else if cond_const {
                            let chosen = if const_val[a as usize] != 0 { tv } else { fv };
                            if sm.dst == chosen {
                                encode_insn(OP_NOP, 0, 0, 0, 0)
                            } else {
                                encode_insn(OP_MOV, sm.dst, chosen, 0, 0)
                            }
                        } else {
                            encode_insn(OP_SELECT, sm.dst, tv, fv, a as i32)
                        };
                        scratch_code[base + pc] = sel_w;
                        scratch_code[base + sm.t_pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        if sm.jmp_pc != usize::MAX {
                            scratch_code[base + sm.jmp_pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                            scratch_code[base + sm.fv_pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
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
                            sm.dst,
                            mod_stamp,
                        );
                        pc = sm.m_pc;
                        continue;
                    }
                    pc += 1;
                    continue;
                }

                if op == OP_SELECT {
                    let d = (imm as u32 & 0xFF) as u8;
                    let dc = (d as usize) < OPT_TRACK_REGS && is_bit(&const_bits, d as usize);
                    let chosen = if b == c {
                        Some(b)
                    } else if dc {
                        Some(if const_val[d as usize] != 0 { b } else { c })
                    } else {
                        None
                    };
                    if let Some(ch) = chosen {
                        if ch == a {
                            scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                            pc += 1;
                            continue;
                        }
                        scratch_code[base + pc] = encode_insn(OP_MOV, a, ch, 0, 0);
                        let cu = ch as usize;
                        let ch_const = cu < OPT_TRACK_REGS && is_bit(&const_bits, cu);
                        let ch_cv = if ch_const { const_val[cu] } else { 0 };
                        let ch_zh = if cu < OPT_TRACK_REGS { zero_hi[cu] } else { 0 };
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
                            if ch_const {
                                set_bit(&mut const_bits, au);
                                const_val[au] = ch_cv;
                                zero_hi[au] = val_bit_width(ch_cv);
                            } else {
                                if cu < OPT_TRACK_REGS {
                                    set_bit(&mut copy_bits, au);
                                    copy_src[au] = ch;
                                }
                                zero_hi[au] = ch_zh;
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
                    pc += 1;
                    continue;
                }

                if op == OP_CMP_SELECT {
                    let u = imm as u32;
                    let lhs = (u & 0xFF) as u8;
                    let rhs = ((u >> 8) & 0xFF) as u8;
                    let fl = ((u >> 16) & 0xFF) as u8;
                    let mut chosen: Option<u8> = None;
                    if b == c {
                        chosen = Some(b);
                    } else if (fl & CMP_FLAG_FLOAT) == 0 {
                        let lc = (lhs as usize) < OPT_TRACK_REGS && is_bit(&const_bits, lhs as usize);
                        let rc = (fl & CMP_FLAG_IMM8) != 0
                            || ((rhs as usize) < OPT_TRACK_REGS && is_bit(&const_bits, rhs as usize));
                        if lc && rc {
                            let lv = const_val[lhs as usize];
                            let rv = if (fl & CMP_FLAG_IMM8) != 0 {
                                if (fl & CMP_FLAG_IMM_SH12) != 0 { (rhs as i64) << 12 } else { rhs as i64 }
                            } else {
                                const_val[rhs as usize]
                            };
                            let cc_k = fl & 7;
                            let cond_t = if (fl & CMP_FLAG_UNSIGNED) != 0 {
                                let lu = lv as u64;
                                let ru = rv as u64;
                                match cc_k {
                                    CMP_COND_EQ => lu == ru,
                                    CMP_COND_NE => lu != ru,
                                    CMP_COND_LT => lu < ru,
                                    CMP_COND_GE => lu >= ru,
                                    CMP_COND_LE => lu <= ru,
                                    _ => lu > ru,
                                }
                            } else {
                                match cc_k {
                                    CMP_COND_EQ => lv == rv,
                                    CMP_COND_NE => lv != rv,
                                    CMP_COND_LT => lv < rv,
                                    CMP_COND_GE => lv >= rv,
                                    CMP_COND_LE => lv <= rv,
                                    _ => lv > rv,
                                }
                            };
                            chosen = Some(if cond_t { b } else { c });
                        }
                    }
                    if let Some(ch) = chosen {
                        if ch == a {
                            scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                            pc += 1;
                            continue;
                        }
                        scratch_code[base + pc] = encode_insn(OP_MOV, a, ch, 0, 0);
                        let cu = ch as usize;
                        let ch_const = cu < OPT_TRACK_REGS && is_bit(&const_bits, cu);
                        let ch_cv = if ch_const { const_val[cu] } else { 0 };
                        let ch_zh = if cu < OPT_TRACK_REGS { zero_hi[cu] } else { 0 };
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
                            if ch_const {
                                set_bit(&mut const_bits, au);
                                const_val[au] = ch_cv;
                                zero_hi[au] = val_bit_width(ch_cv);
                            } else {
                                if cu < OPT_TRACK_REGS {
                                    set_bit(&mut copy_bits, au);
                                    copy_src[au] = ch;
                                }
                                zero_hi[au] = ch_zh;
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
                    let (sym_a, sym_off) = mem.resolve_sym_idx(&last_mod_pc, a);
                    if ac && lc && av >= 0 && lv > av {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                    } else if lc
                        && lv > 0
                        && (a as usize) < OPT_TRACK_REGS
                        && is_bit(&ub_bits, a as usize)
                        && ub_excl[a as usize] <= (lv as u64)
                    {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                    } else if mem.has_chk(a, 0, b, eff_imm, u8::from(eff_const))
                        || (sym_a != a && mem.has_chk(sym_a, sym_off, b, eff_imm, u8::from(eff_const)))
                    {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                    } else {
                        if c == 0 && lc && lv >= 0 && lv <= i32::MAX as i64 {
                            scratch_code[base + pc] = encode_insn(OP_BOUNDS_CHK, a, 0, 1, lv as i32);
                        }
                        if !eff_const || eff_imm >= 0 {
                            mem.record_chk(a, 0, b, eff_imm, u8::from(eff_const));
                            if sym_a != a {
                                mem.record_chk(sym_a, sym_off, b, eff_imm, u8::from(eff_const));
                            }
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

        // 3a. Loop-invariant OP_ALLOCA hoisting when immediately overwritten by a full `[val; N]` STORE_IDX64 loop.
        if has_alloca && live >= 6 && live <= OPT_MAX_FN_INSNS {
            let mut hoisted = 0usize;
            for apc in 1..live {
                if hoisted >= 4 {
                    break;
                }
                let (aop, aa, _, _, asz) = decode_insn(scratch_code[base + apc]);
                if aop != OP_ALLOCA || asz <= 0 || (aa as u32) < fn_meta.param_count {
                    continue;
                }
                let mut in_loop = false;
                for j in (apc + 1)..live {
                    let (jop, _, _, _, jimm) = decode_insn(scratch_code[base + j]);
                    if matches!(jop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) {
                        let t = (j as i32) + jimm;
                        if t >= 0 && (t as usize) <= apc {
                            in_loop = true;
                            break;
                        }
                    }
                }
                if !in_loop {
                    continue;
                }
                let mut reg_ok = true;
                for pc in 0..live {
                    if pc == apc {
                        continue;
                    }
                    let w = scratch_code[base + pc];
                    let wop = (w & 0xFF) as u8;
                    if insn_def(w) == Some(aa) || (wop == OP_LOAD_HI32 && ((w >> 8) & 0xFF) as u8 == aa) {
                        reg_ok = false;
                        break;
                    }
                    if pc < apc && insn_reads(w, aa) {
                        reg_ok = false;
                        break;
                    }
                }
                if !reg_ok {
                    continue;
                }
                let mut c_reg = [0u8; 16];
                let mut c_val = [0i64; 16];
                let mut c_valid = 0u32;
                let mut c_cnt = 0usize;
                let mut full_overwrite = false;
                let scan_end = live.min(apc + 12);
                for q in (apc + 1)..scan_end {
                    let qw = scratch_code[base + q];
                    let (qop, qa, qb, qc, qimm) = decode_insn(qw);
                    if qop == OP_CMP_JZ {
                        if q + 3 < live
                            && (qc & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ)) == 0
                            && qimm == 4
                            && ((qc & 7) == CMP_COND_LT || (qc & 7) == CMP_COND_LE)
                        {
                            let (sop, sa, sb, _, _) = decode_insn(scratch_code[base + q + 1]);
                            let (iop, ia, ib, _, iimm) = decode_insn(scratch_code[base + q + 2]);
                            let (jop, _, _, _, jimm) = decode_insn(scratch_code[base + q + 3]);
                            if (sop == OP_STORE_IDX64 || sop == OP_STORE_IDX8)
                                && sa == aa
                                && sb == qa
                                && iop == OP_ADD_IMM
                                && ia == qa
                                && ib == qa
                                && iimm == 1
                                && jop == OP_JMP
                                && jimm == -3
                            {
                                let elem_bytes = if sop == OP_STORE_IDX64 { 8i64 } else { 1i64 };
                                let mut idx_is_zero = false;
                                for ci in 0..c_cnt {
                                    if (c_valid & (1u32 << ci)) != 0 && c_reg[ci] == qa && c_val[ci] == 0 {
                                        idx_is_zero = true;
                                        break;
                                    }
                                }
                                let mut bound_ok = false;
                                let mut k_val = 0i64;
                                if (qc & CMP_FLAG_IMM8) != 0 {
                                    k_val = if (qc & CMP_FLAG_IMM_SH12) != 0 { (qb as i64) << 12 } else { qb as i64 };
                                    bound_ok = true;
                                } else {
                                    for ci in 0..c_cnt {
                                        if (c_valid & (1u32 << ci)) != 0 && c_reg[ci] == qb {
                                            k_val = c_val[ci];
                                            bound_ok = true;
                                            break;
                                        }
                                    }
                                }
                                if idx_is_zero && bound_ok {
                                    let excl = if (qc & 7) == CMP_COND_LT { k_val } else { k_val + 1 };
                                    if excl > 0 && excl * elem_bytes >= (asz as i64) {
                                        full_overwrite = true;
                                    }
                                }
                            }
                        }
                        break;
                    }
                    if is_pure_def(qop) && !insn_reads(qw, aa) {
                        for ci in 0..c_cnt {
                            if (c_valid & (1u32 << ci)) != 0 && c_reg[ci] == qa {
                                c_valid &= !(1u32 << ci);
                            }
                        }
                        let next_hi32 = q + 1 < live
                            && ((scratch_code[base + q + 1] & 0xFF) as u8) == OP_LOAD_HI32
                            && (((scratch_code[base + q + 1] >> 8) & 0xFF) as u8) == qa;
                        if qop == OP_LOAD_IMM && !next_hi32 && c_cnt < 16 {
                            c_reg[c_cnt] = qa;
                            c_val[c_cnt] = qimm as i64;
                            c_valid |= 1u32 << c_cnt;
                            c_cnt += 1;
                        }
                    } else {
                        break;
                    }
                }
                if full_overwrite {
                    let mut carry = scratch_code[base + apc];
                    for i in 0..=apc {
                        let tmp = scratch_code[base + i];
                        scratch_code[base + i] = carry;
                        carry = tmp;
                    }
                    for new_pc in 1..live {
                        let w = scratch_code[base + new_pc];
                        let (op, a, b, c, imm) = decode_insn(w);
                        if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) {
                            let old_pc = if new_pc <= apc { new_pc - 1 } else { new_pc };
                            let old_t = (old_pc as i32) + imm;
                            let new_t = if old_t < (apc as i32) {
                                old_t + 1
                            } else if old_t == (apc as i32) {
                                (apc as i32) + 1
                            } else {
                                old_t
                            };
                            scratch_code[base + new_pc] = encode_insn(op, a, b, c, new_t - (new_pc as i32));
                        }
                    }
                    hoisted += 1;
                }
            }
        }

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

        // 3d. Single-arg OP_CALL dst/arg coalescing (`CALL a = f(b)` -> `CALL b = f(b)` when `b > a`
        // and `a`'s entire live range is a straight-line post-call segment) so `A64_FN_SCRATCH_X0`
        // keeps both arg0 and return value directly in `x0` with ZERO MOVs around `BL`!
        if live >= 2 && live <= OPT_MAX_FN_INSNS {
            let mut tgt_bits = [0u32; 64];
            for pc in 0..live {
                let (op, _, _, _, imm) = decode_insn(scratch_code[base + pc]);
                if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) {
                    let t = (pc as i32) + imm;
                    if t >= 0 && (t as usize) < live {
                        set_bit(&mut tgt_bits, t as usize);
                    }
                }
            }
            for pc in 0..live {
                let (op, a, b, c, imm) = decode_insn(scratch_code[base + pc]);
                if op != OP_CALL
                    || c != 1
                    || a == b
                    || b <= a
                    || (a as u32) < fn_meta.param_count
                    || (b as u32) < fn_meta.param_count
                {
                    continue;
                }
                // Find straight-line post-call segment where `a` is read.
                let seg_lim = live.min(pc + 9);
                let mut last_use_a = 0usize;
                for q in (pc + 1)..seg_lim {
                    if is_bit(&tgt_bits, q) {
                        break;
                    }
                    let qw = scratch_code[base + q];
                    let (qop, qa, _, _, _) = decode_insn(qw);
                    if matches!(
                        qop,
                        OP_CALL | OP_EXTERN_CALL | OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_RET_VOID | OP_TRAP
                    ) {
                        break;
                    }
                    if insn_reads(qw, a) {
                        last_use_a = q;
                    }
                    if insn_def(qw) == Some(b) || (qop == OP_LOAD_HI32 && qa == b) {
                        break;
                    }
                    if qop == OP_RET {
                        break;
                    }
                }
                if last_use_a == 0 {
                    continue;
                }
                // Verify `a` is only defined at `pc` and only read in `(pc + 1)..=last_use_a`,
                // and `b` is never read anywhere except `pc` and never defined in `(pc + 1)..=last_use_a`.
                let mut ok = true;
                for q in 0..live {
                    if q == pc {
                        continue;
                    }
                    let qw = scratch_code[base + q];
                    let (qop, qa, _, _, _) = decode_insn(qw);
                    if insn_def(qw) == Some(a) || (qop == OP_LOAD_HI32 && qa == a) {
                        ok = false;
                        break;
                    }
                    if insn_reads(qw, b) {
                        ok = false;
                        break;
                    }
                    if (q <= pc || q > last_use_a) && insn_reads(qw, a) {
                        ok = false;
                        break;
                    }
                    if q > pc && q <= last_use_a && (insn_def(qw) == Some(b) || (qop == OP_LOAD_HI32 && qa == b)) {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    scratch_code[base + pc] = encode_insn(OP_CALL, b, b, 1, imm);
                    for q in (pc + 1)..=last_use_a {
                        let qw = scratch_code[base + q];
                        let (qop, mut qa, mut qb, mut qc, mut qimm) = decode_insn(qw);
                        match qop {
                            OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_RET => {
                                if qa == a {
                                    qa = b;
                                }
                            }
                            OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_LOAD8
                            | OP_ADD_IMM | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND
                            | OP_FTRUNC | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64
                            | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM | OP_CLZ | OP_CTZ
                            | OP_BSWAP | OP_POPCNT => {
                                if qb == a {
                                    qb = b;
                                }
                            }
                            OP_STORE64 | OP_STORE8 => {
                                if qa == a {
                                    qa = b;
                                }
                                if qb == a {
                                    qb = b;
                                }
                            }
                            OP_BOUNDS_CHK => {
                                if qa == a {
                                    qa = b;
                                }
                                if qc == 0 && qb == a {
                                    qb = b;
                                }
                            }
                            OP_STORE_IDX64 => {
                                if qa == a {
                                    qa = b;
                                }
                                if qb == a {
                                    qb = b;
                                }
                                if qc == a {
                                    qc = b;
                                }
                            }
                            OP_STORE_IDX8 => {
                                if qa == a {
                                    qa = b;
                                }
                                if qb == a {
                                    qb = b;
                                }
                                if qimm == 0 && qc == a {
                                    qc = b;
                                }
                            }
                            OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => {
                                if qb == a {
                                    qb = b;
                                }
                                if qc == a {
                                    qc = b;
                                }
                                if ((qimm as u32 & 0xFF) as u8) == a {
                                    qimm = b as i32;
                                }
                            }
                            OP_CMP_SELECT => {
                                let u = qimm as u32;
                                let mut ql = (u & 0xFF) as u8;
                                let mut qr = ((u >> 8) & 0xFF) as u8;
                                let qfl = ((u >> 16) & 0xFF) as u8;
                                if qb == a {
                                    qb = b;
                                }
                                if qc == a {
                                    qc = b;
                                }
                                if ql == a {
                                    ql = b;
                                }
                                if (qfl & CMP_FLAG_IMM8) == 0 && qr == a {
                                    qr = b;
                                }
                                qimm = (ql as i32) | ((qr as i32) << 8) | ((qfl as i32) << 16);
                            }
                            _ => {
                                if qb == a {
                                    qb = b;
                                }
                                if qc == a {
                                    qc = b;
                                }
                            }
                        }
                        scratch_code[base + q] = encode_insn(qop, qa, qb, qc, qimm);
                    }
                }
            }
        }

        // 3e. Zero-growth loop-backedge inversion (1:1 mirror of opt.metal):
        // Replace `jpc: OP_JMP -> hdr` with inverted `OP_CMP_JZ(ha, hb, hc ^ CMP_FLAG_JNZ) -> (hdr + 1)`
        // whenever `hdr` is `OP_CMP_JZ -> (jpc + 1)`, eliminating 1 unconditional branch per iteration.
        for jpc in 2..live {
            let (jop, _, _, _, jimm) = decode_insn(scratch_code[base + jpc]);
            if jop != OP_JMP || jpc + 1 >= live {
                continue;
            }
            let hdr_i = (jpc as i32) + jimm;
            if hdr_i < 0 {
                continue;
            }
            let hdr = hdr_i as usize;
            if hdr + 1 >= jpc {
                continue;
            }
            let (hop, ha, hb, hc, himm) = decode_insn(scratch_code[base + hdr]);
            if hop == OP_CMP_JZ && (hdr as i32) + himm == (jpc as i32) + 1 {
                let inv_hc = hc ^ CMP_FLAG_JNZ;
                let new_rel = ((hdr + 1) as i32) - (jpc as i32);
                scratch_code[base + jpc] = encode_insn(OP_CMP_JZ, ha, hb, inv_hc, new_rel);
            }
        }

        // 4. Pinned-aware frequency + cross-call liveness guided register compaction (1:1 mirror of opt.metal).
        let mut loop_lo = [0u16; 16];
        let mut loop_hi = [0u16; 16];
        let mut loop_cnt = 0usize;
        let mut has_user_call = false;
        let mut has_call = false;
        for pc in 0..live {
            let (op, _, _, _, imm) = decode_insn(scratch_code[base + pc]);
            if op == OP_CALL {
                has_user_call = true;
                has_call = true;
            } else if op == OP_EXTERN_CALL {
                has_call = true;
            }
            if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) {
                let t = (pc as i32) + imm;
                if t >= 0 && (t as usize) <= pc && loop_cnt < 16 {
                    loop_lo[loop_cnt] = t as u16;
                    loop_hi[loop_cnt] = pc as u16;
                    loop_cnt += 1;
                }
            }
        }

        let mut pinned_bits = [0u32; 8];
        let mut used_bits = [0u32; 8];
        let mut reg_weight = [0u16; 256];
        for r in 0..(fn_meta.param_count as usize).min(256) {
            set_bit(&mut pinned_bits, r);
            set_bit(&mut used_bits, r);
        }
        let add_w = |weights: &mut [u16; 256], r: usize, w_pc: u16| {
            let sum = (weights[r] as u32) + (w_pc as u32);
            weights[r] = if sum > 65000 { 65000 } else { sum as u16 };
        };
        for pc in 0..live {
            let mut depth = 0u32;
            for lk in 0..loop_cnt {
                if (loop_lo[lk] as usize) <= pc && pc <= (loop_hi[lk] as usize) {
                    depth += 1;
                }
            }
            let d = depth.min(3);
            let w_pc = (1u32 << (d * 3)) as u16;
            let (op, a, b, c, imm) = decode_insn(scratch_code[base + pc]);
            if op == OP_CALL || op == OP_EXTERN_CALL {
                if c >= 2 {
                    for k in 0..(c as usize) {
                        if (b as usize) + k < 256 {
                            set_bit(&mut pinned_bits, (b as usize) + k);
                            set_bit(&mut used_bits, (b as usize) + k);
                            add_w(&mut reg_weight, (b as usize) + k, w_pc);
                        }
                    }
                } else if c == 1 {
                    set_bit(&mut used_bits, b as usize);
                    add_w(&mut reg_weight, b as usize, w_pc);
                }
            }
            match op {
                OP_JMP | OP_RET_VOID | OP_TRAP => {}
                OP_LOAD_IMM | OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_RET | OP_ALLOCA | OP_RODATA_ADDR => {
                    set_bit(&mut used_bits, a as usize);
                    add_w(&mut reg_weight, a as usize, w_pc);
                }
                OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_STORE64 | OP_LOAD8
                | OP_STORE8 | OP_ADD_IMM | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND
                | OP_FTRUNC | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM
                | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT => {
                    set_bit(&mut used_bits, a as usize);
                    set_bit(&mut used_bits, b as usize);
                    add_w(&mut reg_weight, a as usize, w_pc);
                    add_w(&mut reg_weight, b as usize, w_pc);
                }
                OP_BOUNDS_CHK => {
                    set_bit(&mut used_bits, a as usize);
                    add_w(&mut reg_weight, a as usize, w_pc);
                    if c == 0 {
                        set_bit(&mut used_bits, b as usize);
                        add_w(&mut reg_weight, b as usize, w_pc);
                    }
                }
                OP_CMP_JZ => {
                    set_bit(&mut used_bits, a as usize);
                    add_w(&mut reg_weight, a as usize, w_pc);
                    if (c & CMP_FLAG_IMM8) == 0 {
                        set_bit(&mut used_bits, b as usize);
                        add_w(&mut reg_weight, b as usize, w_pc);
                    }
                }
                OP_STORE_IDX8 => {
                    set_bit(&mut used_bits, a as usize);
                    set_bit(&mut used_bits, b as usize);
                    add_w(&mut reg_weight, a as usize, w_pc);
                    add_w(&mut reg_weight, b as usize, w_pc);
                    if imm == 0 {
                        set_bit(&mut used_bits, c as usize);
                        add_w(&mut reg_weight, c as usize, w_pc);
                    }
                }
                OP_CALL | OP_EXTERN_CALL => {
                    set_bit(&mut used_bits, a as usize);
                    add_w(&mut reg_weight, a as usize, w_pc);
                }
                OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => {
                    let d = (imm as u32 & 0xFF) as usize;
                    set_bit(&mut used_bits, a as usize);
                    set_bit(&mut used_bits, b as usize);
                    set_bit(&mut used_bits, c as usize);
                    set_bit(&mut used_bits, d);
                    add_w(&mut reg_weight, a as usize, w_pc);
                    add_w(&mut reg_weight, b as usize, w_pc);
                    add_w(&mut reg_weight, c as usize, w_pc);
                    add_w(&mut reg_weight, d, w_pc);
                }
                OP_CMP_SELECT => {
                    let u = imm as u32;
                    let lhs = (u & 0xFF) as usize;
                    let rhs = ((u >> 8) & 0xFF) as usize;
                    let fl = ((u >> 16) & 0xFF) as u8;
                    set_bit(&mut used_bits, a as usize);
                    set_bit(&mut used_bits, b as usize);
                    set_bit(&mut used_bits, c as usize);
                    set_bit(&mut used_bits, lhs);
                    add_w(&mut reg_weight, a as usize, w_pc);
                    add_w(&mut reg_weight, b as usize, w_pc);
                    add_w(&mut reg_weight, c as usize, w_pc);
                    add_w(&mut reg_weight, lhs, w_pc);
                    if (fl & CMP_FLAG_IMM8) == 0 {
                        set_bit(&mut used_bits, rhs);
                        add_w(&mut reg_weight, rhs, w_pc);
                    }
                }
                _ => {
                    set_bit(&mut used_bits, a as usize);
                    set_bit(&mut used_bits, b as usize);
                    set_bit(&mut used_bits, c as usize);
                    add_w(&mut reg_weight, a as usize, w_pc);
                    add_w(&mut reg_weight, b as usize, w_pc);
                    add_w(&mut reg_weight, c as usize, w_pc);
                }
            }
        }

        // Exact cross-call liveness for small non-leaf functions (`live <= 64, max_reg_plus1 <= 32`)
        // so callee-saved hardware regs `x20..x27` pack densely at the bottom and caller-saved regs
        // land in zero-prologue `SCRATCH4` (`x12..x15`) while preserving VM `OP_CALL` `fp + b` safety!
        let mut cross_mask = 0u32;
        let mut live_in = [0u32; 64];
        let mut liveness_ok = false;
        if has_call && live <= 64 && max_reg_plus1 <= 32 {
            let mut converged = false;
            for _iter in 0..16 {
                let mut changed = false;
                for k in 0..live {
                    let i = (live - 1) - k;
                    let w = scratch_code[base + i];
                    let (op, a, b, c, imm) = decode_insn(w);
                    let mut out = 0u32;
                    if op == OP_JMP {
                        let t = (i as i32) + imm;
                        if t >= 0 && (t as usize) < live {
                            out |= live_in[t as usize];
                        }
                    } else if matches!(op, OP_JZ | OP_JNZ | OP_CMP_JZ) {
                        if i + 1 < live {
                            out |= live_in[i + 1];
                        }
                        let t = (i as i32) + imm;
                        if t >= 0 && (t as usize) < live {
                            out |= live_in[t as usize];
                        }
                    } else if !matches!(op, OP_RET | OP_RET_VOID | OP_TRAP) && i + 1 < live {
                        out |= live_in[i + 1];
                    }
                    let mut in_s = out;
                    if let Some(d) = insn_def(w) {
                        if d < 32 {
                            in_s &= !(1u32 << d);
                        }
                    }
                    match op {
                        OP_NOP | OP_LOAD_IMM | OP_JMP | OP_RET_VOID | OP_ALLOCA | OP_RODATA_ADDR | OP_TRAP => {}
                        OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_RET => {
                            if a < 32 {
                                in_s |= 1u32 << a;
                            }
                        }
                        OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_LOAD8 | OP_ADD_IMM
                        | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC
                        | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM
                        | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT => {
                            if b < 32 {
                                in_s |= 1u32 << b;
                            }
                        }
                        OP_STORE64 | OP_STORE8 => {
                            if a < 32 {
                                in_s |= 1u32 << a;
                            }
                            if b < 32 {
                                in_s |= 1u32 << b;
                            }
                        }
                        OP_BOUNDS_CHK => {
                            if a < 32 {
                                in_s |= 1u32 << a;
                            }
                            if c == 0 && b < 32 {
                                in_s |= 1u32 << b;
                            }
                        }
                        OP_CMP_JZ => {
                            if a < 32 {
                                in_s |= 1u32 << a;
                            }
                            if (c & CMP_FLAG_IMM8) == 0 && b < 32 {
                                in_s |= 1u32 << b;
                            }
                        }
                        OP_STORE_IDX64 => {
                            if a < 32 {
                                in_s |= 1u32 << a;
                            }
                            if b < 32 {
                                in_s |= 1u32 << b;
                            }
                            if c < 32 {
                                in_s |= 1u32 << c;
                            }
                        }
                        OP_STORE_IDX8 => {
                            if a < 32 {
                                in_s |= 1u32 << a;
                            }
                            if b < 32 {
                                in_s |= 1u32 << b;
                            }
                            if imm == 0 && c < 32 {
                                in_s |= 1u32 << c;
                            }
                        }
                        OP_CALL | OP_EXTERN_CALL => {
                            for ak in 0..(c as usize) {
                                let r = (b as usize) + ak;
                                if r < 32 {
                                    in_s |= 1u32 << r;
                                }
                            }
                        }
                        OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => {
                            let d = (imm as u32 & 0xFF) as u8;
                            if b < 32 {
                                in_s |= 1u32 << b;
                            }
                            if c < 32 {
                                in_s |= 1u32 << c;
                            }
                            if d < 32 {
                                in_s |= 1u32 << d;
                            }
                        }
                        OP_CMP_SELECT => {
                            let u = imm as u32;
                            let lhs = (u & 0xFF) as u8;
                            let rhs = ((u >> 8) & 0xFF) as u8;
                            let fl = ((u >> 16) & 0xFF) as u8;
                            if b < 32 {
                                in_s |= 1u32 << b;
                            }
                            if c < 32 {
                                in_s |= 1u32 << c;
                            }
                            if lhs < 32 {
                                in_s |= 1u32 << lhs;
                            }
                            if (fl & CMP_FLAG_IMM8) == 0 && rhs < 32 {
                                in_s |= 1u32 << rhs;
                            }
                        }
                        _ => {
                            if b < 32 {
                                in_s |= 1u32 << b;
                            }
                            if c < 32 {
                                in_s |= 1u32 << c;
                            }
                        }
                    }
                    if in_s != live_in[i] {
                        live_in[i] = in_s;
                        changed = true;
                    }
                }
                if !changed {
                    converged = true;
                    break;
                }
            }
            if converged {
                liveness_ok = true;
                for i in 0..live {
                    let (op, a, _, _, _) = decode_insn(scratch_code[base + i]);
                    if op == OP_CALL || op == OP_EXTERN_CALL {
                        let out = if i + 1 < live { live_in[i + 1] } else { 0 };
                        let after = if a < 32 { out & !(1u32 << a) } else { out };
                        cross_mask |= after;
                    }
                }
            }
        }

        let mut remap = [0u8; 256];
        let mut compact_max_plus1 = fn_meta.param_count.max(1);
        let mut any_remapped = false;
        let mut use_freq_order = !has_user_call || liveness_ok;

        if use_freq_order {
            let mut done_bits = pinned_bits;
            let mut taken_slots = pinned_bits;
            let mut unpinned_cnt = 0usize;
            for r in 0..256usize {
                remap[r] = r as u8;
                if is_bit(&used_bits, r) {
                    if is_bit(&pinned_bits, r) {
                        compact_max_plus1 = compact_max_plus1.max((r + 1) as u32);
                    } else {
                        unpinned_cnt += 1;
                    }
                }
            }
            let mut next_free = 0usize;
            for _step in 0..unpinned_cnt {
                let mut best_r = 256usize;
                let mut best_cross = false;
                let mut best_w = 0u16;
                for r in 0..256usize {
                    if !is_bit(&used_bits, r) || is_bit(&done_bits, r) {
                        continue;
                    }
                    let rc = r < 32 && ((cross_mask >> r) & 1) != 0;
                    let rw = reg_weight[r];
                    if best_r == 256 || (rc && !best_cross) || (rc == best_cross && rw > best_w) {
                        best_r = r;
                        best_cross = rc;
                        best_w = rw;
                    }
                }
                if best_r >= 256 {
                    break;
                }
                while next_free < 256 && is_bit(&taken_slots, next_free) {
                    next_free += 1;
                }
                if next_free >= 256 {
                    break;
                }
                let nr = next_free;
                set_bit(&mut done_bits, best_r);
                set_bit(&mut taken_slots, nr);
                next_free += 1;
                remap[best_r] = nr as u8;
                if nr != best_r {
                    any_remapped = true;
                }
                compact_max_plus1 = compact_max_plus1.max((nr + 1) as u32);
            }
            if has_user_call {
                // Verify VM sliding-window invariant: every register live across an `OP_CALL(base=b)`
                // must remain strictly `< new_b` so the callee frame `fp + new_b` never clobbers it!
                for i in 0..live {
                    let (op, a, b, c, _) = decode_insn(scratch_code[base + i]);
                    if op == OP_CALL {
                        let out = if i + 1 < live { live_in[i + 1] } else { 0 };
                        let after = if a < 32 { out & !(1u32 << a) } else { out };
                        let new_b = if c == 1 { remap[b as usize] } else { b };
                        for r in 0..32usize {
                            if ((after >> r) & 1) != 0 && remap[r] >= new_b {
                                use_freq_order = false;
                                break;
                            }
                        }
                        if !use_freq_order {
                            break;
                        }
                    }
                }
            }
        }

        if !use_freq_order {
            // Safe monotone downward-only compaction with all `OP_CALL` bases pinned so `remap[r] <= r < b`.
            let mut mono_pinned = pinned_bits;
            for pc in 0..live {
                let (op, _, b, c, _) = decode_insn(scratch_code[base + pc]);
                if op == OP_CALL && c == 1 {
                    set_bit(&mut mono_pinned, b as usize);
                }
            }
            let mut next_free = 0usize;
            compact_max_plus1 = fn_meta.param_count.max(1);
            any_remapped = false;
            for r in 0..256usize {
                if !is_bit(&used_bits, r) {
                    remap[r] = r as u8;
                } else if is_bit(&mono_pinned, r) {
                    remap[r] = r as u8;
                    compact_max_plus1 = compact_max_plus1.max((r + 1) as u32);
                } else {
                    while next_free < 256 && is_bit(&mono_pinned, next_free) {
                        next_free += 1;
                    }
                    let nr = if next_free < r { next_free } else { r };
                    set_bit(&mut mono_pinned, nr);
                    if nr == next_free {
                        next_free += 1;
                    }
                    remap[r] = nr as u8;
                    if nr != r {
                        any_remapped = true;
                    }
                    compact_max_plus1 = compact_max_plus1.max((nr + 1) as u32);
                }
            }
        }

        if any_remapped || compact_max_plus1 < max_reg_plus1 {
            for pc in 0..live {
                let (op, mut a, mut b, mut c, mut imm) = decode_insn(scratch_code[base + pc]);
                match op {
                    OP_JMP | OP_RET_VOID | OP_TRAP => {}
                    OP_LOAD_IMM | OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_RET | OP_ALLOCA | OP_RODATA_ADDR => {
                        a = remap[a as usize];
                    }
                    OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_STORE64 | OP_LOAD8
                    | OP_STORE8 | OP_ADD_IMM | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND
                    | OP_FTRUNC | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM
                    | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT => {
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
                        if c == 1 {
                            b = remap[b as usize];
                        }
                    }
                    OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => {
                        a = remap[a as usize];
                        b = remap[b as usize];
                        c = remap[c as usize];
                        imm = remap[(imm as u32 & 0xFF) as usize] as i32;
                    }
                    OP_CMP_SELECT => {
                        let u = imm as u32;
                        let lhs = remap[(u & 0xFF) as usize];
                        let rhs_raw = ((u >> 8) & 0xFF) as u8;
                        let fl = ((u >> 16) & 0xFF) as u8;
                        let rhs = if (fl & CMP_FLAG_IMM8) == 0 { remap[rhs_raw as usize] } else { rhs_raw };
                        a = remap[a as usize];
                        b = remap[b as usize];
                        c = remap[c as usize];
                        imm = (lhs as i32) | ((rhs as i32) << 8) | ((fl as i32) << 16);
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

    #[test]
    fn test_opt_m13_multi_return_inline_hoist_alloca_ifconv_and_sym_cse() {
        // 1. Multi-return leaf helper `clamp_pos(x)` -> early OP_RET + final OP_RET, RO param `r0`
        let clamp_pos = vec![
            encode_insn(OP_LOAD_IMM, 1, 0, 0, 0),
            encode_insn(OP_LT, 2, 0, 1, 0),
            encode_insn(OP_JZ, 2, 0, 0, 2),
            encode_insn(OP_RET, 1, 0, 0, 0),
            encode_insn(OP_RET, 0, 0, 0, 0),
        ];
        // Caller of multi-return leaf helper: must inline completely (0 OP_CALL)!
        let call_clamp = vec![
            encode_insn(OP_MOV, 1, 0, 0, 0),
            encode_insn(OP_CALL, 2, 1, 1, 0),
            encode_insn(OP_ADD_IMM, 2, 2, 0, 10),
            encode_insn(OP_RET, 2, 0, 0, 0),
        ];

        // 2. Loop with ALLOCA 4096 overwritten by [val; 512] STORE_IDX64 + CMP_FLAG_IMM_SH12 BCE + branchless if-conv!
        let hoist_and_ifconv = vec![
            encode_insn(OP_LOAD_IMM, 1, 0, 0, 0),    // 0: acc = 0
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),    // 1: t = 0
            encode_insn(OP_LT, 3, 2, 0, 0),          // 2: t < iters
            encode_insn(OP_JZ, 3, 0, 0, 22),         // 3: -> 25
            encode_insn(OP_ALLOCA, 4, 0, 0, 4096),   // 4: ALLOCA inside loop! (must hoist to pc=0!)
            encode_insn(OP_LOAD_IMM, 5, 0, 0, 1),    // 5: val = 1
            encode_insn(OP_LOAD_IMM, 6, 0, 0, 0),    // 6: i = 0
            encode_insn(OP_LOAD_IMM, 7, 0, 0, 512),  // 7: n = 512 (512 * 8 == 4096)
            encode_insn(OP_LT, 8, 6, 7, 0),          // 8: i < 512
            encode_insn(OP_JZ, 8, 0, 0, 4),          // 9: -> 13
            encode_insn(OP_STORE_IDX64, 4, 6, 5, 0), // 10: a[i] = 1
            encode_insn(OP_ADD_IMM, 6, 6, 0, 1),     // 11: i += 1
            encode_insn(OP_JMP, 0, 0, 0, -4),        // 12: -> 8
            // Unsigned loop `j < 4096` -> CMP_FLAG_IMM_SH12 + BCE + branchless `if b[j] != 0 { acc += 1 }`!
            encode_insn(OP_LOAD_IMM, 6, 0, 0, 0),      // 13: j = 0
            encode_insn(OP_LOAD_IMM, 7, 0, 0, 4096),   // 14: limit = 4096 (1 << 12)
            encode_insn(OP_ULT, 8, 6, 7, 0),           // 15: j <u 4096
            encode_insn(OP_JZ, 8, 0, 0, 8),            // 16: -> 24
            encode_insn(OP_BOUNDS_CHK, 6, 0, 1, 4096), // 17: MUST BE ELIMINATED by CMP_FLAG_IMM_SH12!
            encode_insn(OP_LOAD_IDX8, 9, 4, 6, 0),     // 18: byte = a_bytes[j]
            encode_insn(OP_LOAD_IMM, 10, 0, 0, 0),     // 19: 0
            encode_insn(OP_NE, 10, 9, 10, 0),          // 20: byte != 0
            encode_insn(OP_JZ, 10, 0, 0, 2),           // 21: -> 23 (if-converted to BOOL_NORM + ADD!)
            encode_insn(OP_ADD_IMM, 1, 1, 0, 1),       // 22: acc += 1
            encode_insn(OP_ADD_IMM, 6, 6, 0, 1),       // 23: j += 1
            encode_insn(OP_JMP, 0, 0, 0, -9),          // 24: -> 15 -> wait, target 15!
            // Actually patch jumps cleanly below!
            encode_insn(OP_ADD_IMM, 2, 2, 0, 1), // 25: t += 1
            encode_insn(OP_JMP, 0, 0, 0, -24),   // 26: -> 2
            encode_insn(OP_RET, 1, 0, 0, 0),     // 27: ret acc
        ];
        // Fix exact relative jumps in `hoist_and_ifconv`:
        let mut hoist_fn = hoist_and_ifconv;
        hoist_fn[3] = encode_insn(OP_JZ, 3, 0, 0, 24); // 3 + 24 = 27 (RET)
        hoist_fn[16] = encode_insn(OP_JZ, 8, 0, 0, 9); // 16 + 9 = 25 (t += 1)
        hoist_fn[24] = encode_insn(OP_JMP, 0, 0, 0, -10); // 24 - 10 = 14 (loop header: LOAD_IMM 4096; ULT; JZ)

        // 3. Symbolic indexed-load + BOUNDS_CHK CSE: loads `arr[i - 2]` twice -> only 1 LOAD_IDX64 & 1 BOUNDS_CHK!
        let sym_cse = vec![
            encode_insn(OP_ALLOCA, 1, 0, 0, 64),
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 42),
            encode_insn(OP_STORE64, 1, 2, 0, 24),   // arr[3] = 42
            encode_insn(OP_ADD_IMM, 3, 0, 0, -2),   // idx1 = i - 2
            encode_insn(OP_BOUNDS_CHK, 3, 0, 1, 8), // chk #1
            encode_insn(OP_LOAD_IDX64, 3, 1, 3, 0), // v1 = arr[i - 2] (overwrites r3!)
            encode_insn(OP_ADD_IMM, 4, 0, 0, -2),   // idx2 = i - 2
            encode_insn(OP_BOUNDS_CHK, 4, 0, 1, 8), // chk #2 -> MUST BE ELIMINATED!
            encode_insn(OP_LOAD_IDX64, 4, 1, 4, 0), // v2 = arr[i - 2] -> MUST BE FORWARDED FROM r3!
            encode_insn(OP_ADD, 5, 3, 4, 0),
            encode_insn(OP_RET, 5, 0, 0, 0),
        ];

        let prog = make_prog(vec![
            ("clamp_pos", 1, 4, clamp_pos),
            ("call_clamp", 1, 4, call_clamp),
            ("hoist_ifconv", 1, 12, hoist_fn),
            ("sym_cse", 1, 6, sym_cse),
        ]);
        let opt = optimize_cpu_reference(&prog);

        // 1. Multi-return leaf inlined into `call_clamp`
        let f1 = &opt.functions[1];
        let s1 = &opt.code[f1.pc as usize..(f1.pc + f1.code_len) as usize];
        assert!(
            !s1.iter().any(|&w| (w & 0xFF) as u8 == OP_CALL),
            "expected multi-return leaf `clamp_pos` to inline:\n{}",
            vm::disassemble(&opt)
        );

        // 2. ALLOCA hoisted to pc=0, BCE eliminated via CMP_FLAG_IMM_SH12, and if-converted via OP_BOOL_NORM!
        let f2 = &opt.functions[2];
        let s2 = &opt.code[f2.pc as usize..(f2.pc + f2.code_len) as usize];
        assert_eq!(
            (s2[0] & 0xFF) as u8,
            OP_ALLOCA,
            "expected loop ALLOCA hoisted to entry:\n{}",
            vm::disassemble(&opt)
        );
        assert!(
            !s2.iter().any(|&w| (w & 0xFF) as u8 == OP_BOUNDS_CHK),
            "expected CMP_FLAG_IMM_SH12 to eliminate BOUNDS_CHK:\n{}",
            vm::disassemble(&opt)
        );
        assert!(
            s2.iter().any(|&w| (w & 0xFF) as u8 == OP_CMP_JZ && (((w >> 24) as u8) & CMP_FLAG_IMM_SH12) != 0),
            "expected CMP_FLAG_IMM_SH12 in loop header:\n{}",
            vm::disassemble(&opt)
        );
        assert!(
            s2.iter().any(|&w| (w & 0xFF) as u8 == OP_BOOL_NORM),
            "expected branchless if-conversion (OP_BOOL_NORM):\n{}",
            vm::disassemble(&opt)
        );

        // 3. Symbolic indexed-load + BOUNDS_CHK CSE
        let f3 = &opt.functions[3];
        let s3 = &opt.code[f3.pc as usize..(f3.pc + f3.code_len) as usize];
        let bchk_cnt = s3.iter().filter(|&&w| (w & 0xFF) as u8 == OP_BOUNDS_CHK).count();
        let ldi_cnt = s3.iter().filter(|&&w| (w & 0xFF) as u8 == OP_LOAD_IDX64).count();
        assert_eq!(bchk_cnt, 1, "expected 1 symbolic BOUNDS_CHK after CSE:\n{}", vm::disassemble(&opt));
        assert_eq!(ldi_cnt, 1, "expected 1 symbolic LOAD_IDX64 after CSE:\n{}", vm::disassemble(&opt));

        // Execute VM (unopt & opt) AND native ARM64 JIT!
        let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
        for x in [-5, 0, 7] {
            let exp = vm::execute(&prog, "call_clamp", &[x]).unwrap();
            assert_eq!(vm::execute(&opt, "call_clamp", &[x]).unwrap(), exp);
            assert_eq!(jit.call("call_clamp", &[x]).unwrap(), exp);
        }
        for iters in [0, 2] {
            let exp = vm::execute(&prog, "hoist_ifconv", &[iters]).unwrap();
            assert_eq!(exp, iters * 512);
            assert_eq!(vm::execute(&opt, "hoist_ifconv", &[iters]).unwrap(), exp);
            assert_eq!(jit.call("hoist_ifconv", &[iters]).unwrap(), exp);
        }
        assert_eq!(vm::execute(&opt, "sym_cse", &[5]).unwrap(), 84);
        assert_eq!(jit.call("sym_cse", &[5]).unwrap(), 84);
    }

    #[test]
    fn test_opt_m16_madd_msub_fusion_and_inline() {
        // 1. Leaf helper with `OP_MUL + OP_ADD` (MADD) and `OP_MUL + OP_SUB` (MSUB), plus live-temp negative case!
        let fma_helper = vec![
            encode_insn(OP_MUL, 3, 0, 1, 0), // r3 = a * b (dead after next ADD -> fuse to MADD!)
            encode_insn(OP_ADD, 4, 3, 2, 0), // r4 = a * b + c
            encode_insn(OP_MUL, 5, 0, 2, 0), // r5 = a * c (dead after next SUB -> fuse to MSUB!)
            encode_insn(OP_SUB, 6, 4, 5, 0), // r6 = r4 - a * c
            encode_insn(OP_RET, 6, 0, 0, 0),
        ];
        // 2. Caller that inlines `fma_helper` + preserves a live mul temp (must NOT fuse when prod is still used!)
        let caller = vec![
            encode_insn(OP_MOV, 3, 0, 0, 0),
            encode_insn(OP_MOV, 4, 1, 0, 0),
            encode_insn(OP_MOV, 5, 2, 0, 0),
            encode_insn(OP_CALL, 6, 3, 3, 0), // inline fma_helper(a, b, c)
            encode_insn(OP_MUL, 7, 0, 1, 0),  // r7 = a * b (LIVE after ADD!)
            encode_insn(OP_ADD, 8, 6, 7, 0),  // r8 = r6 + r7 (must NOT fuse because r7 is read below!)
            encode_insn(OP_ADD, 9, 8, 7, 0),  // r9 = r8 + r7
            encode_insn(OP_RET, 9, 0, 0, 0),
        ];
        // 3. FMADD helper inlined + copy-propagated on 4th operand (`imm`) + register-compacted!
        let fmadd_helper = vec![
            encode_insn(OP_MOV, 5, 2, 0, 0),   // copy of 3rd arg
            encode_insn(OP_FMADD, 6, 0, 1, 5), // r6 = fma(r0, r1, r5) -> copy-prop r5 -> r2!
            encode_insn(OP_RET, 6, 0, 0, 0),
        ];
        let fmadd_pc = (fma_helper.len() + caller.len()) as u32;
        let fmadd_caller = vec![
            encode_insn(OP_MOV, 10, 0, 0, 0),
            encode_insn(OP_MOV, 11, 1, 0, 0),
            encode_insn(OP_MOV, 12, 2, 0, 0),
            encode_insn(OP_CALL, 13, 10, 3, fmadd_pc as i32),
            encode_insn(OP_RET, 13, 0, 0, 0),
        ];

        let prog = make_prog(vec![
            ("fma_helper", 3, 8, fma_helper),
            ("caller", 3, 10, caller),
            ("fmadd_helper", 3, 8, fmadd_helper),
            ("fmadd_caller", 3, 16, fmadd_caller),
        ]);
        let opt = optimize_cpu_reference(&prog);

        let f0 = &opt.functions[0];
        let s0 = &opt.code[f0.pc as usize..(f0.pc + f0.code_len) as usize];
        assert!(
            s0.iter().any(|&w| (w & 0xFF) as u8 == OP_MADD),
            "expected OP_MADD fusion in fma_helper:\n{}",
            vm::disassemble(&opt)
        );
        assert!(
            s0.iter().any(|&w| (w & 0xFF) as u8 == OP_MSUB),
            "expected OP_MSUB fusion in fma_helper:\n{}",
            vm::disassemble(&opt)
        );

        let f3 = &opt.functions[3];
        let s3 = &opt.code[f3.pc as usize..(f3.pc + f3.code_len) as usize];
        assert!(
            !s3.iter().any(|&w| (w & 0xFF) as u8 == OP_CALL),
            "expected fmadd_helper to inline:\n{}",
            vm::disassemble(&opt)
        );
        assert!(
            s3.iter().any(|&w| (w & 0xFF) as u8 == OP_FMADD),
            "expected OP_FMADD preserved after inline + compaction:\n{}",
            vm::disassemble(&opt)
        );

        let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
        for (a, b, c) in [(5, 7, 11), (-3, 13, 29), (100, -50, 7)] {
            for fname in ["fma_helper", "caller"] {
                let exp = vm::execute(&prog, fname, &[a, b, c]).unwrap();
                assert_eq!(vm::execute(&opt, fname, &[a, b, c]).unwrap(), exp, "opt VM mismatch on {fname}");
                assert_eq!(jit.call(fname, &[a, b, c]).unwrap(), exp, "JIT mismatch on {fname}");
            }
        }
        let eps = f64::EPSILON;
        let x = (1.0 + eps).to_bits() as i64;
        let z = (-(1.0 + 2.0 * eps)).to_bits() as i64;
        let exp_fma = vm::execute(&prog, "fmadd_caller", &[x, x, z]).unwrap();
        assert_eq!(vm::execute(&opt, "fmadd_caller", &[x, x, z]).unwrap(), exp_fma);
        assert_eq!(jit.call("fmadd_caller", &[x, x, z]).unwrap(), exp_fma);
    }

    #[test]
    fn test_opt_m18_select_diamond_ifconv_and_byte_alloca_hoist() {
        // 1. 2-arm diamond `if a < b { a } else { b }` + 1-arm guarded MOV `if c != 0 { res = c }`
        let select_fn = vec![
            encode_insn(OP_LT, 3, 0, 1, 0),  // 0: r3 = a < b
            encode_insn(OP_JZ, 3, 0, 0, 3),  // 1: -> 4
            encode_insn(OP_MOV, 4, 0, 0, 0), // 2: res = a
            encode_insn(OP_JMP, 0, 0, 0, 2), // 3: -> 5
            encode_insn(OP_MOV, 4, 1, 0, 0), // 4: res = b
            encode_insn(OP_JZ, 2, 0, 0, 2),  // 5: if c == 0 -> 7
            encode_insn(OP_MOV, 4, 2, 0, 0), // 6: res = c
            encode_insn(OP_RET, 4, 0, 0, 0), // 7: ret res
        ];
        // 2. Byte-array ALLOCA inside loop overwritten by OP_STORE_IDX8 0..16 -> must hoist to pc=0!
        let byte_hoist = vec![
            encode_insn(OP_LOAD_IMM, 1, 0, 0, 0),   // 0: acc = 0
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),   // 1: t = 0
            encode_insn(OP_LT, 3, 2, 0, 0),         // 2: t < n
            encode_insn(OP_JZ, 3, 0, 0, 13),        // 3: -> 16
            encode_insn(OP_ALLOCA, 4, 0, 0, 16),    // 4: ALLOCA 16B inside loop!
            encode_insn(OP_LOAD_IMM, 5, 0, 0, 0),   // 5: i = 0
            encode_insn(OP_LOAD_IMM, 6, 0, 0, 16),  // 6: 16
            encode_insn(OP_LOAD_IMM, 7, 0, 0, 3),   // 7: val = 3
            encode_insn(OP_LT, 8, 5, 6, 0),         // 8: i < 16
            encode_insn(OP_JZ, 8, 0, 0, 4),         // 9: -> 13
            encode_insn(OP_STORE_IDX8, 4, 5, 7, 0), // 10: buf[i] = 3
            encode_insn(OP_ADD_IMM, 5, 5, 0, 1),    // 11: i += 1
            encode_insn(OP_JMP, 0, 0, 0, -4),       // 12: -> 8
            encode_insn(OP_LOAD8, 9, 4, 0, 5),      // 13: v = buf[5]
            encode_insn(OP_ADD, 1, 1, 9, 0),        // 14: acc += v
            encode_insn(OP_ADD_IMM, 2, 2, 0, 1),    // 15: t += 1
            encode_insn(OP_JMP, 0, 0, 0, -14),      // 16: -> 2 (fix below)
            encode_insn(OP_RET, 1, 0, 0, 0),        // 17: ret acc
        ];
        let mut bh = byte_hoist;
        bh[3] = encode_insn(OP_JZ, 3, 0, 0, 14); // 3 + 14 = 17 (RET)
        bh[16] = encode_insn(OP_JMP, 0, 0, 0, -14); // 16 - 14 = 2

        let prog = make_prog(vec![("select_fn", 3, 5, select_fn), ("byte_hoist", 1, 10, bh)]);
        let opt = optimize_cpu_reference(&prog);

        let f0 = &opt.functions[0];
        let s0 = &opt.code[f0.pc as usize..(f0.pc + f0.code_len) as usize];
        let sel_cnt = s0.iter().filter(|&&w| matches!((w & 0xFF) as u8, OP_SELECT | OP_CMP_SELECT)).count();
        assert_eq!(sel_cnt, 2, "expected 2 selects (1 CMP_SELECT + 1 SELECT):\n{}", vm::disassemble(&opt));
        assert!(
            s0.iter().any(|&w| (w & 0xFF) as u8 == OP_CMP_SELECT),
            "expected OP_LT + OP_SELECT fused into OP_CMP_SELECT:\n{}",
            vm::disassemble(&opt)
        );
        assert!(
            !s0.iter().any(|&w| matches!((w & 0xFF) as u8, OP_JZ | OP_JNZ | OP_JMP | OP_CMP_JZ)),
            "expected zero branches left in select_fn:\n{}",
            vm::disassemble(&opt)
        );

        let f1 = &opt.functions[1];
        let s1 = &opt.code[f1.pc as usize..(f1.pc + f1.code_len) as usize];
        assert_eq!(
            (s1[0] & 0xFF) as u8,
            OP_ALLOCA,
            "expected OP_STORE_IDX8 ALLOCA hoisted:\n{}",
            vm::disassemble(&opt)
        );

        let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
        for (a, b, c) in [(3, 9, 0), (15, 4, 0), (15, 4, 77), (-8, -2, 0)] {
            let exp = vm::execute(&prog, "select_fn", &[a, b, c]).unwrap();
            assert_eq!(vm::execute(&opt, "select_fn", &[a, b, c]).unwrap(), exp);
            assert_eq!(jit.call("select_fn", &[a, b, c]).unwrap(), exp);
        }
        assert_eq!(vm::execute(&opt, "byte_hoist", &[5]).unwrap(), 15);
        assert_eq!(jit.call("byte_hoist", &[5]).unwrap(), 15);
    }

    #[test]
    fn test_opt_m20_bit_intrinsics_const_fold_and_zero_hi() {
        // 1. Constant folding of CLZ/CTZ/BSWAP/POPCNT (64b & 32b)
        let cf = vec![
            encode_insn(OP_LOAD_IMM, 1, 0, 0, 0x0102_0304),
            encode_insn(OP_CLZ, 2, 1, 1, 0),    // clz32(0x01020304) = 7
            encode_insn(OP_CTZ, 3, 1, 1, 0),    // ctz32(0x01020304) = 2
            encode_insn(OP_POPCNT, 4, 1, 0, 0), // popcnt64(0x01020304) = 5
            encode_insn(OP_BSWAP, 5, 1, 1, 0),  // bswap32(0x01020304) = 0x04030201
            encode_insn(OP_ADD, 2, 2, 3, 0),
            encode_insn(OP_ADD, 2, 2, 4, 0),
            encode_insn(OP_ADD, 2, 2, 5, 0),
            encode_insn(OP_RET, 2, 0, 0, 0),
        ];
        // 2. Redundant OP_AND_MASK(..., 32) after OP_POPCNT/OP_BSWAP(32b) elided via zero_hi!
        let zh = vec![
            encode_insn(OP_POPCNT, 1, 0, 0, 0),
            encode_insn(OP_AND_MASK, 2, 1, 0, 32), // redundant!
            encode_insn(OP_BSWAP, 3, 0, 1, 0),
            encode_insn(OP_AND_MASK, 4, 3, 0, 32), // redundant!
            encode_insn(OP_ADD, 5, 2, 4, 0),
            encode_insn(OP_RET, 5, 0, 0, 0),
        ];
        let prog = make_prog(vec![("cf_bits", 0, 6, cf), ("zh_bits", 1, 6, zh)]);
        let opt = optimize_cpu_reference(&prog);

        let f0 = &opt.functions[0];
        let s0 = &opt.code[f0.pc as usize..(f0.pc + f0.code_len) as usize];
        assert!(
            !s0.iter().any(|&w| matches!((w & 0xFF) as u8, OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT)),
            "expected all constant bit intrinsics folded:\n{}",
            vm::disassemble(&opt)
        );
        let f1 = &opt.functions[1];
        let s1 = &opt.code[f1.pc as usize..(f1.pc + f1.code_len) as usize];
        assert!(
            !s1.iter().any(|&w| (w & 0xFF) as u8 == OP_AND_MASK),
            "expected zero_hi to eliminate redundant AND_MASK 32:\n{}",
            vm::disassemble(&opt)
        );

        let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
        let exp0 = vm::execute(&prog, "cf_bits", &[]).unwrap();
        assert_eq!(exp0, 7 + 2 + 5 + 0x0403_0201);
        assert_eq!(vm::execute(&opt, "cf_bits", &[]).unwrap(), exp0);
        assert_eq!(jit.call("cf_bits", &[]).unwrap(), exp0);
        for &v in &[0i64, -1, 0x1234_5678_9ABC_DEF0u64 as i64] {
            let exp1 = vm::execute(&prog, "zh_bits", &[v]).unwrap();
            assert_eq!(vm::execute(&opt, "zh_bits", &[v]).unwrap(), exp1);
            assert_eq!(jit.call("zh_bits", &[v]).unwrap(), exp1);
        }
    }

    #[test]
    fn test_opt_m21_cmp_select_fusion_and_const_fold() {
        // 1. Int CMP + SELECT -> OP_CMP_SELECT with immediate 42; 2. Float FCMP + SELECT -> float OP_CMP_SELECT; 3. Constant fold
        let int_fuse = vec![
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 42),
            encode_insn(OP_LT, 3, 0, 2, 0),
            encode_insn(OP_SELECT, 4, 0, 1, 3),
            encode_insn(OP_RET, 4, 0, 0, 0),
        ];
        let fp_fuse =
            vec![encode_insn(OP_FLT, 2, 0, 1, 0), encode_insn(OP_SELECT, 3, 0, 1, 2), encode_insn(OP_RET, 3, 0, 0, 0)];
        let cf_cs = vec![
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 10),
            encode_insn(OP_LOAD_IMM, 3, 0, 0, 20),
            encode_insn(OP_CMP_SELECT, 4, 0, 1, 2 | (3 << 8) | ((CMP_COND_LT as i32) << 16)),
            encode_insn(OP_RET, 4, 0, 0, 0),
        ];
        let prog = make_prog(vec![("int_fuse", 2, 5, int_fuse), ("fp_fuse", 2, 4, fp_fuse), ("cf_cs", 2, 5, cf_cs)]);
        let opt = optimize_cpu_reference(&prog);

        for (fid, name) in [(0, "int_fuse"), (1, "fp_fuse")] {
            let f = &opt.functions[fid];
            let sl = &opt.code[f.pc as usize..(f.pc + f.code_len) as usize];
            assert!(
                sl.iter().any(|&w| (w & 0xFF) as u8 == OP_CMP_SELECT),
                "expected OP_CMP_SELECT in {}:\n{}",
                name,
                vm::disassemble(&opt)
            );
            assert!(
                !sl.iter().any(|&w| (w & 0xFF) as u8 == OP_SELECT),
                "expected OP_SELECT eliminated in {}:\n{}",
                name,
                vm::disassemble(&opt)
            );
        }
        let f2 = &opt.functions[2];
        let s2 = &opt.code[f2.pc as usize..(f2.pc + f2.code_len) as usize];
        assert!(
            !s2.iter().any(|&w| (w & 0xFF) as u8 == OP_CMP_SELECT),
            "expected constant OP_CMP_SELECT folded in cf_cs:\n{}",
            vm::disassemble(&opt)
        );

        let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
        for &(a, b) in &[(10i64, 99), (42, 99), (100, 99), (-5, 7)] {
            assert_eq!(jit.call("int_fuse", &[a, b]).unwrap(), vm::execute(&prog, "int_fuse", &[a, b]).unwrap());
            assert_eq!(jit.call("cf_cs", &[a, b]).unwrap(), a);
        }
        for &(x, y) in &[(1.5f64, 2.5f64), (3.5, 2.5), (f64::NAN, 1.0)] {
            let args = [x.to_bits() as i64, y.to_bits() as i64];
            assert_eq!(
                jit.call("fp_fuse", &args).unwrap() as u64,
                vm::execute(&prog, "fp_fuse", &args).unwrap() as u64
            );
        }
    }

    #[test]
    fn test_opt_m22_tail_return_cmp_select_ifconv() {
        // Tail-return if/else diamond:
        //   r2 = GT(r0, r1); JZ r2 -> 3; RET r0; RET r1
        // Must collapse to 2 MIR insns: OP_CMP_SELECT + OP_RET (zero branches!) for both int and f64.
        let max_i = vec![
            encode_insn(OP_GT, 2, 0, 1, 0),
            encode_insn(OP_JZ, 2, 0, 0, 2),
            encode_insn(OP_RET, 0, 0, 0, 0),
            encode_insn(OP_RET, 1, 0, 0, 0),
        ];
        let min_f = vec![
            encode_insn(OP_FLT, 2, 0, 1, 0),
            encode_insn(OP_JZ, 2, 0, 0, 2),
            encode_insn(OP_RET, 0, 0, 0, 0),
            encode_insn(OP_RET, 1, 0, 0, 0),
        ];
        let prog = make_prog(vec![("max_i", 2, 3, max_i), ("min_f", 2, 3, min_f)]);
        let opt = optimize_cpu_reference(&prog);

        for (fid, name) in [(0, "max_i"), (1, "min_f")] {
            let f = &opt.functions[fid];
            let sl = &opt.code[f.pc as usize..(f.pc + f.code_len) as usize];
            assert_eq!(
                sl.len(),
                2,
                "expected 2-insn branchless OP_CMP_SELECT; OP_RET in {}:\n{}",
                name,
                vm::disassemble(&opt)
            );
            assert_eq!((sl[0] & 0xFF) as u8, OP_CMP_SELECT);
            assert_eq!((sl[1] & 0xFF) as u8, OP_RET);
        }

        let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
        for &(a, b) in &[(10i64, 20), (20, 10), (-5, -5), (i64::MIN, i64::MAX)] {
            let exp = vm::execute(&prog, "max_i", &[a, b]).unwrap();
            assert_eq!(vm::execute(&opt, "max_i", &[a, b]).unwrap(), exp);
            assert_eq!(jit.call("max_i", &[a, b]).unwrap(), exp);
        }
        for &(x, y) in &[(1.5f64, 2.5f64), (3.5, 2.5), (-0.0, 0.0), (f64::NAN, 1.0), (1.0, f64::NAN)] {
            let args = [x.to_bits() as i64, y.to_bits() as i64];
            let exp = vm::execute(&prog, "min_f", &args).unwrap() as u64;
            assert_eq!(vm::execute(&opt, "min_f", &args).unwrap() as u64, exp);
            assert_eq!(jit.call("min_f", &args).unwrap() as u64, exp);
        }
    }

    #[test]
    fn test_opt_m24_slice_header_promo_and_loop_backedge_inversion() {
        // 1. Fat-pointer slice-header promotion: repeated LOAD64 [r0+8] & [r0+0] across block 0 & loop
        //    must collapse to just 2 LOAD64 instructions total!
        let slice_sum = vec![
            // Block 0: read a[0] (reuses temp r3 for len, r4 for ptr, then redefines r3=acc, r4=i)
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),
            encode_insn(OP_LOAD64, 3, 0, 0, 8),
            encode_insn(OP_BOUNDS_CHK, 2, 3, 0, 0),
            encode_insn(OP_LOAD64, 4, 0, 0, 0),
            encode_insn(OP_LOAD_IDX64, 5, 4, 2, 0), // acc = a[0]
            encode_insn(OP_MOV, 3, 5, 0, 0),        // redef r3 in block 0
            encode_insn(OP_LOAD_IMM, 4, 0, 0, 1),   // redef r4 = 1 in block 0
            // Loop header (pc 7): while i < n
            encode_insn(OP_CMP_JZ, 4, 1, CMP_COND_LT, 8), // -> 15
            encode_insn(OP_LOAD64, 6, 0, 0, 8),
            encode_insn(OP_BOUNDS_CHK, 4, 6, 0, 0),
            encode_insn(OP_LOAD64, 7, 0, 0, 0),
            encode_insn(OP_LOAD_IDX64, 8, 7, 4, 0),
            encode_insn(OP_ADD, 3, 3, 8, 0),
            encode_insn(OP_ADD_IMM, 4, 4, 0, 1),
            encode_insn(OP_JMP, 0, 0, 0, -7), // -> 7
            encode_insn(OP_RET, 3, 0, 0, 0),
        ];
        // Caller that stack-allocates `[10, 20, 30, 40]` + 16-byte slice header and calls slice_sum.
        let slice_caller = vec![
            encode_insn(OP_ALLOCA, 1, 0, 0, 32), // data
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 10),
            encode_insn(OP_STORE64, 1, 2, 0, 0),
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 20),
            encode_insn(OP_STORE64, 1, 2, 0, 8),
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 30),
            encode_insn(OP_STORE64, 1, 2, 0, 16),
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 40),
            encode_insn(OP_STORE64, 1, 2, 0, 24),
            encode_insn(OP_ALLOCA, 3, 0, 0, 16), // fat header
            encode_insn(OP_STORE64, 3, 1, 0, 0),
            encode_insn(OP_LOAD_IMM, 4, 0, 0, 4),
            encode_insn(OP_STORE64, 3, 4, 0, 8),
            encode_insn(OP_MOV, 5, 3, 0, 0),
            encode_insn(OP_MOV, 6, 0, 0, 0),
            encode_insn(OP_CALL, 7, 5, 2, 0), // calls slice_sum at pc 0
            encode_insn(OP_RET, 7, 0, 0, 0),
        ];
        // 2. NaN-exact floating-point loop for loop-backedge inversion (`while x < limit { x += 1.0; cnt += 1; }`).
        let fp_loop = vec![
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 0), // cnt = 0
            encode_insn(OP_LOAD_IMM, 3, 0, 0, 1),
            encode_insn(OP_I64_TO_F64, 3, 3, 0, 0),                        // 1.0
            encode_insn(OP_CMP_JZ, 0, 1, CMP_COND_LT | CMP_FLAG_FLOAT, 4), // -> 7
            encode_insn(OP_FADD, 0, 0, 3, 0),
            encode_insn(OP_ADD_IMM, 2, 2, 0, 1),
            encode_insn(OP_JMP, 0, 0, 0, -3), // -> 3
            encode_insn(OP_RET, 2, 0, 0, 0),
        ];
        let prog = make_prog(vec![
            ("slice_sum", 2, 9, slice_sum),
            ("slice_caller", 1, 8, slice_caller),
            ("fp_loop", 2, 4, fp_loop),
        ]);
        let opt = optimize_cpu_reference(&prog);

        // Verify slice_sum promoted both [r0+0] and [r0+8] (only 2 LOAD64s left!) AND inverted its backedge (0 JMPs!).
        let f_ss = opt.functions.iter().find(|f| f.name == "slice_sum").unwrap();
        let ss_code = &opt.code[f_ss.pc as usize..(f_ss.pc + f_ss.code_len) as usize];
        let ld64_cnt = ss_code.iter().filter(|&&w| (w & 0xFF) as u8 == OP_LOAD64).count();
        assert_eq!(
            ld64_cnt,
            2,
            "expected slice_sum to promote [r0+0/8] leaving exactly 2 LOAD64s:\n{}",
            vm::disassemble(&opt)
        );
        assert!(
            !ss_code.iter().any(|&w| (w & 0xFF) as u8 == OP_JMP),
            "expected loop-backedge inversion to eliminate OP_JMP in slice_sum:\n{}",
            vm::disassemble(&opt)
        );
        assert!(
            ss_code.iter().any(|&w| (w & 0xFF) as u8 == OP_CMP_JZ && ((w >> 32) as i32) < 0),
            "expected negative-offset OP_CMP_JZ backedge in slice_sum:\n{}",
            vm::disassemble(&opt)
        );

        // Verify fp_loop inverted its backedge with CMP_FLAG_FLOAT | CMP_FLAG_JNZ.
        let f_fp = opt.functions.iter().find(|f| f.name == "fp_loop").unwrap();
        let fp_code = &opt.code[f_fp.pc as usize..(f_fp.pc + f_fp.code_len) as usize];
        assert!(
            !fp_code.iter().any(|&w| (w & 0xFF) as u8 == OP_JMP),
            "expected loop-backedge inversion to eliminate OP_JMP in fp_loop:\n{}",
            vm::disassemble(&opt)
        );

        let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
        for &n in &[1i64, 2, 3, 4] {
            let exp = vm::execute(&prog, "slice_caller", &[n]).unwrap();
            assert_eq!(vm::execute(&opt, "slice_caller", &[n]).unwrap(), exp);
            assert_eq!(jit.call("slice_caller", &[n]).unwrap(), exp);
        }
        for &(x, lim) in &[(0.0f64, 5.0), (5.0, 5.0), (1.5, 4.0), (f64::NAN, 5.0), (0.0, f64::NAN)] {
            let args = [x.to_bits() as i64, lim.to_bits() as i64];
            let exp = vm::execute(&prog, "fp_loop", &args).unwrap();
            assert_eq!(vm::execute(&opt, "fp_loop", &args).unwrap(), exp);
            assert_eq!(jit.call("fp_loop", &args).unwrap(), exp);
        }
    }
}
