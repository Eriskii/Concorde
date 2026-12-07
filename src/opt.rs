//! GPU-parallel MIR peephole, constant-folding, compare-branch fusion, and DCE optimizer
//! (`src/shaders/opt.metal` + exact 1:1 Rust CPU reference mirror).
//!
//! 3-pass GPU pipeline:
//!   1. `opt_optimize_functions` (1 GPU thread / function): intra-block constant propagation &
//!      folding, copy propagation, algebraic identities, compile-time bounds-check elimination,
//!      `CMP + JZ/JNZ -> OP_CMP_JZ` fusion, single-use temp-`MOV` destination folding, dead
//!      pure-op elimination, local `OP_NOP` compaction, jump remapping, and tight `max_regs`.
//!   2. `encode_scan_u32` (hardware-SIMD exclusive prefix sum): computes new dense PC per function.
//!   3. `opt_pack_and_patch_calls` (1 GPU thread / function): packs compacted bytecode and remaps
//!      every `OP_CALL` target PC via binary search on sorted `old_pc`.

use std::collections::HashMap;

use crate::bytecode::*;
use crate::compiler::{CompiledFn, CompiledProgram};
use crate::metal::MetalContext;
use crate::scan;

pub const OPT_SHADER_SRC: &str = include_str!("shaders/opt.metal");
pub const OPT_KERNELS: &[&str] = &["opt_optimize_functions", "opt_pack_and_patch_calls"];

const OPT_MAX_FN_INSNS: usize = 2048;
const OPT_TRACK_REGS: usize = 64;

/// Per-function GPU metadata uploaded to `opt_optimize_functions` and `opt_pack_and_patch_calls` (16 bytes).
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

    // Build sorted (by old_pc) function index table so GPU binary search in `opt_pack_and_patch_calls` works.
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
    let scratch_buf = ctx.alloc_buffer::<u64>(total_in)?;
    let new_lens_buf = ctx.alloc_buffer::<u32>(num_fns)?;
    let new_max_regs_buf = ctx.alloc_buffer::<u32>(num_fns)?;
    let new_pcs_buf = ctx.alloc_buffer::<u32>(num_fns)?;

    // Batch 1: Pass O1 (parallel per-function optimize) + Pass O2 (SIMD prefix sum over new lengths).
    let batch1 = ctx.begin_batch()?;
    batch1.bind_pipeline(ctx.pipeline("opt_optimize_functions"));
    batch1.set_buffer(0, &in_code_buf);
    batch1.set_buffer(1, &meta_buf);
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
    batch2.set_buffer(1, &meta_buf);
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
        gpu_ms_1 + gpu_ms_2,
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

    let mut scratch_code = prog.code.clone();
    let mut new_lens = vec![0u32; num_fns];
    let mut new_max_regs = vec![0u32; num_fns];

    // Pass O1
    for fid in 0..num_fns {
        let (nl, nmr) = cpu_ref::optimize_one_fn(&mut scratch_code, metas[fid]);
        new_lens[fid] = nl;
        new_max_regs[fid] = nmr;
    }

    // Pass O2: exclusive prefix sum
    let mut new_pcs = vec![0u32; num_fns];
    let mut acc = 0u32;
    for fid in 0..num_fns {
        new_pcs[fid] = acc;
        acc += new_lens[fid];
    }
    let total_out = acc as usize;

    // Pass O3: pack & patch calls
    let mut out_code = vec![0u64; total_out];
    for fid in 0..num_fns {
        let src_base = metas[fid].old_pc as usize;
        let dst_base = new_pcs[fid] as usize;
        let len = new_lens[fid] as usize;
        for i in 0..len {
            let mut w = scratch_code[src_base + i];
            if (w & 0xFF) as u8 == OP_CALL {
                let old_target = (w >> 32) as u32;
                let mut lo = 0usize;
                let mut hi = num_fns;
                while lo < hi {
                    let mid = (lo + hi) >> 1;
                    if metas[mid].old_pc < old_target {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                if lo < num_fns && metas[lo].old_pc == old_target {
                    w = (w & 0xFFFF_FFFF) | ((new_pcs[lo] as u64) << 32);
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
    use super::{OPT_MAX_FN_INSNS, OPT_TRACK_REGS, OptFnMeta};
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
    fn insn_reads(word: u64, r: u8) -> bool {
        let (op, a, b, c, _imm) = decode_insn(word);
        match op {
            OP_NOP | OP_LOAD_IMM | OP_JMP | OP_RET_VOID | OP_ALLOCA | OP_RODATA_ADDR | OP_TRAP => false,
            OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_RET => a == r,
            OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_LOAD8 | OP_ADD_IMM | OP_FNEG
            | OP_FSQRT | OP_FABS | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 => b == r,
            OP_STORE64 | OP_STORE8 => a == r || b == r,
            OP_BOUNDS_CHK => a == r || (c == 0 && b == r),
            OP_CMP_JZ => a == r || ((c & CMP_FLAG_IMM8) == 0 && b == r),
            OP_STORE_IDX64 => a == r || b == r || c == r,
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
            | OP_FGE | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 => Some(a),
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
        let limit = n.min(start_pc + 64);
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
                if t > q as i32 && (t as usize) < n {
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
    fn invalidate_reg(const_bits: &mut [u32; 2], copy_bits: &mut [u32; 2], copy_src: &[u8; OPT_TRACK_REGS], reg: u8) {
        let ru = reg as usize;
        if ru < OPT_TRACK_REGS {
            clr_bit(const_bits, ru);
            clr_bit(copy_bits, ru);
        }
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

    fn count_uses(code: &[u64], base: usize, n: usize, use_cnt: &mut [u16; 256]) {
        use_cnt.fill(0);
        for pc in 0..n {
            let (op, a, b, c, _imm) = decode_insn(code[base + pc]);
            let mut inc = |r: u8| {
                let slot = &mut use_cnt[r as usize];
                if *slot < 65000 {
                    *slot += 1;
                }
            };
            match op {
                OP_NOP | OP_LOAD_IMM | OP_JMP | OP_RET_VOID | OP_ALLOCA | OP_RODATA_ADDR | OP_TRAP => {}
                OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_RET => inc(a),
                OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_LOAD8 | OP_ADD_IMM | OP_FNEG
                | OP_FSQRT | OP_FABS | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 => inc(b),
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

        // 1. Mark basic-block leaders.
        let mut leader_bits = [0u32; 64];
        set_bit(&mut leader_bits, 0);
        for pc in 0..n {
            let (op, _a, _b, _c, imm) = decode_insn(scratch_code[base + pc]);
            if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) {
                let t = (pc as i32) + imm;
                if t >= 0 && (t as usize) < n {
                    set_bit(&mut leader_bits, t as usize);
                }
                if pc + 1 < n {
                    set_bit(&mut leader_bits, pc + 1);
                }
            }
        }

        // 2. Run 2 optimization iterations.
        let mut const_val = [0i64; OPT_TRACK_REGS];
        let mut copy_src = [0u8; OPT_TRACK_REGS];
        let mut use_cnt = [0u16; 256];

        for _iter in 0..2 {
            count_uses(scratch_code, base, n, &mut use_cnt);
            let mut const_bits = [0u32; 2];
            let mut copy_bits = [0u32; 2];

            let mut pc = 0usize;
            while pc < n {
                if is_bit(&leader_bits, pc) {
                    const_bits = [0; 2];
                    copy_bits = [0; 2];
                }

                let mut w = scratch_code[base + pc];
                let (op, mut a, mut b, mut c, imm) = decode_insn(w);
                if op == OP_NOP {
                    pc += 1;
                    continue;
                }

                // 2a. Copy propagation into non-CALL scalar operands.
                let mut changed_ops = false;
                match op {
                    OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_LOAD8 | OP_ADD_IMM
                    | OP_FNEG | OP_FSQRT | OP_FABS | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 => {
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

                // 2b. Constant folding, algebraic simplification, immediate fusion, CMP_JZ fusion.
                if op == OP_LOAD_IMM {
                    let mut v = imm as i64;
                    invalidate_reg(&mut const_bits, &mut copy_bits, &copy_src, a);
                    if pc + 1 < n && !is_bit(&leader_bits, pc + 1) {
                        let (nop, na, _, _, nimm) = decode_insn(scratch_code[base + pc + 1]);
                        if nop == OP_LOAD_HI32 && na == a {
                            let lo32 = (imm as u32) as u64;
                            let hi32 = (nimm as u32) as u64;
                            v = (lo32 | (hi32 << 32)) as i64;
                            if (a as usize) < OPT_TRACK_REGS {
                                set_bit(&mut const_bits, a as usize);
                                const_val[a as usize] = v;
                            }
                            pc += 2;
                            continue;
                        }
                    }
                    if (a as usize) < OPT_TRACK_REGS {
                        set_bit(&mut const_bits, a as usize);
                        const_val[a as usize] = v;
                    }
                    pc += 1;
                    continue;
                }

                if op == OP_LOAD_HI32 {
                    invalidate_reg(&mut const_bits, &mut copy_bits, &copy_src, a);
                    pc += 1;
                    continue;
                }

                if op == OP_MOV {
                    if a == b {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        pc += 1;
                        continue;
                    }
                    let b_const = (b as usize) < OPT_TRACK_REGS && is_bit(&const_bits, b as usize);
                    let bv = if b_const { const_val[b as usize] } else { 0 };
                    invalidate_reg(&mut const_bits, &mut copy_bits, &copy_src, a);
                    if b_const {
                        if fits_i32(bv) {
                            scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, bv as i32);
                        }
                        if (a as usize) < OPT_TRACK_REGS {
                            set_bit(&mut const_bits, a as usize);
                            const_val[a as usize] = bv;
                        }
                    } else if (a as usize) < OPT_TRACK_REGS && (b as usize) < OPT_TRACK_REGS {
                        set_bit(&mut copy_bits, a as usize);
                        copy_src[a as usize] = b;
                    }
                    pc += 1;
                    continue;
                }

                if op == OP_ADD_IMM {
                    let b_const = (b as usize) < OPT_TRACK_REGS && is_bit(&const_bits, b as usize);
                    let bv = if b_const { const_val[b as usize] } else { 0 };
                    invalidate_reg(&mut const_bits, &mut copy_bits, &copy_src, a);
                    if b_const {
                        let rv = bv.wrapping_add(imm as i64);
                        if fits_i32(rv) {
                            scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, rv as i32);
                            if (a as usize) < OPT_TRACK_REGS {
                                set_bit(&mut const_bits, a as usize);
                                const_val[a as usize] = rv;
                            }
                        }
                    } else if imm == 0 {
                        if a == b {
                            scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        } else {
                            scratch_code[base + pc] = encode_insn(OP_MOV, a, b, 0, 0);
                            if (a as usize) < OPT_TRACK_REGS && (b as usize) < OPT_TRACK_REGS {
                                set_bit(&mut copy_bits, a as usize);
                                copy_src[a as usize] = b;
                            }
                        }
                    }
                    pc += 1;
                    continue;
                }

                if matches!(op, OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM) {
                    let b_const = (b as usize) < OPT_TRACK_REGS && is_bit(&const_bits, b as usize);
                    let bv = if b_const { const_val[b as usize] } else { 0 };
                    invalidate_reg(&mut const_bits, &mut copy_bits, &copy_src, a);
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
                            }
                        }
                    }
                    pc += 1;
                    continue;
                }

                if (op >= OP_ADD && op <= OP_SHR) || (op >= OP_UDIV && op <= OP_LSHR) {
                    let bc = (b as usize) < OPT_TRACK_REGS && is_bit(&const_bits, b as usize);
                    let cc = (c as usize) < OPT_TRACK_REGS && is_bit(&const_bits, c as usize);
                    let bv = if bc { const_val[b as usize] } else { 0 };
                    let cv = if cc { const_val[c as usize] } else { 0 };
                    invalidate_reg(&mut const_bits, &mut copy_bits, &copy_src, a);

                    if bc && cc {
                        let mut ok = true;
                        let bu = bv as u64;
                        let cu = cv as u64;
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
                                if cu == 0 {
                                    ok = false;
                                    0
                                } else {
                                    (bu / cu) as i64
                                }
                            }
                            OP_UMOD => {
                                if cu == 0 {
                                    ok = false;
                                    0
                                } else {
                                    (bu % cu) as i64
                                }
                            }
                            OP_BIT_AND => bv & cv,
                            OP_BIT_OR => bv | cv,
                            OP_BIT_XOR => bv ^ cv,
                            OP_SHL => (bu << ((cu as u32) & 63)) as i64,
                            OP_LSHR => (bu >> ((cu as u32) & 63)) as i64,
                            _ => bv >> ((cu as u32) & 63),
                        };
                        if ok && fits_i32(rv) {
                            scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, rv as i32);
                            if (a as usize) < OPT_TRACK_REGS {
                                set_bit(&mut const_bits, a as usize);
                                const_val[a as usize] = rv;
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
                                if (a as usize) < OPT_TRACK_REGS {
                                    set_bit(&mut const_bits, a as usize);
                                    const_val[a as usize] = 0;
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
                            }
                        }
                        OP_DIV | OP_UDIV => {
                            if cc && cv == 1 {
                                scratch_code[base + pc] = if a == b {
                                    encode_insn(OP_NOP, 0, 0, 0, 0)
                                } else {
                                    encode_insn(OP_MOV, a, b, 0, 0)
                                };
                            }
                        }
                        OP_BIT_AND => {
                            if (cc && cv == 0) || (bc && bv == 0) {
                                scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, 0);
                                if (a as usize) < OPT_TRACK_REGS {
                                    set_bit(&mut const_bits, a as usize);
                                    const_val[a as usize] = 0;
                                }
                            }
                        }
                        OP_BIT_OR | OP_BIT_XOR => {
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
                            }
                        }
                        OP_SHL | OP_SHR | OP_LSHR => {
                            if cc && cv == 0 {
                                scratch_code[base + pc] = if a == b {
                                    encode_insn(OP_NOP, 0, 0, 0, 0)
                                } else {
                                    encode_insn(OP_MOV, a, b, 0, 0)
                                };
                            }
                        }
                        _ => {}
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
                                if cc && (0..=255).contains(&cv) {
                                    scratch_code[base + next_pc] =
                                        encode_insn(OP_CMP_JZ, b, cv as u8, cond | CMP_FLAG_IMM8, jrel);
                                } else if bc && (0..=255).contains(&bv) {
                                    scratch_code[base + next_pc] =
                                        encode_insn(OP_CMP_JZ, c, bv as u8, swap_cmp_cond(cond) | CMP_FLAG_IMM8, jrel);
                                } else {
                                    scratch_code[base + next_pc] = encode_insn(OP_CMP_JZ, b, c, cond, jrel);
                                }
                                scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                                invalidate_reg(&mut const_bits, &mut copy_bits, &copy_src, a);
                                pc = next_pc + 1;
                                continue;
                            }
                        }
                    }

                    invalidate_reg(&mut const_bits, &mut copy_bits, &copy_src, a);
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
                        }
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
                    if ac && lc && av >= 0 && lv > av {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                    } else if c == 0 && lc && lv >= 0 && lv <= i32::MAX as i64 {
                        scratch_code[base + pc] = encode_insn(OP_BOUNDS_CHK, a, 0, 1, lv as i32);
                    }
                    pc += 1;
                    continue;
                }

                if op == OP_CALL || op == OP_EXTERN_CALL {
                    const_bits = [0; 2];
                    copy_bits = [0; 2];
                    pc += 1;
                    continue;
                }

                if let Some(def_r) = insn_def(w) {
                    invalidate_reg(&mut const_bits, &mut copy_bits, &copy_src, def_r);
                }
                pc += 1;
            }

            // 2c. Single-use temp-MOV destination folding & dead pure-op elimination.
            count_uses(scratch_code, base, n, &mut use_cnt);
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

        let mut max_reg_plus1 = fn_meta.param_count.max(1);
        let mut out_pc = 0usize;
        for pc in 0..n {
            let mut w = scratch_code[base + pc];
            let (op, a, b, c, imm) = decode_insn(w);
            if op == OP_NOP {
                continue;
            }
            if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) {
                let old_t = (pc as i32) + imm;
                let new_t = if old_t >= 0 && (old_t as usize) < n { old_to_new[old_t as usize] as usize } else { live };
                let new_rel = (new_t as i32) - (out_pc as i32);
                w = encode_insn(op, a, b, c, new_rel);
            }

            let a_u = a as u32;
            let b_u = b as u32;
            let c_u = c as u32;
            match op {
                OP_JMP | OP_RET_VOID | OP_TRAP => {}
                OP_LOAD_IMM | OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_RET | OP_ALLOCA | OP_RODATA_ADDR => {
                    max_reg_plus1 = max_reg_plus1.max(a_u + 1);
                }
                OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_STORE64 | OP_LOAD8
                | OP_STORE8 | OP_ADD_IMM | OP_FNEG | OP_FSQRT | OP_FABS | OP_I64_TO_F64 | OP_U64_TO_F64
                | OP_F64_TO_I64 | OP_F64_TO_U64 => {
                    max_reg_plus1 = max_reg_plus1.max(a_u + 1).max(b_u + 1);
                }
                OP_BOUNDS_CHK => {
                    max_reg_plus1 = max_reg_plus1.max(a_u + 1);
                    if c == 0 {
                        max_reg_plus1 = max_reg_plus1.max(b_u + 1);
                    }
                }
                OP_CMP_JZ => {
                    max_reg_plus1 = max_reg_plus1.max(a_u + 1);
                    if (c & CMP_FLAG_IMM8) == 0 {
                        max_reg_plus1 = max_reg_plus1.max(b_u + 1);
                    }
                }
                OP_CALL | OP_EXTERN_CALL => {
                    max_reg_plus1 = max_reg_plus1.max(a_u + 1);
                    if c_u > 0 {
                        max_reg_plus1 = max_reg_plus1.max(b_u + c_u);
                    }
                }
                _ => {
                    max_reg_plus1 = max_reg_plus1.max(a_u + 1).max(b_u + 1).max(c_u + 1);
                }
            }

            scratch_code[base + out_pc] = w;
            out_pc += 1;
        }

        // 4. Pinned-aware dense register compaction (1:1 mirror of opt.metal).
        let mut pinned_bits = [0u32; 8];
        let mut used_bits = [0u32; 8];
        for r in 0..(fn_meta.param_count as usize).min(256) {
            set_bit(&mut pinned_bits, r);
            set_bit(&mut used_bits, r);
        }
        for pc in 0..live {
            let (op, a, b, c, _imm) = decode_insn(scratch_code[base + pc]);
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
                | OP_F64_TO_I64 | OP_F64_TO_U64 => {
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
                    | OP_F64_TO_I64 | OP_F64_TO_U64 => {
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
        assert!(OPT_SHADER_SRC.contains("kernel void opt_optimize_functions"));
        assert!(OPT_SHADER_SRC.contains("kernel void opt_pack_and_patch_calls"));
        assert!(!OPT_SHADER_SRC.contains("k--"), "opt.metal must not use backwards k-- loops");
    }

    #[test]
    fn test_opt_fib_fuses_cmp_jz_add_imm_and_matches_vm_and_jit() {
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

        assert!(
            opt.code.len() <= 8,
            "expected fib to shrink from 12 -> <=8 insns, got {}:\n{}",
            opt.code.len(),
            vm::disassemble(&opt)
        );
        assert!(opt.code.iter().any(|&w| (w & 0xFF) as u8 == OP_CMP_JZ), "expected OP_CMP_JZ fusion");
        assert!(opt.code.iter().any(|&w| (w & 0xFF) as u8 == OP_ADD_IMM), "expected OP_ADD_IMM fusion");

        let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
        for n in [0, 1, 2, 5, 10, 20] {
            let expected = vm::execute(&prog, "fib", &[n]).unwrap();
            let got_vm = vm::execute(&opt, "fib", &[n]).unwrap();
            let got_jit = jit.call("fib", &[n]).unwrap();
            assert_eq!(got_vm, expected, "VM mismatch at fib({})", n);
            assert_eq!(got_jit, expected, "ARM64 JIT mismatch at fib({})", n);
        }
    }

    #[test]
    fn test_opt_const_fold_bounds_elim_mov_fold_and_call_reloc() {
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
        // caller(x): calls helper(x) with constant-index bounds check eliminated
        let caller = vec![
            encode_insn(OP_LOAD_IMM, 1, 0, 0, 2),
            encode_insn(OP_BOUNDS_CHK, 1, 0, 1, 16), // 2 <u 16 -> eliminated!
            encode_insn(OP_MOV, 2, 0, 0, 0),
            encode_insn(OP_CALL, 3, 2, 1, 0), // old pc of helper = 0
            encode_insn(OP_MOV, 1, 3, 0, 0),
            encode_insn(OP_RET, 1, 0, 0, 0),
        ];
        let prog = make_prog(vec![("helper", 1, 10, helper), ("caller", 1, 8, caller)]);
        let opt = optimize_cpu_reference(&prog);

        assert!(opt.functions[0].code_len <= 2, "helper should fold down to ADD_IMM + RET:\n{}", vm::disassemble(&opt));
        assert!(
            opt.functions[0].max_regs <= 8,
            "helper max_regs should stay in hardware regs <=8, got {}",
            opt.functions[0].max_regs
        );
        assert!(!opt.code.iter().any(|&w| (w & 0xFF) as u8 == OP_BOUNDS_CHK), "const bounds check must be eliminated");

        let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
        for x in [-10, 0, 25, 1000] {
            assert_eq!(vm::execute(&opt, "caller", &[x]).unwrap(), x + 17);
            assert_eq!(jit.call("caller", &[x]).unwrap(), x + 17);
        }
    }
}
