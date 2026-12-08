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

mod analysis;
mod inline_pass;
mod pass_alu;
mod pass_alu_bin;
mod pass_cfg;
mod pass_loop_ext;
mod pass_loop_sr;
mod pass_mem;
mod pass_post_cfg;
mod pass_post_v14;
mod pass_post_v14_cfg;
mod pass_post_v15;
mod pass_post_v16;
mod pass_regalloc;
mod pass_slice_promo;
mod pass_sroa;
mod pass_sroa_multi;
mod post_helpers;
mod state;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_v11;
#[cfg(test)]
mod tests_v16;
#[cfg(test)]
mod tests_v6;

/// Concatenated modular Metal shader source for the GPU MIR optimizer.
pub const OPT_SHADER_SRC: &str = concat!(
    include_str!("../shaders/opt/defs.metal"),
    "\n",
    include_str!("../shaders/opt/inline_pass.metal"),
    "\n",
    include_str!("../shaders/opt/analysis.metal"),
    "\n",
    include_str!("../shaders/opt/state.metal"),
    "\n",
    include_str!("../shaders/opt/post_helpers.metal"),
    "\n",
    include_str!("../shaders/opt/pass_loop_sr.metal"),
    "\n",
    include_str!("../shaders/opt/pass_loop_ext.metal"),
    "\n",
    include_str!("../shaders/opt/pass_sroa_multi.metal"),
    "\n",
    include_str!("../shaders/opt/pass_sroa.metal"),
    "\n",
    include_str!("../shaders/opt/pass_post_v14.metal"),
    "\n",
    include_str!("../shaders/opt/pass_post_v14_cfg.metal"),
    "\n",
    include_str!("../shaders/opt/pass_post_v16.metal"),
    "\n",
    include_str!("../shaders/opt/pass_post_v15.metal"),
    "\n",
    include_str!("../shaders/opt/pass_slice_promo.metal"),
    "\n",
    include_str!("../shaders/opt/pass_alu_bin.metal"),
    "\n",
    include_str!("../shaders/opt/pass_alu.metal"),
    "\n",
    include_str!("../shaders/opt/pass_mem_cfg.metal"),
    "\n",
    include_str!("../shaders/opt/pass_post_cfg.metal"),
    "\n",
    include_str!("../shaders/opt/pass_regalloc.metal"),
    "\n",
    include_str!("../shaders/opt/kernel.metal"),
);
pub const OPT_KERNELS: &[&str] =
    &["opt_measure_inline", "opt_expand_inline", "opt_optimize_functions", "opt_pack_and_patch_calls"];

const OPT_MAX_FN_INSNS: usize = 2048;
const OPT_MAX_INLINE_CALLEE: usize = 32;
const OPT_MAX_INLINE_ACYCLIC_CALLEE: usize = 44;
const OPT_MAX_INLINE_FN_INSNS: usize = 1900;
const OPT_TRE_SLACK: usize = 12;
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

pub use inline_pass::has_inlineable_leaf_call;

/// Optimize a `CompiledProgram` completely on the Metal GPU using `OPT_KERNELS` + `SCAN_KERNELS`.
/// Runs a 2nd GPU inline+optimize round automatically when Round 1 turns a callee into an inlineable leaf
/// (e.g. `partition` after inlining `swap`, or `Vec3::add/sub/len` after inlining `Vec3::new/dot`).
pub fn optimize_on_ctx(ctx: &MetalContext, prog: &CompiledProgram) -> Result<(CompiledProgram, f64), String> {
    let (mut cur, mut total_ms) = optimize_on_ctx_round(ctx, prog)?;
    for _round in 1..4 {
        let metas: Vec<OptFnMeta> = cur
            .functions
            .iter()
            .map(|f| OptFnMeta {
                old_pc: f.pc,
                old_len: f.code_len,
                param_count: f.param_count,
                old_max_regs: f.max_regs,
            })
            .collect();
        if !inline_pass::has_inlineable_leaf_call(&cur.code, &metas) {
            break;
        }
        let (next, ms) = optimize_on_ctx_round(ctx, &cur)?;
        cur = next;
        total_ms += ms;
    }
    Ok((cur, total_ms))
}

fn optimize_on_ctx_round(ctx: &MetalContext, prog: &CompiledProgram) -> Result<(CompiledProgram, f64), String> {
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
    let mut cur = optimize_cpu_round(prog);
    for _round in 1..4 {
        let metas: Vec<OptFnMeta> = cur
            .functions
            .iter()
            .map(|f| OptFnMeta {
                old_pc: f.pc,
                old_len: f.code_len,
                param_count: f.param_count,
                old_max_regs: f.max_regs,
            })
            .collect();
        if !inline_pass::has_inlineable_leaf_call(&cur.code, &metas) {
            break;
        }
        cur = optimize_cpu_round(&cur);
    }
    cur
}

fn optimize_cpu_round(prog: &CompiledProgram) -> CompiledProgram {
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
        let (el, ec) = inline_pass::measure_inline_one_fn(&prog.code, &metas, fid);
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
        exp_metas[fid] = inline_pass::expand_inline_one_fn(&prog.code, &metas, &exp_lens, &exp_pcs, &mut exp_code, fid);
    }

    // Pass O1: Optimize each function independently
    let mut scratch_code = exp_code;
    let mut new_lens = vec![0u32; num_fns];
    let mut new_max_regs = vec![0u32; num_fns];
    for fid in 0..num_fns {
        let (nl, nmr) = optimize_one_fn(&mut scratch_code, exp_metas[fid]);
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
                if let Some(cid) = inline_pass::find_fn_by_pc(&exp_metas, old_target) {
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

fn optimize_one_fn(scratch_code: &mut [u64], fn_meta: OptFnMeta) -> (u32, u32) {
    use analysis::OptIterState;
    use inline_pass::{clr_bit, is_bit, set_bit};

    let base = fn_meta.old_pc as usize;
    let mut n = fn_meta.old_len as usize;
    if n == 0 || n > OPT_MAX_FN_INSNS {
        return (fn_meta.old_len, fn_meta.old_max_regs);
    }
    let scratch_cap = n + OPT_TRE_SLACK;

    let mut st = OptIterState::new();
    // 1. Mark basic-block leaders & actual branch targets, and single-def constants.
    let mut def_cnt = [0u8; OPT_TRACK_REGS];
    set_bit(&mut st.leader_bits, 0);
    set_bit(&mut st.target_bits, 0);
    st.backedge_to_0 = false;
    for pc in 0..n {
        let (op, _a, _b, _c, imm) = decode_insn(scratch_code[base + pc]);
        if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
            let t = (pc as i32) + imm;
            if t >= 0 && (t as usize) < n {
                if t == 0 {
                    st.backedge_to_0 = true;
                }
                set_bit(&mut st.leader_bits, t as usize);
                set_bit(&mut st.target_bits, t as usize);
            }
            if pc + 1 < n {
                set_bit(&mut st.leader_bits, pc + 1);
            }
        } else if matches!(op, OP_RET | OP_RET_VOID | OP_TRAP) && pc + 1 < n {
            set_bit(&mut st.leader_bits, pc + 1);
        }
    }
    st.entry_end_pc = n;
    for pc in 1..n {
        if is_bit(&st.leader_bits, pc) {
            st.entry_end_pc = pc;
            break;
        }
    }
    for r in 0..OPT_TRACK_REGS {
        def_cnt[r] = if (r as u32) < fn_meta.param_count { 2 } else { 0 };
    }
    for pc in 0..n {
        let w = scratch_code[base + pc];
        let (op, a, _, c, imm) = decode_insn(w);
        if op == OP_LOAD_HI32 {
            if (a as usize) < OPT_TRACK_REGS {
                def_cnt[a as usize] = 2;
                clr_bit(&mut st.single_const_bits, a as usize);
            }
            continue;
        }
        if op == OP_LDP64 {
            if (a as usize) < OPT_TRACK_REGS {
                def_cnt[a as usize] = 2;
                clr_bit(&mut st.single_const_bits, a as usize);
            }
            if (c as usize) < OPT_TRACK_REGS {
                def_cnt[c as usize] = 2;
                clr_bit(&mut st.single_const_bits, c as usize);
            }
            continue;
        }
        if let Some(dr) = analysis::insn_def(w) {
            let dru = dr as usize;
            if dru < OPT_TRACK_REGS {
                if def_cnt[dru] == 0 && op == OP_LOAD_IMM && imm >= 0 {
                    def_cnt[dru] = 1;
                    set_bit(&mut st.single_const_bits, dru);
                    st.single_const_val[dru] = imm as u64;
                } else {
                    def_cnt[dru] = 2;
                    clr_bit(&mut st.single_const_bits, dru);
                }
            }
        }
    }

    // 2. Run 3 optimization iterations.
    for iter_idx in 0..3 {
        st.iter_idx = iter_idx;
        if iter_idx == 1 && fn_meta.param_count > 0 {
            let new_n = pass_slice_promo::pass_slice_header_promo(scratch_code, base, n, scratch_cap, fn_meta);
            if new_n != n {
                n = new_n;
                st.leader_bits.fill(0);
                st.target_bits.fill(0);
                set_bit(&mut st.leader_bits, 0);
                set_bit(&mut st.target_bits, 0);
                st.backedge_to_0 = false;
                for pc in 0..n {
                    let (op, _, _, _, imm) = decode_insn(scratch_code[base + pc]);
                    if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
                        let t = (pc as i32) + imm;
                        if t >= 0 && (t as usize) < n {
                            if t == 0 {
                                st.backedge_to_0 = true;
                            }
                            set_bit(&mut st.leader_bits, t as usize);
                            set_bit(&mut st.target_bits, t as usize);
                        }
                        if pc + 1 < n {
                            set_bit(&mut st.leader_bits, pc + 1);
                        }
                    } else if matches!(op, OP_RET | OP_RET_VOID | OP_TRAP) && pc + 1 < n {
                        set_bit(&mut st.leader_bits, pc + 1);
                    }
                }
                st.entry_end_pc = n;
                for pc in 1..n {
                    if is_bit(&st.leader_bits, pc) {
                        st.entry_end_pc = pc;
                        break;
                    }
                }
            }
        }
        analysis::count_uses(scratch_code, base, n, &st.leader_bits, &mut st.use_cnt);
        st.last_def_pc.fill(0);
        for q in 0..n {
            let qw = scratch_code[base + q];
            let (qop, qa, _, qc, _) = decode_insn(qw);
            if qop == OP_LOAD_HI32 {
                if (qa as usize) < OPT_TRACK_REGS {
                    st.last_def_pc[qa as usize] = (q + 1) as u16;
                }
            } else if qop == OP_LDP64 {
                if (qa as usize) < OPT_TRACK_REGS {
                    st.last_def_pc[qa as usize] = (q + 1) as u16;
                }
                if (qc as usize) < OPT_TRACK_REGS {
                    st.last_def_pc[qc as usize] = (q + 1) as u16;
                }
            } else if let Some(dr) = analysis::insn_def(qw) {
                if (dr as usize) < OPT_TRACK_REGS {
                    st.last_def_pc[dr as usize] = (q + 1) as u16;
                }
            }
        }
        st.entry_chk_cnt = 0;
        st.clear_forward_state();
        st.last_mul_dst = 0;
        st.last_mul_b = 0;
        st.last_mul_c = 0;

        let mut pc = 0usize;
        while pc < n {
            if is_bit(&st.target_bits, pc) {
                st.clear_forward_state();
                // Guarded do-while loop header BCE re-seeding:
                // If fallthrough from `pc - 1` proves `x <u y` AND every branch targeting `pc`
                // is `CMP_JZ(x, y, LT | UNSIGNED | JNZ) -> pc`, then `x <u y` holds on ALL incoming paths!
                if pc > 0 {
                    let (pop, pa, pb, pc_fl, _) = decode_insn(scratch_code[base + pc - 1]);
                    if pop == OP_CMP_JZ
                        && (pc_fl & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ | CMP_FLAG_IMM8)) == 0
                        && (pc_fl & CMP_FLAG_UNSIGNED) != 0
                        && (pc_fl & 7) == CMP_COND_LT
                    {
                        let mut has_back = false;
                        let mut all_match = true;
                        for q in 0..n {
                            let (qop, qa, qb, qc, qimm) = decode_insn(scratch_code[base + q]);
                            if matches!(qop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ)
                                && (q as i32) + qimm == (pc as i32)
                            {
                                if qop == OP_CMP_JZ && qa == pa && qb == pb && qc == (pc_fl | CMP_FLAG_JNZ) {
                                    has_back = true;
                                } else {
                                    all_match = false;
                                    break;
                                }
                            }
                        }
                        if has_back && all_match {
                            st.mem.record_chk(pa, 0, pb, 0, 0);
                        }
                    }
                }
            }

            let mut w = scratch_code[base + pc];
            let (op, mut a, mut b, mut c, mut imm) = decode_insn(w);
            if op == OP_NOP {
                pc += 1;
                continue;
            }
            st.prev_mul_pc = st.last_mul_pc;
            st.prev_mul_dst = st.last_mul_dst;
            st.prev_mul_b = st.last_mul_b;
            st.prev_mul_c = st.last_mul_c;
            st.last_mul_pc = u32::MAX;
            let mod_stamp = (pc + 1) as u16;

            let mut pc_jumped = false;
            if !pass_alu::step_alu(
                scratch_code,
                base,
                n,
                &mut pc,
                op,
                &mut a,
                &mut b,
                &mut c,
                &mut imm,
                &mut w,
                mod_stamp,
                &mut st,
            ) && !pass_mem::step_mem(scratch_code, base, pc, op, a, b, c, imm, mod_stamp, &mut st)
            {
                pc_jumped = pass_cfg::step_cfg(scratch_code, base, n, &mut pc, op, a, b, c, imm, w, mod_stamp, &mut st);
            }
            if !pc_jumped {
                pc += 1;
            }
        }

        pass_cfg::pass_dce(scratch_code, base, n, &mut st);
    }

    let (live, max_reg, early) = pass_post_cfg::pass_post_cfg(scratch_code, base, n, fn_meta, &mut st);
    if early {
        return (live as u32, max_reg);
    }
    let final_max_regs = pass_regalloc::pass_regalloc(scratch_code, base, live, max_reg, fn_meta);
    (live as u32, final_max_regs)
}
