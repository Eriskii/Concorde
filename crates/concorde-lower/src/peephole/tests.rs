use concorde_codegen::ir::{LPAD_CATCH, Op};
use concorde_codegen::opcodes::*;
use concorde_codegen::strip::Funcs;

use super::classify::{exact_can_forward, gpr_cons_a_kind, gpr_cons_b_kind, gpr_fwd_prod_kind, target_block_of};
use super::regalloc::optimize_ops;
use super::{NOP, Scratch, compute_may_unwind, is_scratch_tag, strip_fn_pads};

fn collect_referenced_blocks(ops: &[Op], out: &mut Vec<u32>) {
    out.clear();
    for op in ops {
        if let Some(bid) = target_block_of(op) {
            out.push(bid);
        }
    }
    out.sort_unstable();
    out.dedup();
}

/// Pure slice implementation of whole-program bottom-up `nounwind` LSDA pruning (unit-testable without `MetalContext`).
pub(crate) fn prune_nounwind_lsdas_slice(ops: &mut [Op], plan: &mut Funcs) -> usize {
    let n_ops = ops.len();
    let nf = plan.starts.len();
    if nf == 0 || !plan.live.iter().zip(&plan.pads).any(|(&l, &p)| l && p) {
        return 0;
    }
    let may_unwind = compute_may_unwind(ops, plan);
    let mut pruned = 0usize;
    for r in 0..nf {
        if !plan.live[r] || !plan.pads[r] {
            continue;
        }
        let (s, e) = (plan.starts[r] as usize, plan.end(r, n_ops) as usize);
        if !strip_fn_pads(&mut ops[s..e], &plan.of_id, nf, &may_unwind) {
            plan.pads[r] = false;
            pruned += 1;
        }
    }
    pruned
}


fn op(code: u8, ty: u8, d: u32, a: u32, b: u32) -> Op { Op { code, ty, flags: 0, d, a, b } }
fn opf(code: u8, ty: u8, flags: u16, d: u32, a: u32, b: u32) -> Op { Op { code, ty, flags, d, a, b } }
fn pro(sz: u32) -> Op { op(OP_PROLOGUE, TY_I64, 0, sz, 0) }
fn prm(i: u16, ty: u8, d: u32) -> Op { opf(OP_PARAM, ty, i, d, 0, 0) }
fn kn(ty: u8, d: u32, v: u32) -> Op { op(OP_CONST, ty, d, v, 0) }
fn cp(ty: u8, d: u32, a: u32) -> Op { op(OP_COPY, ty, d, a, 0) }
fn call(f: u32) -> Op { op(OP_CALL, TY_I64, 0, f, 0) }
fn ret() -> Op { op(OP_RET, TY_I8, 0, 0, 0) }
fn reti(ty: u8, a: u32) -> Op { op(OP_RETI, ty, 0, a, 0) }
fn ca(flags: u16) -> u16 { unpack_ca(flags) as u16 }
fn cb(flags: u16) -> u16 { unpack_cb(flags) as u16 }
fn fd(flags: u16) -> u16 { unpack_fd(flags) as u16 }
fn opt(sc: &mut Scratch, ops: &mut [Op]) -> usize { optimize_ops(sc, ops, &mut [], 0, false, true, false, None) }
fn opt_b(sc: &mut Scratch, ops: &mut [Op], blocks: &mut [u32], fn_start: usize) -> usize {
    optimize_ops(sc, ops, blocks, fn_start, false, true, false, None)
}

#[test]
fn peephole_propagates_copies_folds_addi_dces_and_compacts_nops_with_block_remap() {
    let mut sc = Scratch::default();
    let mut ops = vec![
        pro(64), prm(0, TY_I64, 16), cp(TY_I64, 24, 16), kn(TY_I64, 32, 7),
        op(OP_ADD, TY_I64, 40, 24, 32), reti(TY_I64, 40),
    ];
    let mut blocks = vec![101u32, 105, 106];
    assert_eq!(opt_b(&mut sc, &mut ops, &mut blocks, 100), 4);
    assert_eq!(blocks, vec![101, 103, 104]);
    assert_eq!((ops[2].code, ops[2].d, ops[2].a, ops[2].b), (OP_ADDI, 40, 16, 7));
    assert_eq!((ops[3].code, ops[3].a), (OP_RETI, 40));
}

#[test]
fn peephole_coalesces_destination_copy_into_loop_increment() {
    let mut sc = Scratch::default();
    let mut ops = vec![pro(48), prm(0, TY_I64, 16), op(OP_ADDI, TY_I64, 24, 16, 1), cp(TY_I64, 16, 24), reti(TY_I64, 16)];
    assert_eq!(opt(&mut sc, &mut ops), 4);
    assert_eq!((ops[2].code, ops[2].d, ops[2].a, ops[2].b), (OP_ADDI, 16, 16, 1));
    assert_eq!((ops[3].code, ops[3].a, ops[3].flags & 7, ops[0].flags, ops[0].a), (OP_RETI, 16, 1, 4, 0));
}

#[test]
fn peephole_preserves_frameaddr_escaped_slots() {
    let mut sc = Scratch::default();
    let mut ops = vec![
        pro(112), kn(TY_I64, 16, 42), kn(TY_I64, 72, 99),
        op(OP_FRAMEADDR, TY_PTR, 80, 16, 0), op(OP_LOAD, TY_I64, 88, 80, 0), reti(TY_I64, 88),
    ];
    assert_eq!(opt(&mut sc, &mut ops), 6);
    assert_eq!((ops[0].flags, ops[1], ops[2]), (0, kn(TY_I64, 16, 42), kn(TY_I64, 72, 99)));
    assert!(has_dead_d(ops[3].flags) && has_dead_d(ops[4].flags));
}

#[test]
fn reg_cache_x12_x15_stamps_fd_reg_only_ca_cb_and_resets_on_clobbers() {
    let mut sc = Scratch::default();
    let mut ops = vec![
        pro(80), prm(0, TY_PTR, 16), op(OP_LOAD, TY_I64, 24, 16, 0), op(OP_ADD, TY_I64, 32, 24, 16),
        op(OP_STORE, TY_I64, 16, 32, 0), op(OP_ADDI, TY_I64, 40, 24, 5), op(OP_TLSADDR, TY_PTR, 48, 0, 0),
        op(OP_ADD, TY_I64, 56, 40, 48), reti(TY_I64, 56),
    ];
    assert_eq!(opt(&mut sc, &mut ops), 9);
    assert_eq!((ops[0].flags, fd(ops[1].flags), ca(ops[2].flags), fd(ops[2].flags)), (0, 1, 1, 2));
    assert!(ops[1].flags & FLAG_REG_ONLY_D != 0 && ops[2].flags & FLAG_REG_ONLY_D != 0);
    assert_eq!((ca(ops[3].flags), cb(ops[3].flags), ops[3].flags & FLAG_DEAD_D != 0), (2, 1, true));
    assert_eq!((cb(ops[4].flags), ca(ops[5].flags), fd(ops[5].flags), ops[5].flags & FLAG_REG_ONLY_D), (1, 2, 0, 0));
    assert_eq!((ca(ops[7].flags), cb(ops[7].flags)), (0, 0));
}

#[test]
fn reg_cache_pins_reg_only_values_against_eviction_and_guards_block_heads() {
    let mut sc = Scratch::default();
    let mut ops = vec![
        pro(128), prm(0, TY_PTR, 16), prm(1, TY_I64, 24), prm(2, TY_I64, 32), prm(3, TY_I64, 40),
        op(OP_LOAD, TY_I64, 48, 16, 0), op(OP_MUL, TY_I64, 56, 24, 32), op(OP_MUL, TY_I64, 64, 40, 48),
        op(OP_MUL, TY_I64, 72, 16, 24), op(OP_MUL, TY_I64, 80, 32, 40), op(OP_ADD, TY_I64, 88, 56, 64),
        op(OP_ADD, TY_I64, 96, 72, 80), op(OP_ADD, TY_I64, 104, 88, 96), op(OP_ADD, TY_I64, 112, 104, 48),
        reti(TY_I64, 112),
    ];
    assert_eq!(opt(&mut sc, &mut ops), 15);
    assert_eq!(ops[0].flags, 0);
    for r in 1..=3 {
        assert_eq!((fd(ops[r].flags), ops[r].flags & FLAG_REG_ONLY_D != 0), (r as u16, true));
    }
    assert_eq!((fd(ops[4].flags), ops[4].flags & FLAG_REG_ONLY_D != 0, has_dead_d(ops[4].flags)), (13, true, false));
    assert_eq!((fd(ops[5].flags), ops[5].flags & FLAG_REG_ONLY_D, ca(ops[8].flags), cb(ops[8].flags), ca(ops[9].flags), cb(ops[9].flags)), (0, 0, 1, 2, 3, 13));
}

#[test]
fn fuse_icmp_jmp_fuses_and_inverts_all_comparisons_and_ptr_ty() {
    let mut sc = Scratch::default();
    for (ic, ty, jc, wc, wty, wa, wb) in [
        (OP_ICMP_EQ, TY_I64, OP_JMPZ, OP_JMP_NE, TY_I64, 16, 24),
        (OP_ICMP_NE, TY_PTR, OP_JMPZ, OP_JMP_EQ, TY_I64, 16, 24),
        (OP_ICMP_ULT, TY_I64, OP_JMPZ, OP_JMP_ULE, TY_I64, 24, 16),
        (OP_ICMP_ULE, TY_I32, OP_JMPZ, OP_JMP_ULT, TY_I32, 24, 16),
        (OP_ICMP_SLT, TY_I64, OP_JMPZ, OP_JMP_SLE, TY_I64, 24, 16),
        (OP_ICMP_SLE, TY_I64, OP_JMPZ, OP_JMP_SLT, TY_I64, 24, 16),
        (OP_ICMP_ULT, TY_PTR, OP_JMPNZ, OP_JMP_ULT, TY_I64, 16, 24),
    ] {
        let mut ops = vec![pro(64), prm(0, ty, 16), prm(1, ty, 24), op(ic, ty, 32, 16, 24), op(jc, TY_I8, 0, 32, 7), ret()];
        let mut blocks = vec![5];
        assert_eq!(opt_b(&mut sc, &mut ops, &mut blocks, 0), 5);
        assert_eq!((ops[3].code, ops[3].ty, ops[3].d, ops[3].a, ops[3].b, blocks), (wc, wty, 7, wa, wb, vec![4]));
    }
}

#[test]
fn frameless_leaf_promotes_multi_arg_and_narrow_param_leaves_and_rejects_calls() {
    let mut sc = Scratch::default();
    let mut leaf = vec![pro(192), prm(0, TY_PTR, 16), op(OP_LOAD, TY_I64, 24, 16, 8), reti(TY_I64, 24)];
    assert_eq!(opt(&mut sc, &mut leaf), 4);
    assert_eq!((leaf[0].flags, leaf[0].a, leaf[3].flags & 7), (4, 0, 1));

    let mut with_call = vec![pro(192), call(3), ret()];
    let _ = opt(&mut sc, &mut with_call);
    assert_eq!((with_call[0].flags, with_call[2].flags), (0, 0));

    let mut three_param = vec![
        pro(192), prm(0, TY_I64, 16), prm(1, TY_I64, 24), prm(2, TY_I8, 32),
        op(OP_ADD, TY_I64, 40, 16, 24), opf(OP_ZEXT, TY_I64, TY_I8 as u16, 48, 32, 0),
        op(OP_ADD, TY_I64, 56, 40, 48), reti(TY_I64, 56),
    ];
    let _ = opt(&mut sc, &mut three_param);
    assert_eq!((three_param[0].flags, three_param[0].a, three_param[7].flags & 7), (4, 0, 1));
    for k in 1..=3 {
        assert_eq!((fd(three_param[k].flags), three_param[k].flags & FLAG_REG_ONLY_D != 0), (k as u16, true));
    }
}

#[test]
fn callee_saved_x19_x22_pins_hot_loop_and_call_crossing_slots_cleanly() {
    let mut sc = Scratch::default();
    let mut loop2 = vec![
        pro(64), prm(0, TY_I64, 16), kn(TY_I64, 24, 0), op(OP_JMP_EQ, TY_I64, 1, 16, 24),
        call(7), op(OP_ADDOVF_U, TY_I64, 32, 24, 16), cp(TY_I64, 24, 32),
        op(OP_ADDI, TY_I64, 16, 16, 1), op(OP_BR, TY_I8, 0, 0, 0), reti(TY_I64, 24),
    ];
    assert_eq!(opt_b(&mut sc, &mut loop2, &mut [3, 9], 0), 10);
    assert_eq!((loop2[0].flags, loop2[0].a, loop2[9].flags & 7), (5, 80, 2));
    let (i_reg, s_reg) = (fd(loop2[1].flags), fd(loop2[2].flags));
    assert!((4..=5).contains(&i_reg) && (4..=5).contains(&s_reg) && i_reg != s_reg);
    assert!(loop2[1].flags & FLAG_REG_ONLY_D != 0 && loop2[2].flags & FLAG_REG_ONLY_D != 0);
    assert_eq!((ca(loop2[5].flags), cb(loop2[5].flags), ca(loop2[9].flags)), (s_reg, i_reg, s_reg));

    let mut big = vec![pro(4096), prm(0, TY_I64, 16), call(1), op(OP_ADDI, TY_I64, 16, 16, 1), op(OP_ADD, TY_I64, 24, 16, 16), reti(TY_I64, 24)];
    let _ = opt(&mut sc, &mut big);
    assert_eq!((big[0].ty, big[0].flags, big[0].a, big[5].flags & 7, fd(big[1].flags)), (TY_PTR, 3, 4112, 2, 4));

    let mut tc = vec![pro(64), prm(0, TY_I64, 16), call(1), op(OP_ADDI, TY_I64, 16, 16, 1), op(OP_ADD, TY_I64, 24, 16, 16), op(OP_TAILCALL, TY_I64, 0, 2, 0)];
    let _ = opt(&mut sc, &mut tc);
    assert_eq!(tc[0].flags, 0);
}

#[test]
fn collect_referenced_blocks_tracks_branches_and_landing_pads_and_tail_nop_compaction() {
    let mut ops = vec![
        op(OP_PROLOGUE, TY_I64, 1, 64, 0), prm(0, TY_I64, 16), cp(TY_I64, 24, 16), kn(TY_I64, 32, 1),
        op(OP_ICMP_EQ, TY_I64, 40, 24, 32), op(OP_JMPZ, TY_I8, 0, 40, 10),
        op(OP_CALL, TY_I64, 0, 5, (11 + 1) | LPAD_CATCH), op(OP_BR, TY_I8, 0, 12, 0), ret(),
    ];
    let mut bids = Vec::new();
    collect_referenced_blocks(&ops, &mut bids);
    assert_eq!(bids, vec![10, 11, 12]);
    let mut bops = vec![57u32, 58, 58];
    let mut sc = Scratch::default();
    ops[0].d = 0;
    let new_len = opt_b(&mut sc, &mut ops, &mut bops, 50);
    ops[new_len..].fill(NOP);
    assert!(new_len < ops.len() && ops[new_len..].iter().all(|o| o.code == OP_NOP));
    let shift = (ops.len() - new_len) as u32;
    assert_eq!(bops, vec![57 - shift, 58 - shift, 58 - shift]);
}

#[test]
fn prune_nounwind_lsdas_strips_nounwind_calls_and_preserves_unwinding_paths() {
    let mut ops = vec![
        pro(32), ret(),
        pro(32), call(0), ret(),
        pro(32), op(OP_CALL, TY_I64, 0, 1, 8), ret(),
        pro(32), op(OP_CALLEXT, TY_I64, 0, 0, 0), ret(),
        pro(32), call(3), ret(),
        pro(32), op(OP_CALL, TY_I64, 0, 1, 10), op(OP_CALL, TY_I64, 0, 4, 11), ret(),
    ];
    let mut plan = Funcs::default();
    plan.starts = vec![0, 2, 5, 8, 11, 14];
    plan.pads = vec![false, false, true, false, false, true];
    plan.live = vec![true; 6];
    plan.words = vec![u32::MAX; 6];
    plan.of_id = vec![0, 1, 2, 3, 4, 5];
    assert_eq!(prune_nounwind_lsdas_slice(&mut ops, &mut plan), 1);
    assert_eq!((ops[6].b, plan.pads[2], ops[15].b, ops[16].b, plan.pads[5]), (0, false, 0, 11, true));
    assert_eq!(compute_may_unwind(&ops, &plan), vec![false, false, false, true, true, true]);
}

#[test]
fn peephole_folds_constant_shifts_within_bitwidth() {
    let mut sc = Scratch::default();
    for (src, dst, ty, amt) in [(OP_SHL, OP_SHLI, TY_I64, 3u32), (OP_LSHR, OP_LSHRI, TY_I32, 7), (OP_ASHR, OP_ASHRI, TY_I64, 63)] {
        let mut ops = vec![pro(64), prm(0, ty, 16), kn(ty, 24, amt), op(src, ty, 32, 16, 24), reti(ty, 32)];
        assert_eq!(opt(&mut sc, &mut ops), 4);
        assert_eq!((ops[2].code, ops[2].a, ops[2].b), (dst, 16, amt));
    }
    let mut bad = vec![pro(64), prm(0, TY_I32, 16), kn(TY_I32, 24, 32), op(OP_SHL, TY_I32, 32, 16, 24), reti(TY_I32, 32)];
    assert_eq!((opt(&mut sc, &mut bad), bad[3].code), (5, OP_SHL));
}

#[test]
fn fold_const_icmp_and_jmp_imm12_handles_rhs_lhs_swaps_and_signed_bounds() {
    let mut sc = Scratch::default();
    let mut tag_eq = vec![pro(64), prm(0, TY_I8, 16), kn(TY_I8, 24, 3), op(OP_ICMP_EQ, TY_I8, 32, 16, 24), op(OP_JMPZ, TY_I8, 0, 32, 7), ret()];
    assert_eq!(opt(&mut sc, &mut tag_eq), 4);
    assert_eq!((tag_eq[2].code, tag_eq[2].flags & 7, tag_eq[2].d, tag_eq[2].a, tag_eq[2].b, cb(tag_eq[2].flags), tag_eq[0].flags), (OP_JMP_NE, 1, 7, 16, 3, 0, 4));

    let mut ptr_null = vec![pro(64), prm(0, TY_PTR, 16), kn(TY_PTR, 24, 0), op(OP_ICMP_EQ, TY_PTR, 32, 24, 16), op(OP_JMPZ, TY_I8, 0, 32, 9), ret()];
    assert_eq!(opt(&mut sc, &mut ptr_null), 4);
    assert_eq!((ptr_null[2].code, ptr_null[2].ty, ptr_null[2].flags & 7, ptr_null[2].d, ptr_null[2].a, ptr_null[2].b), (OP_JMP_NE, TY_I64, 1, 9, 16, 0));

    let mut range_lo = vec![pro(64), prm(0, TY_I64, 16), kn(TY_I64, 24, 10), op(OP_ICMP_ULE, TY_I64, 32, 24, 16), op(OP_JMPZ, TY_I8, 0, 32, 5), ret()];
    assert_eq!(opt(&mut sc, &mut range_lo), 4);
    assert_eq!((range_lo[2].code, range_lo[2].flags & 7, range_lo[2].d, range_lo[2].a, range_lo[2].b), (OP_JMP_ULT, 1, 5, 16, 10));

    let mut s8_neg = vec![pro(64), prm(0, TY_I8, 16), kn(TY_I8, 24, 200), op(OP_ICMP_SLT, TY_I8, 32, 16, 24), reti(TY_I8, 32)];
    assert_eq!((opt(&mut sc, &mut s8_neg), s8_neg[3].flags & 7), (5, 0));

    let mut s8_pos = vec![pro(64), prm(0, TY_I8, 16), kn(TY_I8, 24, 42), op(OP_ICMP_SLT, TY_I8, 32, 16, 24), reti(TY_I8, 32)];
    assert_eq!(opt(&mut sc, &mut s8_pos), 4);
    assert_eq!((s8_pos[2].code, s8_pos[2].flags & 7, s8_pos[2].b, gpr_cons_a_kind(&s8_pos[2]), gpr_cons_b_kind(&s8_pos[2])), (OP_ICMP_SLT, 1, 42, 0, (0, 0)));
}

#[test]
fn peephole_folds_addi_pointer_offsets_into_load_and_store_and_dces_addi() {
    let mut sc = Scratch::default();
    let mut chained = vec![
        pro(64), prm(0, TY_PTR, 16), op(OP_ADDI, TY_I64, 24, 16, 8), op(OP_ADDI, TY_I64, 32, 24, 16),
        op(OP_LOAD, TY_I64, 40, 32, 8), op(OP_STORE, TY_I64, 24, 40, 24), reti(TY_I64, 40),
    ];
    assert_eq!(opt(&mut sc, &mut chained), 5);
    assert_eq!((chained[2].code, chained[2].a, chained[2].b, chained[3].code, chained[3].d, chained[3].b, chained[0].flags), (OP_LOAD, 16, 32, OP_STORE, 16, 32, 4));

    let mut clobbered = vec![pro(64), prm(0, TY_PTR, 16), op(OP_ADDI, TY_I64, 24, 16, 8), op(OP_ADDI, TY_I64, 16, 16, 16), op(OP_LOAD, TY_I64, 32, 24, 0), reti(TY_I64, 32)];
    assert_eq!(opt(&mut sc, &mut clobbered), 6);
    assert_eq!((clobbered[4].code, clobbered[4].a, clobbered[4].b), (OP_LOAD, 24, 0));

    for bad_off in [4u32, 32768] {
        let mut ops = vec![pro(64), prm(0, TY_PTR, 16), op(OP_ADDI, TY_I64, 24, 16, bad_off), op(OP_LOAD, TY_I64, 32, 24, 0), reti(TY_I64, 32)];
        assert_eq!((opt(&mut sc, &mut ops), ops[3].code, ops[3].a, ops[3].b), (5, OP_LOAD, 24, 0));
    }
}

#[test]
fn peephole_fuses_ptridx_and_load_into_load_idx_frameless_leaf() {
    let mut sc = Scratch::default();
    let mut fused = vec![pro(64), prm(0, TY_PTR, 16), prm(1, TY_I64, 24), opf(OP_PTRIDX, TY_I64, 3, 32, 16, 24), op(OP_LOAD, TY_I64, 40, 32, 0), reti(TY_I64, 40)];
    assert_eq!(opt(&mut sc, &mut fused), 5);
    assert_eq!((fused[3].code, fused[3].ty, fused[3].flags & 7, fused[3].d, fused[3].a, fused[3].b), (OP_LOAD_IDX, TY_I64, 3, 40, 16, 24));
    assert!(ca(fused[3].flags) != 0 && cb(fused[3].flags) != 0 && (fused[0].flags, fused[4].flags & 7) == (4, 1));

    for (ty, sh, off) in [(TY_I128, 4u16, 0u32), (TY_I64, 3, 8)] {
        let mut ops = vec![pro(96), prm(0, TY_PTR, 16), prm(1, TY_I64, 24), opf(OP_PTRIDX, TY_I64, sh, 32, 16, 24), op(OP_LOAD, ty, 48, 32, off), reti(ty, 48)];
        assert_eq!((opt(&mut sc, &mut ops), ops[4].code), (6, OP_LOAD));
    }
    let mut clobbered = vec![
        pro(64), prm(0, TY_PTR, 16), prm(1, TY_I64, 24), opf(OP_PTRIDX, TY_I64, 3, 32, 16, 24),
        op(OP_ADDI, TY_I64, 24, 24, 1), op(OP_LOAD, TY_I64, 40, 32, 0), op(OP_ADD, TY_I64, 48, 40, 24), reti(TY_I64, 48),
    ];
    assert_eq!((opt(&mut sc, &mut clobbered), clobbered[5].code), (8, OP_LOAD));
}

#[test]
fn peephole_fuses_ptridx_and_store_into_store_idx_with_ca_cb_and_guards() {
    let mut sc = Scratch::default();
    let mut fused = vec![
        pro(96), prm(0, TY_PTR, 16), prm(1, TY_I64, 24), prm(2, TY_I64, 32),
        opf(OP_PTRIDX, TY_I64, 3, 40, 16, 24), op(OP_ADDI, TY_I64, 48, 32, 1), op(OP_STORE, TY_I64, 40, 48, 0), reti(TY_I64, 48),
    ];
    assert_eq!(opt(&mut sc, &mut fused), 7);
    assert_eq!((fused[5].code, fused[5].ty, fused[5].flags & 7, fused[5].d, fused[5].a, fused[5].b), (OP_STORE_IDX, TY_I64, 3, 16, 48, 24));
    assert!(cb(fused[5].flags) != 0 && ca(fused[5].flags) != 0 && fd(fused[5].flags) != 0);
    assert_eq!((fused[5].flags & FLAG_REG_ONLY_D, has_dead_d(fused[5].flags), fused[2].flags & FLAG_REG_ONLY_D != 0, fused[0].flags, fused[0].a), (0, false, true, 4, 0));

    let mut mismatched = vec![pro(96), prm(0, TY_PTR, 16), prm(1, TY_I64, 24), prm(2, TY_I64, 32), opf(OP_PTRIDX, TY_I64, 4, 40, 16, 24), op(OP_STORE, TY_I64, 40, 32, 0), ret()];
    assert_eq!(opt(&mut sc, &mut mismatched), 6);
    assert_eq!((mismatched[4].code, mismatched[4].flags & 7, fd(mismatched[4].flags), mismatched[2].flags & FLAG_REG_ONLY_D, mismatched[0].flags), (OP_STORE_IDX, 4, 0, 0, 0));

    let mut store_loop = vec![
        pro(96), prm(0, TY_PTR, 16), prm(1, TY_I64, 24), kn(TY_I64, 32, 0),
        opf(OP_PTRIDX, TY_I64, 3, 40, 16, 32), op(OP_STORE, TY_I64, 40, 32, 0),
        op(OP_ADDI, TY_I64, 32, 32, 1), op(OP_JMP_ULT, TY_I64, 0, 32, 24), op(OP_LOAD, TY_I64, 48, 16, 0), reti(TY_I64, 48),
    ];
    assert_eq!(opt_b(&mut sc, &mut store_loop, &mut [4], 0), 9);
    assert_eq!((store_loop[4].code, store_loop[4].flags & 7), (OP_STORE_IDX, 3));
    assert!(ca(store_loop[4].flags) >= 4 && cb(store_loop[4].flags) >= 4 && fd(store_loop[4].flags) >= 4 && ca(store_loop[4].flags) == fd(store_loop[4].flags));
    assert!(store_loop[3].flags & FLAG_REG_ONLY_D != 0 && store_loop[5].flags & FLAG_REG_ONLY_D != 0);

    let mut i128_st = vec![pro(96), prm(0, TY_PTR, 16), prm(1, TY_I64, 24), opf(OP_PTRIDX, TY_I64, 4, 32, 16, 24), op(OP_STORE, TY_I128, 32, 48, 0), ret()];
    assert_eq!((opt(&mut sc, &mut i128_st), i128_st[4].code), (6, OP_STORE));
    let mut nz_off = vec![pro(96), prm(0, TY_PTR, 16), prm(1, TY_I64, 24), prm(2, TY_I64, 32), opf(OP_PTRIDX, TY_I64, 3, 40, 16, 24), op(OP_STORE, TY_I64, 40, 32, 8), ret()];
    assert_eq!((opt(&mut sc, &mut nz_off), nz_off[5].code), (7, OP_STORE));
    let mut clob = vec![pro(96), prm(0, TY_PTR, 16), prm(1, TY_I64, 24), opf(OP_PTRIDX, TY_I64, 3, 32, 16, 24), op(OP_ADDI, TY_I64, 24, 24, 1), op(OP_STORE, TY_I64, 32, 24, 0), ret()];
    assert_eq!((opt(&mut sc, &mut clob), clob[5].code), (7, OP_STORE));
}

#[test]
fn peephole_sroa_two_word_copy_promotes_pairs_and_poisons_subword_overlaps() {
    let mut sc = Scratch::default();
    let mut pair64 = vec![pro(96), prm(0, TY_I64, 16), prm(1, TY_I64, 24), cp(TY_I64, 32, 16), cp(TY_I64, 40, 24), op(OP_ADD, TY_I64, 48, 32, 40), reti(TY_I64, 48)];
    assert_eq!((opt(&mut sc, &mut pair64), pair64[3].code, pair64[3].a, pair64[3].b, pair64[0].flags), (5, OP_ADD, 16, 24, 4));
    let mut sw_after = vec![pro(96), prm(0, TY_I64, 16), cp(TY_I64, 24, 16), op(OP_ADD, TY_I32, 32, 24, 28), reti(TY_I32, 32)];
    assert_eq!((opt(&mut sc, &mut sw_after), sw_after[2].flags & FLAG_REG_ONLY_D, sw_after[0].flags), (5, 0, 0));
    let mut sw_before = vec![pro(96), prm(0, TY_I32, 16), prm(1, TY_I32, 20), cp(TY_I64, 24, 16), reti(TY_I64, 24)];
    assert_eq!((opt(&mut sc, &mut sw_before), sw_before[1].flags & FLAG_REG_ONLY_D, sw_before[2].flags & FLAG_REG_ONLY_D, sw_before[0].flags), (5, 0, 0, 0));
}

#[test]
fn peephole_fuses_checked_ovf_into_scalar_sub2_sub3_br_ovf_and_pins_x19() {
    let mut sc = Scratch::default();
    let mut loop_ovf = vec![
        pro(128), prm(0, TY_I64, 16), kn(TY_I64, 24, 0), kn(TY_I64, 32, 0),
        op(OP_ADDOVF_U, TY_I64, 48, 32, 24), op(OP_JMPNZ, TY_I8, 0, 56, 1), cp(TY_I64, 32, 48),
        kn(TY_I64, 64, 1), op(OP_ADDOVF_U, TY_I64, 80, 24, 64), op(OP_JMPNZ, TY_I8, 0, 88, 1),
        cp(TY_I64, 24, 80), op(OP_JMP_ULT, TY_I64, 0, 24, 16), reti(TY_I64, 32), op(OP_TRAP, TY_I8, 0, 0, 0),
    ];
    let mut blocks = vec![4u32, 13];
    assert_eq!(opt_b(&mut sc, &mut loop_ovf, &mut blocks, 0), 11);
    assert_eq!((loop_ovf[4].code, loop_ovf[4].flags & 7, loop_ovf[4].d, loop_ovf[4].a, loop_ovf[4].b), (OP_ADDOVF_U, 2, 32, 32, 24));
    assert!(fd(loop_ovf[4].flags) >= 4 && loop_ovf[4].flags & FLAG_REG_ONLY_D != 0 && ca(loop_ovf[4].flags) >= 4 && cb(loop_ovf[4].flags) >= 4);
    assert_eq!((loop_ovf[5].code, loop_ovf[5].flags & 7, loop_ovf[5].b), (OP_BR_OVF, 0, 1));
    assert_eq!((loop_ovf[6].code, loop_ovf[6].flags & 7, loop_ovf[6].d, loop_ovf[6].a, loop_ovf[6].b), (OP_ADDOVF_U, 3, 24, 24, 1));
    assert!(fd(loop_ovf[6].flags) >= 4 && loop_ovf[6].flags & FLAG_REG_ONLY_D != 0 && ca(loop_ovf[6].flags) >= 4 && cb(loop_ovf[6].flags) == 0);
    assert_eq!((loop_ovf[7].code, loop_ovf[7].flags & 7, loop_ovf[7].b, blocks), (OP_BR_OVF, 0, 1, vec![4, 10]));

    let mut user_ovf = vec![
        pro(96), prm(0, TY_I64, 16), kn(TY_I64, 24, 1), op(OP_SUBOVF_U, TY_I64, 32, 16, 24),
        op(OP_JMPNZ, TY_I8, 0, 40, 0), cp(TY_I64, 16, 32), reti(TY_I64, 16), reti(TY_I64, 16),
    ];
    assert_eq!(opt_b(&mut sc, &mut user_ovf, &mut [7], 0), 7);
    assert_eq!((user_ovf[2].code, user_ovf[2].flags & 7, user_ovf[2].d, user_ovf[3].code, user_ovf[3].flags & 7, user_ovf[4].code, user_ovf[4].d, user_ovf[4].a), (OP_SUBOVF_U, 3, 32, OP_BR_OVF, 1, OP_COPY, 16, 32));
}

#[test]
fn callee_saved_x19_x26_and_x15_scratch_pack_4bit_tags_without_dead_d_collision() {
    let mut sc = Scratch::default();
    let make_loop = |k: usize| {
        let mut v = vec![pro(128)];
        v.extend((0..k).map(|i| prm(i as u16, TY_I64, 16 + 8 * i as u32)));
        v.push(call(7));
        v.extend((0..k).map(|i| op(OP_ADD, TY_I64, 16 + 8 * i as u32, 16 + 8 * i as u32, 16 + 8 * ((i + 1) % k) as u32)));
        v.extend([op(OP_JMP_ULT, TY_I64, 0, 16, 16 + 8 * (k as u32 - 1)), reti(TY_I64, 16)]);
        v
    };
    let mut loop8 = make_loop(8);
    assert_eq!(opt_b(&mut sc, &mut loop8, &mut [9], 0), 20);
    assert_eq!((loop8[0].ty, loop8[0].flags, loop8[0].a, loop8[19].flags & 7), (TY_PTR, 6, 192, 5));
    let mut param_tags: Vec<u16> = (1..=8).map(|i| fd(loop8[i].flags)).collect();
    param_tags.sort_unstable();
    assert_eq!(param_tags, vec![4, 5, 6, 7, 9, 10, 11, 12]);
    for i in 1..=8 {
        assert!(loop8[i].flags & FLAG_REG_ONLY_D != 0 && !has_dead_d(loop8[i].flags));
        if fd(loop8[i].flags) >= 9 {
            assert_ne!(loop8[i].flags & FLAG_FD_HI, 0);
        }
    }
    assert!(ca(loop8[19].flags) >= 4);

    let mut loop6 = make_loop(6);
    assert_eq!((opt_b(&mut sc, &mut loop6, &mut [7], 0), loop6[0].ty, loop6[0].flags, loop6[0].a, loop6[15].flags & 7), (16, TY_PTR, 5, 176, 4));

    let mut leaf4 = vec![
        pro(128), prm(0, TY_I64, 16), prm(1, TY_I64, 24), prm(2, TY_I64, 32), prm(3, TY_I64, 40),
        op(OP_ADD, TY_I64, 48, 16, 24), op(OP_ADD, TY_I64, 56, 48, 32), op(OP_ADD, TY_I64, 64, 56, 40), reti(TY_I64, 64),
    ];
    assert_eq!(opt(&mut sc, &mut leaf4), 9);
    assert_eq!((leaf4[0].ty, leaf4[0].flags, leaf4[0].a, leaf4[8].flags & 7, fd(leaf4[4].flags), cb(leaf4[7].flags)), (TY_I64, 4, 0, 1, 13, 13));
    assert!(leaf4[4].flags & FLAG_REG_ONLY_D != 0 && !has_dead_d(leaf4[4].flags));
    assert!(has_dead_d(leaf4[5].flags) && has_dead_d(leaf4[6].flags) && has_dead_d(leaf4[7].flags));
}

#[test]
fn peephole_strength_reduces_pow2_udiv_urem_mul_and_folds_const_branches() {
    let mut sc = Scratch::default();
    let mut ops = vec![
        pro(160), prm(0, TY_I64, 16), kn(TY_I64, 24, 8), kn(TY_I64, 32, 0), op(OP_JMP_EQ, TY_I64, 0, 24, 32),
        op(OP_UDIV, TY_I64, 40, 16, 24), kn(TY_I64, 48, 16), op(OP_UREM, TY_I64, 56, 40, 48), kn(TY_I64, 64, 4),
        op(OP_MUL, TY_I64, 72, 56, 64), kn(TY_I64, 80, 63), kn(TY_I64, 88, 13), op(OP_JMP_ULT, TY_I64, 0, 80, 88),
        op(OP_SHL, TY_I64, 96, 72, 88), reti(TY_I64, 96),
    ];
    assert_eq!(opt(&mut sc, &mut ops), 7);
    assert_eq!((ops[2].code, ops[2].b, ops[3].code, ops[3].b, ops[4].code, ops[4].b, ops[5].code, ops[5].b, ops[0].flags, ops[0].a), (OP_LSHRI, 3, OP_ANDI, 15, OP_SHLI, 2, OP_SHLI, 13, 4, 0));

    let mut sdiv = vec![
        pro(128), prm(0, TY_I64, 16), kn(TY_I64, 24, 10), kn(TY_I64, 32, 0), op(OP_JMP_EQ, TY_I64, 1, 24, 32),
        op(OP_CONST, TY_I64, 40, u32::MAX, u32::MAX), op(OP_JMP_NE, TY_I64, 0, 24, 40),
        op(OP_CONST, TY_I64, 48, 0, 0x8000_0000), op(OP_JMP_EQ, TY_I64, 1, 16, 48),
        op(OP_SDIV, TY_I64, 56, 16, 24), reti(TY_I64, 56), op(OP_TRAP, TY_I8, 0, 0, 0),
    ];
    let mut sblocks = vec![9u32, 11];
    assert_eq!(opt_b(&mut sc, &mut sdiv, &mut sblocks, 0), 7);
    assert_eq!((sdiv[3].code, sdiv[3].a, sdiv[4].code, sblocks), (OP_BR, 0, OP_SDIV, vec![4, 6]));
}

#[test]
fn op_retval_narrow_and_hi_x1_pin_and_cache_without_false_x0_forward() {
    let mut sc = Scratch::default();
    let mut pinned = vec![
        pro(128), call(1), op(OP_RETVAL, TY_I32, 16, 0, 0), opf(OP_RETVAL, TY_I64, 1, 24, 0, 0),
        op(OP_ARG, TY_I32, 0, 16, 0), opf(OP_ARG, TY_I64, 1, 0, 24, 0), call(2),
        op(OP_ADD, TY_I32, 32, 16, 16), op(OP_ARG, TY_I32, 0, 32, 0), call(3),
        op(OP_ADD, TY_I64, 40, 24, 24), reti(TY_I64, 40),
    ];
    assert_eq!(opt(&mut sc, &mut pinned), 12);
    assert_eq!((pinned[2].flags & 7, pinned[3].flags & 7), (0, 1));
    assert!(fd(pinned[2].flags) >= 4 && fd(pinned[3].flags) >= 4 && pinned[2].flags & FLAG_REG_ONLY_D != 0 && pinned[3].flags & FLAG_REG_ONLY_D != 0);
    assert_eq!((ca(pinned[7].flags), ca(pinned[10].flags)), (fd(pinned[2].flags), fd(pinned[3].flags)));

    let mut hi_only = vec![pro(128), call(1), opf(OP_RETVAL, TY_I64, 1, 24, 0, 0), op(OP_ADDI, TY_I64, 32, 24, 5), reti(TY_I64, 32)];
    assert_eq!((gpr_fwd_prod_kind(&hi_only[2]), exact_can_forward(&hi_only[2], &hi_only[3])), (0, false));
    assert_eq!(opt(&mut sc, &mut hi_only), 5);
    assert_eq!((has_dead_d(hi_only[2].flags), fd(hi_only[2].flags), ca(hi_only[3].flags), hi_only[2].flags & FLAG_REG_ONLY_D != 0), (false, 1, 1, true));

    for ty in [TY_I8, TY_I16, TY_I32] {
        let mut narrow = vec![pro(128), call(1), op(OP_RETVAL, ty, 16, 0, 0), op(OP_ADDI, ty, 24, 16, 1), reti(ty, 24)];
        assert_eq!(opt(&mut sc, &mut narrow), 5);
        assert_eq!((has_dead_d(narrow[2].flags), fd(narrow[2].flags), ca(narrow[3].flags), narrow[2].flags & FLAG_REG_ONLY_D != 0), (false, 1, 1, true));
    }
}

#[test]
fn fuse_icmp_zext_jmp_folds_niche_option_branch() {
    let mut sc = Scratch::default();
    for (jmp_code, imm, want_code) in [(OP_JMP_EQ, 1u32, OP_JMP_NE), (OP_JMP_NE, 0, OP_JMP_NE), (OP_JMP_EQ, 0, OP_JMP_EQ), (OP_JMP_NE, 1, OP_JMP_EQ)] {
        let mut ops = vec![
            pro(128), prm(0, TY_I64, 16), kn(TY_I64, 24, 0), op(OP_ICMP_NE, TY_I64, 32, 16, 24),
            opf(OP_ZEXT, TY_I64, TY_I8 as u16, 40, 32, 0), kn(TY_I64, 48, imm), op(jmp_code, TY_I64, 0, 40, 48),
            kn(TY_I64, 56, 7), reti(TY_I64, 56), kn(TY_I64, 56, 9), reti(TY_I64, 56),
        ];
        let n = opt_b(&mut sc, &mut ops, &mut [9], 0);
        assert!(!ops[..n].iter().any(|o| matches!(o.code, OP_ICMP_EQ..=OP_ICMP_SLE | OP_ZEXT)));
        let jmp = ops[..n].iter().find(|o| o.code == want_code).expect("fused OP_JMP_*");
        assert_eq!((jmp.flags & 7, jmp.a, jmp.b), (1, 16, 0));
    }
}

#[test]
fn dce_eliminates_dead_globaladdr_and_funcaddr_and_preserves_live() {
    let mut sc = Scratch::default();
    let mut ops = vec![pro(128), op(OP_GLOBALADDR, TY_PTR, 16, 0x10, 0), op(OP_FUNCADDR, TY_PTR, 24, 3, 0), op(OP_GLOBALADDR, TY_PTR, 32, 0x20, 0), reti(TY_I64, 32)];
    assert_eq!((opt(&mut sc, &mut ops), ops[1].code, ops[1].a, ops[2].code), (3, OP_GLOBALADDR, 0x20, OP_RETI));
}

#[test]
fn narrow_bitwise_and_xori_earn_direct_reg_only_d() {
    let mut sc = Scratch::default();
    let mut ops = vec![pro(128), prm(0, TY_I8, 16), kn(TY_I8, 24, 1), op(OP_XOR, TY_I8, 32, 16, 24), reti(TY_I8, 32)];
    assert_eq!((opt(&mut sc, &mut ops), ops[2].code, ops[2].b, ops[0].a), (4, OP_XORI, 1, 0));
    assert!(ca(ops[2].flags) != 0 && fd(ops[2].flags) != 0 && ops[2].flags & FLAG_REG_ONLY_D != 0);

    let mut ops2 = vec![pro(128), prm(0, TY_I8, 16), prm(0, TY_I8, 24), op(OP_AND, TY_I8, 32, 16, 24), op(OP_LSHRI, TY_I8, 40, 32, 3), reti(TY_I8, 40)];
    assert_eq!(opt(&mut sc, &mut ops2), 6);
    assert!(ops2[3].flags & FLAG_REG_ONLY_D != 0 && ops2[4].flags & FLAG_REG_ONLY_D != 0 && ops2[0].a == 0);
}

#[test]
fn x86_64_peephole_caps_callee_pins_at_5_and_protects_r8_r9_params_and_args() {
    let mut sc = Scratch::default();
    // 6 hot call-crossing slots: on x86_64 at most 5 get pinned (`PIN_TAGS[..5] = [4, 5, 6, 7, 9]`, never 10..=12).
    let mut ops = vec![
        pro(256),
        prm(0, TY_I64, 16), prm(1, TY_I64, 24), prm(2, TY_I64, 32),
        prm(3, TY_I64, 40), prm(4, TY_I64, 48), prm(5, TY_I64, 56),
        call(1),
        op(OP_ADD, TY_I64, 64, 16, 24), op(OP_ADD, TY_I64, 72, 32, 40), op(OP_ADD, TY_I64, 80, 48, 56),
        call(2),
        op(OP_ADD, TY_I64, 88, 16, 24), op(OP_ADD, TY_I64, 96, 32, 40), op(OP_ADD, TY_I64, 104, 48, 56),
        op(OP_ADD, TY_I64, 112, 64, 72), op(OP_ADD, TY_I64, 120, 80, 88), op(OP_ADD, TY_I64, 128, 96, 104),
        op(OP_ADD, TY_I64, 136, 112, 120), op(OP_ADD, TY_I64, 144, 136, 128),
        reti(TY_I64, 144),
    ];
    let n = optimize_ops(&mut sc, &mut ops, &mut [], 0, false, true, true, None);
    let mut pin_tags = std::collections::BTreeSet::new();
    for o in &ops[1..n] {
        for t in [ca(o.flags), cb(o.flags), fd(o.flags)] {
            if matches!(t, 4..=7 | 9..=12) {
                assert!(matches!(t, 4 | 5 | 6 | 7 | 9), "x86_64 must never use callee tag {t}");
                pin_tags.insert(t);
            }
        }
    }
    assert!(pin_tags.len() <= 5);
    // Incoming `OP_PARAM 0..=3` before `OP_PARAM 4/5` must never cache into scratch tag `1` (`r8`) or `2` (`r9`).
    for i in 1..=4 {
        assert!(!matches!(fd(ops[i].flags), 1 | 2), "op {i} clobbered incoming r8/r9 before OP_PARAM 4/5");
    }
}

#[test]
fn frame_compaction_shrinks_oversized_disjoint_scalars_and_preserves_loops_and_frameaddr() {
    let mut sc = Scratch::default();
    // Simulated 8 KiB recursive-parser frame:
    // - `OP_FRAMEADDR` pinned at `[256, 288)`
    // - Cross-BB loop accumulator at `4096` (live across backward branch)
    // - 3 mutually-exclusive match arms with disjoint intra-BB temporaries at `5000..8000`
    let mut ops = vec![
        pro(8192),
        prm(0, TY_I64, 4096),                 // 1: BB0 entry
        op(OP_FRAMEADDR, TY_PTR, 5000, 256, 0), // 2: pinned [256, 288)
        op(OP_STORE, TY_I64, 5000, 4096, 0),  // 3
        op(OP_JMP_EQ, TY_I64, 1, 4096, 5008), // 4: -> arm B (blk 1)
        // Arm A (BB1, op 5..9): uses high slots 6000, 6008, 6016
        op(OP_CALL, TY_I64, 0, 1, 0),         // 5
        op(OP_RETVAL, TY_I64, 6000, 0, 0),    // 6
        op(OP_ADD, TY_I64, 6008, 6000, 4096), // 7
        op(OP_COPY, TY_I64, 4096, 6008, 0),   // 8
        op(OP_BR, TY_I8, 0, 2, 0),            // 9: -> merge (blk 2)
        // Arm B (BB2, op 10..13): uses high slots 7000, 7008
        op(OP_CALL, TY_I64, 0, 2, 0),         // 10
        op(OP_RETVAL, TY_I64, 7000, 0, 0),    // 11
        op(OP_SUB, TY_I64, 7008, 7000, 4096), // 12
        op(OP_COPY, TY_I64, 4096, 7008, 0),   // 13
        // Merge / loop back-edge (BB3, op 14..16): reads 4096, branches back to BB1 (blk 0)
        op(OP_LOAD, TY_I64, 7500, 5000, 0),   // 14: reads 5000 (cross-BB) + updates 4096
        op(OP_ADD, TY_I64, 4096, 4096, 7500), // 15
        op(OP_JMP_NE, TY_I64, 0, 4096, 5008), // 16: backward edge -> blk 0 (op 5)
        reti(TY_I64, 4096),                   // 17
    ];
    // Initialize 5008 in BB0 before the branch so it's cross-BB too.
    ops.insert(2, kn(TY_I64, 5008, 7));
    // Block targets: blk 0 -> op 6 (arm A), blk 1 -> op 11 (arm B), blk 2 -> op 15 (merge).
    let mut blocks = vec![6u32, 11, 15];
    let n = optimize_ops(&mut sc, &mut ops, &mut blocks, 0, false, true, false, Some((0, 16)));
    // Frame must shrink dramatically from 8192 B down to <= 384 B!
    assert!(ops[0].a < 512, "expected compacted frame < 512 B, got {}", ops[0].a);
    // `OP_FRAMEADDR` cluster `[256, 288)` shifts rigidly by a multiple of 16 bytes (preserving alignment & bounds).
    let fa = ops[1..n].iter().find(|o| o.code == OP_FRAMEADDR).expect("OP_FRAMEADDR present");
    assert!(fa.a <= 256 && (256 - fa.a).is_multiple_of(16), "bad relocated fa.a={}", fa.a);
    // No clean scalar slot may overlap relocated `[fa.a, fa.a + 32)`, nor collide with cross-BB slots.
    let param_slot = ops[1].d;
    assert!(param_slot + 8 <= fa.a || param_slot >= fa.a + 32);
    assert_ne!(fa.d, param_slot, "cross-BB `5000` and `4096` are live simultaneously and must not collide");

    // Also verify high `Base::Fr` cluster (`[6400, 6432)` with direct field store at `+8`) AND contiguous
    // `Base::Far` block (`[8000, 8192)`) both compact cleanly below 512 B with exact internal offsets!
    let mut far_ops = vec![
        pro(8192),
        prm(0, TY_I64, 4096),
        op(OP_COPY, TY_I64, 6408, 4096, 0),
        op(OP_FRAMEADDR, TY_PTR, 5000, 6400, 0),
        op(OP_FRAMEADDR, TY_PTR, 5008, 8000, 0),
        op(OP_FRAMEADDR, TY_PTR, 5016, 8048, 0),
        op(OP_LOAD, TY_I64, 6000, 5000, 8),
        op(OP_STORE, TY_I64, 5008, 6000, 0),
        op(OP_LOAD, TY_I64, 6008, 5016, 0),
        op(OP_ADD, TY_I64, 6016, 6008, 4096),
        reti(TY_I64, 6016),
    ];
    let fn2 = optimize_ops(&mut sc, &mut far_ops, &mut [], 0, false, true, false, Some((8000, 16)));
    assert!(far_ops[0].a < 512, "expected compacted cluster+Base::Far frame < 512 B, got {}", far_ops[0].a);
    let fas: Vec<u32> = far_ops[1..fn2].iter().filter(|o| o.code == OP_FRAMEADDR).map(|o| o.a).collect();
    assert_eq!(fas.len(), 3);
    let cp_dst = far_ops[1..fn2].iter().find(|o| o.code == OP_COPY).expect("cluster store").d;
    assert_eq!(cp_dst - fas[0], 8, "direct field store inside relocated Base::Fr cluster must keep +8 offset");
    assert!((6400 - fas[0]).is_multiple_of(16));
    assert_eq!(fas[2] - fas[1], 48, "relative offset inside Base::Far block must stay exact");
    assert!(fas[1] >= fas[0] + 32 && fas[1] < 384 && (fas[1] as usize).is_multiple_of(16));
}

#[test]
fn x86_64_argstk_and_paramstk_i128_flush_r11_scratch_cache() {
    let mut sc = Scratch::default();
    // Force 4 live scratch values (filling tags 1=r8, 2=r9, 3=r10, 13=r11), then emit `OP_ARGSTK(TY_I128)`
    // which clobbers `r11` on x86_64 (`x86/table.rs:1390`), followed by consumers of all 4 values.
    let mut ops = vec![
        pro(256),
        prm(0, TY_I64, 16),
        kn(TY_I64, 24, 11),
        kn(TY_I64, 32, 22),
        kn(TY_I64, 40, 33),
        kn(TY_I64, 48, 44),
        op(OP_ADD, TY_I64, 56, 16, 24),
        op(OP_ADD, TY_I64, 64, 16, 32),
        op(OP_ADD, TY_I64, 72, 16, 40),
        op(OP_ADD, TY_I64, 80, 16, 48),
        // `OP_ARGSTK(TY_I128)` clobbers `r11` -> must act as Pass F barrier on x86_64!
        op(OP_ARGSTK, TY_I128, 0, 96, 0),
        op(OP_ADD, TY_I64, 112, 56, 64),
        op(OP_ADD, TY_I64, 120, 72, 80),
        op(OP_ADD, TY_I64, 128, 112, 120),
        reti(TY_I64, 128),
    ];
    let n = optimize_ops(&mut sc, &mut ops, &mut [], 0, false, true, true, None);
    let barrier = ops[1..n].iter().position(|o| o.code == OP_ARGSTK && o.ty == TY_I128).unwrap() + 1;
    // None of the ops AFTER `OP_ARGSTK(TY_I128)` may read a scratch tag (`1, 2, 3, 13`) produced BEFORE it.
    for o in &ops[barrier + 1..n] {
        if o.code == OP_ADD && (o.a == 56 || o.a == 72) {
            assert!(!is_scratch_tag(unpack_ca(o.flags)), "scratch tag leaked across OP_ARGSTK(I128): {o:?}");
            assert!(!is_scratch_tag(unpack_cb(o.flags)), "scratch tag leaked across OP_ARGSTK(I128): {o:?}");
        }
    }
}

#[test]
fn pass_f_linear_backward_summary_matches_redef_self_update_and_store_idx() {
    let mut sc = Scratch::default();
    // Covers: self-updating `x = addi(x, 1)` (redefined in same BB), double read `add(x, x)`,
    // `OP_STORE_IDX` consuming `b` via `FD`, narrow `OP_ANDI` (`narrow_bitwise_direct_ok`), and live-out def.
    let mut ops = vec![
        pro(256),
        prm(0, TY_PTR, 16), // base ptr
        prm(1, TY_I64, 24), // idx
        prm(2, TY_I64, 32), // x
        prm(3, TY_I8, 40),  // narrow byte
        // Use `x` twice in one op, then redefine `x` in place (`redefined_in_bb = true` -> first def is `REG_ONLY_D`).
        op(OP_ADD, TY_I64, 48, 32, 32),
        op(OP_ADDI, TY_I64, 32, 32, 7),
        // Store `48` at `base[idx * 8]` (`OP_STORE_IDX` with `sub = 3`), reusing `idx` and `base`.
        opf(OP_STORE_IDX, TY_I64, 3, 16, 48, 24),
        // Narrow bitwise `OP_ANDI(TY_I8, 0x0F)` -> earns `FLAG_REG_ONLY_D` when sole read is cacheable.
        op(OP_ANDI, TY_I8, 41, 40, 0x0F),
        op(OP_ZEXT, TY_I64, 56, 41, 0),
        op(OP_ADD, TY_I64, 64, 32, 56),
        op(OP_ADD, TY_I64, 72, 64, 24),
        reti(TY_I64, 72),
    ];
    let n = optimize_ops(&mut sc, &mut ops, &mut [], 0, false, true, false, None);
    // `prm(2, TY_I64, 32)` is redefined in the same BB after cacheable reads -> must get `REG_ONLY_D`.
    let p_x = ops[1..n].iter().find(|o| o.code == OP_PARAM && o.d == 32).unwrap();
    assert_ne!(unpack_fd(p_x.flags), 0, "x param must be cached: {p_x:?}");
    assert_ne!(p_x.flags & FLAG_REG_ONLY_D, 0, "redefined x param must be REG_ONLY_D: {p_x:?}");
    // `OP_STORE_IDX` must get `FD` (for `idx`), `CA` (for `48` or forwarded), and `CB` (for `base`).
    let st = ops[1..n].iter().find(|o| o.code == OP_STORE_IDX).unwrap();
    assert!(is_scratch_tag(unpack_cb(st.flags)), "STORE_IDX base ptr must be cached in CB: {st:?}");
    assert!(is_scratch_tag(unpack_fd(st.flags)), "STORE_IDX idx must be cached in FD: {st:?}");
    // Narrow `OP_ANDI` with 1 cacheable `OP_ZEXT` read must earn `REG_ONLY_D`.
    let andi = ops[1..n].iter().find(|o| o.code == OP_ANDI).unwrap();
    assert!(is_scratch_tag(unpack_fd(andi.flags)), "narrow OP_ANDI must earn FD: {andi:?}");
    assert_ne!(andi.flags & FLAG_REG_ONLY_D, 0, "narrow OP_ANDI must earn REG_ONLY_D: {andi:?}");
}

#[test]
fn pass_b_and_d2_fast_skip_preserves_frameless_leaf_and_dce() {
    let mut sc = Scratch::default();
    // Single-BB leaf with zero `OP_COPY`, zero `OP_CONST`, and zero `OP_ADDI`: triggers both the Pass B skip
    // and the Pass D2 (`pin_callee_saved_slots`) skip while still running DCE + Pass E/F + Pass G frameless leaf.
    let mut ops = vec![
        pro(128),
        prm(0, TY_I64, 16),
        prm(1, TY_I64, 24),
        op(OP_ADD, TY_I64, 32, 16, 24),
        op(OP_MUL, TY_I64, 40, 16, 24), // dead pure scalar op -> must still be DCE'd
        op(OP_SUB, TY_I64, 48, 32, 16),
        reti(TY_I64, 48),
    ];
    let n = optimize_ops(&mut sc, &mut ops, &mut [], 0, false, true, false, None);
    assert_eq!(ops[0].a, 0, "single-BB leaf must still promote to frameless (a == 0): {:?}", ops[0]);
    assert!(!ops[1..n].iter().any(|o| o.code == OP_MUL), "dead OP_MUL must still be DCE'd: {:?}", &ops[..n]);
    assert!(ops[1..n].iter().any(|o| o.code == OP_SUB), "live OP_SUB must remain: {:?}", &ops[..n]);
}

#[test]
fn pass_d2_stamps_reg_only_d_on_bb1_init_slots_and_pins_loop_hot_params() {
    let mut sc = Scratch::default();
    // 1. Slot 32 initialized AFTER a branch (BB1, `pm.bb0 == 0`) with 100% cached reads across BB1/BB2:
    //    Pass D2 must pin it to `x19..x26` WITH `FLAG_REG_ONLY_D` (zero dead write-through `str [sp, #32]`).
    let mut bb1_ops = vec![
        pro(128),
        prm(0, TY_I64, 16),                  // BB0
        op(OP_JMP_EQ, TY_I64, 1, 16, 0),     // -> exit(bid 1)
        // BB1 (bid 0): defines slot 32 (`pm.bb0 == 0`), crosses call, read twice across BBs.
        op(OP_ADDI, TY_I64, 32, 16, 7),
        call(1),
        op(OP_ADD, TY_I64, 40, 32, 32),
        call(2),
        op(OP_ADD, TY_I64, 48, 40, 32),
        reti(TY_I64, 48),
        // BB2 (bid 1): exit
        reti(TY_I64, 16),
    ];
    let mut b1 = vec![3u32, 9];
    let n1 = opt_b(&mut sc, &mut bb1_ops, &mut b1, 0);
    let def32 = bb1_ops[1..n1].iter().find(|o| o.code == OP_ADDI && o.d == 32).unwrap();
    assert!(fd(def32.flags) >= 4, "BB1 slot 32 must be pinned to x19..x26: {def32:?}");
    assert_ne!(def32.flags & FLAG_REG_ONLY_D, 0, "100%-cached BB1 pinned slot must earn FLAG_REG_ONLY_D: {def32:?}");

    // 2. Loop-hot `OP_PARAM` (`writes == 1, cached == 1, max_depth == 1`): must pin into `x19..x26` + `FLAG_REG_ONLY_D`!
    let mut loop_ops = vec![
        pro(128),
        prm(0, TY_I64, 16), // n: written once in BB0, read ONCE inside loop (depth 1)!
        kn(TY_I64, 24, 0),  // i = 0
        // loop header (idx 3, bid 0):
        op(OP_ADDI, TY_I64, 24, 24, 1),
        op(OP_JMP_ULT, TY_I64, 0, 24, 16),
        reti(TY_I64, 24),
    ];
    let mut lb = vec![3u32];
    let depths = [0u8, 0, 0, 1, 1, 0];
    let n2 = super::optimize_ops_with_depth(&mut sc, &mut loop_ops, &mut lb, 0, false, true, false, None, Some(&depths));
    let p_n = loop_ops[1..n2].iter().find(|o| o.code == OP_PARAM && o.d == 16).unwrap();
    assert!(fd(p_n.flags) >= 4, "loop-hot OP_PARAM with 1 static loop read must pin into x19..x26: {p_n:?}");
    assert_ne!(p_n.flags & FLAG_REG_ONLY_D, 0, "loop-hot OP_PARAM must earn FLAG_REG_ONLY_D: {p_n:?}");
}

#[test]
fn frameless_leaf_refuses_cached_ca_forward_b_mov_mismatch_and_matches_tables_can_skip_store() {
    // Regression for `#1797` (`Bucket::from_base_index`):
    //   p0(16) = PARAM 0 -> x12
    //   p1(24) = PARAM 1 -> x13
    //   c(264) = CONST 24 (FLAG_DEAD_D)
    //   m(272) = MUL p1(ca=x13), c(264)     <- `ca != 0` blocks `Tables::forward_b_mov`!
    //   r(280) = SUB p0(ca=x12), m(272)     <- `ca != 0` blocks `Tables::forward_b_mov`!
    //   RETI r(280)
    // `promote_frameless_leaf` MUST NOT promote this to `OP_PROLOGUE sub=4` (`a == 0`) if any op still emits a stack
    // store according to `concorde_codegen::cpu::tables::Tables::can_skip_store`!
    let mut sc = Scratch::default();
    let mut ops = vec![
        pro(320),
        prm(0, TY_I64, 16),
        prm(1, TY_I64, 24),
        kn(TY_I64, 264, 24),
        op(OP_MUL, TY_I64, 272, 24, 264),
        op(OP_SUB, TY_I64, 280, 16, 272),
        reti(TY_I64, 280),
    ];
    let n = opt(&mut sc, &mut ops);
    // 1. With free scratch regs (`x14`/`x15`), Pass F replaces the blocked `FLAG_DEAD_D` on `OP_CONST 24` and `OP_MUL`
    //    with `FLAG_REG_ONLY_D` cache tags, making `Bucket::from_base_index` a TRUE 0-store frameless leaf!
    assert_eq!((ops[0].flags, ops[0].a, n), (4, 0, 7), "Bucket::from_base_index must promote cleanly with REG_ONLY_D: {:?}", &ops[..n]);
    assert_ne!(ops[3].flags & FLAG_REG_ONLY_D, 0, "CONST 24 must earn REG_ONLY_D: {:?}", ops[3]);
    assert_ne!(ops[4].flags & FLAG_REG_ONLY_D, 0, "MUL must earn REG_ONLY_D: {:?}", ops[4]);
    assert!(!has_dead_d(ops[3].flags) && !has_dead_d(ops[4].flags));

    // 2. When all 4 scratch regs (`x12..x15`) are pinned by live params, `OP_CONST 24` cannot get a scratch reg and
    //    `exact_forward_b_mov` MUST reject `ca != 0` on `OP_MUL`, keeping the full stack frame (`ops[0].flags == 0`)!
    let mut busy = vec![
        pro(320),
        prm(0, TY_I64, 16),
        prm(1, TY_I64, 24),
        prm(2, TY_I64, 32),
        prm(3, TY_I64, 40),
        kn(TY_I64, 264, 24),
        op(OP_MUL, TY_I64, 272, 24, 264),
        op(OP_ADD, TY_I64, 280, 16, 272),
        op(OP_ADD, TY_I64, 288, 280, 32),
        op(OP_ADD, TY_I64, 296, 288, 40),
        reti(TY_I64, 296),
    ];
    let nb = opt(&mut sc, &mut busy);
    assert_eq!((busy[0].flags, busy[0].a), (0, 320), "must NOT promote to frameless when ca!=0 blocks forward_b_mov with 4 live regs: {:?}", &busy[..nb]);

    // Also verify live native ARM64 execution of the exact `Bucket::from_base_index` IR does NOT smash caller stack/FP!
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::patch::sym_hash;
        use concorde_codegen::strip::Funcs;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 4, blocks: 4 }).unwrap();
        let f = m.declare_func().0;
        m.func_first_op.as_mut_slice()[f as usize] = 0;
        for o in [
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 2, a: 320, b: 0 },
            prm(0, TY_I64, 16),
            prm(1, TY_I64, 24),
            kn(TY_I64, 264, 24),
            op(OP_MUL, TY_I64, 272, 24, 264),
            op(OP_SUB, TY_I64, 280, 16, 272),
            reti(TY_I64, 280),
        ] {
            m.push(o);
        }
        m.entry_func = f;
        m.names = vec!["_bucket_from_base_index".into()];
        let mut plan = Funcs::all(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            true,
            true,
            true,
            false,
            crate::opt::OptCfg::from_mode(crate::worklist::opt_mode::OS, false),
        );
        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
        for &(base, idx) in &[(1000i64, 0i64), (1000, 1), (1000, 17), (0x1_0000_0000, 42)] {
            assert_eq!(
                jit.call_i64(sym_hash("_bucket_from_base_index"), base, idx).unwrap(),
                base.wrapping_sub(idx.wrapping_mul(24))
            );
        }
    }
}

#[test]
fn skip_stencil_regalloc_keeps_ir_passes_and_omits_stencil_register_tags() {
    let mut ops = vec![
        Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 128, b: 0 },
        Op { code: OP_PARAM, ty: TY_PTR, flags: 0, d: 16, a: 0, b: 0 },
        Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
        Op { code: OP_PTRIDX, ty: TY_I64, flags: 0, d: 32, a: 16, b: 24 },
        Op { code: OP_LOAD, ty: TY_I64, flags: 0, d: 40, a: 32, b: 0 },
        Op { code: OP_COPY, ty: TY_I64, flags: 0, d: 48, a: 40, b: 0 },
        Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 48, b: 0 },
    ];
    let mut bops = vec![];
    let mut sc = Scratch::default();
    let new_len = super::regalloc::optimize_ops_inner(
        &mut sc,
        &mut ops,
        &mut bops,
        0,
        true,
        true,
        false,
        Some((0, 16)),
        None,
        None,
        true,
    );
    // Passes A-D fused `OP_PTRIDX + OP_LOAD -> OP_LOAD_IDX` and eliminated the dead copy.
    assert!(new_len < ops.len());
    assert!(ops[1..new_len].iter().any(|o| o.code == OP_LOAD_IDX));
    // Passes D2-G were skipped: no `FLAG_DEAD_D`, no `FLAG_REG_ONLY_D`, no frameless `OP_PROLOGUE sub=4`.
    assert_eq!(ops[0].flags & 7, 0);
    assert!(ops[1..new_len].iter().all(|o| (o.flags & !7) == 0));
}

#[test]
fn skip_stencil_regalloc_preserves_oversized_frame_size_for_frame_objs() {
    // Regression for `run_unit` (`>= 4 KiB` frames): under `-O1+` (`skip_stencil_regalloc == true`), Pass D1.5
    // (`compact_clean_scalar_slots`) MUST NOT shrink `ops[0].a` or remap offsets, or `concorde-opt/src/lift.rs:621`
    // (`pre_pin == rec_frame`) rejects `func_frame_objs` and collapses the entire frame into one escaped `slot 0`.
    let orig_frame = 4352u32;
    let template = vec![
        Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: orig_frame, b: 0 },
        Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 4200, a: 0, b: 0 },
        Op { code: OP_FRAMEADDR, ty: TY_PTR, flags: 0, d: 4208, a: 200, b: 0 },
        Op { code: OP_STORE, ty: TY_I64, flags: 0, d: 4208, a: 4200, b: 0 },
        Op { code: OP_ADDI, ty: TY_I64, flags: 0, d: 4216, a: 4200, b: 1 },
        Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 4216, b: 0 },
    ];

    let mut sc = Scratch::default();
    let mut ops_ssa = template.clone();
    let mut bops = vec![];
    let n_ssa = super::regalloc::optimize_ops_inner(
        &mut sc,
        &mut ops_ssa,
        &mut bops,
        0,
        true,
        true,
        false,
        Some((0, 16)),
        None,
        None,
        true,
    );
    assert_eq!(ops_ssa[0].a, orig_frame, "SSA mode must preserve `ops[0].a == rec_frame` for `lift.rs`");
    assert_eq!(ops_ssa[1].d, 4200, "SSA mode must not remap scalar offsets out from under `frame_objs`");
    assert!(n_ssa <= template.len());

    let mut ops_stencil = template;
    let _ = super::regalloc::optimize_ops_inner(
        &mut sc,
        &mut ops_stencil,
        &mut bops,
        0,
        true,
        true,
        false,
        Some((0, 16)),
        None,
        None,
        false,
    );
    assert!(ops_stencil[0].a < orig_frame, "stencil mode must still compact oversized frames: {}", ops_stencil[0].a);
}

#[test]
fn o0_normal_mode_pins_and_caches_large_fn_and_prioritizes_backedge_loop_vars() {
    // 1. Verify `!unlimited` (`-O0` DEFAULT) runs BOTH Pass D2 (`x19..x26`) and Pass F (`x12..x15`) on a `> 1024`-op
    //    function (`<= NORMAL_MAX_OPS = 4096`) and a `> 128`-op basic block (`<= 512`), and prioritizes a loop-carried
    //    variable via O(L) back-edge loop-depth detection (`loop_depth == None`) over 9 cold outside-loop slots that
    //    have MORE static references!
    let mut ops = vec![Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 512, b: 0 }];
    let mut bops = vec![0u32; 3]; // blk 0 = cold_setup_join, blk 1 = loop_hdr, blk 2 = exit
    // Init 9 cold slots (`192..=256`, step 8) + 1 loop var (`264`) + 1 scratch-cached slot (`272`).
    for k in 0..9u32 {
        ops.push(Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 192 + k * 8, a: 0, b: 0 });
    }
    ops.push(Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 264, a: 0, b: 0 });
    ops.push(Op { code: OP_PARAM, ty: TY_I64, flags: 2, d: 272, a: 0, b: 0 });
    ops.push(Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 });

    // blk 0: > 160-op straight-line BB touching each of the 9 cold slots 8x (`cached = 8`, score = 16 outside loop)
    //        and repeating a scratch-cacheable intra-BB sequence to push total fn length > 1100 ops.
    bops[0] = ops.len() as u32;
    for k in 0..9u32 {
        let s = 192 + k * 8;
        for _ in 0..8 {
            ops.push(Op { code: OP_ARG, ty: TY_I64, flags: 0, d: 0, a: s, b: 0 });
        }
    }
    // Intra-BB scratch-cacheable slot `280` read multiple times in a > 160-op BB.
    ops.push(Op { code: OP_MUL, ty: TY_I64, flags: 0, d: 280, a: 272, b: 272 });
    for _ in 0..160 {
        ops.push(Op { code: OP_ADDI, ty: TY_I64, flags: 0, d: 288, a: 280, b: 1 });
        ops.push(Op { code: OP_ARG, ty: TY_I64, flags: 1, d: 0, a: 288, b: 0 });
    }
    // Pad with benign multi-BB call blocks so total ops > 1100 (exceeding old 1024 cap, within 4096).
    for _ in 0..380 {
        ops.push(Op { code: OP_CALL, ty: TY_I8, flags: 0, d: 0, a: 1, b: 0 });
        ops.push(Op { code: OP_ARG, ty: TY_I64, flags: 0, d: 0, a: 272, b: 0 });
    }

    // blk 1: loop body with a backward branch (`OP_JMP_ULT` -> blk 1) touching loop var `264` only 2x!
    bops[1] = ops.len() as u32;
    ops.push(Op { code: OP_ADDI, ty: TY_I64, flags: 0, d: 264, a: 264, b: 1 });
    ops.push(Op { code: OP_JMP_ULT, ty: TY_I64, flags: 1, d: 1, a: 264, b: 100 });

    // blk 2: exit
    bops[2] = ops.len() as u32;
    ops.push(Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 264, b: 0 });

    assert!(ops.len() > 1024 && ops.len() <= super::NORMAL_MAX_OPS);
    let mut sc = Scratch::default();
    let new_len = super::regalloc::optimize_ops_inner(
        &mut sc,
        &mut ops,
        &mut bops,
        0,
        false, // `-O0` normal mode (`!unlimited`)
        true,
        false,
        None,
        None,
        None,  // `loop_depth == None` (no `mid_opt`)
        false,
    );
    // Pass D2 ran on the > 1024-op fn and upgraded `OP_PROLOGUE` to callee-saved frame.
    assert_ne!(ops[0].flags & 7, 0, "Pass D2 must pin callee-saved slots on 1025..=4096-op `-O0` fns");
    // Loop var `264` (only 3 reads, loop-weighted `10x` -> score 80) must outrank ALL 9 cold slots (8 reads each ->
    // score 17) and win `x20` (`PIN_TAGS[1] == 5`) right behind the 381-read slot `272` (`x19`, `PIN_TAGS[0] == 4`)!
    let loop_op = ops[1..new_len].iter().find(|o| o.code == OP_ADDI && o.d == 264 && o.a == 264).unwrap();
    assert_eq!(
        unpack_fd(loop_op.flags),
        super::PIN_TAGS[1] as u32,
        "back-edge loop var `264` must win callee-saved slot `x20` over all 9 cold slots at `-O0`"
    );
    assert_ne!(loop_op.flags & FLAG_REG_ONLY_D, 0, "loop var `264` must get FLAG_REG_ONLY_D");
    // At least 2 of the 9 cold slots (`192..=256`) were evicted from the 8 callee-saved regs by `272` + loop var `264`.
    let cold_unpinned = (0..9u32)
        .filter(|&k| {
            let s = 192 + k * 8;
            ops[1..new_len].iter().any(|o| o.code == OP_PARAM && o.d == s && unpack_fd(o.flags) == 0)
        })
        .count();
    assert!(cold_unpinned >= 2, "expected >= 2 cold slots displaced by loop var `264`, got {cold_unpinned}");
    // Pass F ran on the > 128-op BB and cached slot `280` into a scratch register (`SCRATCH_TAGS`).
    let scratch_def = ops[1..new_len].iter().find(|o| o.code == OP_MUL && o.d == 280).unwrap();
    assert!(
        super::is_scratch_tag(unpack_fd(scratch_def.flags)),
        "Pass F must cache slot `280` in a > 128-op BB inside a > 1024-op `-O0` fn"
    );
}

#[test]
fn wave85_pass_b_folds_const_arith_zext_sext_ptridx_and_zero_identities() {
    let mut sc = Scratch::default();
    // 1. Constant-index `OP_PTRIDX(base, const 3, sh=3)` + chained `OP_ADDI(..., 8)` + `OP_LOAD(..., 0)`
    //    folds straight into `OP_LOAD(base, 32)` with zero `OP_CONST` / `OP_PTRIDX` / `OP_ADDI` remaining!
    let mut ops = vec![
        pro(128),
        prm(0, TY_PTR, 16),
        op(OP_ADDI, TY_PTR, 24, 16, 0),            // identity `base + 0` -> copy-propagated away
        op(OP_CONST, TY_I8, 32, 0xFE, 0),          // -2i8
        opf(OP_SEXT, TY_I64, TY_I8 as u16, 40, 32, 0), // -> -2i64
        op(OP_ADDI, TY_I64, 48, 40, 5),            // -2 + 5 = 3
        opf(OP_PTRIDX, TY_I64, 3, 56, 24, 48),     // base + (3 << 3) = base + 24
        op(OP_ADDI, TY_PTR, 64, 56, 8),            // chained -> base + 32
        op(OP_LOAD, TY_I64, 72, 64, 0),            // folded -> OP_LOAD(16, 32)
        reti(TY_I64, 72),
    ];
    let n = optimize_ops(&mut sc, &mut ops, &mut [], 0, false, true, false, None);
    let body = &ops[1..n];
    assert!(
        body.iter().any(|o| o.code == OP_LOAD && o.a == 16 && o.b == 32),
        "expected folded OP_LOAD(base=16, off=32), got: {body:?}"
    );
    assert!(
        !body.iter().any(|o| matches!(o.code, OP_CONST | OP_SEXT | OP_PTRIDX | OP_ADDI)),
        "all dead const/sext/ptridx/addi intermediates must be folded & DCE'd, got: {body:?}"
    );
    assert_eq!(ops[0].flags & 7, 4, "folded 3-op leaf must promote to frameless leaf");

    // 2. Two-constant arithmetic + `OP_ZEXT` + `OP_NEG` folds down to a single constant return!
    let mut ops2 = vec![
        pro(96),
        op(OP_CONST, TY_I8, 16, 0xAB, 0),
        opf(OP_ZEXT, TY_I32, TY_I8 as u16, 20, 16, 0), // 0xABu32
        op(OP_CONST, TY_I32, 24, 0x10, 0),
        op(OP_ADD, TY_I32, 28, 20, 24),                // 0xBB
        op(OP_NEG, TY_I32, 32, 28, 0),                 // (-0xBBi32) as u32
        reti(TY_I32, 32),
    ];
    let n2 = optimize_ops(&mut sc, &mut ops2, &mut [], 0, false, true, false, None);
    let body2 = &ops2[1..n2];
    let expected = 0u32.wrapping_sub(0xBB);
    assert_eq!(body2.len(), 2, "expected single OP_CONST + OP_RETI, got: {body2:?}");
    assert_eq!(body2[0].code, OP_CONST);
    assert_eq!(body2[0].a, expected);
}

#[test]
fn wave88_unsigned_boundary_cmp_and_jmpz_fusion() {
    let mut sc = Scratch::default();
    // 1. `if x > 0` (`0 <u x` + `OP_JMPZ`) folds `0 <u x` -> `OP_ICMP_NE sub=1 #0` -> fuses into `OP_JMP_EQ sub=1 #0`!
    let mut ops = vec![
        pro(96),
        prm(0, TY_I64, 16),
        op(OP_CONST, TY_I64, 24, 0, 0),
        op(OP_ICMP_ULT, TY_I64, 32, 24, 16), // 0 <u x  <=>  x != 0
        op(OP_JMPZ, TY_I8, 0, 32, 0),        // jump blk 0 if !(x != 0) <=> x == 0
        op(OP_CONST, TY_I64, 40, 1, 0),
        reti(TY_I64, 40),
        op(OP_CONST, TY_I64, 48, 2, 0),
        reti(TY_I64, 48),
    ];
    let mut bops = vec![7u32];
    let n = optimize_ops(&mut sc, &mut ops, &mut bops, 0, false, true, false, None);
    let jmp = ops[1..n].iter().find(|o| o.code == OP_JMP_EQ).expect("expected fused OP_JMP_EQ sub=1 #0");
    assert_eq!(jmp.flags & 7, 1);
    assert_eq!(jmp.a, 16);
    assert_eq!(jmp.b, 0);
    assert!(!ops[1..n].iter().any(|o| matches!(o.code, OP_ICMP_ULT | OP_JMPZ)));

    // 2. `!(x <=u 0)` and `!(x <u 1)` both fuse with `OP_JMPZ` into `OP_JMP_NE sub=1 #0`.
    for (cmp_code, imm) in [(OP_ICMP_ULE, 0u32), (OP_ICMP_ULT, 1u32)] {
        let mut ops2 = vec![
            pro(96),
            prm(0, TY_I64, 16),
            op(OP_CONST, TY_I64, 24, imm, 0),
            op(cmp_code, TY_I64, 32, 16, 24),
            op(OP_JMPZ, TY_I8, 0, 32, 0),
            op(OP_CONST, TY_I64, 40, 1, 0),
            reti(TY_I64, 40),
            op(OP_CONST, TY_I64, 48, 2, 0),
            reti(TY_I64, 48),
        ];
        let mut b2 = vec![7u32];
        let n2 = optimize_ops(&mut sc, &mut ops2, &mut b2, 0, false, true, false, None);
        let jmp2 = ops2[1..n2].iter().find(|o| o.code == OP_JMP_NE).expect("expected fused OP_JMP_NE sub=1 #0");
        assert_eq!(jmp2.flags & 7, 1);
        assert_eq!(jmp2.a, 16);
        assert_eq!(jmp2.b, 0);
        assert!(!ops2[1..n2].iter().any(|o| matches!(o.code, OP_ICMP_ULE | OP_ICMP_ULT | OP_JMPZ)));
    }

    // 3. `x <u 0` is always false (`OP_CONST 0` -> `OP_JMPZ` folds to `OP_BR`); `0 <=u x` is always true (`OP_CONST 1`).
    let mut ops3 = vec![
        pro(96),
        prm(0, TY_I64, 16),
        op(OP_CONST, TY_I64, 24, 0, 0),
        op(OP_ICMP_ULT, TY_I64, 32, 16, 24), // x <u 0 -> false
        op(OP_JMPZ, TY_I8, 0, 32, 0),        // always jumps to blk 0
        op(OP_CONST, TY_I64, 40, 99, 0),
        reti(TY_I64, 40),
        op(OP_CONST, TY_I64, 48, 7, 0),
        reti(TY_I64, 48),
    ];
    let mut b3 = vec![7u32];
    let n3 = optimize_ops(&mut sc, &mut ops3, &mut b3, 0, false, true, false, None);
    assert!(ops3[1..n3].iter().any(|o| o.code == OP_BR && o.a == 0), "x <u 0 + JMPZ must fold to OP_BR");
    assert!(!ops3[1..n3].iter().any(|o| o.code == OP_CONST && o.a == 99), "dead fallthrough must be pruned");

    let mut ops4 = vec![
        pro(96),
        prm(0, TY_I8, 16),
        op(OP_CONST, TY_I8, 24, 0, 0),
        op(OP_ICMP_ULE, TY_I8, 32, 24, 16), // 0 <=u x -> always true (1)
        reti(TY_I8, 32),
    ];
    let n4 = optimize_ops(&mut sc, &mut ops4, &mut [], 0, false, true, false, None);
    assert!(ops4[1..n4].iter().any(|o| o.code == OP_CONST && o.a == 1), "0 <=u x must fold to const 1");
    assert!(!ops4[1..n4].iter().any(|o| o.code == OP_ICMP_ULE));

    // 4. Self-operand identities: `x - x -> 0`, `x ^ x -> 0`, `x & x -> x`, `x | x -> x`, `OP_JMP_NE(x, x) -> NOP`,
    //    `OP_JMP_EQ(x, x) -> OP_BR`.
    let mut ops5 = vec![
        pro(96),
        prm(0, TY_I64, 16),
        op(OP_AND, TY_I64, 24, 16, 16),      // x & x -> x
        op(OP_OR, TY_I64, 32, 24, 24),       // x | x -> x
        op(OP_SUB, TY_I64, 40, 32, 32),      // x - x -> 0
        op(OP_XOR, TY_I64, 48, 16, 16),      // x ^ x -> 0
        op(OP_ADD, TY_I64, 56, 40, 48),      // 0 + 0 -> 0
        op(OP_JMP_NE, TY_I64, 0, 16, 16),    // never taken -> NOP
        op(OP_JMP_EQ, TY_I64, 0, 16, 16),    // always taken -> OP_BR 0
        op(OP_CONST, TY_I64, 64, 77, 0),     // dead
        reti(TY_I64, 64),
        reti(TY_I64, 56),
    ];
    let mut b5 = vec![11u32];
    let n5 = optimize_ops(&mut sc, &mut ops5, &mut b5, 0, false, true, false, None);
    assert!(!ops5[1..n5].iter().any(|o| matches!(o.code, OP_AND | OP_OR | OP_SUB | OP_XOR | OP_JMP_NE | OP_JMP_EQ)));
    assert!(ops5[1..n5].iter().any(|o| o.code == OP_BR && o.a == 0));
    assert!(!ops5[1..n5].iter().any(|o| o.code == OP_CONST && o.a == 77));

    // 5. `OP_SUBI(OP_ADDI(base, off1), off2)` folding:
    //    - `off1 == off2` -> direct `base` (eliminates both `OP_ADDI` and `OP_SUBI`);
    //    - `off1 > off2`  -> `OP_ADDI(base, off1 - off2)`;
    //    - `off1 < off2`  -> `OP_SUBI(base, off2 - off1)`.
    let mut ops6 = vec![
        pro(96),
        prm(0, TY_I64, 16),
        op(OP_ADDI, TY_I64, 24, 16, 12), // s24 = base + 12
        op(OP_SUBI, TY_I64, 32, 24, 12), // s32 = base
        op(OP_SUBI, TY_I64, 40, 24, 4),  // s40 = base + 8
        op(OP_SUBI, TY_I64, 48, 24, 20), // s48 = base - 8
        op(OP_ADD, TY_I64, 56, 32, 40),
        op(OP_ADD, TY_I64, 64, 56, 48),
        reti(TY_I64, 64),
    ];
    let n6 = optimize_ops(&mut sc, &mut ops6, &mut [], 0, false, true, false, None);
    // Original `OP_ADDI +12` is dead once all three `OP_SUBI` consumers re-anchor to `base`.
    assert!(!ops6[1..n6].iter().any(|o| o.code == OP_ADDI && o.b == 12));
    assert!(ops6[1..n6].iter().any(|o| o.code == OP_ADDI && o.b == 8));
    assert!(ops6[1..n6].iter().any(|o| o.code == OP_SUBI && o.b == 8));
}

#[test]
fn wave114_peephole_preserves_measured_forget_sentinel_so_subsequent_strip_keeps_spec_callee() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::{Caps, Measured, MeasuredFn, ModuleBuf};
    use concorde_gpu::MetalContext;

    let ctx = MetalContext::host_only();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 16, blocks: 64 }).unwrap();

    // f0 = entry (calls f1 originally), f1 = orig_callee.
    let f0 = m.declare_func();
    {
        let mut b = FuncBuilder::new(&mut m, f0, 0);
        let x = b.param(TY_I64, 0);
        let r = b.call(concorde_codegen::ir::FuncId(1), &[(TY_I64, x)], Some(TY_I64)).unwrap();
        b.ret_val(TY_I64, r);
        b.finish();
    }
    let f0_lo = m.func_first_op.as_slice()[f0.0 as usize];
    // Mark `f0` for deferred peephole (`OP_PROLOGUE.d = 1`), just like real lowering does!
    m.ops.as_mut_slice()[f0_lo as usize].d = 1;

    let f1 = m.declare_func();
    {
        let mut b = FuncBuilder::new(&mut m, f1, 0);
        let x = b.param(TY_I64, 0);
        b.ret_val(TY_I64, x);
        b.finish();
    }
    let f1_lo = m.func_first_op.as_slice()[f1.0 as usize];
    let ms_hi = m.n_ops as u32;
    m.entry_func = f0.0;

    // Seed `m.measured` with stale pre-`const_spec` refs (`f0 -> f1`).
    m.measured = Some(Box::new(Measured {
        lo: 0,
        hi: ms_hi,
        funcs: vec![
            MeasuredFn { id: f0.0, first: f0_lo, words: 8, pads: false, refs: (0, 0, 1) },
            MeasuredFn { id: f1.0, first: f1_lo, words: 4, pads: false, refs: (0, 0, 0) },
        ],
        refs: vec![vec![f1.0]],
    }));

    // Simulate `const_spec` / `devirt`: append `f2 = spec_callee` past `ms.hi`, rewrite `f0`'s `OP_CALL` to `f2`,
    // and call `ms.forget(f0_lo)`!
    let f2 = m.declare_func();
    {
        let mut b = FuncBuilder::new(&mut m, f2, 0);
        let x = b.param(TY_I64, 0);
        b.ret_val(TY_I64, x);
        b.finish();
    }
    for op in &mut m.ops.as_mut_slice()[f0_lo as usize + 1..f1_lo as usize] {
        if op.code == OP_CALL && op.a == f1.0 {
            op.a = f2.0;
        }
    }
    m.measured.as_mut().unwrap().forget(f0_lo);

    // 1. First `strip::Funcs::reachable` + `peephole` (`names.rs` pipeline).
    let mut plan1 = concorde_codegen::strip::Funcs::reachable(&m);
    let r2_1 = plan1.of_id[f2.0 as usize] as usize;
    assert!(plan1.live[r2_1], "spec callee f2 must be live in first strip plan");
    super::optimize_and_prune_reachable_ex(
        &mut m,
        &mut plan1,
        true,
        true,
        true,
        false,
        crate::opt::OptCfg::from_mode(crate::worklist::opt_mode::O1, false),
        true,
    );

    // `m.measured.funcs[0].words` MUST STILL be `u32::MAX` (never un-forgotten with stale `mf.refs`!).
    assert_eq!(
        m.measured.as_ref().unwrap().funcs[0].words,
        u32::MAX,
        "peephole must preserve Measured::forget sentinel u32::MAX when mf.refs is stale"
    );

    // 2. Second `strip::Funcs::reachable` (inside `concorde-codegen` after `concorde-opt`!):
    //    `f2` MUST STILL BE LIVE (previously dead-stripped -> `OP_CALL` `K_B26` `bad: true` crash!).
    let plan2 = concorde_codegen::strip::Funcs::reachable(&m);
    let r2_2 = plan2.of_id[f2.0 as usize] as usize;
    assert!(plan2.live[r2_2], "spec callee f2 must remain live in second strip::Funcs::reachable!");
}

#[test]
fn wave120_frameaddr_48b_w40_w48_pins_all_6_words_during_compaction() {
    let mut sc = Scratch::default();
    // Reproduce exact `pm_host` `Buffer::drop` / 64B `W64` return shape:
    // - `OP_CALL` + `OP_RETVAL 0..=7` writes 8 contiguous words into `[400, 464)` (64B `Base::Fr`).
    // - `OP_FRAMEADDR` takes `&mut buf` at `400` and passes it to a drop call!
    // - Frame compaction MUST keep ALL 8 words `[fa, fa + 64)` contiguous in exact +0..+56 order
    //   and NEVER relocate words 4..7 (`+32..+56`) or overlap `fa.d` into `[fa, fa + 64)`!
    let mut ops = vec![
        pro(8192),
        call(1),
        opf(OP_RETVAL, TY_I64, 0, 400, 0, 0),
        opf(OP_RETVAL, TY_I64, 1, 408, 0, 0),
        opf(OP_RETVAL, TY_I64, 2, 416, 0, 0),
        opf(OP_RETVAL, TY_I64, 3, 424, 0, 0),
        opf(OP_RETVAL, TY_I64, 4, 432, 0, 0),
        opf(OP_RETVAL, TY_I64, 5, 440, 0, 0),
        opf(OP_RETVAL, TY_I64, 6, 448, 0, 0),
        opf(OP_RETVAL, TY_I64, 7, 456, 0, 0),
        op(OP_FRAMEADDR, TY_PTR, 5000, 400, 0),
        opf(OP_ARG, TY_PTR, 0, 0, 5000, 0),
        call(2),
        ret(),
    ];
    let n = optimize_ops(&mut sc, &mut ops, &mut [], 0, false, true, false, Some((0, 16)));
    let fa = ops[1..n].iter().find(|o| o.code == OP_FRAMEADDR).expect("OP_FRAMEADDR present");
    let retvals: Vec<(u16, u32)> = ops[1..n]
        .iter()
        .filter(|o| o.code == OP_RETVAL)
        .map(|o| (o.flags & 7, o.d))
        .collect();
    assert_eq!(retvals.len(), 8, "all 8 OP_RETVAL words must remain live: {retvals:?}");
    for (k, &(sub, dst)) in retvals.iter().enumerate() {
        assert_eq!(sub, k as u16);
        assert_eq!(
            dst,
            fa.a + (k as u32) * 8,
            "OP_RETVAL word {k} must stay pinned at fa.a + {} (got {dst}, fa.a={})",
            k * 8,
            fa.a
        );
    }
    assert!(
        fa.d + 8 <= fa.a || fa.d >= fa.a + 64,
        "OP_FRAMEADDR dest slot {} must NOT overlap 64B object [{}, {})",
        fa.d,
        fa.a,
        fa.a + 64
    );
}

#[test]
fn wave122d_x86_compacts_sub_4k_frames_above_1536b_down_to_out_args_x86() {
    assert_eq!(crate::fx::OUT_ARGS_X86, 256);
    // Case 1: no `OP_ARGSTK` -> reclaims unused outgoing-arg space too (`<= 64 B`).
    let mut sc = Scratch::default();
    let mut ops = vec![
        pro(2048),
        op(OP_CONST, TY_I64, 1024, 1, 0),
        opf(OP_ARG, TY_I64, 0, 0, 1024, 0),
        call(1),
        op(OP_CONST, TY_I64, 1984, 2, 0),
        opf(OP_ARG, TY_I64, 0, 0, 1984, 0),
        call(2),
        ret(),
    ];
    let _n = optimize_ops(&mut sc, &mut ops, &mut [], 0, false, true, true, Some((0, 16)));
    assert!(
        ops[0].a <= 64,
        "x86_64 2048 B frame with no OP_ARGSTK must compact to <= 64 B, got {}",
        ops[0].a
    );
    // Case 2: active `OP_ARGSTK` at offset 248 (needs 256 B) -> preserves `[0, 256)` strictly!
    let mut ops2 = vec![
        pro(2048),
        op(OP_CONST, TY_I64, 1024, 1, 0),
        opf(OP_ARGSTK, TY_I64, 0, 0, 1024, 248),
        call(1),
        op(OP_CONST, TY_I64, 1984, 2, 0),
        opf(OP_ARG, TY_I64, 0, 0, 1984, 0),
        call(2),
        ret(),
    ];
    let _n2 = optimize_ops(&mut sc, &mut ops2, &mut [], 0, false, true, true, Some((0, 16)));
    assert!(
        ops2[0].a >= crate::fx::OUT_ARGS_X86 && ops2[0].a <= 384,
        "x86_64 2048 B frame with 256 B OP_ARGSTK must compact into [256, 384] B, got {}",
        ops2[0].a
    );
}

#[test]
fn wave133_arm64_compacts_1024b_recursive_frame_and_trims_unused_out_args() {
    let mut sc = Scratch::default();
    // 1. ARM64 1744 B recursive parser-like frame with disjoint dead temporaries compacts below 64 B.
    let mut ops = vec![
        pro(1744),
        op(OP_CONST, TY_I64, 256, 11, 0),
        opf(OP_ARG, TY_I64, 0, 0, 256, 0),
        call(1),
        op(OP_CONST, TY_I64, 960, 22, 0),
        opf(OP_ARG, TY_I64, 0, 0, 960, 0),
        call(2),
        op(OP_CONST, TY_I64, 1680, 33, 0),
        opf(OP_ARG, TY_I64, 0, 0, 1680, 0),
        call(3),
        ret(),
    ];
    let _n = optimize_ops(&mut sc, &mut ops, &mut [], 0, false, true, false, Some((0, 16)));
    assert!(ops[0].a <= 64, "ARM64 1744 B disjoint-temp frame must compact to <= 64 B, got {}", ops[0].a);

    // 2. Small 240 B non-leaf frame with zero `OP_ARGSTK` reclaims unused 192 B outgoing-arg reservation -> 48 B.
    let mut small = vec![
        pro(240),
        opf(OP_PARAM, TY_I64, 0, 192, 0, 0),
        op(OP_FRAMEADDR, TY_PTR, 200, 208, 0),
        opf(OP_ARG, TY_I64, 0, 0, 192, 0),
        opf(OP_ARG, TY_PTR, 1, 0, 200, 0),
        call(1),
        ret(),
    ];
    let _ns = optimize_ops(&mut sc, &mut small, &mut [], 0, false, true, false, Some((0, 16)));
    assert_eq!(small[0].a, 48, "240 B frame with zero OP_ARGSTK must trim 192 B -> 48 B");
    let fa = small.iter().find(|o| o.code == OP_FRAMEADDR).expect("OP_FRAMEADDR present");
    assert_eq!(fa.a, 16, "OP_FRAMEADDR offset 208 must shift down by 192 -> 16");

    // 3. Small 240 B frame WITH `OP_ARGSTK` at byte 16 (needs 32 B) and `far_align = 32` shifts by multiple of 32.
    let mut with_stk = vec![
        pro(240),
        opf(OP_PARAM, TY_I64, 0, 192, 0, 0),
        opf(OP_ARGSTK, TY_I64, 0, 0, 192, 16),
        call(1),
        ret(),
    ];
    let _nw = optimize_ops(&mut sc, &mut with_stk, &mut [], 0, false, true, false, Some((0, 32)));
    assert_eq!(with_stk[0].a, 80, "240 B frame with 32 B OP_ARGSTK & align 32 must trim 160 B -> 80 B");
}
