//! Expression-level Polonius fact scanner (`cpu_scan_expr`, 1:1 mirror of `scan_expr.metal`).

use super::helpers::*;
use super::*;
use crate::bytecode::*;

pub(super) fn cpu_scan_expr(
    tokens: &[Token],
    expr_start: usize,
    expr_end: usize,
    nc_hashes: &[u32],
    nc_mask: u32,
    cp_hashes: &[u32],
    cp_mask: u32,
    method_hashes: &[u32],
    method_kinds: &[u32],
    method_mask: u32,
    fn_ret_hashes: &[u32],
    fn_ret_kinds: &[u32],
    fn_ret_mask: u32,
    facts: &mut BckFnFacts,
    ctx: &CpuExtractCtx,
    pt: u32,
    target_var: u32,
    is_let_init: bool,
    is_ret_expr: bool,
) {
    if pt as usize >= BCK_MAX_POINTS || expr_start >= expr_end {
        return;
    }
    let pt_i = pt as usize;
    let mut s = expr_start;
    let mut e = expr_end;

    for _ in 0..8 {
        if e > s + 1 && tokens[s].kind == TOK_LPAREN && tokens[e - 1].kind == TOK_RPAREN {
            let match_end = cpu_skip_balanced(tokens, s, e, TOK_LPAREN, TOK_RPAREN);
            if match_end == e {
                s += 1;
                e -= 1;
                continue;
            }
        }
        break;
    }
    if s >= e {
        return;
    }

    let mut has_top_binop = false;
    {
        let (mut pd, mut bd, mut cd) = (0u32, 0u32, 0u32);
        let mut exp_val = true;
        for tok in &tokens[s..e] {
            let k = tok.kind;
            if k == TOK_LPAREN {
                pd += 1;
                exp_val = true;
                continue;
            }
            if k == TOK_RPAREN {
                pd = pd.saturating_sub(1);
                exp_val = false;
                continue;
            }
            if k == TOK_LBRACKET {
                bd += 1;
                exp_val = true;
                continue;
            }
            if k == TOK_RBRACKET {
                bd = bd.saturating_sub(1);
                exp_val = false;
                continue;
            }
            if k == TOK_LBRACE {
                cd += 1;
                exp_val = true;
                continue;
            }
            if k == TOK_RBRACE {
                cd = cd.saturating_sub(1);
                exp_val = false;
                continue;
            }
            if pd == 0 && bd == 0 && cd == 0 {
                if !exp_val && cpu_is_binary_op(k) {
                    has_top_binop = true;
                    break;
                }
                if matches!(
                    k,
                    TOK_IDENT
                        | TOK_INT
                        | TOK_STRING
                        | TOK_CHAR
                        | TOK_FLOAT
                        | TOK_INT_U64
                        | TOK_INT_U32
                        | TOK_INT_U8
                        | TOK_INT_I32
                        | TOK_KW_TRUE
                        | TOK_KW_FALSE
                        | TOK_KW_SELF_VAL
                ) {
                    exp_val = false;
                } else {
                    exp_val = true;
                }
            }
        }
    }

    // Shape A: pure borrow `& [mut] place`
    if !has_top_binop && (tokens[s].kind == TOK_AMP || tokens[s].kind == TOK_AMP_AMP) {
        let amp_tok = s as u32;
        let mut p = s + 1;
        let mut is_mut = false;
        if p < e && tokens[p].kind == TOK_KW_MUT {
            is_mut = true;
            p += 1;
        }
        let mut is_reborrow_deref = false;
        if p < e && tokens[p].kind == TOK_STAR {
            is_reborrow_deref = true;
            p += 1;
        }
        if p < e && tokens[p].kind == TOK_LPAREN {
            p += 1;
        }
        if p < e && (tokens[p].kind == TOK_IDENT || cpu_is_self_val(tokens[p])) {
            let h = if cpu_is_self_val(tokens[p]) { BCK_HASH_SELF } else { tokens[p].data };
            let v = cpu_lookup_var(ctx, facts.num_vars, h);
            let after_base = p + 1;
            let has_field_or_idx =
                after_base < e && (tokens[after_base].kind == TOK_DOT || tokens[after_base].kind == TOK_LBRACKET);
            if (v as usize) < BCK_MAX_VARS {
                let vbit = 1u64 << v;
                facts.pt_use[pt_i] |= vbit;
                let v_is_ref = (facts.var_is_ref_mask & vbit) != 0;
                let v_is_param_ref = (facts.var_is_param_ref_mask & vbit) != 0;
                if is_reborrow_deref || (v_is_ref && has_field_or_idx) {
                    if is_mut && v_is_ref && (facts.var_is_mut_ref_mask & vbit) == 0 {
                        facts.pt_ret_info[pt_i] |= BCK_RET_IMMEDIATE_CONFLICT;
                    }
                    if (target_var as usize) < BCK_MAX_VARS {
                        facts.var_is_ref_mask |= 1u64 << target_var;
                        if is_mut {
                            facts.var_is_mut_ref_mask |= 1u64 << target_var;
                        }
                        cpu_add_subset(facts, v, target_var);
                    }
                    if is_ret_expr {
                        cpu_set_ret_var(facts, pt, v);
                    }
                } else {
                    if is_mut {
                        facts.pt_borrow_mut[pt_i] |= vbit;
                    } else {
                        facts.pt_borrow_imm[pt_i] |= vbit;
                    }
                    let is_local = !v_is_param_ref;
                    let lid = cpu_alloc_loan(facts, v, is_mut, is_local, amp_tok);
                    if lid != BCK_INVALID_U32 {
                        facts.pt_loan_issued[pt_i] |= 1u32 << lid;
                        if (target_var as usize) < BCK_MAX_VARS {
                            facts.var_init_loans[target_var as usize] |= 1u32 << lid;
                            facts.var_is_ref_mask |= 1u64 << target_var;
                            if is_mut {
                                facts.var_is_mut_ref_mask |= 1u64 << target_var;
                            }
                        }
                    }
                    if is_ret_expr && is_local {
                        facts.pt_ret_info[pt_i] |= BCK_RET_DIRECT_LOCAL_REF;
                    }
                }
            }
            let mut scan = after_base;
            while scan < e {
                if tokens[scan].kind == TOK_LBRACKET {
                    let idx_end = cpu_skip_balanced(tokens, scan, e, TOK_LBRACKET, TOK_RBRACKET);
                    if idx_end > scan + 1 {
                        for tok in &tokens[(scan + 1)..(idx_end - 1)] {
                            if tok.kind == TOK_IDENT {
                                let iv = cpu_lookup_var(ctx, facts.num_vars, tok.data);
                                if (iv as usize) < BCK_MAX_VARS {
                                    facts.pt_use[pt_i] |= 1u64 << iv;
                                }
                            }
                        }
                    }
                    scan = idx_end;
                    continue;
                }
                scan += 1;
            }
        }
        return;
    }

    // Shape B: bare variable `v`
    if !has_top_binop && e == s + 1 && (tokens[s].kind == TOK_IDENT || cpu_is_self_val(tokens[s])) {
        let h = if cpu_is_self_val(tokens[s]) { BCK_HASH_SELF } else { tokens[s].data };
        let v = cpu_lookup_var(ctx, facts.num_vars, h);
        if (v as usize) < BCK_MAX_VARS {
            let vbit = 1u64 << v;
            facts.pt_use[pt_i] |= vbit;
            if (facts.var_is_move_mask & vbit) != 0 {
                facts.pt_moved[pt_i] |= vbit;
                if is_let_init && (target_var as usize) < BCK_MAX_VARS {
                    facts.var_is_move_mask |= 1u64 << target_var;
                }
            }
            if (facts.var_is_ref_mask & vbit) != 0 {
                if (target_var as usize) < BCK_MAX_VARS {
                    facts.var_is_ref_mask |= 1u64 << target_var;
                    if (facts.var_is_mut_ref_mask & vbit) != 0 {
                        facts.var_is_mut_ref_mask |= 1u64 << target_var;
                    }
                    cpu_add_subset(facts, v, target_var);
                }
                if is_ret_expr {
                    cpu_set_ret_var(facts, pt, v);
                }
            } else if is_ret_expr && (facts.fn_flags & BCK_FN_RETURNS_REF) != 0 {
                cpu_set_ret_var(facts, pt, v);
            }
        }
        return;
    }

    // Shape C: general expression scan
    // Only apply Move/Ref type inference when the constructor/call spans the entire RHS expression
    // (so trailing `.unwrap()`, `.len()`, `.field`, `?`, etc. do not inherit the receiver's type).
    if is_let_init && (target_var as usize) < BCK_MAX_VARS && !has_top_binop {
        let t0 = tokens[s];
        if t0.kind == TOK_IDENT || cpu_is_self_ty(t0) {
            let mut after_t0 = s + 1;
            if after_t0 + 1 < e && tokens[after_t0].kind == TOK_COLON_COLON && tokens[after_t0 + 1].kind == TOK_LT {
                after_t0 = cpu_skip_angles(tokens, after_t0 + 1, e);
            }
            if after_t0 < e && tokens[after_t0].kind == TOK_LBRACE {
                let end_lit = cpu_skip_balanced(tokens, after_t0, e, TOK_LBRACE, TOK_RBRACE);
                if end_lit == e && (cpu_is_self_ty(t0) || !cpu_hashset_contains(cp_hashes, cp_mask, t0.data)) {
                    facts.var_is_move_mask |= 1u64 << target_var;
                }
            } else if s + 1 < e && tokens[s + 1].kind == TOK_COLON_COLON {
                let mut q = s + 1;
                for _ in 0..8 {
                    if q < e && tokens[q].kind == TOK_COLON_COLON {
                        q += 1;
                        if q < e && tokens[q].kind == TOK_LT {
                            q = cpu_skip_angles(tokens, q, e);
                        } else if q < e && tokens[q].kind == TOK_IDENT {
                            q += 1;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if q < e && tokens[q].kind == TOK_LPAREN {
                    q = cpu_skip_balanced(tokens, q, e, TOK_LPAREN, TOK_RPAREN);
                } else if q < e && tokens[q].kind == TOK_LBRACE {
                    q = cpu_skip_balanced(tokens, q, e, TOK_LBRACE, TOK_RBRACE);
                }
                if q == e && (cpu_is_self_ty(t0) || cpu_is_noncopy_type_hash(t0.data, nc_hashes, nc_mask)) {
                    facts.var_is_move_mask |= 1u64 << target_var;
                }
            } else if t0.kind == TOK_IDENT && t0.data == BCK_HASH_VEC_MAC && s + 1 < e && tokens[s + 1].kind == TOK_BANG
            {
                facts.var_is_move_mask |= 1u64 << target_var;
            } else if t0.kind == TOK_IDENT && s + 1 < e && tokens[s + 1].kind == TOK_LPAREN {
                let end_call = cpu_skip_balanced(tokens, s + 1, e, TOK_LPAREN, TOK_RPAREN);
                if end_call == e {
                    let rk = cpu_hashmap_lookup(fn_ret_hashes, fn_ret_kinds, fn_ret_mask, t0.data);
                    if rk == BCK_FNRET_MOVE {
                        facts.var_is_move_mask |= 1u64 << target_var;
                    } else if rk == BCK_FNRET_REF {
                        facts.var_is_ref_mask |= 1u64 << target_var;
                    }
                }
            }
        }
    }

    let mut call_stack = [CpuCallFrame::default(); BCK_MAX_CALL_DEPTH];
    let mut call_sp = 0usize;
    let mut paren_depth = 0u32;
    let mut brace_depth_rel = 0u32;
    let mut struct_brace_mask = 0u64;
    let mut expr_moved_mask = 0u64;
    let mut expect_value = true;
    let mut at_struct_field_pos = false;
    let mut next_is_deref = false;

    let mut p = s;
    while p < e {
        let guard = p;
        let tok = tokens[p];
        let k = tok.kind;

        if k == TOK_RPAREN {
            if call_sp > 0 && call_stack[call_sp - 1].paren_depth == paren_depth {
                call_sp -= 1;
            }
            paren_depth = paren_depth.saturating_sub(1);
            expect_value = false;
            next_is_deref = false;
            p += 1;
            continue;
        }
        if k == TOK_RBRACE {
            if brace_depth_rel > 0 {
                struct_brace_mask &= !(1u64 << (brace_depth_rel & 63));
                brace_depth_rel -= 1;
            }
            at_struct_field_pos = false;
            expect_value = false;
            next_is_deref = false;
            p += 1;
            continue;
        }
        if k == TOK_RBRACKET {
            expect_value = false;
            next_is_deref = false;
            p += 1;
            continue;
        }
        if k == TOK_COMMA {
            expect_value = true;
            next_is_deref = false;
            if brace_depth_rel > 0 && (struct_brace_mask & (1u64 << (brace_depth_rel & 63))) != 0 {
                at_struct_field_pos = true;
            }
            p += 1;
            continue;
        }
        if k == TOK_LPAREN {
            paren_depth += 1;
            expect_value = true;
            next_is_deref = false;
            p += 1;
            continue;
        }
        if k == TOK_LBRACKET {
            expect_value = true;
            next_is_deref = false;
            p += 1;
            continue;
        }
        if k == TOK_LBRACE {
            brace_depth_rel += 1;
            expect_value = true;
            next_is_deref = false;
            p += 1;
            continue;
        }
        if k == TOK_KW_AS {
            p += 1;
            cpu_parse_type_flags(tokens, &mut p, e, nc_hashes, nc_mask);
            expect_value = false;
            next_is_deref = false;
            if p <= guard {
                p = guard + 1;
            }
            continue;
        }
        if at_struct_field_pos && k == TOK_IDENT && p + 1 < e && tokens[p + 1].kind == TOK_COLON {
            at_struct_field_pos = false;
            expect_value = true;
            p += 2;
            continue;
        }
        at_struct_field_pos = false;

        if k == TOK_STAR && expect_value {
            next_is_deref = true;
            expect_value = true;
            p += 1;
            continue;
        }

        if (k == TOK_AMP || k == TOK_AMP_AMP) && expect_value {
            let amp_tok = p as u32;
            p += 1;
            let mut is_mut = false;
            if p < e && tokens[p].kind == TOK_KW_MUT {
                is_mut = true;
                p += 1;
            }
            let mut is_reborrow = false;
            if p < e && tokens[p].kind == TOK_STAR {
                is_reborrow = true;
                p += 1;
            }
            if p < e && (tokens[p].kind == TOK_IDENT || cpu_is_self_val(tokens[p])) {
                let h = if cpu_is_self_val(tokens[p]) { BCK_HASH_SELF } else { tokens[p].data };
                let v = cpu_lookup_var(ctx, facts.num_vars, h);
                p += 1;
                if (v as usize) < BCK_MAX_VARS {
                    let vbit = 1u64 << v;
                    facts.pt_use[pt_i] |= vbit;
                    if !is_reborrow {
                        if is_mut {
                            facts.pt_borrow_mut[pt_i] |= vbit;
                        } else {
                            facts.pt_borrow_imm[pt_i] |= vbit;
                        }
                        if call_sp > 0 {
                            let ci = call_sp - 1;
                            if is_mut {
                                let conflict = (call_stack[ci].arg_mut_mask
                                    | call_stack[ci].arg_imm_mask
                                    | call_stack[ci].arg_use_mask
                                    | call_stack[ci].arg_move_mask)
                                    & vbit;
                                if conflict != 0 {
                                    facts.pt_ret_info[pt_i] |= BCK_RET_IMMEDIATE_CONFLICT;
                                }
                                call_stack[ci].arg_mut_mask |= vbit;
                            } else {
                                let conflict = (call_stack[ci].arg_mut_mask | call_stack[ci].arg_move_mask) & vbit;
                                if conflict != 0 {
                                    facts.pt_ret_info[pt_i] |= BCK_RET_IMMEDIATE_CONFLICT;
                                }
                                call_stack[ci].arg_imm_mask |= vbit;
                            }
                            let prop_tgt = call_stack[ci].propagate_ref_target;
                            if (prop_tgt as usize) < BCK_MAX_VARS {
                                let is_local = (facts.var_is_param_ref_mask & vbit) == 0;
                                let lid = cpu_alloc_loan(facts, v, is_mut, is_local, amp_tok);
                                if lid != BCK_INVALID_U32 {
                                    facts.pt_loan_issued[pt_i] |= 1u32 << lid;
                                    facts.var_init_loans[prop_tgt as usize] |= 1u32 << lid;
                                    facts.var_is_ref_mask |= 1u64 << prop_tgt;
                                }
                            }
                        }
                    }
                }
                for _ in 0..8 {
                    if p + 1 < e && tokens[p].kind == TOK_DOT && tokens[p + 1].kind == TOK_IDENT {
                        p += 2;
                    } else {
                        break;
                    }
                }
            }
            expect_value = false;
            next_is_deref = false;
            continue;
        }

        if k == TOK_IDENT && p + 1 < e && tokens[p + 1].kind == TOK_BANG {
            let is_borr_mac = cpu_is_borrow_macro_hash(tok.data);
            p += 2;
            if p < e && (tokens[p].kind == TOK_LPAREN || tokens[p].kind == TOK_LBRACKET) {
                if tokens[p].kind == TOK_LPAREN {
                    paren_depth += 1;
                    if call_sp < BCK_MAX_CALL_DEPTH {
                        call_stack[call_sp] = CpuCallFrame {
                            paren_depth,
                            is_borrow_macro: u32::from(is_borr_mac),
                            propagate_ref_target: BCK_NO_VAR,
                            ..Default::default()
                        };
                        call_sp += 1;
                    }
                }
                p += 1;
            }
            expect_value = true;
            next_is_deref = false;
            continue;
        }

        if (k == TOK_IDENT || cpu_is_self_ty(tok)) && p + 1 < e && tokens[p + 1].kind == TOK_COLON_COLON {
            let mut last_name = tok.data;
            p += 1;
            for _ in 0..6 {
                if p < e && tokens[p].kind == TOK_COLON_COLON {
                    p += 1;
                    if p < e && tokens[p].kind == TOK_LT {
                        p = cpu_skip_angles(tokens, p, e);
                    } else if p < e && tokens[p].kind == TOK_IDENT {
                        last_name = tokens[p].data;
                        p += 1;
                    }
                } else {
                    break;
                }
            }
            if p < e && tokens[p].kind == TOK_LBRACE {
                brace_depth_rel += 1;
                struct_brace_mask |= 1u64 << (brace_depth_rel & 63);
                at_struct_field_pos = true;
                expect_value = true;
                p += 1;
            } else if p < e && tokens[p].kind == TOK_LPAREN {
                paren_depth += 1;
                if call_sp < BCK_MAX_CALL_DEPTH {
                    let mut prop_tgt = BCK_NO_VAR;
                    if (target_var as usize) < BCK_MAX_VARS && paren_depth == 1 {
                        let tgt_is_ref = (facts.var_is_ref_mask & (1u64 << target_var)) != 0;
                        if tgt_is_ref
                            || cpu_hashmap_lookup(fn_ret_hashes, fn_ret_kinds, fn_ret_mask, last_name) == BCK_FNRET_REF
                        {
                            prop_tgt = target_var;
                        }
                    }
                    call_stack[call_sp] =
                        CpuCallFrame { paren_depth, propagate_ref_target: prop_tgt, ..Default::default() };
                    call_sp += 1;
                }
                expect_value = true;
                p += 1;
            } else {
                expect_value = false;
            }
            next_is_deref = false;
            continue;
        }

        if (k == TOK_IDENT || cpu_is_self_ty(tok)) && p + 1 < e && tokens[p + 1].kind == TOK_LBRACE {
            p += 2;
            brace_depth_rel += 1;
            struct_brace_mask |= 1u64 << (brace_depth_rel & 63);
            at_struct_field_pos = true;
            expect_value = true;
            next_is_deref = false;
            continue;
        }

        if k == TOK_IDENT && p + 1 < e && tokens[p + 1].kind == TOK_LPAREN {
            let fn_hash = tok.data;
            p += 2;
            paren_depth += 1;
            if call_sp < BCK_MAX_CALL_DEPTH {
                let mut prop_tgt = BCK_NO_VAR;
                if (target_var as usize) < BCK_MAX_VARS && paren_depth == 1 {
                    let tgt_is_ref = (facts.var_is_ref_mask & (1u64 << target_var)) != 0;
                    if tgt_is_ref
                        || cpu_hashmap_lookup(fn_ret_hashes, fn_ret_kinds, fn_ret_mask, fn_hash) == BCK_FNRET_REF
                    {
                        prop_tgt = target_var;
                    }
                }
                call_stack[call_sp] = CpuCallFrame {
                    paren_depth,
                    is_borrow_macro: u32::from(matches!(
                        fn_hash,
                        BCK_HASH_ERIS_WRITE_I64
                            | BCK_HASH_ERIS_FMT_PUSH
                            | BCK_HASH_ERIS_VEC_STRIDE
                            | BCK_HASH_ERIS_VEC_LOAD
                            | BCK_HASH_ERIS_VEC_STORE
                    )),
                    propagate_ref_target: prop_tgt,
                    ..Default::default()
                };
                call_sp += 1;
            }
            expect_value = true;
            next_is_deref = false;
            continue;
        }

        if k == TOK_IDENT || cpu_is_self_val(tok) {
            let h = if cpu_is_self_val(tok) { BCK_HASH_SELF } else { tok.data };
            let v = cpu_lookup_var(ctx, facts.num_vars, h);
            p += 1;
            let followed_by_dot = p < e && tokens[p].kind == TOK_DOT;
            let followed_by_idx = p < e && tokens[p].kind == TOK_LBRACKET;

            if (v as usize) < BCK_MAX_VARS {
                let vbit = 1u64 << v;
                facts.pt_use[pt_i] |= vbit;

                let is_direct_method = followed_by_dot
                    && p + 2 < e
                    && tokens[p + 1].kind == TOK_IDENT
                    && (tokens[p + 2].kind == TOK_LPAREN || tokens[p + 2].kind == TOK_COLON_COLON);

                if is_direct_method {
                    let mhash = tokens[p + 1].data;
                    let mut recv = cpu_hashmap_lookup(method_hashes, method_kinds, method_mask, mhash);
                    if recv == BCK_RECV_NONE && cpu_is_mutating_std_method(mhash) {
                        recv = BCK_RECV_MUT_REF;
                    }
                    if recv == BCK_RECV_MUT_REF {
                        let v_is_ref = (facts.var_is_ref_mask & vbit) != 0;
                        if v_is_ref {
                            if (facts.var_is_mut_ref_mask & vbit) == 0 {
                                facts.pt_ret_info[pt_i] |= BCK_RET_IMMEDIATE_CONFLICT;
                            }
                        } else {
                            facts.pt_borrow_mut[pt_i] |= vbit;
                            facts.pt_mutated[pt_i] |= vbit;
                        }
                    } else if recv == BCK_RECV_VALUE {
                        if (facts.var_is_move_mask & vbit) != 0 {
                            if (expr_moved_mask & vbit) != 0 {
                                facts.pt_ret_info[pt_i] |= BCK_RET_IMMEDIATE_UAM;
                            }
                            facts.pt_moved[pt_i] |= vbit;
                            expr_moved_mask |= vbit;
                        }
                    } else {
                        facts.pt_borrow_imm[pt_i] |= vbit;
                    }
                    p += 2;
                    if p + 1 < e && tokens[p].kind == TOK_COLON_COLON && tokens[p + 1].kind == TOK_LT {
                        p = cpu_skip_angles(tokens, p + 1, e);
                    }
                    if p < e && tokens[p].kind == TOK_LPAREN {
                        paren_depth += 1;
                        if call_sp < BCK_MAX_CALL_DEPTH {
                            call_stack[call_sp] =
                                CpuCallFrame { paren_depth, propagate_ref_target: BCK_NO_VAR, ..Default::default() };
                            call_sp += 1;
                        }
                        p += 1;
                        expect_value = true;
                        next_is_deref = false;
                        continue;
                    }
                } else if p < e && tokens[p].kind == TOK_EQ {
                    facts.pt_mutated[pt_i] |= vbit;
                } else if followed_by_dot
                    || followed_by_idx
                    || next_is_deref
                    || (p < e && matches!(tokens[p].kind, TOK_EQ_EQ | TOK_BANG_EQ | TOK_LT | TOK_LE | TOK_GT | TOK_GE))
                    || (p >= 2
                        && matches!(tokens[p - 2].kind, TOK_EQ_EQ | TOK_BANG_EQ | TOK_LT | TOK_LE | TOK_GT | TOK_GE))
                {
                    if call_sp > 0 {
                        let ci = call_sp - 1;
                        if (call_stack[ci].arg_mut_mask & vbit) != 0 {
                            facts.pt_ret_info[pt_i] |= BCK_RET_IMMEDIATE_CONFLICT;
                        }
                        call_stack[ci].arg_use_mask |= vbit;
                    }
                } else {
                    let in_borr_macro = call_sp > 0 && call_stack[call_sp - 1].is_borrow_macro != 0;
                    if (facts.var_is_move_mask & vbit) != 0 && !in_borr_macro {
                        if (expr_moved_mask & vbit) != 0 {
                            facts.pt_ret_info[pt_i] |= BCK_RET_IMMEDIATE_UAM;
                        }
                        facts.pt_moved[pt_i] |= vbit;
                        expr_moved_mask |= vbit;
                        if call_sp > 0 {
                            let ci = call_sp - 1;
                            if ((call_stack[ci].arg_imm_mask | call_stack[ci].arg_mut_mask) & vbit) != 0 {
                                facts.pt_ret_info[pt_i] |= BCK_RET_IMMEDIATE_CONFLICT;
                            }
                            call_stack[ci].arg_move_mask |= vbit;
                        }
                    } else if call_sp > 0 {
                        let ci = call_sp - 1;
                        if (call_stack[ci].arg_mut_mask & vbit) != 0 {
                            facts.pt_ret_info[pt_i] |= BCK_RET_IMMEDIATE_CONFLICT;
                        }
                        call_stack[ci].arg_use_mask |= vbit;
                        if (facts.var_is_ref_mask & vbit) != 0 {
                            let prop_tgt = call_stack[ci].propagate_ref_target;
                            if (prop_tgt as usize) < BCK_MAX_VARS {
                                cpu_add_subset(facts, v, prop_tgt);
                            }
                        }
                    }
                }
            }

            let mut opened_call = false;
            for _ in 0..8 {
                if p < e && tokens[p].kind == TOK_DOT {
                    if p + 2 < e && tokens[p + 1].kind == TOK_IDENT && tokens[p + 2].kind == TOK_LPAREN {
                        p += 3;
                        paren_depth += 1;
                        if call_sp < BCK_MAX_CALL_DEPTH {
                            call_stack[call_sp] =
                                CpuCallFrame { paren_depth, propagate_ref_target: BCK_NO_VAR, ..Default::default() };
                            call_sp += 1;
                        }
                        opened_call = true;
                        break;
                    } else if p + 1 < e && (tokens[p + 1].kind == TOK_IDENT || tokens[p + 1].kind == TOK_INT) {
                        p += 2;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            expect_value = opened_call;
            next_is_deref = false;
            continue;
        }

        if k == TOK_DOT {
            if p + 1 < e && (tokens[p + 1].kind == TOK_IDENT || tokens[p + 1].kind == TOK_INT) {
                if p + 2 < e && tokens[p + 1].kind == TOK_IDENT && tokens[p + 2].kind == TOK_LPAREN {
                    p += 3;
                    paren_depth += 1;
                    if call_sp < BCK_MAX_CALL_DEPTH {
                        call_stack[call_sp] =
                            CpuCallFrame { paren_depth, propagate_ref_target: BCK_NO_VAR, ..Default::default() };
                        call_sp += 1;
                    }
                    expect_value = true;
                } else {
                    p += 2;
                    expect_value = false;
                }
            } else {
                p += 1;
                expect_value = false;
            }
            next_is_deref = false;
            continue;
        }

        if matches!(
            k,
            TOK_INT
                | TOK_STRING
                | TOK_CHAR
                | TOK_FLOAT
                | TOK_INT_U64
                | TOK_INT_U32
                | TOK_INT_U8
                | TOK_INT_I32
                | TOK_KW_TRUE
                | TOK_KW_FALSE
        ) {
            expect_value = false;
            next_is_deref = false;
            p += 1;
            continue;
        }

        expect_value = true;
        next_is_deref = false;
        p += 1;
        if p <= guard {
            p = guard + 1;
        }
    }
}

pub(super) fn cpu_find_innermost_loop(ctx: &CpuExtractCtx) -> Option<usize> {
    let mut found = None;
    for i in 0..ctx.ctrl_sp {
        if ctx.ctrl[i].kind == BCK_CTRL_LOOP {
            found = Some(i);
        }
    }
    found
}
