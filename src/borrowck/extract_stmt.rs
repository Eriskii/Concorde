//! Statement-level Polonius fact extractors for `let` bindings and assignments/expressions (1:1 mirror of `extract_stmt.metal`).

use super::helpers::*;
use super::scan_expr::cpu_scan_expr;
use super::*;
use crate::bytecode::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn cpu_extract_let(
    tokens: &[Token],
    pos_ref: &mut usize,
    limit: usize,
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
    mut ctx: &mut CpuExtractCtx,
) {
    let mut pos = *pos_ref;
    (|| {
        let let_tok = pos as u32;
        pos += 1;
        if pos < limit && tokens[pos].kind == TOK_KW_MUT {
            pos += 1;
        }
        let mut var_id = BCK_NO_VAR;
        let mut var_hash = 0u32;
        let mut is_wildcard = false;
        if pos < limit
            && (tokens[pos].kind == TOK_IDENT || cpu_is_self_ty(tokens[pos]))
            && pos + 1 < limit
            && (tokens[pos + 1].kind == TOK_LBRACE || tokens[pos + 1].kind == TOK_LPAREN)
        {
            let is_braced = tokens[pos + 1].kind == TOK_LBRACE;
            let close_tok = cpu_skip_balanced(
                tokens,
                pos + 1,
                limit,
                if is_braced { TOK_LBRACE } else { TOK_LPAREN },
                if is_braced { TOK_RBRACE } else { TOK_RPAREN },
            );
            let tp = cpu_chain_pt(facts, &mut ctx, let_tok);
            for q in (pos + 2)..close_tok {
                if tokens[q].kind == TOK_IDENT {
                    if is_braced && q + 1 < close_tok && tokens[q + 1].kind == TOK_COLON {
                        continue;
                    }
                    let tv = cpu_declare_var(facts, &mut ctx, tokens[q].data);
                    if (tv as usize) < BCK_MAX_VARS && tp != BCK_NO_PT {
                        facts.pt_def[tp as usize] |= 1u64 << tv;
                        facts.pt_reinit[tp as usize] |= 1u64 << tv;
                    }
                }
            }
            pos = close_tok;
            is_wildcard = true;
        } else if pos < limit && tokens[pos].kind == TOK_IDENT {
            var_hash = tokens[pos].data;
            pos += 1;
        } else if pos < limit && tokens[pos].kind == TOK_UNDERSCORE {
            is_wildcard = true;
            pos += 1;
        } else if pos < limit && tokens[pos].kind == TOK_LPAREN {
            let rp = cpu_skip_balanced(tokens, pos, limit, TOK_LPAREN, TOK_RPAREN);
            let tp = cpu_chain_pt(facts, &mut ctx, let_tok);
            for tok in &tokens[(pos + 1)..rp] {
                if tok.kind == TOK_IDENT {
                    let tv = cpu_declare_var(facts, &mut ctx, tok.data);
                    if (tv as usize) < BCK_MAX_VARS && tp != BCK_NO_PT {
                        facts.pt_def[tp as usize] |= 1u64 << tv;
                        facts.pt_reinit[tp as usize] |= 1u64 << tv;
                    }
                }
            }
            pos = rp;
            is_wildcard = true;
        }

        let mut ty_flags = 0u32;
        if pos < limit && tokens[pos].kind == TOK_COLON {
            pos += 1;
            ty_flags = cpu_parse_type_flags(tokens, &mut pos, limit, nc_hashes, nc_mask);
        }

        if pos < limit && tokens[pos].kind == TOK_EQ {
            pos += 1;
            if pos + 2 < limit
                && tokens[pos].kind == TOK_APOSTROPHE
                && tokens[pos + 1].kind == TOK_IDENT
                && tokens[pos + 2].kind == TOK_COLON
            {
                pos += 3;
            }
            if pos < limit && tokens[pos].kind == TOK_KW_LOOP {
                if !is_wildcard && var_hash != 0 {
                    var_id = cpu_declare_var(facts, &mut ctx, var_hash);
                    if (var_id as usize) < BCK_MAX_VARS {
                        let vbit = 1u64 << var_id;
                        if (ty_flags & BCK_TY_IS_REF) != 0 {
                            facts.var_is_ref_mask |= vbit;
                            if (ty_flags & BCK_TY_IS_MUT_REF) != 0 {
                                facts.var_is_mut_ref_mask |= vbit;
                            }
                        } else if (ty_flags & BCK_TY_IS_MOVE) != 0 {
                            facts.var_is_move_mask |= vbit;
                        }
                    }
                }
                let lp_tok = pos as u32;
                pos += 1;
                let hdr_pt = cpu_chain_pt(facts, &mut ctx, lp_tok);
                let exit_pt = cpu_alloc_pt(facts, lp_tok);
                if (var_id as usize) < BCK_MAX_VARS && hdr_pt != BCK_NO_PT {
                    facts.pt_def[hdr_pt as usize] |= 1u64 << var_id;
                    facts.pt_reinit[hdr_pt as usize] |= 1u64 << var_id;
                }
                if pos < limit && tokens[pos].kind == TOK_LBRACE {
                    pos += 1;
                    ctx.scope_depth += 1;
                    cpu_push_ctrl(&mut ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, var_id, 0, 0);
                } else {
                    ctx.cur_pt = exit_pt;
                }
                return;
            }
            if pos < limit && tokens[pos].kind == TOK_KW_IF {
                if !is_wildcard && var_hash != 0 {
                    var_id = cpu_declare_var(facts, &mut ctx, var_hash);
                    if (var_id as usize) < BCK_MAX_VARS {
                        let vbit = 1u64 << var_id;
                        if (ty_flags & BCK_TY_IS_REF) != 0 {
                            facts.var_is_ref_mask |= vbit;
                            if (ty_flags & BCK_TY_IS_MUT_REF) != 0 {
                                facts.var_is_mut_ref_mask |= vbit;
                            }
                        } else if (ty_flags & BCK_TY_IS_MOVE) != 0 {
                            facts.var_is_move_mask |= vbit;
                        }
                    }
                }
                let if_tok = pos as u32;
                pos += 1;
                let cond_start = pos;
                let cond_end = cpu_find_cond_end(tokens, cond_start, limit, nc_hashes, nc_mask);
                let cond_pt = cpu_chain_pt(facts, &mut ctx, if_tok);
                let join_pt = cpu_alloc_pt(facts, cond_end as u32);
                cpu_scan_expr(
                    tokens,
                    cond_start,
                    cond_end,
                    nc_hashes,
                    nc_mask,
                    cp_hashes,
                    cp_mask,
                    method_hashes,
                    method_kinds,
                    method_mask,
                    fn_ret_hashes,
                    fn_ret_kinds,
                    fn_ret_mask,
                    facts,
                    &ctx,
                    cond_pt,
                    BCK_NO_VAR,
                    false,
                    false,
                );
                pos = cond_end;
                if pos < limit && tokens[pos].kind == TOK_LBRACE {
                    pos += 1;
                    ctx.scope_depth += 1;
                    cpu_push_ctrl(&mut ctx, BCK_CTRL_IF_THEN, cond_pt, join_pt, var_id, 1, 0);
                } else {
                    cpu_add_edge(facts, cond_pt, join_pt);
                    ctx.cur_pt = join_pt;
                }
                return;
            }
            if pos < limit && tokens[pos].kind == TOK_KW_MATCH {
                if !is_wildcard && var_hash != 0 {
                    var_id = cpu_declare_var(facts, &mut ctx, var_hash);
                    if (var_id as usize) < BCK_MAX_VARS {
                        let vbit = 1u64 << var_id;
                        if (ty_flags & BCK_TY_IS_REF) != 0 {
                            facts.var_is_ref_mask |= vbit;
                            if (ty_flags & BCK_TY_IS_MUT_REF) != 0 {
                                facts.var_is_mut_ref_mask |= vbit;
                            }
                        } else if (ty_flags & BCK_TY_IS_MOVE) != 0 {
                            facts.var_is_move_mask |= vbit;
                        }
                    }
                }
                let mt_tok = pos as u32;
                pos += 1;
                let sc_start = pos;
                let sc_end = cpu_find_cond_end(tokens, sc_start, limit, nc_hashes, nc_mask);
                let scrut_pt = cpu_chain_pt(facts, &mut ctx, mt_tok);
                let join_pt = cpu_alloc_pt(facts, sc_end as u32);
                cpu_scan_expr(
                    tokens,
                    sc_start,
                    sc_end,
                    nc_hashes,
                    nc_mask,
                    cp_hashes,
                    cp_mask,
                    method_hashes,
                    method_kinds,
                    method_mask,
                    fn_ret_hashes,
                    fn_ret_kinds,
                    fn_ret_mask,
                    facts,
                    &ctx,
                    scrut_pt,
                    BCK_NO_VAR,
                    false,
                    false,
                );
                pos = sc_end;
                if pos < limit && tokens[pos].kind == TOK_LBRACE {
                    pos += 1;
                    ctx.scope_depth += 1;
                    cpu_push_ctrl(&mut ctx, BCK_CTRL_MATCH, scrut_pt, join_pt, var_id, 1, 0);
                } else {
                    cpu_add_edge(facts, scrut_pt, join_pt);
                    ctx.cur_pt = join_pt;
                }
                return;
            }

            let rhs_start = pos;
            let rhs_end = cpu_find_stmt_end(tokens, rhs_start, limit);
            let lpt = cpu_chain_pt(facts, &mut ctx, let_tok);
            let mut new_v = BCK_NO_VAR;
            if !is_wildcard && var_hash != 0 {
                if (facts.num_vars as usize) < BCK_MAX_VARS {
                    new_v = facts.num_vars;
                    facts.num_vars += 1;
                    ctx.var_hashes[new_v as usize] = var_hash;
                    ctx.var_scopes[new_v as usize] = ctx.scope_depth;
                } else {
                    new_v = cpu_lookup_var(&ctx, BCK_MAX_VARS as u32, var_hash);
                }
                if (new_v as usize) < BCK_MAX_VARS {
                    let vbit = 1u64 << new_v;
                    if (ty_flags & BCK_TY_IS_REF) != 0 {
                        facts.var_is_ref_mask |= vbit;
                        if (ty_flags & BCK_TY_IS_MUT_REF) != 0 {
                            facts.var_is_mut_ref_mask |= vbit;
                        }
                    } else if (ty_flags & BCK_TY_IS_MOVE) != 0 {
                        facts.var_is_move_mask |= vbit;
                    }
                }
            }

            cpu_scan_expr(
                tokens,
                rhs_start,
                rhs_end,
                nc_hashes,
                nc_mask,
                cp_hashes,
                cp_mask,
                method_hashes,
                method_kinds,
                method_mask,
                fn_ret_hashes,
                fn_ret_kinds,
                fn_ret_mask,
                facts,
                &ctx,
                lpt,
                new_v,
                true,
                false,
            );

            if (new_v as usize) < BCK_MAX_VARS {
                ctx.var_active_mask |= 1u64 << new_v;
                if lpt != BCK_NO_PT {
                    facts.pt_def[lpt as usize] |= 1u64 << new_v;
                    facts.pt_reinit[lpt as usize] |= 1u64 << new_v;
                }
            }
            pos = rhs_end;
            if pos < limit && tokens[pos].kind == TOK_SEMI {
                pos += 1;
            }
            return;
        } else {
            let end_s = cpu_find_stmt_end(tokens, pos, limit);
            if !is_wildcard && var_hash != 0 {
                var_id = cpu_declare_var(facts, &mut ctx, var_hash);
                if (var_id as usize) < BCK_MAX_VARS {
                    let vbit = 1u64 << var_id;
                    if (ty_flags & BCK_TY_IS_REF) != 0 {
                        facts.var_is_ref_mask |= vbit;
                        if (ty_flags & BCK_TY_IS_MUT_REF) != 0 {
                            facts.var_is_mut_ref_mask |= vbit;
                        }
                    } else if (ty_flags & BCK_TY_IS_MOVE) != 0 {
                        facts.var_is_move_mask |= vbit;
                    }
                }
            }
            pos = end_s;
            if pos < limit && tokens[pos].kind == TOK_SEMI {
                pos += 1;
            }
            return;
        }
    })();
    *pos_ref = pos;
}

#[allow(clippy::too_many_arguments)]
pub(super) fn cpu_extract_assign_or_expr(
    tokens: &[Token],
    pos_ref: &mut usize,
    limit: usize,
    guard: usize,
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
    mut ctx: &mut CpuExtractCtx,
) {
    let mut pos = *pos_ref;
    let top = if ctx.ctrl_sp > 0 { ctx.ctrl[ctx.ctrl_sp - 1] } else { CpuCtrlFrame::default() };
    (|| {
        // Assignment or expression / tail statement
        let stmt_start = pos;
        let stmt_end = cpu_find_stmt_end(tokens, stmt_start, limit);
        let has_semi = stmt_end < limit && tokens[stmt_end].kind == TOK_SEMI;
        let is_block_tail = !has_semi && stmt_end < limit && tokens[stmt_end].kind == TOK_RBRACE;

        let mut eq_pos = None;
        {
            let (mut pd, mut bd, mut cd) = (0u32, 0u32, 0u32);
            for q in stmt_start..stmt_end {
                let qk = tokens[q].kind;
                if qk == TOK_LPAREN {
                    pd += 1;
                } else if qk == TOK_RPAREN {
                    pd = pd.saturating_sub(1);
                } else if qk == TOK_LBRACKET {
                    bd += 1;
                } else if qk == TOK_RBRACKET {
                    bd = bd.saturating_sub(1);
                } else if qk == TOK_LBRACE {
                    cd += 1;
                } else if qk == TOK_RBRACE {
                    cd = cd.saturating_sub(1);
                } else if pd == 0 && bd == 0 && cd == 0 && cpu_is_assign_op(qk) {
                    eq_pos = Some(q);
                    break;
                }
            }
        }

        if let Some(ep) = eq_pos {
            let op = tokens[ep].kind;
            let rhs_start = ep + 1;
            let rhs_end = stmt_end;

            if tokens[stmt_start].kind == TOK_STAR {
                let apt = cpu_chain_pt(facts, &mut ctx, stmt_start as u32);
                cpu_scan_expr(
                    tokens,
                    rhs_start,
                    rhs_end,
                    nc_hashes,
                    nc_mask,
                    cp_hashes,
                    cp_mask,
                    method_hashes,
                    method_kinds,
                    method_mask,
                    fn_ret_hashes,
                    fn_ret_kinds,
                    fn_ret_mask,
                    facts,
                    &ctx,
                    apt,
                    BCK_NO_VAR,
                    false,
                    false,
                );
                let mut rp = stmt_start + 1;
                if rp < ep && tokens[rp].kind == TOK_LPAREN {
                    rp += 1;
                }
                if rp < ep && (tokens[rp].kind == TOK_IDENT || cpu_is_self_val(tokens[rp])) {
                    let rh = if cpu_is_self_val(tokens[rp]) { BCK_HASH_SELF } else { tokens[rp].data };
                    let rv = cpu_lookup_var(&ctx, facts.num_vars, rh);
                    if (rv as usize) < BCK_MAX_VARS && apt != BCK_NO_PT {
                        let rbit = 1u64 << rv;
                        facts.pt_use[apt as usize] |= rbit;
                        if (facts.var_is_ref_mask & rbit) != 0 && (facts.var_is_mut_ref_mask & rbit) == 0 {
                            facts.pt_ret_info[apt as usize] |= BCK_RET_IMMEDIATE_CONFLICT;
                        }
                    }
                }
            } else if ep == stmt_start + 1
                && (tokens[stmt_start].kind == TOK_IDENT || cpu_is_self_val(tokens[stmt_start]))
            {
                let lh = if cpu_is_self_val(tokens[stmt_start]) { BCK_HASH_SELF } else { tokens[stmt_start].data };
                let lv = cpu_lookup_var(&ctx, facts.num_vars, lh);
                let rhs_is_ref_rebind = op == TOK_EQ
                    && rhs_start < rhs_end
                    && (tokens[rhs_start].kind == TOK_AMP
                        || tokens[rhs_start].kind == TOK_AMP_AMP
                        || ((lv as usize) < BCK_MAX_VARS && (facts.var_is_ref_mask & (1u64 << lv)) != 0));

                if op == TOK_EQ && rhs_start < rhs_end && tokens[rhs_start].kind == TOK_KW_IF {
                    pos = rhs_start + 1;
                    let cond_start = pos;
                    let cond_end = cpu_find_cond_end(tokens, cond_start, limit, nc_hashes, nc_mask);
                    let cond_pt = cpu_chain_pt(facts, &mut ctx, rhs_start as u32);
                    let join_pt = cpu_alloc_pt(facts, cond_end as u32);
                    cpu_scan_expr(
                        tokens,
                        cond_start,
                        cond_end,
                        nc_hashes,
                        nc_mask,
                        cp_hashes,
                        cp_mask,
                        method_hashes,
                        method_kinds,
                        method_mask,
                        fn_ret_hashes,
                        fn_ret_kinds,
                        fn_ret_mask,
                        facts,
                        &ctx,
                        cond_pt,
                        BCK_NO_VAR,
                        false,
                        false,
                    );
                    pos = cond_end;
                    if pos < limit && tokens[pos].kind == TOK_LBRACE {
                        pos += 1;
                        ctx.scope_depth += 1;
                        cpu_push_ctrl(&mut ctx, BCK_CTRL_IF_THEN, cond_pt, join_pt, lv, 2, 0);
                    } else {
                        cpu_add_edge(facts, cond_pt, join_pt);
                        ctx.cur_pt = join_pt;
                    }
                    return;
                }
                if op == TOK_EQ && rhs_start < rhs_end && tokens[rhs_start].kind == TOK_KW_MATCH {
                    pos = rhs_start + 1;
                    let sc_start = pos;
                    let sc_end = cpu_find_cond_end(tokens, sc_start, limit, nc_hashes, nc_mask);
                    let scrut_pt = cpu_chain_pt(facts, &mut ctx, rhs_start as u32);
                    let join_pt = cpu_alloc_pt(facts, sc_end as u32);
                    cpu_scan_expr(
                        tokens,
                        sc_start,
                        sc_end,
                        nc_hashes,
                        nc_mask,
                        cp_hashes,
                        cp_mask,
                        method_hashes,
                        method_kinds,
                        method_mask,
                        fn_ret_hashes,
                        fn_ret_kinds,
                        fn_ret_mask,
                        facts,
                        &ctx,
                        scrut_pt,
                        BCK_NO_VAR,
                        false,
                        false,
                    );
                    if (lv as usize) < BCK_MAX_VARS && scrut_pt != BCK_NO_PT {
                        let lbit = 1u64 << lv;
                        facts.pt_mutated[scrut_pt as usize] |= lbit;
                        facts.pt_def[scrut_pt as usize] |= lbit;
                        facts.pt_reinit[scrut_pt as usize] |= lbit;
                    }
                    pos = sc_end;
                    if pos < limit && tokens[pos].kind == TOK_LBRACE {
                        pos += 1;
                        ctx.scope_depth += 1;
                        cpu_push_ctrl(&mut ctx, BCK_CTRL_MATCH, scrut_pt, join_pt, lv, 2, 0);
                    } else {
                        cpu_add_edge(facts, scrut_pt, join_pt);
                        ctx.cur_pt = join_pt;
                    }
                    return;
                }
                let assign_lbl_loop = op == TOK_EQ
                    && rhs_start + 3 < rhs_end
                    && tokens[rhs_start].kind == TOK_APOSTROPHE
                    && tokens[rhs_start + 1].kind == TOK_IDENT
                    && tokens[rhs_start + 2].kind == TOK_COLON
                    && tokens[rhs_start + 3].kind == TOK_KW_LOOP;
                if op == TOK_EQ && rhs_start < rhs_end && (tokens[rhs_start].kind == TOK_KW_LOOP || assign_lbl_loop) {
                    let lp_pos = if assign_lbl_loop { rhs_start + 3 } else { rhs_start };
                    pos = lp_pos + 1;
                    let hdr_pt = cpu_chain_pt(facts, &mut ctx, lp_pos as u32);
                    let exit_pt = cpu_alloc_pt(facts, lp_pos as u32);
                    if (lv as usize) < BCK_MAX_VARS && hdr_pt != BCK_NO_PT {
                        let lbit = 1u64 << lv;
                        facts.pt_mutated[hdr_pt as usize] |= lbit;
                        facts.pt_def[hdr_pt as usize] |= lbit;
                        facts.pt_reinit[hdr_pt as usize] |= lbit;
                    }
                    if pos < limit && tokens[pos].kind == TOK_LBRACE {
                        pos += 1;
                        ctx.scope_depth += 1;
                        cpu_push_ctrl(&mut ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, lv, 0, 0);
                    } else {
                        ctx.cur_pt = exit_pt;
                    }
                    return;
                }
                if op == TOK_EQ && rhs_start < rhs_end && tokens[rhs_start].kind == TOK_LBRACE {
                    let bpt = cpu_chain_pt(facts, &mut ctx, rhs_start as u32);
                    if (lv as usize) < BCK_MAX_VARS && bpt != BCK_NO_PT {
                        let lbit = 1u64 << lv;
                        facts.pt_mutated[bpt as usize] |= lbit;
                        facts.pt_def[bpt as usize] |= lbit;
                        facts.pt_reinit[bpt as usize] |= lbit;
                    }
                    pos = rhs_start + 1;
                    ctx.scope_depth += 1;
                    cpu_push_ctrl(&mut ctx, BCK_CTRL_BLOCK, bpt, BCK_NO_PT, lv, 0, 0);
                    return;
                }

                if op == TOK_EQ && rhs_is_ref_rebind {
                    let apt = cpu_chain_pt(facts, &mut ctx, stmt_start as u32);
                    cpu_scan_expr(
                        tokens,
                        rhs_start,
                        rhs_end,
                        nc_hashes,
                        nc_mask,
                        cp_hashes,
                        cp_mask,
                        method_hashes,
                        method_kinds,
                        method_mask,
                        fn_ret_hashes,
                        fn_ret_kinds,
                        fn_ret_mask,
                        facts,
                        &ctx,
                        apt,
                        lv,
                        false,
                        false,
                    );
                    if (lv as usize) < BCK_MAX_VARS && apt != BCK_NO_PT {
                        let lbit = 1u64 << lv;
                        facts.pt_mutated[apt as usize] |= lbit;
                        facts.pt_def[apt as usize] |= lbit;
                        facts.pt_reinit[apt as usize] |= lbit;
                    }
                } else if op == TOK_EQ {
                    if cpu_range_has_ident(tokens, rhs_start, rhs_end) {
                        let rhs_pt = cpu_chain_pt(facts, &mut ctx, rhs_start as u32);
                        cpu_scan_expr(
                            tokens,
                            rhs_start,
                            rhs_end,
                            nc_hashes,
                            nc_mask,
                            cp_hashes,
                            cp_mask,
                            method_hashes,
                            method_kinds,
                            method_mask,
                            fn_ret_hashes,
                            fn_ret_kinds,
                            fn_ret_mask,
                            facts,
                            &ctx,
                            rhs_pt,
                            BCK_NO_VAR,
                            false,
                            false,
                        );
                    }
                    let lhs_pt = cpu_chain_pt(facts, &mut ctx, stmt_start as u32);
                    if (lv as usize) < BCK_MAX_VARS && lhs_pt != BCK_NO_PT {
                        let lbit = 1u64 << lv;
                        facts.pt_mutated[lhs_pt as usize] |= lbit;
                        facts.pt_def[lhs_pt as usize] |= lbit;
                        facts.pt_reinit[lhs_pt as usize] |= lbit;
                    }
                } else {
                    if cpu_range_has_ident(tokens, rhs_start, rhs_end) {
                        let rhs_pt = cpu_chain_pt(facts, &mut ctx, rhs_start as u32);
                        cpu_scan_expr(
                            tokens,
                            rhs_start,
                            rhs_end,
                            nc_hashes,
                            nc_mask,
                            cp_hashes,
                            cp_mask,
                            method_hashes,
                            method_kinds,
                            method_mask,
                            fn_ret_hashes,
                            fn_ret_kinds,
                            fn_ret_mask,
                            facts,
                            &ctx,
                            rhs_pt,
                            BCK_NO_VAR,
                            false,
                            false,
                        );
                    }
                    let lhs_pt = cpu_chain_pt(facts, &mut ctx, stmt_start as u32);
                    if (lv as usize) < BCK_MAX_VARS && lhs_pt != BCK_NO_PT {
                        let lbit = 1u64 << lv;
                        facts.pt_use[lhs_pt as usize] |= lbit;
                        facts.pt_mutated[lhs_pt as usize] |= lbit;
                    }
                }
            } else {
                if cpu_range_has_ident(tokens, rhs_start, rhs_end) {
                    let rhs_pt = cpu_chain_pt(facts, &mut ctx, rhs_start as u32);
                    cpu_scan_expr(
                        tokens,
                        rhs_start,
                        rhs_end,
                        nc_hashes,
                        nc_mask,
                        cp_hashes,
                        cp_mask,
                        method_hashes,
                        method_kinds,
                        method_mask,
                        fn_ret_hashes,
                        fn_ret_kinds,
                        fn_ret_mask,
                        facts,
                        &ctx,
                        rhs_pt,
                        BCK_NO_VAR,
                        false,
                        false,
                    );
                }
                let lhs_pt = cpu_chain_pt(facts, &mut ctx, stmt_start as u32);
                if tokens[stmt_start].kind == TOK_IDENT || cpu_is_self_val(tokens[stmt_start]) {
                    let lh = if cpu_is_self_val(tokens[stmt_start]) { BCK_HASH_SELF } else { tokens[stmt_start].data };
                    let lv = cpu_lookup_var(&ctx, facts.num_vars, lh);
                    if (lv as usize) < BCK_MAX_VARS && lhs_pt != BCK_NO_PT {
                        let lbit = 1u64 << lv;
                        facts.pt_use[lhs_pt as usize] |= lbit;
                        if (facts.var_is_ref_mask & lbit) != 0 {
                            if (facts.var_is_mut_ref_mask & lbit) == 0 {
                                facts.pt_ret_info[lhs_pt as usize] |= BCK_RET_IMMEDIATE_CONFLICT;
                            }
                        } else {
                            facts.pt_mutated[lhs_pt as usize] |= lbit;
                        }
                    }
                }
                let mut lp = stmt_start + 1;
                while lp < ep {
                    if tokens[lp].kind == TOK_LBRACKET {
                        let idx_end = cpu_skip_balanced(tokens, lp, ep, TOK_LBRACKET, TOK_RBRACKET);
                        if idx_end > lp + 1 {
                            cpu_scan_expr(
                                tokens,
                                lp + 1,
                                idx_end - 1,
                                nc_hashes,
                                nc_mask,
                                cp_hashes,
                                cp_mask,
                                method_hashes,
                                method_kinds,
                                method_mask,
                                fn_ret_hashes,
                                fn_ret_kinds,
                                fn_ret_mask,
                                facts,
                                &ctx,
                                lhs_pt,
                                BCK_NO_VAR,
                                false,
                                false,
                            );
                        }
                        lp = idx_end;
                        continue;
                    }
                    lp += 1;
                }
            }
        } else if stmt_start < stmt_end {
            let ept = cpu_chain_pt(facts, &mut ctx, stmt_start as u32);
            let do_ret = is_block_tail && top.is_tail_ctx != 0;
            let tgt = if is_block_tail { top.assign_target } else { BCK_NO_VAR };
            let is_let_t = is_block_tail && (top.assign_flags & 1) != 0;
            cpu_scan_expr(
                tokens,
                stmt_start,
                stmt_end,
                nc_hashes,
                nc_mask,
                cp_hashes,
                cp_mask,
                method_hashes,
                method_kinds,
                method_mask,
                fn_ret_hashes,
                fn_ret_kinds,
                fn_ret_mask,
                facts,
                &ctx,
                ept,
                tgt,
                is_let_t,
                do_ret,
            );
            if is_block_tail && (tgt as usize) < BCK_MAX_VARS && ept != BCK_NO_PT {
                let tbit = 1u64 << tgt;
                facts.pt_def[ept as usize] |= tbit;
                facts.pt_reinit[ept as usize] |= tbit;
                if (top.assign_flags & 2) != 0 {
                    facts.pt_mutated[ept as usize] |= tbit;
                }
            }
            if is_block_tail && (top.assign_flags & 4) != 0 {
                ctx.cur_pt = BCK_NO_PT;
            }
        }

        pos = stmt_end;
        if pos < limit && tokens[pos].kind == TOK_SEMI {
            pos += 1;
        }
        if pos <= guard && (pos >= limit || tokens[pos].kind != TOK_RBRACE) {
            pos = guard + 1;
        }
    })();
    *pos_ref = pos;
}
