//! Control-flow Polonius fact extractor (`cpu_extract_single_fn`, 1:1 mirror of `extract_ctrl.metal`).

use super::extract_stmt::{cpu_extract_assign_or_expr, cpu_extract_let};
use super::helpers::*;
use super::scan_expr::{cpu_find_innermost_loop, cpu_scan_expr};
use super::*;
use crate::bytecode::*;

pub(super) fn cpu_extract_single_fn(
    tokens: &[Token],
    span: BckFnSpan,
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
) {
    *facts = BckFnFacts::default();
    facts.fn_flags = span.flags;
    facts.early_err_tok = span.start_tok;
    for p in 0..BCK_MAX_POINTS {
        facts.pt_tok[p] = span.start_tok;
    }

    if (span.flags & BCK_FN_SKIPPED) != 0 || span.body_tok == BCK_INVALID_U32 || span.end_tok <= span.body_tok {
        return;
    }

    let mut ctx = CpuExtractCtx::default();

    // Parse parameters into scope 0
    let body_tok = span.body_tok as usize;
    let mut p = span.start_tok as usize + 2;
    if p < body_tok && tokens[p].kind == TOK_LT {
        p = cpu_skip_angles(tokens, p, body_tok);
    }
    if p < body_tok && tokens[p].kind == TOK_LPAREN {
        let rp = cpu_skip_balanced(tokens, p, body_tok, TOK_LPAREN, TOK_RPAREN);
        let mut q = p + 1;
        let param_end = rp.saturating_sub(1);
        for _ in 0..64 {
            if q >= param_end {
                break;
            }
            let q_guard = q;
            if tokens[q].kind == TOK_COMMA {
                q += 1;
                continue;
            }
            if tokens[q].kind == TOK_AMP {
                q += 1;
                if q < param_end && tokens[q].kind == TOK_APOSTROPHE {
                    q += 1;
                    if q < param_end && tokens[q].kind == TOK_IDENT {
                        q += 1;
                    }
                }
                let mut is_mut = false;
                if q < param_end && tokens[q].kind == TOK_KW_MUT {
                    is_mut = true;
                    q += 1;
                }
                if q < param_end && cpu_is_self_val(tokens[q]) {
                    let sv = cpu_declare_var(facts, &mut ctx, BCK_HASH_SELF);
                    if (sv as usize) < BCK_MAX_VARS {
                        let bit = 1u64 << sv;
                        facts.var_is_ref_mask |= bit;
                        facts.var_is_param_ref_mask |= bit;
                        if is_mut {
                            facts.var_is_mut_ref_mask |= bit;
                        }
                    }
                    q += 1;
                }
                continue;
            }
            if tokens[q].kind == TOK_KW_MUT {
                q += 1;
            }
            if q < param_end && cpu_is_self_val(tokens[q]) {
                let sv = cpu_declare_var(facts, &mut ctx, BCK_HASH_SELF);
                if (sv as usize) < BCK_MAX_VARS {
                    facts.var_is_move_mask |= 1u64 << sv;
                }
                q += 1;
                if q < param_end && tokens[q].kind == TOK_COLON {
                    q += 1;
                    let tf = cpu_parse_type_flags(tokens, &mut q, param_end, nc_hashes, nc_mask);
                    if (sv as usize) < BCK_MAX_VARS && (tf & BCK_TY_IS_REF) != 0 {
                        let bit = 1u64 << sv;
                        facts.var_is_move_mask &= !bit;
                        facts.var_is_ref_mask |= bit;
                        facts.var_is_param_ref_mask |= bit;
                        if (tf & BCK_TY_IS_MUT_REF) != 0 {
                            facts.var_is_mut_ref_mask |= bit;
                        }
                    }
                }
                continue;
            }
            if q < param_end && tokens[q].kind == TOK_IDENT {
                let phash = tokens[q].data;
                let pv = cpu_declare_var(facts, &mut ctx, phash);
                q += 1;
                if q < param_end && tokens[q].kind == TOK_COLON {
                    q += 1;
                    let tf = cpu_parse_type_flags(tokens, &mut q, param_end, nc_hashes, nc_mask);
                    if (pv as usize) < BCK_MAX_VARS {
                        let bit = 1u64 << pv;
                        if (tf & BCK_TY_IS_REF) != 0 {
                            facts.var_is_ref_mask |= bit;
                            facts.var_is_param_ref_mask |= bit;
                            if (tf & BCK_TY_IS_MUT_REF) != 0 {
                                facts.var_is_mut_ref_mask |= bit;
                            }
                        } else if (tf & BCK_TY_IS_MOVE) != 0 {
                            facts.var_is_move_mask |= bit;
                        }
                    }
                }
                continue;
            }
            if q <= q_guard {
                q = q_guard + 1;
            }
        }
    }

    let entry_pt = cpu_alloc_pt(facts, span.body_tok);
    for v in 0..facts.num_vars {
        facts.pt_def[entry_pt as usize] |= 1u64 << v;
        facts.pt_reinit[entry_pt as usize] |= 1u64 << v;
    }
    ctx.cur_pt = entry_pt;
    ctx.scope_depth = 1;
    cpu_push_ctrl(&mut ctx, BCK_CTRL_FN, BCK_NO_PT, BCK_NO_PT, BCK_NO_VAR, 0, 1);

    let mut pos = body_tok + 1;
    let limit = span.end_tok as usize + 1;
    let max_steps = (limit - pos) + 32;

    for _ in 0..max_steps {
        if pos >= limit || ctx.ctrl_sp == 0 {
            break;
        }
        let guard = pos;
        let k = tokens[pos].kind;
        let top = ctx.ctrl[ctx.ctrl_sp - 1];

        if k == TOK_SEMI {
            pos += 1;
            continue;
        }

        if k == TOK_RBRACE {
            pos += 1;
            cpu_pop_scope(&mut ctx, facts.num_vars);
            ctx.ctrl_sp -= 1;

            if top.kind == BCK_CTRL_FN {
                break;
            } else if top.kind == BCK_CTRL_BLOCK {
                // fallthrough stays at ctx.cur_pt
            } else if top.kind == BCK_CTRL_IF_THEN {
                if ctx.cur_pt != BCK_NO_PT {
                    cpu_add_edge(facts, ctx.cur_pt, top.pt_b);
                }
                if pos < limit && tokens[pos].kind == TOK_KW_ELSE {
                    pos += 1;
                    if pos < limit && tokens[pos].kind == TOK_KW_IF {
                        let if2_tok = pos as u32;
                        pos += 1;
                        let cond_start = pos;
                        let cond_end = cpu_find_cond_end(tokens, cond_start, limit, nc_hashes, nc_mask);
                        ctx.cur_pt = top.pt_a;
                        let cond2_pt = cpu_chain_pt(facts, &mut ctx, if2_tok);
                        if cond_start < cond_end && tokens[cond_start].kind == TOK_KW_LET {
                            let mut eq_p = cond_start + 1;
                            while eq_p < cond_end && tokens[eq_p].kind != TOK_EQ {
                                eq_p += 1;
                            }
                            if eq_p + 1 < cond_end {
                                cpu_scan_expr(
                                    tokens,
                                    eq_p + 1,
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
                                    cond2_pt,
                                    BCK_NO_VAR,
                                    false,
                                    false,
                                );
                            }
                        } else {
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
                                cond2_pt,
                                BCK_NO_VAR,
                                false,
                                false,
                            );
                        }
                        pos = cond_end;
                        if pos < limit && tokens[pos].kind == TOK_LBRACE {
                            pos += 1;
                            ctx.scope_depth += 1;
                            cpu_push_ctrl(
                                &mut ctx,
                                BCK_CTRL_IF_THEN,
                                cond2_pt,
                                top.pt_b,
                                top.assign_target,
                                top.assign_flags,
                                top.is_tail_ctx,
                            );
                        } else {
                            cpu_add_edge(facts, cond2_pt, top.pt_b);
                            ctx.cur_pt = top.pt_b;
                        }
                    } else if pos < limit && tokens[pos].kind == TOK_LBRACE {
                        pos += 1;
                        ctx.cur_pt = top.pt_a;
                        ctx.scope_depth += 1;
                        cpu_push_ctrl(
                            &mut ctx,
                            BCK_CTRL_IF_ELSE,
                            top.pt_a,
                            top.pt_b,
                            top.assign_target,
                            top.assign_flags,
                            top.is_tail_ctx,
                        );
                    } else {
                        cpu_add_edge(facts, top.pt_a, top.pt_b);
                        ctx.cur_pt = top.pt_b;
                    }
                } else {
                    cpu_add_edge(facts, top.pt_a, top.pt_b);
                    ctx.cur_pt = top.pt_b;
                }
            } else if top.kind == BCK_CTRL_IF_ELSE {
                if ctx.cur_pt != BCK_NO_PT {
                    cpu_add_edge(facts, ctx.cur_pt, top.pt_b);
                }
                ctx.cur_pt = top.pt_b;
            } else if top.kind == BCK_CTRL_LOOP {
                if ctx.cur_pt != BCK_NO_PT {
                    cpu_add_edge(facts, ctx.cur_pt, top.pt_a);
                }
                ctx.cur_pt = top.pt_b;
            } else if top.kind == BCK_CTRL_MATCH_ARM {
                if ctx.cur_pt != BCK_NO_PT {
                    cpu_add_edge(facts, ctx.cur_pt, top.pt_b);
                }
                if pos < limit && tokens[pos].kind == TOK_COMMA {
                    pos += 1;
                }
                ctx.cur_pt = top.pt_a;
            } else if top.kind == BCK_CTRL_MATCH {
                ctx.cur_pt = top.pt_b;
            }
            continue;
        }

        if top.kind == BCK_CTRL_MATCH {
            ctx.cur_pt = top.pt_a;
            let pat_start = pos;
            let mut arrow_pos = pos;
            let mut pd = 0u32;
            while arrow_pos < limit {
                let ak = tokens[arrow_pos].kind;
                if ak == TOK_LPAREN {
                    pd += 1;
                } else if ak == TOK_RPAREN {
                    pd = pd.saturating_sub(1);
                } else if (ak == TOK_FAT_ARROW || ak == TOK_RBRACE) && pd == 0 {
                    break;
                }
                arrow_pos += 1;
            }
            if arrow_pos >= limit || tokens[arrow_pos].kind != TOK_FAT_ARROW {
                pos = if arrow_pos > guard { arrow_pos } else { guard + 1 };
                continue;
            }
            ctx.scope_depth += 1;
            let arm_bind_pt = cpu_chain_pt(facts, &mut ctx, pat_start as u32);
            let mut in_pat_parens = false;
            for tok in &tokens[pat_start..arrow_pos] {
                if tok.kind == TOK_LPAREN {
                    in_pat_parens = true;
                } else if tok.kind == TOK_RPAREN {
                    in_pat_parens = false;
                } else if in_pat_parens && tok.kind == TOK_IDENT {
                    let bv = cpu_declare_var(facts, &mut ctx, tok.data);
                    if (bv as usize) < BCK_MAX_VARS && arm_bind_pt != BCK_NO_PT {
                        facts.pt_def[arm_bind_pt as usize] |= 1u64 << bv;
                        facts.pt_reinit[arm_bind_pt as usize] |= 1u64 << bv;
                    }
                }
            }
            pos = arrow_pos + 1;
            if pos < limit && tokens[pos].kind == TOK_LBRACE {
                pos += 1;
                cpu_push_ctrl(
                    &mut ctx,
                    BCK_CTRL_MATCH_ARM,
                    top.pt_a,
                    top.pt_b,
                    top.assign_target,
                    top.assign_flags,
                    top.is_tail_ctx,
                );
            } else {
                let arm_start = pos;
                let mut arm_end = pos;
                let (mut apd, mut abd, mut acd) = (0u32, 0u32, 0u32);
                while arm_end < limit {
                    let ak = tokens[arm_end].kind;
                    if ak == TOK_LPAREN {
                        apd += 1;
                    } else if ak == TOK_RPAREN {
                        apd = apd.saturating_sub(1);
                    } else if ak == TOK_LBRACKET {
                        abd += 1;
                    } else if ak == TOK_RBRACKET {
                        abd = abd.saturating_sub(1);
                    } else if ak == TOK_LBRACE {
                        acd += 1;
                    } else if ak == TOK_RBRACE {
                        if acd == 0 && apd == 0 && abd == 0 {
                            break;
                        }
                        acd = acd.saturating_sub(1);
                    } else if ak == TOK_COMMA && apd == 0 && abd == 0 && acd == 0 {
                        break;
                    }
                    arm_end += 1;
                }
                if arm_start < arm_end {
                    if tokens[arm_start].kind == TOK_KW_RETURN {
                        let rpt = cpu_chain_pt(facts, &mut ctx, arm_start as u32);
                        if arm_start + 1 < arm_end {
                            cpu_scan_expr(
                                tokens,
                                arm_start + 1,
                                arm_end,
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
                                rpt,
                                BCK_NO_VAR,
                                false,
                                true,
                            );
                        }
                        ctx.cur_pt = BCK_NO_PT;
                    } else if tokens[arm_start].kind == TOK_KW_BREAK {
                        if let Some(lidx) = cpu_find_innermost_loop(&ctx)
                            && ctx.cur_pt != BCK_NO_PT
                        {
                            cpu_add_edge(facts, ctx.cur_pt, ctx.ctrl[lidx].pt_b);
                        }
                        ctx.cur_pt = BCK_NO_PT;
                    } else if tokens[arm_start].kind == TOK_KW_CONTINUE {
                        if let Some(lidx) = cpu_find_innermost_loop(&ctx)
                            && ctx.cur_pt != BCK_NO_PT
                        {
                            cpu_add_edge(facts, ctx.cur_pt, ctx.ctrl[lidx].pt_a);
                        }
                        ctx.cur_pt = BCK_NO_PT;
                    } else {
                        let apt = cpu_chain_pt(facts, &mut ctx, arm_start as u32);
                        let arm_ret = top.is_tail_ctx != 0;
                        let arm_let = (top.assign_flags & 1) != 0;
                        cpu_scan_expr(
                            tokens,
                            arm_start,
                            arm_end,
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
                            top.assign_target,
                            arm_let,
                            arm_ret,
                        );
                        if (top.assign_target as usize) < BCK_MAX_VARS && apt != BCK_NO_PT {
                            let tbit = 1u64 << top.assign_target;
                            facts.pt_def[apt as usize] |= tbit;
                            facts.pt_reinit[apt as usize] |= tbit;
                            if (top.assign_flags & 2) != 0 {
                                facts.pt_mutated[apt as usize] |= tbit;
                            }
                        }
                        if ctx.cur_pt != BCK_NO_PT {
                            cpu_add_edge(facts, ctx.cur_pt, top.pt_b);
                        }
                    }
                }
                cpu_pop_scope(&mut ctx, facts.num_vars);
                pos = arm_end;
                if pos < limit && tokens[pos].kind == TOK_COMMA {
                    pos += 1;
                }
                ctx.cur_pt = top.pt_a;
            }
            continue;
        }

        if matches!(
            k,
            TOK_KW_FN
                | TOK_KW_STRUCT
                | TOK_KW_ENUM
                | TOK_KW_CONST
                | TOK_KW_TYPE
                | TOK_KW_USE
                | TOK_KW_MOD
                | TOK_KW_TRAIT
                | TOK_KW_IMPL
                | TOK_KW_PUB
        ) {
            while pos < limit {
                let skk = tokens[pos].kind;
                if skk == TOK_SEMI {
                    pos += 1;
                    break;
                }
                if skk == TOK_LBRACE {
                    pos = cpu_skip_balanced(tokens, pos, limit, TOK_LBRACE, TOK_RBRACE);
                    break;
                }
                pos += 1;
            }
            continue;
        }

        if k == TOK_APOSTROPHE
            && pos + 2 < limit
            && tokens[pos + 1].kind == TOK_IDENT
            && tokens[pos + 2].kind == TOK_COLON
        {
            pos += 3;
            continue;
        }

        if k == TOK_LBRACE {
            let blk_end = cpu_skip_balanced(tokens, pos, limit, TOK_LBRACE, TOK_RBRACE);
            let is_end_tail = blk_end < limit && tokens[blk_end].kind == TOK_RBRACE;
            let child_tail = u32::from(top.is_tail_ctx != 0 && is_end_tail);
            let child_tgt = if is_end_tail { top.assign_target } else { BCK_NO_VAR };
            let child_af = if is_end_tail { top.assign_flags } else { 0 };
            pos += 1;
            ctx.scope_depth += 1;
            cpu_push_ctrl(&mut ctx, BCK_CTRL_BLOCK, BCK_NO_PT, BCK_NO_PT, child_tgt, child_af, child_tail);
            continue;
        }

        if k == TOK_KW_IF {
            let if_tok = pos;
            let child_tail =
                u32::from(top.is_tail_ctx != 0 && cpu_is_tail_after_if(tokens, if_tok, limit, nc_hashes, nc_mask));
            let child_tgt = if child_tail != 0 { top.assign_target } else { BCK_NO_VAR };
            let child_af = if child_tail != 0 { top.assign_flags } else { 0 };
            pos += 1;
            let cond_start = pos;
            let cond_end = cpu_find_cond_end(tokens, cond_start, limit, nc_hashes, nc_mask);
            let cond_pt = cpu_chain_pt(facts, &mut ctx, if_tok as u32);
            let join_pt = cpu_alloc_pt(facts, cond_end as u32);

            let mut pat_bind_v = BCK_NO_VAR;
            if cond_start < cond_end && tokens[cond_start].kind == TOK_KW_LET {
                let mut eq_p = cond_start + 1;
                while eq_p < cond_end && tokens[eq_p].kind != TOK_EQ {
                    eq_p += 1;
                }
                if eq_p + 1 < cond_end {
                    cpu_scan_expr(
                        tokens,
                        eq_p + 1,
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
                }
                for pp in (cond_start + 1)..eq_p {
                    if tokens[pp].kind == TOK_LPAREN && pp + 1 < eq_p && tokens[pp + 1].kind == TOK_IDENT {
                        pat_bind_v = tokens[pp + 1].data;
                        break;
                    }
                }
            } else {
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
            }
            pos = cond_end;
            if pos < limit && tokens[pos].kind == TOK_LBRACE {
                pos += 1;
                ctx.scope_depth += 1;
                if pat_bind_v != BCK_NO_VAR {
                    let bv = cpu_declare_var(facts, &mut ctx, pat_bind_v);
                    if (bv as usize) < BCK_MAX_VARS {
                        let bp = cpu_chain_pt(facts, &mut ctx, cond_start as u32);
                        if bp != BCK_NO_PT {
                            facts.pt_def[bp as usize] |= 1u64 << bv;
                            facts.pt_reinit[bp as usize] |= 1u64 << bv;
                        }
                    }
                }
                cpu_push_ctrl(&mut ctx, BCK_CTRL_IF_THEN, cond_pt, join_pt, child_tgt, child_af, child_tail);
            } else {
                cpu_add_edge(facts, cond_pt, join_pt);
                ctx.cur_pt = join_pt;
            }
            continue;
        }

        if k == TOK_KW_WHILE {
            let wh_tok = pos as u32;
            pos += 1;
            let cond_start = pos;
            let cond_end = cpu_find_cond_end(tokens, cond_start, limit, nc_hashes, nc_mask);
            let hdr_pt = cpu_chain_pt(facts, &mut ctx, wh_tok);
            let exit_pt = cpu_alloc_pt(facts, cond_end as u32);
            if cond_start < cond_end && tokens[cond_start].kind == TOK_KW_LET {
                let mut eq_p = cond_start + 1;
                while eq_p < cond_end && tokens[eq_p].kind != TOK_EQ {
                    eq_p += 1;
                }
                if eq_p + 1 < cond_end {
                    cpu_scan_expr(
                        tokens,
                        eq_p + 1,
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
                        hdr_pt,
                        BCK_NO_VAR,
                        false,
                        false,
                    );
                }
            } else {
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
                    hdr_pt,
                    BCK_NO_VAR,
                    false,
                    false,
                );
            }
            cpu_add_edge(facts, hdr_pt, exit_pt);
            pos = cond_end;
            if pos < limit && tokens[pos].kind == TOK_LBRACE {
                pos += 1;
                ctx.scope_depth += 1;
                cpu_push_ctrl(&mut ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, BCK_NO_VAR, 0, 0);
            } else {
                ctx.cur_pt = exit_pt;
            }
            continue;
        }

        if k == TOK_KW_LOOP {
            let lp_tok = pos as u32;
            pos += 1;
            let hdr_pt = cpu_chain_pt(facts, &mut ctx, lp_tok);
            let exit_pt = cpu_alloc_pt(facts, lp_tok);
            if pos < limit && tokens[pos].kind == TOK_LBRACE {
                pos += 1;
                ctx.scope_depth += 1;
                cpu_push_ctrl(&mut ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, BCK_NO_VAR, 0, 0);
            } else {
                ctx.cur_pt = exit_pt;
            }
            continue;
        }

        if k == TOK_KW_FOR {
            let for_tok = pos as u32;
            pos += 1;
            let mut var_hash = 0u32;
            let mut var_hash2 = 0u32;
            if pos < limit && tokens[pos].kind == TOK_LPAREN {
                let rp = cpu_skip_balanced(tokens, pos, limit, TOK_LPAREN, TOK_RPAREN);
                for tok in &tokens[(pos + 1)..rp] {
                    if tok.kind == TOK_IDENT {
                        if var_hash == 0 {
                            var_hash = tok.data;
                        } else if var_hash2 == 0 {
                            var_hash2 = tok.data;
                        }
                    }
                }
                pos = rp;
            } else {
                if pos < limit && tokens[pos].kind == TOK_AMP {
                    pos += 1;
                    if pos < limit && tokens[pos].kind == TOK_KW_MUT {
                        pos += 1;
                    }
                } else if pos < limit && tokens[pos].kind == TOK_KW_MUT {
                    pos += 1;
                }
                if pos < limit && tokens[pos].kind == TOK_IDENT {
                    var_hash = tokens[pos].data;
                    pos += 1;
                } else if pos < limit && tokens[pos].kind == TOK_UNDERSCORE {
                    pos += 1;
                }
            }
            if pos < limit && tokens[pos].kind == TOK_KW_IN {
                pos += 1;
            }
            let iter_start = pos;
            let iter_end = cpu_find_cond_end(tokens, iter_start, limit, nc_hashes, nc_mask);
            let iter_pt = cpu_chain_pt(facts, &mut ctx, for_tok);
            let mut iter_ref_var = BCK_NO_VAR;
            if iter_start < iter_end && tokens[iter_start].kind == TOK_AMP {
                iter_ref_var = cpu_declare_var(facts, &mut ctx, 0x1000_0000 ^ for_tok);
                if (iter_ref_var as usize) < BCK_MAX_VARS && iter_pt != BCK_NO_PT {
                    facts.pt_def[iter_pt as usize] |= 1u64 << iter_ref_var;
                    facts.pt_reinit[iter_pt as usize] |= 1u64 << iter_ref_var;
                }
            } else if iter_start + 2 < iter_end
                && tokens[iter_start].kind == TOK_IDENT
                && tokens[iter_start + 1].kind == TOK_DOT
                && tokens[iter_start + 2].kind == TOK_IDENT
            {
                let mh = tokens[iter_start + 2].data;
                let is_mut_iter = mh == BCK_HASH_ITER_MUT || mh == BCK_HASH_CHUNKS_MUT;
                let is_imm_iter = mh == BCK_HASH_ITER
                    || mh == BCK_HASH_BYTES
                    || mh == BCK_HASH_CHARS
                    || mh == BCK_HASH_LINES
                    || mh == BCK_HASH_SPLIT_WHITESPACE
                    || mh == BCK_HASH_SPLIT
                    || mh == BCK_HASH_WINDOWS
                    || mh == BCK_HASH_CHUNKS;
                if (is_mut_iter || is_imm_iter) && iter_pt != BCK_NO_PT {
                    let col_var = cpu_lookup_var(&ctx, facts.num_vars, tokens[iter_start].data);
                    if (col_var as usize) < BCK_MAX_VARS {
                        iter_ref_var = cpu_declare_var(facts, &mut ctx, 0x1000_0000 ^ for_tok);
                        if (iter_ref_var as usize) < BCK_MAX_VARS {
                            facts.pt_def[iter_pt as usize] |= 1u64 << iter_ref_var;
                            facts.pt_reinit[iter_pt as usize] |= 1u64 << iter_ref_var;
                            let vbit = 1u64 << col_var;
                            if is_mut_iter {
                                facts.pt_borrow_mut[iter_pt as usize] |= vbit;
                            } else {
                                facts.pt_borrow_imm[iter_pt as usize] |= vbit;
                            }
                            let is_local = (facts.var_is_param_ref_mask & vbit) == 0;
                            let lid = cpu_alloc_loan(facts, col_var, is_mut_iter, is_local, iter_start as u32);
                            if lid != BCK_INVALID_U32 {
                                facts.pt_loan_issued[iter_pt as usize] |= 1u32 << lid;
                                facts.var_init_loans[iter_ref_var as usize] |= 1u32 << lid;
                                facts.var_is_ref_mask |= 1u64 << iter_ref_var;
                                if is_mut_iter {
                                    facts.var_is_mut_ref_mask |= 1u64 << iter_ref_var;
                                }
                            }
                        }
                    }
                }
            }
            cpu_scan_expr(
                tokens,
                iter_start,
                iter_end,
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
                iter_pt,
                iter_ref_var,
                true,
                false,
            );
            let hdr_pt = cpu_chain_pt(facts, &mut ctx, for_tok);
            let exit_pt = cpu_alloc_pt(facts, iter_end as u32);
            if (iter_ref_var as usize) < BCK_MAX_VARS && hdr_pt != BCK_NO_PT {
                facts.pt_use[hdr_pt as usize] |= 1u64 << iter_ref_var;
            }
            cpu_add_edge(facts, hdr_pt, exit_pt);
            pos = iter_end;
            if pos < limit && tokens[pos].kind == TOK_LBRACE {
                pos += 1;
                ctx.scope_depth += 1;
                if var_hash != 0 {
                    let lv = cpu_declare_var(facts, &mut ctx, var_hash);
                    if (lv as usize) < BCK_MAX_VARS && hdr_pt != BCK_NO_PT {
                        facts.pt_def[hdr_pt as usize] |= 1u64 << lv;
                        facts.pt_reinit[hdr_pt as usize] |= 1u64 << lv;
                    }
                }
                if var_hash2 != 0 {
                    let lv2 = cpu_declare_var(facts, &mut ctx, var_hash2);
                    if (lv2 as usize) < BCK_MAX_VARS && hdr_pt != BCK_NO_PT {
                        facts.pt_def[hdr_pt as usize] |= 1u64 << lv2;
                        facts.pt_reinit[hdr_pt as usize] |= 1u64 << lv2;
                    }
                }
                cpu_push_ctrl(&mut ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, BCK_NO_VAR, 0, 0);
            } else {
                ctx.cur_pt = exit_pt;
            }
            continue;
        }

        if k == TOK_KW_MATCH {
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
                let m_close = cpu_skip_balanced(tokens, pos, limit, TOK_LBRACE, TOK_RBRACE);
                let is_end_tail = m_close < limit && tokens[m_close].kind == TOK_RBRACE;
                let child_tail = u32::from(top.is_tail_ctx != 0 && is_end_tail);
                let child_tgt = if child_tail != 0 { top.assign_target } else { BCK_NO_VAR };
                let child_af = if child_tail != 0 { top.assign_flags } else { 0 };
                pos += 1;
                ctx.scope_depth += 1;
                cpu_push_ctrl(&mut ctx, BCK_CTRL_MATCH, scrut_pt, join_pt, child_tgt, child_af, child_tail);
            } else {
                cpu_add_edge(facts, scrut_pt, join_pt);
                ctx.cur_pt = join_pt;
            }
            continue;
        }

        if k == TOK_KW_BREAK {
            let brk_tok = pos as u32;
            pos += 1;
            if pos + 1 < limit && tokens[pos].kind == TOK_APOSTROPHE && tokens[pos + 1].kind == TOK_IDENT {
                pos += 2;
            }
            let end_s = cpu_find_stmt_end(tokens, pos, limit);
            if pos < end_s {
                let bpt = cpu_chain_pt(facts, &mut ctx, brk_tok);
                cpu_scan_expr(
                    tokens,
                    pos,
                    end_s,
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
                    bpt,
                    BCK_NO_VAR,
                    false,
                    false,
                );
            }
            if let Some(lidx) = cpu_find_innermost_loop(&ctx)
                && ctx.cur_pt != BCK_NO_PT
            {
                cpu_add_edge(facts, ctx.cur_pt, ctx.ctrl[lidx].pt_b);
            }
            ctx.cur_pt = BCK_NO_PT;
            pos = end_s;
            if pos < limit && tokens[pos].kind == TOK_SEMI {
                pos += 1;
            }
            continue;
        }

        if k == TOK_KW_CONTINUE {
            pos += 1;
            if pos + 1 < limit && tokens[pos].kind == TOK_APOSTROPHE && tokens[pos + 1].kind == TOK_IDENT {
                pos += 2;
            }
            if let Some(lidx) = cpu_find_innermost_loop(&ctx)
                && ctx.cur_pt != BCK_NO_PT
            {
                cpu_add_edge(facts, ctx.cur_pt, ctx.ctrl[lidx].pt_a);
            }
            ctx.cur_pt = BCK_NO_PT;
            if pos < limit && tokens[pos].kind == TOK_SEMI {
                pos += 1;
            }
            continue;
        }

        if k == TOK_KW_RETURN {
            let ret_tok = pos as u32;
            pos += 1;
            if pos + 2 < limit
                && tokens[pos].kind == TOK_APOSTROPHE
                && tokens[pos + 1].kind == TOK_IDENT
                && tokens[pos + 2].kind == TOK_COLON
            {
                pos += 3;
            }
            if pos < limit && tokens[pos].kind == TOK_KW_LOOP {
                let lp_tok = pos as u32;
                pos += 1;
                let hdr_pt = cpu_chain_pt(facts, &mut ctx, lp_tok);
                let exit_pt = cpu_alloc_pt(facts, lp_tok);
                if pos < limit && tokens[pos].kind == TOK_LBRACE {
                    pos += 1;
                    ctx.scope_depth += 1;
                    cpu_push_ctrl(&mut ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, BCK_NO_VAR, 0, 0);
                } else {
                    ctx.cur_pt = exit_pt;
                }
                continue;
            }
            if pos < limit && tokens[pos].kind == TOK_KW_IF {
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
                    cpu_push_ctrl(&mut ctx, BCK_CTRL_IF_THEN, cond_pt, join_pt, BCK_NO_VAR, 4, 1);
                }
                continue;
            }
            let end_s = cpu_find_stmt_end(tokens, pos, limit);
            let rpt = cpu_chain_pt(facts, &mut ctx, ret_tok);
            if pos < end_s {
                cpu_scan_expr(
                    tokens,
                    pos,
                    end_s,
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
                    rpt,
                    BCK_NO_VAR,
                    false,
                    true,
                );
            }
            ctx.cur_pt = BCK_NO_PT;
            pos = end_s;
            if pos < limit && tokens[pos].kind == TOK_SEMI {
                pos += 1;
            }
            continue;
        }

        if k == TOK_KW_LET {
            cpu_extract_let(
                tokens,
                &mut pos,
                limit,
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
                &mut ctx,
            );
            continue;
        }

        cpu_extract_assign_or_expr(
            tokens,
            &mut pos,
            limit,
            guard,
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
            &mut ctx,
        );
    }
}
