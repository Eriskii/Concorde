//! Closing-brace (`}`) control-flow terminator and match-arm continuation for CPU Polonius extraction.

use super::helpers::*;
use super::scan_expr::{cpu_find_innermost_loop, cpu_scan_expr};
use super::*;
use crate::bytecode::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn cpu_extract_rbrace(
    tokens: &[Token],
    limit: usize,
    pos_ref: &mut usize,
    top: CpuCtrlFrame,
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
    ctx: &mut CpuExtractCtx,
) -> bool {
    let mut pos = *pos_ref;
    pos += 1;
    cpu_pop_scope(ctx, facts.num_vars);
    ctx.ctrl_sp -= 1;

    if top.kind == BCK_CTRL_FN {
        *pos_ref = pos;
        return true;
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
                let cond2_pt = cpu_chain_pt(facts, ctx, if2_tok);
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
                            ctx,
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
                        ctx,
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
                        ctx,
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
                    ctx,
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
    *pos_ref = pos;
    false
}

#[allow(clippy::too_many_arguments)]
pub(super) fn cpu_extract_match_arm(
    tokens: &[Token],
    limit: usize,
    guard: usize,
    pos_ref: &mut usize,
    top: CpuCtrlFrame,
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
    ctx: &mut CpuExtractCtx,
) {
    let mut pos = *pos_ref;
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
        *pos_ref = if arrow_pos > guard { arrow_pos } else { guard + 1 };
        return;
    }
    ctx.scope_depth += 1;
    let arm_bind_pt = cpu_chain_pt(facts, ctx, pat_start as u32);
    let mut in_pat_parens = false;
    for tok in &tokens[pat_start..arrow_pos] {
        if tok.kind == TOK_LPAREN {
            in_pat_parens = true;
        } else if tok.kind == TOK_RPAREN {
            in_pat_parens = false;
        } else if in_pat_parens && tok.kind == TOK_IDENT {
            let bv = cpu_declare_var(facts, ctx, tok.data);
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
            ctx,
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
                let rpt = cpu_chain_pt(facts, ctx, arm_start as u32);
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
                        ctx,
                        rpt,
                        BCK_NO_VAR,
                        false,
                        true,
                    );
                }
                ctx.cur_pt = BCK_NO_PT;
            } else if tokens[arm_start].kind == TOK_KW_BREAK {
                if let Some(lidx) = cpu_find_innermost_loop(ctx)
                    && ctx.cur_pt != BCK_NO_PT
                {
                    cpu_add_edge(facts, ctx.cur_pt, ctx.ctrl[lidx].pt_b);
                }
                ctx.cur_pt = BCK_NO_PT;
            } else if tokens[arm_start].kind == TOK_KW_CONTINUE {
                if let Some(lidx) = cpu_find_innermost_loop(ctx)
                    && ctx.cur_pt != BCK_NO_PT
                {
                    cpu_add_edge(facts, ctx.cur_pt, ctx.ctrl[lidx].pt_a);
                }
                ctx.cur_pt = BCK_NO_PT;
            } else {
                let apt = cpu_chain_pt(facts, ctx, arm_start as u32);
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
                    ctx,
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
        cpu_pop_scope(ctx, facts.num_vars);
        pos = arm_end;
        if pos < limit && tokens[pos].kind == TOK_COMMA {
            pos += 1;
        }
        ctx.cur_pt = top.pt_a;
    }

    *pos_ref = pos;
}
