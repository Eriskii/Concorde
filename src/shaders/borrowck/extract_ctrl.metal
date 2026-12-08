// ============================================================================
// Pass B1: Parallel CFG Construction & Polonius Datalog Fact Extraction
// ============================================================================

__attribute__((noinline))
static void bck_extract_single_fn(
    device const Token* tokens,
    BckFnSpan           span,
    device const uint*  noncopy_hashes,
    uint                noncopy_mask,
    device const uint*  copy_hashes,
    uint                copy_mask,
    device const uint*  method_hashes,
    device const uint*  method_kinds,
    uint                method_mask,
    device const uint*  fn_ret_hashes,
    device const uint*  fn_ret_kinds,
    uint                fn_ret_mask,
    device BckFnFacts&  facts
) {
    // Zero-initialize `facts` cleanly using strictly forward loops
    for (uint i = 0u; i < BCK_MAX_POINTS; i++) {
        facts.pt_use[i]        = 0UL;
        facts.pt_def[i]        = 0UL;
        facts.pt_mutated[i]    = 0UL;
        facts.pt_moved[i]      = 0UL;
        facts.pt_reinit[i]     = 0UL;
        facts.pt_borrow_imm[i] = 0UL;
        facts.pt_borrow_mut[i] = 0UL;
        facts.pt_loan_issued[i]= 0u;
        facts.pt_tok[i]        = span.start_tok;
        facts.pt_ret_info[i]   = BCK_NO_VAR;
    }
    for (uint i = 0u; i < BCK_MAX_LOANS; i++) {
        facts.loan_var[i] = BCK_NO_VAR;
        facts.loan_tok[i] = span.start_tok;
    }
    for (uint i = 0u; i < BCK_MAX_VARS; i++) {
        facts.var_init_loans[i] = 0u;
    }
    facts.var_is_move_mask      = 0UL;
    facts.var_is_param_ref_mask = 0UL;
    facts.var_is_ref_mask       = 0UL;
    facts.var_is_mut_ref_mask   = 0UL;
    facts.loan_mut_mask         = 0u;
    facts.loan_local_mask       = 0u;
    facts.num_points            = 0u;
    facts.num_vars              = 0u;
    facts.num_loans             = 0u;
    facts.num_edges             = 0u;
    facts.num_subsets           = 0u;
    facts.fn_flags              = span.flags;
    facts.early_err_code        = ERR_NONE;
    facts.early_err_tok         = span.start_tok;

    if ((span.flags & BCK_FN_SKIPPED) != 0u || span.body_tok == BCK_INVALID_U32 || span.end_tok <= span.body_tok) {
        return;
    }

    BckExtractCtx ctx;
    for (uint i = 0u; i < BCK_MAX_VARS; i++) {
        ctx.var_hashes[i] = 0u;
        ctx.var_scopes[i] = 0u;
    }
    ctx.var_active_mask = 0UL;
    ctx.scope_depth     = 0u;
    ctx.cur_pt          = BCK_NO_PT;
    ctx.ctrl_sp         = 0u;
    ctx.pad0            = 0u;

    // --- 1. Parse function parameters into scope 0 ---
    uint p = span.start_tok + 2u; // after `fn <name>`
    if (p < span.body_tok && tokens[p].kind == TOK_LT) {
        p = bck_skip_angles(tokens, p, span.body_tok);
    }
    if (p < span.body_tok && tokens[p].kind == TOK_LPAREN) {
        uint rp = bck_skip_balanced(tokens, p, span.body_tok, TOK_LPAREN, TOK_RPAREN);
        uint q = p + 1u;
        uint param_end = (rp > 0u) ? (rp - 1u) : rp;
        for (uint step = 0u; step < 64u; step++) {
            if (q >= param_end) break;
            uint q_guard = q;
            if (tokens[q].kind == TOK_COMMA) {
                q++;
                continue;
            }
            // Handle `&self` / `&mut self` / `mut self` / `self`
            if (tokens[q].kind == TOK_AMP) {
                q++;
                if (q < param_end && tokens[q].kind == TOK_APOSTROPHE) {
                    q++;
                    if (q < param_end && tokens[q].kind == TOK_IDENT) q++;
                }
                bool is_mut = false;
                if (q < param_end && tokens[q].kind == TOK_KW_MUT) {
                    is_mut = true;
                    q++;
                }
                if (q < param_end && bck_is_self_val(tokens[q])) {
                    uint sv = bck_declare_var(facts, ctx, BCK_HASH_SELF);
                    if (sv < BCK_MAX_VARS) {
                        ulong bit = 1UL << sv;
                        facts.var_is_ref_mask |= bit;
                        facts.var_is_param_ref_mask |= bit;
                        if (is_mut) facts.var_is_mut_ref_mask |= bit;
                    }
                    q++;
                }
                continue;
            }
            if (tokens[q].kind == TOK_KW_MUT) {
                q++;
            }
            if (q < param_end && bck_is_self_val(tokens[q])) {
                uint sv = bck_declare_var(facts, ctx, BCK_HASH_SELF);
                if (sv < BCK_MAX_VARS && (span.flags & BCK_FN_SELF_COPY) == 0u) {
                    facts.var_is_move_mask |= (1UL << sv);
                }
                q++;
                if (q < param_end && tokens[q].kind == TOK_COLON) {
                    q++;
                    uint tf = bck_parse_type_flags(tokens, q, param_end, noncopy_hashes, noncopy_mask);
                    if (sv < BCK_MAX_VARS && (tf & BCK_TY_IS_REF) != 0u) {
                        ulong bit = 1UL << sv;
                        facts.var_is_move_mask &= ~bit;
                        facts.var_is_ref_mask |= bit;
                        facts.var_is_param_ref_mask |= bit;
                        if ((tf & BCK_TY_IS_MUT_REF) != 0u) facts.var_is_mut_ref_mask |= bit;
                    }
                }
                continue;
            }
            if (q < param_end && tokens[q].kind == TOK_IDENT) {
                uint phash = tokens[q].data;
                uint pv = bck_declare_var(facts, ctx, phash);
                q++;
                if (q < param_end && tokens[q].kind == TOK_COLON) {
                    q++;
                    uint tf = bck_parse_type_flags(tokens, q, param_end, noncopy_hashes, noncopy_mask);
                    if (pv < BCK_MAX_VARS) {
                        ulong bit = 1UL << pv;
                        if ((tf & BCK_TY_IS_REF) != 0u) {
                            facts.var_is_ref_mask |= bit;
                            facts.var_is_param_ref_mask |= bit;
                            if ((tf & BCK_TY_IS_MUT_REF) != 0u) facts.var_is_mut_ref_mask |= bit;
                        } else if ((tf & BCK_TY_IS_MOVE) != 0u) {
                            facts.var_is_move_mask |= bit;
                        }
                    }
                }
                continue;
            }
            if (q <= q_guard) q = q_guard + 1u;
        }
    }

    // Create entry point `p0` defining all parameters
    uint entry_pt = bck_alloc_pt(facts, span.body_tok);
    for (uint v = 0u; v < facts.num_vars; v++) {
        facts.pt_def[entry_pt]    |= (1UL << v);
        facts.pt_reinit[entry_pt] |= (1UL << v);
    }
    ctx.cur_pt = entry_pt;

    // Push function body frame `{ ... }`
    ctx.scope_depth = 1u;
    bck_push_ctrl(ctx, BCK_CTRL_FN, BCK_NO_PT, BCK_NO_PT, BCK_NO_VAR, 0u, 1u);

    uint pos = span.body_tok + 1u;
    uint limit = span.end_tok + 1u;
    uint max_steps = (limit - pos) + 32u;

    // --- 2. Iterative Statement & CFG Extraction Loop ---
    for (uint step = 0u; step < max_steps; step++) {
        if (pos >= limit || ctx.ctrl_sp == 0u) break;
        uint guard = pos;
        uint k = tokens[pos].kind;
        uint top_idx = ctx.ctrl_sp - 1u;
        BckCtrlFrame top = ctx.ctrl[top_idx];

        // Skip stray semicolons
        if (k == TOK_SEMI) {
            pos++;
            continue;
        }

        // --- Closing brace `}`: pop control frame and wire CFG edges! ---
        if (k == TOK_RBRACE) {
            pos++;
            bck_pop_scope(ctx, facts.num_vars);
            ctx.ctrl_sp = ctx.ctrl_sp - 1u;

            if (top.kind == BCK_CTRL_FN) {
                break;
            } else if (top.kind == BCK_CTRL_BLOCK) {
                // Fallthrough stays at ctx.cur_pt
            } else if (top.kind == BCK_CTRL_IF_THEN) {
                if (ctx.cur_pt != BCK_NO_PT) {
                    bck_add_edge(facts, ctx.cur_pt, top.pt_b);
                }
                if (pos < limit && tokens[pos].kind == TOK_KW_ELSE) {
                    pos++;
                    if (pos < limit && tokens[pos].kind == TOK_KW_IF) {
                        // `else if cond2 { ... }`: chain from `cond_pt` into new `cond2_pt`, share `join_pt`!
                        uint if2_tok = pos;
                        pos++;
                        uint cond_start = pos;
                        uint cond_end = bck_find_cond_end(tokens, cond_start, limit, noncopy_hashes, noncopy_mask);
                        ctx.cur_pt = top.pt_a;
                        uint cond2_pt = bck_chain_pt(facts, ctx, if2_tok);
                        if (cond_start < cond_end && tokens[cond_start].kind == TOK_KW_LET) {
                            uint eq_p = cond_start + 1u;
                            for (uint es = 0u; es < (cond_end - cond_start); es++) {
                                if (eq_p >= cond_end || tokens[eq_p].kind == TOK_EQ) break;
                                eq_p++;
                            }
                            if (eq_p + 1u < cond_end) {
                                bck_scan_expr(tokens, eq_p + 1u, cond_end,
                                    noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                                    method_hashes, method_kinds, method_mask,
                                    fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                                    facts, ctx, cond2_pt, BCK_NO_VAR, false, false);
                            }
                        } else {
                            bck_scan_expr(tokens, cond_start, cond_end,
                                noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                                method_hashes, method_kinds, method_mask,
                                fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                                facts, ctx, cond2_pt, BCK_NO_VAR, false, false);
                        }
                        pos = cond_end;
                        if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                            pos++;
                            ctx.scope_depth++;
                            bck_push_ctrl(ctx, BCK_CTRL_IF_THEN, cond2_pt, top.pt_b,
                                top.assign_target, top.assign_flags, top.is_tail_ctx);
                        } else {
                            bck_add_edge(facts, cond2_pt, top.pt_b);
                            ctx.cur_pt = top.pt_b;
                        }
                    } else if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                        pos++;
                        ctx.cur_pt = top.pt_a; // false branch starts at `cond_pt`
                        ctx.scope_depth++;
                        bck_push_ctrl(ctx, BCK_CTRL_IF_ELSE, top.pt_a, top.pt_b,
                            top.assign_target, top.assign_flags, top.is_tail_ctx);
                    } else {
                        bck_add_edge(facts, top.pt_a, top.pt_b);
                        ctx.cur_pt = top.pt_b;
                    }
                } else {
                    // No `else`: false edge `cond_pt -> join_pt`
                    bck_add_edge(facts, top.pt_a, top.pt_b);
                    ctx.cur_pt = top.pt_b;
                }
            } else if (top.kind == BCK_CTRL_IF_ELSE) {
                if (ctx.cur_pt != BCK_NO_PT) {
                    bck_add_edge(facts, ctx.cur_pt, top.pt_b);
                }
                ctx.cur_pt = top.pt_b;
            } else if (top.kind == BCK_CTRL_LOOP) {
                // Back-edge from end of loop body -> loop header!
                if (ctx.cur_pt != BCK_NO_PT) {
                    bck_add_edge(facts, ctx.cur_pt, top.pt_a);
                }
                ctx.cur_pt = top.pt_b; // continue after loop at `exit_pt`
            } else if (top.kind == BCK_CTRL_MATCH_ARM) {
                if (ctx.cur_pt != BCK_NO_PT) {
                    bck_add_edge(facts, ctx.cur_pt, top.pt_b);
                }
                if (pos < limit && tokens[pos].kind == TOK_COMMA) pos++;
                ctx.cur_pt = top.pt_a;
            } else if (top.kind == BCK_CTRL_MATCH) {
                ctx.cur_pt = top.pt_b;
            }
            continue;
        }

        // --- Inside `match { ... }`: parse one arm `pat => body` ---
        if (top.kind == BCK_CTRL_MATCH) {
            ctx.cur_pt = top.pt_a; // every arm branches from `scrut_pt`
            uint pat_start = pos;
            uint arrow_pos = pos;
            uint pd = 0u;
            for (uint as = 0u; as < (limit - pos); as++) {
                if (arrow_pos >= limit) break;
                uint ak = tokens[arrow_pos].kind;
                if (ak == TOK_LPAREN) pd++;
                else if (ak == TOK_RPAREN && pd > 0u) pd = pd - 1u;
                else if (ak == TOK_FAT_ARROW && pd == 0u) break;
                else if (ak == TOK_RBRACE && pd == 0u) break;
                arrow_pos++;
            }
            if (arrow_pos >= limit || tokens[arrow_pos].kind != TOK_FAT_ARROW) {
                pos = (arrow_pos > guard) ? arrow_pos : (guard + 1u);
                continue;
            }
            ctx.scope_depth++;
            // Bind payload pattern variables inside `Variant(x, y)`
            uint arm_bind_pt = bck_chain_pt(facts, ctx, pat_start);
            bool in_pat_parens = false;
            for (uint pp = pat_start; pp < arrow_pos; pp++) {
                uint pk = tokens[pp].kind;
                if (pk == TOK_LPAREN) {
                    in_pat_parens = true;
                } else if (pk == TOK_RPAREN) {
                    in_pat_parens = false;
                } else if (in_pat_parens && pk == TOK_IDENT) {
                    uint bv = bck_declare_var(facts, ctx, tokens[pp].data);
                    if (bv < BCK_MAX_VARS && arm_bind_pt != BCK_NO_PT) {
                        facts.pt_def[arm_bind_pt]    |= (1UL << bv);
                        facts.pt_reinit[arm_bind_pt] |= (1UL << bv);
                    }
                }
            }
            pos = arrow_pos + 1u;
            if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                pos++;
                bck_push_ctrl(ctx, BCK_CTRL_MATCH_ARM, top.pt_a, top.pt_b,
                    top.assign_target, top.assign_flags, top.is_tail_ctx);
            } else {
                // Expression arm up to `,` or `}` at depth 0
                uint arm_start = pos;
                uint arm_end = pos;
                uint apd = 0u;
                uint abd = 0u;
                uint acd = 0u;
                for (uint es = 0u; es < (limit - pos); es++) {
                    if (arm_end >= limit) break;
                    uint ak = tokens[arm_end].kind;
                    if (ak == TOK_LPAREN) apd++;
                    else if (ak == TOK_RPAREN && apd > 0u) apd = apd - 1u;
                    else if (ak == TOK_LBRACKET) abd++;
                    else if (ak == TOK_RBRACKET && abd > 0u) abd = abd - 1u;
                    else if (ak == TOK_LBRACE) acd++;
                    else if (ak == TOK_RBRACE) {
                        if (acd == 0u && apd == 0u && abd == 0u) break;
                        if (acd > 0u) acd = acd - 1u;
                    } else if (ak == TOK_COMMA && apd == 0u && abd == 0u && acd == 0u) {
                        break;
                    }
                    arm_end++;
                }
                if (arm_start < arm_end) {
                    if (tokens[arm_start].kind == TOK_KW_RETURN) {
                        uint rpt = bck_chain_pt(facts, ctx, arm_start);
                        if (arm_start + 1u < arm_end) {
                            bck_scan_expr(tokens, arm_start + 1u, arm_end,
                                noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                                method_hashes, method_kinds, method_mask,
                                fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                                facts, ctx, rpt, BCK_NO_VAR, false, true);
                        }
                        ctx.cur_pt = BCK_NO_PT;
                    } else if (tokens[arm_start].kind == TOK_KW_BREAK) {
                        uint lidx = bck_find_innermost_loop(ctx);
                        if (lidx != BCK_INVALID_U32 && ctx.cur_pt != BCK_NO_PT) {
                            bck_add_edge(facts, ctx.cur_pt, ctx.ctrl[lidx].pt_b);
                        }
                        ctx.cur_pt = BCK_NO_PT;
                    } else if (tokens[arm_start].kind == TOK_KW_CONTINUE) {
                        uint lidx = bck_find_innermost_loop(ctx);
                        if (lidx != BCK_INVALID_U32 && ctx.cur_pt != BCK_NO_PT) {
                            bck_add_edge(facts, ctx.cur_pt, ctx.ctrl[lidx].pt_a);
                        }
                        ctx.cur_pt = BCK_NO_PT;
                    } else {
                        uint apt = bck_chain_pt(facts, ctx, arm_start);
                        bool arm_ret = (top.is_tail_ctx != 0u);
                        bool arm_let = (top.assign_flags & 1u) != 0u;
                        bck_scan_expr(tokens, arm_start, arm_end,
                            noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                            method_hashes, method_kinds, method_mask,
                            fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                            facts, ctx, apt, top.assign_target, arm_let, arm_ret);
                        if (top.assign_target < BCK_MAX_VARS && apt != BCK_NO_PT) {
                            ulong tbit = 1UL << top.assign_target;
                            facts.pt_def[apt]    |= tbit;
                            facts.pt_reinit[apt] |= tbit;
                            if ((top.assign_flags & 2u) != 0u) {
                                facts.pt_mutated[apt] |= tbit;
                            }
                        }
                        if (ctx.cur_pt != BCK_NO_PT) {
                            bck_add_edge(facts, ctx.cur_pt, top.pt_b);
                        }
                    }
                }
                bck_pop_scope(ctx, facts.num_vars);
                pos = arm_end;
                if (pos < limit && tokens[pos].kind == TOK_COMMA) pos++;
                ctx.cur_pt = top.pt_a;
            }
            continue;
        }

        // --- Skip nested item declarations inside a function body ---
        if (k == TOK_KW_FN || k == TOK_KW_STRUCT || k == TOK_KW_ENUM
            || k == TOK_KW_CONST || k == TOK_KW_TYPE || k == TOK_KW_USE
            || k == TOK_KW_MOD || k == TOK_KW_TRAIT || k == TOK_KW_IMPL || k == TOK_KW_PUB) {
            for (uint sk = 0u; sk < (limit - pos); sk++) {
                if (pos >= limit) break;
                uint skk = tokens[pos].kind;
                if (skk == TOK_SEMI) {
                    pos++;
                    break;
                }
                if (skk == TOK_LBRACE) {
                    pos = bck_skip_balanced(tokens, pos, limit, TOK_LBRACE, TOK_RBRACE);
                    break;
                }
                pos++;
            }
            continue;
        }

        // --- Labeled loop prefix `'label: loop/while/for` ---
        if (k == TOK_APOSTROPHE && pos + 2u < limit
            && tokens[pos + 1u].kind == TOK_IDENT
            && tokens[pos + 2u].kind == TOK_COLON) {
            pos += 3u;
            continue;
        }

        // --- Plain block `{ ... }` ---
        if (k == TOK_LBRACE) {
            uint blk_end = bck_skip_balanced(tokens, pos, limit, TOK_LBRACE, TOK_RBRACE);
            uint child_tail = (top.is_tail_ctx != 0u && blk_end < limit && tokens[blk_end].kind == TOK_RBRACE) ? 1u : 0u;
            uint child_tgt = (blk_end < limit && tokens[blk_end].kind == TOK_RBRACE) ? top.assign_target : BCK_NO_VAR;
            uint child_af  = (blk_end < limit && tokens[blk_end].kind == TOK_RBRACE) ? top.assign_flags : 0u;
            pos++;
            ctx.scope_depth++;
            bck_push_ctrl(ctx, BCK_CTRL_BLOCK, BCK_NO_PT, BCK_NO_PT, child_tgt, child_af, child_tail);
            continue;
        }

        // --- `if cond { ... } [else ...]` ---
        if (k == TOK_KW_IF) {
            uint if_tok = pos;
            uint child_tail = (top.is_tail_ctx != 0u
                && bck_is_tail_after_if(tokens, if_tok, limit, noncopy_hashes, noncopy_mask)) ? 1u : 0u;
            uint child_tgt = (child_tail != 0u) ? top.assign_target : BCK_NO_VAR;
            uint child_af  = (child_tail != 0u) ? top.assign_flags : 0u;
            pos++;
            uint cond_start = pos;
            uint cond_end = bck_find_cond_end(tokens, cond_start, limit, noncopy_hashes, noncopy_mask);
            uint cond_pt = bck_chain_pt(facts, ctx, if_tok);
            uint join_pt = bck_alloc_pt(facts, cond_end);

            uint pat_bind_v = BCK_NO_VAR;
            if (cond_start < cond_end && tokens[cond_start].kind == TOK_KW_LET) {
                uint eq_p = cond_start + 1u;
                for (uint es = 0u; es < (cond_end - cond_start); es++) {
                    if (eq_p >= cond_end || tokens[eq_p].kind == TOK_EQ) break;
                    eq_p++;
                }
                if (eq_p + 1u < cond_end) {
                    bck_scan_expr(tokens, eq_p + 1u, cond_end,
                        noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                        method_hashes, method_kinds, method_mask,
                        fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                        facts, ctx, cond_pt, BCK_NO_VAR, false, false);
                }
                // Remember bound ident inside `if let Some(v) = ...`
                for (uint pp = cond_start + 1u; pp < eq_p; pp++) {
                    if (tokens[pp].kind == TOK_LPAREN && pp + 1u < eq_p && tokens[pp + 1u].kind == TOK_IDENT) {
                        pat_bind_v = tokens[pp + 1u].data;
                        break;
                    }
                }
            } else {
                bck_scan_expr(tokens, cond_start, cond_end,
                    noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                    method_hashes, method_kinds, method_mask,
                    fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                    facts, ctx, cond_pt, BCK_NO_VAR, false, false);
            }
            pos = cond_end;
            if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                pos++;
                ctx.scope_depth++;
                if (pat_bind_v != BCK_NO_VAR) {
                    uint bv = bck_declare_var(facts, ctx, pat_bind_v);
                    if (bv < BCK_MAX_VARS) {
                        uint bp = bck_chain_pt(facts, ctx, cond_start);
                        if (bp != BCK_NO_PT) {
                            facts.pt_def[bp]    |= (1UL << bv);
                            facts.pt_reinit[bp] |= (1UL << bv);
                        }
                    }
                }
                bck_push_ctrl(ctx, BCK_CTRL_IF_THEN, cond_pt, join_pt, child_tgt, child_af, child_tail);
            } else {
                bck_add_edge(facts, cond_pt, join_pt);
                ctx.cur_pt = join_pt;
            }
            continue;
        }

        // --- `while cond { ... }` ---
        if (k == TOK_KW_WHILE) {
            uint wh_tok = pos;
            pos++;
            uint cond_start = pos;
            uint cond_end = bck_find_cond_end(tokens, cond_start, limit, noncopy_hashes, noncopy_mask);
            uint hdr_pt  = bck_chain_pt(facts, ctx, wh_tok);
            uint exit_pt = bck_alloc_pt(facts, cond_end);
            if (cond_start < cond_end && tokens[cond_start].kind == TOK_KW_LET) {
                uint eq_p = cond_start + 1u;
                for (uint es = 0u; es < (cond_end - cond_start); es++) {
                    if (eq_p >= cond_end || tokens[eq_p].kind == TOK_EQ) break;
                    eq_p++;
                }
                if (eq_p + 1u < cond_end) {
                    bck_scan_expr(tokens, eq_p + 1u, cond_end,
                        noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                        method_hashes, method_kinds, method_mask,
                        fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                        facts, ctx, hdr_pt, BCK_NO_VAR, false, false);
                }
            } else {
                bck_scan_expr(tokens, cond_start, cond_end,
                    noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                    method_hashes, method_kinds, method_mask,
                    fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                    facts, ctx, hdr_pt, BCK_NO_VAR, false, false);
            }
            bck_add_edge(facts, hdr_pt, exit_pt);
            pos = cond_end;
            if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                pos++;
                ctx.scope_depth++;
                bck_push_ctrl(ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, BCK_NO_VAR, 0u, 0u);
            } else {
                ctx.cur_pt = exit_pt;
            }
            continue;
        }

        // --- `loop { ... }` ---
        if (k == TOK_KW_LOOP) {
            uint lp_tok = pos;
            pos++;
            uint hdr_pt  = bck_chain_pt(facts, ctx, lp_tok);
            uint exit_pt = bck_alloc_pt(facts, lp_tok);
            if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                pos++;
                ctx.scope_depth++;
                bck_push_ctrl(ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, BCK_NO_VAR, 0u, 0u);
            } else {
                ctx.cur_pt = exit_pt;
            }
            continue;
        }

        // --- `for (i, x) / [&[mut]] ident in iter { ... }` ---
        if (k == TOK_KW_FOR) {
            uint for_tok = pos;
            pos++;
            uint var_hash = 0u;
            uint var_hash2 = 0u;
            if (pos < limit && tokens[pos].kind == TOK_LPAREN) {
                uint rp = bck_skip_balanced(tokens, pos, limit, TOK_LPAREN, TOK_RPAREN);
                for (uint q = pos + 1u; q < rp; q++) {
                    if (tokens[q].kind == TOK_IDENT) {
                        if (var_hash == 0u) var_hash = tokens[q].data;
                        else if (var_hash2 == 0u) var_hash2 = tokens[q].data;
                    }
                }
                pos = rp;
            } else {
                if (pos < limit && tokens[pos].kind == TOK_AMP) {
                    pos++;
                    if (pos < limit && tokens[pos].kind == TOK_KW_MUT) pos++;
                } else if (pos < limit && tokens[pos].kind == TOK_KW_MUT) {
                    pos++;
                }
                if (pos < limit && tokens[pos].kind == TOK_IDENT) {
                    var_hash = tokens[pos].data;
                    pos++;
                } else if (pos < limit && tokens[pos].kind == TOK_UNDERSCORE) {
                    pos++;
                }
            }
            if (pos < limit && tokens[pos].kind == TOK_KW_IN) {
                pos++;
            }
            uint iter_start = pos;
            uint iter_end = bck_find_cond_end(tokens, iter_start, limit, noncopy_hashes, noncopy_mask);
            uint iter_pt = bck_chain_pt(facts, ctx, for_tok);

            // If iterating over `&col` / `&mut col`, bind an anonymous ref kept alive in `hdr_pt`
            // so mutating `col` inside the loop body triggers `ERR_BORROW_CONFLICT`!
            uint iter_ref_var = BCK_NO_VAR;
            if (iter_start < iter_end && tokens[iter_start].kind == TOK_AMP) {
                iter_ref_var = bck_declare_var(facts, ctx, 0x10000000u ^ for_tok);
                if (iter_ref_var < BCK_MAX_VARS && iter_pt != BCK_NO_PT) {
                    facts.pt_def[iter_pt]    |= (1UL << iter_ref_var);
                    facts.pt_reinit[iter_pt] |= (1UL << iter_ref_var);
                }
            } else if (iter_start + 2u < iter_end &&
                       tokens[iter_start].kind == TOK_IDENT &&
                       tokens[iter_start + 1u].kind == TOK_DOT &&
                       tokens[iter_start + 2u].kind == TOK_IDENT) {
                uint mh = tokens[iter_start + 2u].data;
                bool is_mut_iter = (mh == BCK_HASH_ITER_MUT || mh == BCK_HASH_CHUNKS_MUT || mh == BCK_HASH_CHUNKS_EXACT_MUT);
                bool is_imm_iter = (mh == BCK_HASH_ITER || mh == BCK_HASH_BYTES || mh == BCK_HASH_CHARS ||
                                    mh == BCK_HASH_LINES || mh == BCK_HASH_SPLIT_WHITESPACE ||
                                    mh == BCK_HASH_SPLIT || mh == BCK_HASH_WINDOWS ||
                                    mh == BCK_HASH_CHUNKS || mh == BCK_HASH_CHUNKS_EXACT);
                if ((is_mut_iter || is_imm_iter) && iter_pt != BCK_NO_PT) {
                    uint col_var = bck_lookup_var(ctx, facts.num_vars, tokens[iter_start].data);
                    if (col_var < BCK_MAX_VARS) {
                        iter_ref_var = bck_declare_var(facts, ctx, 0x10000000u ^ for_tok);
                        if (iter_ref_var < BCK_MAX_VARS) {
                            facts.pt_def[iter_pt]    |= (1UL << iter_ref_var);
                            facts.pt_reinit[iter_pt] |= (1UL << iter_ref_var);
                            ulong vbit = (1UL << col_var);
                            if (is_mut_iter) {
                                facts.pt_borrow_mut[iter_pt] |= vbit;
                            } else {
                                facts.pt_borrow_imm[iter_pt] |= vbit;
                            }
                            bool is_local = ((facts.var_is_param_ref_mask & vbit) == 0UL);
                            uint lid = bck_alloc_loan(facts, col_var, is_mut_iter, is_local, iter_start);
                            if (lid != BCK_INVALID_U32) {
                                facts.pt_loan_issued[iter_pt] |= (1u << lid);
                                facts.var_init_loans[iter_ref_var] |= (1u << lid);
                                facts.var_is_ref_mask |= (1UL << iter_ref_var);
                                if (is_mut_iter) {
                                    facts.var_is_mut_ref_mask |= (1UL << iter_ref_var);
                                }
                            }
                        }
                    }
                }
            }
            bck_scan_expr(tokens, iter_start, iter_end,
                noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                method_hashes, method_kinds, method_mask,
                fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                facts, ctx, iter_pt, iter_ref_var, true, false);

            uint hdr_pt  = bck_chain_pt(facts, ctx, for_tok);
            uint exit_pt = bck_alloc_pt(facts, iter_end);
            if (iter_ref_var < BCK_MAX_VARS && hdr_pt != BCK_NO_PT) {
                facts.pt_use[hdr_pt] |= (1UL << iter_ref_var);
            }
            bck_add_edge(facts, hdr_pt, exit_pt);
            pos = iter_end;
            if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                pos++;
                ctx.scope_depth++;
                if (var_hash != 0u) {
                    uint lv = bck_declare_var(facts, ctx, var_hash);
                    if (lv < BCK_MAX_VARS && hdr_pt != BCK_NO_PT) {
                        facts.pt_def[hdr_pt]    |= (1UL << lv);
                        facts.pt_reinit[hdr_pt] |= (1UL << lv);
                    }
                }
                if (var_hash2 != 0u) {
                    uint lv2 = bck_declare_var(facts, ctx, var_hash2);
                    if (lv2 < BCK_MAX_VARS && hdr_pt != BCK_NO_PT) {
                        facts.pt_def[hdr_pt]    |= (1UL << lv2);
                        facts.pt_reinit[hdr_pt] |= (1UL << lv2);
                    }
                }
                bck_push_ctrl(ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, BCK_NO_VAR, 0u, 0u);
            } else {
                ctx.cur_pt = exit_pt;
            }
            continue;
        }

        // --- `match scrutinee { ... }` ---
        if (k == TOK_KW_MATCH) {
            uint mt_tok = pos;
            pos++;
            uint sc_start = pos;
            uint sc_end = bck_find_cond_end(tokens, sc_start, limit, noncopy_hashes, noncopy_mask);
            uint scrut_pt = bck_chain_pt(facts, ctx, mt_tok);
            uint join_pt  = bck_alloc_pt(facts, sc_end);
            bck_scan_expr(tokens, sc_start, sc_end,
                noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                method_hashes, method_kinds, method_mask,
                fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                facts, ctx, scrut_pt, BCK_NO_VAR, false, false);
            pos = sc_end;
            if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                uint m_close = bck_skip_balanced(tokens, pos, limit, TOK_LBRACE, TOK_RBRACE);
                uint child_tail = (top.is_tail_ctx != 0u && m_close < limit && tokens[m_close].kind == TOK_RBRACE) ? 1u : 0u;
                uint child_tgt  = (child_tail != 0u) ? top.assign_target : BCK_NO_VAR;
                uint child_af   = (child_tail != 0u) ? top.assign_flags : 0u;
                pos++;
                ctx.scope_depth++;
                bck_push_ctrl(ctx, BCK_CTRL_MATCH, scrut_pt, join_pt, child_tgt, child_af, child_tail);
            } else {
                bck_add_edge(facts, scrut_pt, join_pt);
                ctx.cur_pt = join_pt;
            }
            continue;
        }

        // --- `break ['label] [expr];` ---
        if (k == TOK_KW_BREAK) {
            uint brk_tok = pos;
            pos++;
            if (pos + 1u < limit && tokens[pos].kind == TOK_APOSTROPHE && tokens[pos + 1u].kind == TOK_IDENT) {
                pos += 2u;
            }
            uint end_s = bck_find_stmt_end(tokens, pos, limit);
            if (pos < end_s) {
                uint bpt = bck_chain_pt(facts, ctx, brk_tok);
                bck_scan_expr(tokens, pos, end_s,
                    noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                    method_hashes, method_kinds, method_mask,
                    fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                    facts, ctx, bpt, BCK_NO_VAR, false, false);
            }
            uint lidx = bck_find_innermost_loop(ctx);
            if (lidx != BCK_INVALID_U32 && ctx.cur_pt != BCK_NO_PT) {
                bck_add_edge(facts, ctx.cur_pt, ctx.ctrl[lidx].pt_b);
            }
            ctx.cur_pt = BCK_NO_PT;
            pos = end_s;
            if (pos < limit && tokens[pos].kind == TOK_SEMI) pos++;
            continue;
        }

        // --- `continue ['label];` ---
        if (k == TOK_KW_CONTINUE) {
            pos++;
            if (pos + 1u < limit && tokens[pos].kind == TOK_APOSTROPHE && tokens[pos + 1u].kind == TOK_IDENT) {
                pos += 2u;
            }
            uint lidx = bck_find_innermost_loop(ctx);
            if (lidx != BCK_INVALID_U32 && ctx.cur_pt != BCK_NO_PT) {
                bck_add_edge(facts, ctx.cur_pt, ctx.ctrl[lidx].pt_a);
            }
            ctx.cur_pt = BCK_NO_PT;
            if (pos < limit && tokens[pos].kind == TOK_SEMI) pos++;
            continue;
        }

        // --- `return [expr];` ---
        if (k == TOK_KW_RETURN) {
            uint ret_tok = pos;
            pos++;
            if (pos + 2u < limit && tokens[pos].kind == TOK_APOSTROPHE
                && tokens[pos + 1u].kind == TOK_IDENT
                && tokens[pos + 2u].kind == TOK_COLON) {
                pos += 3u;
            }
            if (pos < limit && tokens[pos].kind == TOK_KW_LOOP) {
                uint lp_tok = pos;
                pos++;
                uint hdr_pt  = bck_chain_pt(facts, ctx, lp_tok);
                uint exit_pt = bck_alloc_pt(facts, lp_tok);
                if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                    pos++;
                    ctx.scope_depth++;
                    bck_push_ctrl(ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, BCK_NO_VAR, 0u, 0u);
                } else {
                    ctx.cur_pt = exit_pt;
                }
                continue;
            }
            if (pos < limit && tokens[pos].kind == TOK_KW_IF) {
                // `return if c { ... } else { ... };`
                uint if_tok = pos;
                pos++;
                uint cond_start = pos;
                uint cond_end = bck_find_cond_end(tokens, cond_start, limit, noncopy_hashes, noncopy_mask);
                uint cond_pt = bck_chain_pt(facts, ctx, if_tok);
                uint join_pt = bck_alloc_pt(facts, cond_end);
                bck_scan_expr(tokens, cond_start, cond_end,
                    noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                    method_hashes, method_kinds, method_mask,
                    fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                    facts, ctx, cond_pt, BCK_NO_VAR, false, false);
                pos = cond_end;
                if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                    pos++;
                    ctx.scope_depth++;
                    bck_push_ctrl(ctx, BCK_CTRL_IF_THEN, cond_pt, join_pt, BCK_NO_VAR, 4u, 1u);
                }
                continue;
            }
            uint end_s = bck_find_stmt_end(tokens, pos, limit);
            uint rpt = bck_chain_pt(facts, ctx, ret_tok);
            if (pos < end_s) {
                bck_scan_expr(tokens, pos, end_s,
                    noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                    method_hashes, method_kinds, method_mask,
                    fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                    facts, ctx, rpt, BCK_NO_VAR, false, true);
            }
            ctx.cur_pt = BCK_NO_PT;
            pos = end_s;
            if (pos < limit && tokens[pos].kind == TOK_SEMI) pos++;
            continue;
        }

        // --- `let [mut] pat [: Type] [= rhs];` ---
        if (k == TOK_KW_LET) {
            bck_extract_let(
                tokens, pos, limit,
                noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                method_hashes, method_kinds, method_mask,
                fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                facts, ctx
            );
            continue;
        }

        // --- Assignment or Expression / Tail Statement ---
        bck_extract_assign_or_expr(
            tokens, pos, limit, guard,
            noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
            method_hashes, method_kinds, method_mask,
            fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
            facts, ctx
        );
    }
}


kernel void bck_extract_facts(
    device const Token*     tokens         BCK_BUF(0),
    device const BckFnSpan* fn_spans       BCK_BUF(1),
    device const uint*      noncopy_hashes BCK_BUF(2),
    device const uint*      copy_hashes    BCK_BUF(3),
    device const uint*      method_hashes  BCK_BUF(4),
    device const uint*      method_kinds   BCK_BUF(5),
    device const uint*      fn_ret_hashes  BCK_BUF(6),
    device const uint*      fn_ret_kinds   BCK_BUF(7),
    device BckFnFacts*      all_facts      BCK_BUF(8),
    constant BckParams&     params         BCK_BUF(9),
    uint gid BCK_GID
) {
    if (gid >= params.num_fns) return;
    bck_extract_single_fn(
        tokens,
        fn_spans[gid],
        noncopy_hashes, params.noncopy_mask,
        copy_hashes,    params.copy_mask,
        method_hashes,  method_kinds, params.method_mask,
        fn_ret_hashes,  fn_ret_kinds, params.ref_fn_mask,
        all_facts[gid]
    );
}

