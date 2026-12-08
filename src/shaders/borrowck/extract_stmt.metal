// Statement-level Polonius fact extractors for `let` bindings and assignments/expressions.

__attribute__((noinline))
static void bck_extract_let(
    device const Token*  tokens,
    thread uint&         pos,
    uint                 limit,
    device const uint*   noncopy_hashes,
    uint                 noncopy_mask,
    device const uint*   copy_hashes,
    uint                 copy_mask,
    device const uint*   method_hashes,
    device const uint*   method_kinds,
    uint                 method_mask,
    device const uint*   fn_ret_hashes,
    device const uint*   fn_ret_kinds,
    uint                 fn_ret_mask,
    device BckFnFacts&   facts,
    thread BckExtractCtx& ctx
) {
    uint let_tok = pos;
    pos++;
    if (pos < limit && tokens[pos].kind == TOK_KW_MUT) {
        pos++;
    }
    uint var_id = BCK_NO_VAR;
    uint var_hash = 0u;
    bool is_wildcard = false;
    if (pos < limit && (tokens[pos].kind == TOK_IDENT || bck_is_self_ty(tokens[pos]))
        && pos + 1u < limit
        && (tokens[pos + 1u].kind == TOK_LBRACE || tokens[pos + 1u].kind == TOK_LPAREN)) {
        // Struct / tuple-struct destructuring `let Point { x, y: mut py, .. } = ...` or `let Color(r, g, _) = ...`
        bool is_braced = (tokens[pos + 1u].kind == TOK_LBRACE);
        uint close_tok = bck_skip_balanced(
            tokens,
            pos + 1u,
            limit,
            is_braced ? TOK_LBRACE : TOK_LPAREN,
            is_braced ? TOK_RBRACE : TOK_RPAREN
        );
        uint tp = bck_chain_pt(facts, ctx, let_tok);
        for (uint q = pos + 2u; q < close_tok; q++) {
            if (tokens[q].kind == TOK_IDENT) {
                // In `{ field: pat }`, skip the field name immediately before `:`
                if (is_braced && q + 1u < close_tok && tokens[q + 1u].kind == TOK_COLON) {
                    continue;
                }
                uint tv = bck_declare_var(facts, ctx, tokens[q].data);
                if (tv < BCK_MAX_VARS && tp != BCK_NO_PT) {
                    facts.pt_def[tp]    |= (1UL << tv);
                    facts.pt_reinit[tp] |= (1UL << tv);
                }
            }
        }
        pos = close_tok;
        is_wildcard = true;
    } else if (pos < limit && tokens[pos].kind == TOK_IDENT) {
        var_hash = tokens[pos].data;
        pos++;
    } else if (pos < limit && tokens[pos].kind == TOK_UNDERSCORE) {
        is_wildcard = true;
        pos++;
    } else if (pos < limit && tokens[pos].kind == TOK_LPAREN) {
        // Simple tuple binding `let (a, b) = ...`
        uint rp = bck_skip_balanced(tokens, pos, limit, TOK_LPAREN, TOK_RPAREN);
        uint tp = bck_chain_pt(facts, ctx, let_tok);
        for (uint q = pos + 1u; q < rp; q++) {
            if (tokens[q].kind == TOK_IDENT) {
                uint tv = bck_declare_var(facts, ctx, tokens[q].data);
                if (tv < BCK_MAX_VARS && tp != BCK_NO_PT) {
                    facts.pt_def[tp]    |= (1UL << tv);
                    facts.pt_reinit[tp] |= (1UL << tv);
                }
            }
        }
        pos = rp;
        is_wildcard = true;
    }

    uint ty_flags = 0u;
    if (pos < limit && tokens[pos].kind == TOK_COLON) {
        pos++;
        ty_flags = bck_parse_type_flags(tokens, pos, limit, noncopy_hashes, noncopy_mask);
    }

    if (pos < limit && tokens[pos].kind == TOK_EQ) {
        pos++;
        if (pos + 2u < limit && tokens[pos].kind == TOK_APOSTROPHE
            && tokens[pos + 1u].kind == TOK_IDENT
            && tokens[pos + 2u].kind == TOK_COLON) {
            pos += 3u;
        }
        if (pos < limit && tokens[pos].kind == TOK_KW_LOOP) {
            if (!is_wildcard && var_hash != 0u) {
                var_id = bck_declare_var(facts, ctx, var_hash);
                if (var_id < BCK_MAX_VARS) {
                    ulong vbit = 1UL << var_id;
                    if ((ty_flags & BCK_TY_IS_REF) != 0u) {
                        facts.var_is_ref_mask |= vbit;
                        if ((ty_flags & BCK_TY_IS_MUT_REF) != 0u) facts.var_is_mut_ref_mask |= vbit;
                    } else if ((ty_flags & BCK_TY_IS_MOVE) != 0u) {
                        facts.var_is_move_mask |= vbit;
                    }
                }
            }
            uint lp_tok = pos;
            pos++;
            uint hdr_pt  = bck_chain_pt(facts, ctx, lp_tok);
            uint exit_pt = bck_alloc_pt(facts, lp_tok);
            if (var_id < BCK_MAX_VARS && hdr_pt != BCK_NO_PT) {
                facts.pt_def[hdr_pt]    |= (1UL << var_id);
                facts.pt_reinit[hdr_pt] |= (1UL << var_id);
            }
            if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                pos++;
                ctx.scope_depth++;
                bck_push_ctrl(ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, var_id, 0u, 0u);
            } else {
                ctx.cur_pt = exit_pt;
            }
            return;
        }
        if (pos < limit && tokens[pos].kind == TOK_KW_IF) {
            // `let r = if c { &x } else { &y };`
            if (!is_wildcard && var_hash != 0u) {
                var_id = bck_declare_var(facts, ctx, var_hash);
                if (var_id < BCK_MAX_VARS) {
                    ulong vbit = 1UL << var_id;
                    if ((ty_flags & BCK_TY_IS_REF) != 0u) {
                        facts.var_is_ref_mask |= vbit;
                        if ((ty_flags & BCK_TY_IS_MUT_REF) != 0u) facts.var_is_mut_ref_mask |= vbit;
                    } else if ((ty_flags & BCK_TY_IS_MOVE) != 0u) {
                        facts.var_is_move_mask |= vbit;
                    }
                }
            }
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
                bck_push_ctrl(ctx, BCK_CTRL_IF_THEN, cond_pt, join_pt, var_id, 1u, 0u);
            } else {
                bck_add_edge(facts, cond_pt, join_pt);
                ctx.cur_pt = join_pt;
            }
            return;
        }
        if (pos < limit && tokens[pos].kind == TOK_KW_MATCH) {
            // `let x = match e { ... };`
            if (!is_wildcard && var_hash != 0u) {
                var_id = bck_declare_var(facts, ctx, var_hash);
                if (var_id < BCK_MAX_VARS) {
                    ulong vbit = 1UL << var_id;
                    if ((ty_flags & BCK_TY_IS_REF) != 0u) {
                        facts.var_is_ref_mask |= vbit;
                        if ((ty_flags & BCK_TY_IS_MUT_REF) != 0u) facts.var_is_mut_ref_mask |= vbit;
                    } else if ((ty_flags & BCK_TY_IS_MOVE) != 0u) {
                        facts.var_is_move_mask |= vbit;
                    }
                }
            }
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
                pos++;
                ctx.scope_depth++;
                bck_push_ctrl(ctx, BCK_CTRL_MATCH, scrut_pt, join_pt, var_id, 1u, 0u);
            } else {
                bck_add_edge(facts, scrut_pt, join_pt);
                ctx.cur_pt = join_pt;
            }
            return;
        }

        // Regular `let x = expr;`
        // Scan RHS BEFORE declaring `x` in active scope so `let x = x + 1;` reads outer `x`!
        uint rhs_start = pos;
        uint rhs_end = bck_find_stmt_end(tokens, rhs_start, limit);
        uint lpt = bck_chain_pt(facts, ctx, let_tok);

        // Reserve slot `new_v` without activating yet so RHS can still bind loans/subsets to `new_v`
        // while `bck_lookup_var` still resolves shadowed names to the outer variable!
        uint new_v = BCK_NO_VAR;
        if (!is_wildcard && var_hash != 0u) {
            if (facts.num_vars < BCK_MAX_VARS) {
                new_v = facts.num_vars;
                facts.num_vars = new_v + 1u;
                ctx.var_hashes[new_v] = var_hash;
                ctx.var_scopes[new_v] = ctx.scope_depth;
            } else {
                new_v = bck_lookup_var(ctx, BCK_MAX_VARS, var_hash);
            }
            if (new_v < BCK_MAX_VARS) {
                ulong vbit = 1UL << new_v;
                if ((ty_flags & BCK_TY_IS_REF) != 0u) {
                    facts.var_is_ref_mask |= vbit;
                    if ((ty_flags & BCK_TY_IS_MUT_REF) != 0u) facts.var_is_mut_ref_mask |= vbit;
                } else if ((ty_flags & BCK_TY_IS_MOVE) != 0u) {
                    facts.var_is_move_mask |= vbit;
                }
            }
        }

        bck_scan_expr(tokens, rhs_start, rhs_end,
            noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
            method_hashes, method_kinds, method_mask,
            fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
            facts, ctx, lpt, new_v, true, false);

        if (new_v < BCK_MAX_VARS) {
            ctx.var_active_mask |= (1UL << new_v);
            if (lpt != BCK_NO_PT) {
                facts.pt_def[lpt]    |= (1UL << new_v);
                facts.pt_reinit[lpt] |= (1UL << new_v);
            }
        }

        pos = rhs_end;
        if (pos < limit && tokens[pos].kind == TOK_SEMI) pos++;
        return;
    } else {
        // Uninitialized `let x: T;`
        uint end_s = bck_find_stmt_end(tokens, pos, limit);
        if (!is_wildcard && var_hash != 0u) {
            var_id = bck_declare_var(facts, ctx, var_hash);
            if (var_id < BCK_MAX_VARS) {
                ulong vbit = 1UL << var_id;
                if ((ty_flags & BCK_TY_IS_REF) != 0u) {
                    facts.var_is_ref_mask |= vbit;
                    if ((ty_flags & BCK_TY_IS_MUT_REF) != 0u) facts.var_is_mut_ref_mask |= vbit;
                } else if ((ty_flags & BCK_TY_IS_MOVE) != 0u) {
                    facts.var_is_move_mask |= vbit;
                }
            }
        }
        pos = end_s;
        if (pos < limit && tokens[pos].kind == TOK_SEMI) pos++;
        return;
    }
}

__attribute__((noinline))
static void bck_extract_assign_or_expr(
    device const Token*  tokens,
    thread uint&         pos,
    uint                 limit,
    uint                 guard,
    device const uint*   noncopy_hashes,
    uint                 noncopy_mask,
    device const uint*   copy_hashes,
    uint                 copy_mask,
    device const uint*   method_hashes,
    device const uint*   method_kinds,
    uint                 method_mask,
    device const uint*   fn_ret_hashes,
    device const uint*   fn_ret_kinds,
    uint                 fn_ret_mask,
    device BckFnFacts&   facts,
    thread BckExtractCtx& ctx
) {
    BckCtrlFrame top = (ctx.ctrl_sp > 0u) ? ctx.ctrl[ctx.ctrl_sp - 1u] : BckCtrlFrame{0u, 0u, 0u, 0u, 0u, 0u};
    // --- Assignment or Expression / Tail Statement ---
    uint stmt_start = pos;
    uint stmt_end = bck_find_stmt_end(tokens, stmt_start, limit);
    bool has_semi = (stmt_end < limit && tokens[stmt_end].kind == TOK_SEMI);
    bool is_block_tail = (!has_semi && stmt_end < limit && tokens[stmt_end].kind == TOK_RBRACE);

    // Search for top-level assignment operator (`=`, `+=`, ...) in `[stmt_start, stmt_end)`
    uint eq_pos = BCK_INVALID_U32;
    {
        uint pd = 0u;
        uint bd = 0u;
        uint cd = 0u;
        for (uint q = stmt_start; q < stmt_end; q++) {
            uint qk = tokens[q].kind;
            if (qk == TOK_LPAREN) pd++;
            else if (qk == TOK_RPAREN && pd > 0u) pd = pd - 1u;
            else if (qk == TOK_LBRACKET) bd++;
            else if (qk == TOK_RBRACKET && bd > 0u) bd = bd - 1u;
            else if (qk == TOK_LBRACE) cd++;
            else if (qk == TOK_RBRACE && cd > 0u) cd = cd - 1u;
            else if (pd == 0u && bd == 0u && cd == 0u && bck_is_assign_op(qk)) {
                eq_pos = q;
                break;
            }
        }
    }

    if (eq_pos != BCK_INVALID_U32) {
        uint op = tokens[eq_pos].kind;
        uint rhs_start = eq_pos + 1u;
        uint rhs_end = stmt_end;

        if (tokens[stmt_start].kind == TOK_STAR) {
            // Deref assignment: `*r = rhs;` or `*r += rhs;`
            uint apt = bck_chain_pt(facts, ctx, stmt_start);
            bck_scan_expr(tokens, rhs_start, rhs_end,
                noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                method_hashes, method_kinds, method_mask,
                fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                facts, ctx, apt, BCK_NO_VAR, false, false);
            uint rp = stmt_start + 1u;
            if (rp < eq_pos && tokens[rp].kind == TOK_LPAREN) rp++;
            if (rp < eq_pos && (tokens[rp].kind == TOK_IDENT || bck_is_self_val(tokens[rp]))) {
                uint rh = bck_is_self_val(tokens[rp]) ? BCK_HASH_SELF : tokens[rp].data;
                uint rv = bck_lookup_var(ctx, facts.num_vars, rh);
                if (rv < BCK_MAX_VARS && apt != BCK_NO_PT) {
                    ulong rbit = 1UL << rv;
                    facts.pt_use[apt] |= rbit;
                    if (((facts.var_is_ref_mask & rbit) != 0UL) && ((facts.var_is_mut_ref_mask & rbit) == 0UL)) {
                        facts.pt_ret_info[apt] |= BCK_RET_IMMEDIATE_CONFLICT;
                    }
                }
            }
        } else if (eq_pos == stmt_start + 1u
                   && (tokens[stmt_start].kind == TOK_IDENT || bck_is_self_val(tokens[stmt_start]))) {
            // Direct variable assignment: `x = rhs;` or `x += rhs;`
            uint lh = bck_is_self_val(tokens[stmt_start]) ? BCK_HASH_SELF : tokens[stmt_start].data;
            uint lv = bck_lookup_var(ctx, facts.num_vars, lh);
            bool rhs_is_ref_rebind = (op == TOK_EQ && rhs_start < rhs_end)
                && (tokens[rhs_start].kind == TOK_AMP
                    || tokens[rhs_start].kind == TOK_AMP_AMP
                    || (lv < BCK_MAX_VARS && ((facts.var_is_ref_mask & (1UL << lv)) != 0UL)));

            if (op == TOK_EQ && rhs_start < rhs_end && tokens[rhs_start].kind == TOK_KW_IF) {
                // `x = if c { ... } else { ... };`
                pos = rhs_start + 1u;
                uint cond_start = pos;
                uint cond_end = bck_find_cond_end(tokens, cond_start, limit, noncopy_hashes, noncopy_mask);
                uint cond_pt = bck_chain_pt(facts, ctx, rhs_start);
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
                    bck_push_ctrl(ctx, BCK_CTRL_IF_THEN, cond_pt, join_pt, lv, 2u, 0u);
                } else {
                    bck_add_edge(facts, cond_pt, join_pt);
                    ctx.cur_pt = join_pt;
                }
                return;
            }
            if (op == TOK_EQ && rhs_start < rhs_end && tokens[rhs_start].kind == TOK_KW_MATCH) {
                pos = rhs_start + 1u;
                uint sc_start = pos;
                uint sc_end = bck_find_cond_end(tokens, sc_start, limit, noncopy_hashes, noncopy_mask);
                uint scrut_pt = bck_chain_pt(facts, ctx, rhs_start);
                uint join_pt = bck_alloc_pt(facts, sc_end);
                bck_scan_expr(tokens, sc_start, sc_end,
                    noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                    method_hashes, method_kinds, method_mask,
                    fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                    facts, ctx, scrut_pt, BCK_NO_VAR, false, false);
                if (lv < BCK_MAX_VARS && scrut_pt != BCK_NO_PT) {
                    ulong lbit = 1UL << lv;
                    facts.pt_mutated[scrut_pt] |= lbit;
                    facts.pt_def[scrut_pt]     |= lbit;
                    facts.pt_reinit[scrut_pt]  |= lbit;
                }
                pos = sc_end;
                if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                    pos++;
                    ctx.scope_depth++;
                    bck_push_ctrl(ctx, BCK_CTRL_MATCH, scrut_pt, join_pt, lv, 2u, 0u);
                } else {
                    bck_add_edge(facts, scrut_pt, join_pt);
                    ctx.cur_pt = join_pt;
                }
                return;
            }
            bool assign_lbl_loop = (op == TOK_EQ && rhs_start + 3u < rhs_end
                && tokens[rhs_start].kind == TOK_APOSTROPHE
                && tokens[rhs_start + 1u].kind == TOK_IDENT
                && tokens[rhs_start + 2u].kind == TOK_COLON
                && tokens[rhs_start + 3u].kind == TOK_KW_LOOP);
            if (op == TOK_EQ && rhs_start < rhs_end &&
                (tokens[rhs_start].kind == TOK_KW_LOOP || assign_lbl_loop)) {
                uint lp_pos = assign_lbl_loop ? (rhs_start + 3u) : rhs_start;
                pos = lp_pos + 1u;
                uint hdr_pt = bck_chain_pt(facts, ctx, lp_pos);
                uint exit_pt = bck_alloc_pt(facts, lp_pos);
                if (lv < BCK_MAX_VARS && hdr_pt != BCK_NO_PT) {
                    ulong lbit = 1UL << lv;
                    facts.pt_mutated[hdr_pt] |= lbit;
                    facts.pt_def[hdr_pt]     |= lbit;
                    facts.pt_reinit[hdr_pt]  |= lbit;
                }
                if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                    pos++;
                    ctx.scope_depth++;
                    bck_push_ctrl(ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, lv, 0u, 0u);
                } else {
                    ctx.cur_pt = exit_pt;
                }
                return;
            }
            if (op == TOK_EQ && rhs_start < rhs_end && tokens[rhs_start].kind == TOK_LBRACE) {
                uint bpt = bck_chain_pt(facts, ctx, rhs_start);
                if (lv < BCK_MAX_VARS && bpt != BCK_NO_PT) {
                    ulong lbit = 1UL << lv;
                    facts.pt_mutated[bpt] |= lbit;
                    facts.pt_def[bpt]     |= lbit;
                    facts.pt_reinit[bpt]  |= lbit;
                }
                pos = rhs_start + 1u;
                ctx.scope_depth++;
                bck_push_ctrl(ctx, BCK_CTRL_BLOCK, bpt, BCK_NO_PT, lv, 0u, 0u);
                return;
            }

            if (op == TOK_EQ && rhs_is_ref_rebind) {
                // Re-binding reference `r = &y;` or `r = p;`:
                // Single point with `pt_def[p] |= {r}` kills old origin and issues new loan!
                uint apt = bck_chain_pt(facts, ctx, stmt_start);
                bck_scan_expr(tokens, rhs_start, rhs_end,
                    noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                    method_hashes, method_kinds, method_mask,
                    fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                    facts, ctx, apt, lv, false, false);
                if (lv < BCK_MAX_VARS && apt != BCK_NO_PT) {
                    ulong lbit = 1UL << lv;
                    facts.pt_mutated[apt] |= lbit;
                    facts.pt_def[apt]     |= lbit;
                    facts.pt_reinit[apt]  |= lbit;
                }
            } else if (op == TOK_EQ) {
                // Value overwrite `x = rhs;`: evaluate RHS before LHS write so NLL drops borrows used only in RHS
                if (bck_range_has_ident(tokens, rhs_start, rhs_end)) {
                    uint rhs_pt = bck_chain_pt(facts, ctx, rhs_start);
                    bck_scan_expr(tokens, rhs_start, rhs_end,
                        noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                        method_hashes, method_kinds, method_mask,
                        fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                        facts, ctx, rhs_pt, BCK_NO_VAR, false, false);
                }
                uint lhs_pt = bck_chain_pt(facts, ctx, stmt_start);
                if (lv < BCK_MAX_VARS && lhs_pt != BCK_NO_PT) {
                    ulong lbit = 1UL << lv;
                    facts.pt_mutated[lhs_pt] |= lbit;
                    facts.pt_def[lhs_pt]     |= lbit;
                    facts.pt_reinit[lhs_pt]  |= lbit;
                }
            } else {
                // Compound assignment `x += rhs;`: reads AND mutates `x`, does NOT reinit
                if (bck_range_has_ident(tokens, rhs_start, rhs_end)) {
                    uint rhs_pt = bck_chain_pt(facts, ctx, rhs_start);
                    bck_scan_expr(tokens, rhs_start, rhs_end,
                        noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                        method_hashes, method_kinds, method_mask,
                        fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                        facts, ctx, rhs_pt, BCK_NO_VAR, false, false);
                }
                uint lhs_pt = bck_chain_pt(facts, ctx, stmt_start);
                if (lv < BCK_MAX_VARS && lhs_pt != BCK_NO_PT) {
                    ulong lbit = 1UL << lv;
                    facts.pt_use[lhs_pt]     |= lbit;
                    facts.pt_mutated[lhs_pt] |= lbit;
                }
            }
        } else {
            // Place assignment `p.x = rhs;` or `a[i] = rhs;` or `r.x = rhs;`
            if (bck_range_has_ident(tokens, rhs_start, rhs_end)) {
                uint rhs_pt = bck_chain_pt(facts, ctx, rhs_start);
                bck_scan_expr(tokens, rhs_start, rhs_end,
                    noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                    method_hashes, method_kinds, method_mask,
                    fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                    facts, ctx, rhs_pt, BCK_NO_VAR, false, false);
            }
            uint lhs_pt = bck_chain_pt(facts, ctx, stmt_start);
            if (tokens[stmt_start].kind == TOK_IDENT || bck_is_self_val(tokens[stmt_start])) {
                uint lh = bck_is_self_val(tokens[stmt_start]) ? BCK_HASH_SELF : tokens[stmt_start].data;
                uint lv = bck_lookup_var(ctx, facts.num_vars, lh);
                if (lv < BCK_MAX_VARS && lhs_pt != BCK_NO_PT) {
                    ulong lbit = 1UL << lv;
                    facts.pt_use[lhs_pt] |= lbit;
                    if ((facts.var_is_ref_mask & lbit) != 0UL) {
                        if ((facts.var_is_mut_ref_mask & lbit) == 0UL) {
                            facts.pt_ret_info[lhs_pt] |= BCK_RET_IMMEDIATE_CONFLICT;
                        }
                    } else {
                        facts.pt_mutated[lhs_pt] |= lbit;
                    }
                }
            }
            // Scan index expressions `[idx]` on the LHS
            uint lp = stmt_start + 1u;
            for (uint lstep = 0u; lstep < (eq_pos - stmt_start); lstep++) {
                if (lp >= eq_pos) break;
                if (tokens[lp].kind == TOK_LBRACKET) {
                    uint idx_end = bck_skip_balanced(tokens, lp, eq_pos, TOK_LBRACKET, TOK_RBRACKET);
                    if (idx_end > lp + 1u) {
                        bck_scan_expr(tokens, lp + 1u, idx_end - 1u,
                            noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                            method_hashes, method_kinds, method_mask,
                            fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                            facts, ctx, lhs_pt, BCK_NO_VAR, false, false);
                    }
                    lp = idx_end;
                    continue;
                }
                lp++;
            }
        }
    } else if (stmt_start < stmt_end) {
        // Expression statement or block tail expression
        uint ept = bck_chain_pt(facts, ctx, stmt_start);
        bool do_ret = is_block_tail && (top.is_tail_ctx != 0u);
        uint tgt = is_block_tail ? top.assign_target : BCK_NO_VAR;
        bool is_let_t = is_block_tail && ((top.assign_flags & 1u) != 0u);
        bck_scan_expr(tokens, stmt_start, stmt_end,
            noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
            method_hashes, method_kinds, method_mask,
            fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
            facts, ctx, ept, tgt, is_let_t, do_ret);
        if (is_block_tail && tgt < BCK_MAX_VARS && ept != BCK_NO_PT) {
            ulong tbit = 1UL << tgt;
            facts.pt_def[ept]    |= tbit;
            facts.pt_reinit[ept] |= tbit;
            if ((top.assign_flags & 2u) != 0u) {
                facts.pt_mutated[ept] |= tbit;
            }
        }
        if (is_block_tail && ((top.assign_flags & 4u) != 0u)) {
            ctx.cur_pt = BCK_NO_PT;
        }
    }

    pos = stmt_end;
    if (pos < limit && tokens[pos].kind == TOK_SEMI) pos++;
    if (pos <= guard && (pos >= limit || tokens[pos].kind != TOK_RBRACE)) {
        pos = guard + 1u;
    }
}
