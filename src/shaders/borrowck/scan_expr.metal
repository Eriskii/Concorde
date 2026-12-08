__attribute__((noinline))
static void bck_scan_expr(
    device const Token*   tokens,
    uint                  expr_start,
    uint                  expr_end,
    device const uint*    noncopy_hashes,
    uint                  noncopy_mask,
    device const uint*    copy_hashes,
    uint                  copy_mask,
    device const uint*    method_hashes,
    device const uint*    method_kinds,
    uint                  method_mask,
    device const uint*    fn_ret_hashes,
    device const uint*    fn_ret_kinds,
    uint                  fn_ret_mask,
    device BckFnFacts&    facts,
    thread BckExtractCtx& ctx,
    uint                  pt,
    uint                  target_var,
    bool                  is_let_init,
    bool                  is_ret_expr
) {
    if (pt >= BCK_MAX_POINTS || expr_start >= expr_end) return;

    uint s = expr_start;
    uint e = expr_end;

    // Unwrap matching outer parentheses: `(&x)` -> `&x`, `(r)` -> `r`
    for (uint unwrap = 0u; unwrap < 8u; unwrap++) {
        if (e > s + 1u && tokens[s].kind == TOK_LPAREN && tokens[e - 1u].kind == TOK_RPAREN) {
            uint match_end = bck_skip_balanced(tokens, s, e, TOK_LPAREN, TOK_RPAREN);
            if (match_end == e) {
                s++;
                e = e - 1u;
                continue;
            }
        }
        break;
    }
    if (s >= e) return;

    // Check if there is any top-level binary operator inside `[s, e)`
    bool has_top_binop = false;
    {
        uint pd = 0u;
        uint bd = 0u;
        uint cd = 0u;
        bool exp_val = true;
        for (uint p = s; p < e; p++) {
            uint k = tokens[p].kind;
            if (k == TOK_LPAREN) { pd++; exp_val = true; continue; }
            if (k == TOK_RPAREN) { if (pd > 0u) pd = pd - 1u; exp_val = false; continue; }
            if (k == TOK_LBRACKET) { bd++; exp_val = true; continue; }
            if (k == TOK_RBRACKET) { if (bd > 0u) bd = bd - 1u; exp_val = false; continue; }
            if (k == TOK_LBRACE) { cd++; exp_val = true; continue; }
            if (k == TOK_RBRACE) { if (cd > 0u) cd = cd - 1u; exp_val = false; continue; }
            if (pd == 0u && bd == 0u && cd == 0u) {
                if (!exp_val && bck_is_binary_op(k)) {
                    has_top_binop = true;
                    break;
                }
                if (k == TOK_IDENT || k == TOK_INT || k == TOK_STRING || k == TOK_CHAR
                    || (k >= TOK_FLOAT && k <= TOK_INT_I32)
                    || k == TOK_KW_TRUE || k == TOK_KW_FALSE || k == TOK_KW_SELF_VAL) {
                    exp_val = false;
                } else if (k == TOK_DOT || k == TOK_COLON_COLON) {
                    exp_val = true;
                } else {
                    exp_val = true;
                }
            }
        }
    }

    // --- Fast-path Shape A: Pure top-level borrow `& [mut] place` ---
    if (!has_top_binop && (tokens[s].kind == TOK_AMP || tokens[s].kind == TOK_AMP_AMP)) {
        uint amp_tok = s;
        uint p = s + 1u;
        bool is_mut = false;
        if (p < e && tokens[p].kind == TOK_KW_MUT) {
            is_mut = true;
            p++;
        }
        bool is_reborrow_deref = false;
        if (p < e && tokens[p].kind == TOK_STAR) {
            is_reborrow_deref = true;
            p++;
        }
        if (p < e && tokens[p].kind == TOK_LPAREN) {
            p++;
        }
        if (p < e && (tokens[p].kind == TOK_IDENT || bck_is_self_val(tokens[p]))) {
            uint h = bck_is_self_val(tokens[p]) ? BCK_HASH_SELF : tokens[p].data;
            uint v = bck_lookup_var(ctx, facts.num_vars, h);
            uint after_base = p + 1u;
            bool has_field_or_idx = (after_base < e)
                && (tokens[after_base].kind == TOK_DOT || tokens[after_base].kind == TOK_LBRACKET);
            if (v < BCK_MAX_VARS) {
                ulong vbit = 1UL << v;
                facts.pt_use[pt] |= vbit;
                bool v_is_ref = (facts.var_is_ref_mask & vbit) != 0UL;
                bool v_is_param_ref = (facts.var_is_param_ref_mask & vbit) != 0UL;

                if (is_reborrow_deref || (v_is_ref && has_field_or_idx)) {
                    // Reborrowing through a reference (`&*r`, `&p.x` where `p: &Point`):
                    // propagates `v`'s origin rather than borrowing local stack storage of `v`!
                    if (is_mut && v_is_ref && ((facts.var_is_mut_ref_mask & vbit) == 0UL)) {
                        facts.pt_ret_info[pt] |= BCK_RET_IMMEDIATE_CONFLICT;
                    }
                    if (target_var < BCK_MAX_VARS) {
                        facts.var_is_ref_mask |= (1UL << target_var);
                        if (is_mut) facts.var_is_mut_ref_mask |= (1UL << target_var);
                        bck_add_subset(facts, v, target_var);
                    }
                    if (is_ret_expr) {
                        bck_set_ret_var(facts, pt, v);
                    }
                } else {
                    if (is_mut) {
                        facts.pt_borrow_mut[pt] |= vbit;
                    } else {
                        facts.pt_borrow_imm[pt] |= vbit;
                    }
                    bool is_local = !v_is_param_ref;
                    uint lid = bck_alloc_loan(facts, v, is_mut, is_local, amp_tok);
                    if (lid != BCK_INVALID_U32) {
                        facts.pt_loan_issued[pt] |= (1u << lid);
                        if (target_var < BCK_MAX_VARS) {
                            facts.var_init_loans[target_var] |= (1u << lid);
                            facts.var_is_ref_mask |= (1UL << target_var);
                            if (is_mut) {
                                facts.var_is_mut_ref_mask |= (1UL << target_var);
                            }
                        }
                    }
                    if (is_ret_expr && is_local) {
                        facts.pt_ret_info[pt] |= BCK_RET_DIRECT_LOCAL_REF;
                    }
                }
            }
            // Scan any index expressions `[idx]` inside the place `&a[idx]`
            uint scan = after_base;
            for (uint step = 0u; step < (e - after_base); step++) {
                if (scan >= e) break;
                if (tokens[scan].kind == TOK_LBRACKET) {
                    uint idx_end = bck_skip_balanced(tokens, scan, e, TOK_LBRACKET, TOK_RBRACKET);
                    if (idx_end > scan + 1u) {
                        uint idx_inner = idx_end - 1u;
                        for (uint ip = scan + 1u; ip < idx_inner; ip++) {
                            if (tokens[ip].kind == TOK_IDENT) {
                                uint iv = bck_lookup_var(ctx, facts.num_vars, tokens[ip].data);
                                if (iv < BCK_MAX_VARS) {
                                    facts.pt_use[pt] |= (1UL << iv);
                                }
                            }
                        }
                    }
                    scan = idx_end;
                    continue;
                }
                scan++;
            }
        }
        return;
    }

    // --- Fast-path Shape B: Bare local variable `v` ---
    if (!has_top_binop && (e == s + 1u) && (tokens[s].kind == TOK_IDENT || bck_is_self_val(tokens[s]))) {
        uint h = bck_is_self_val(tokens[s]) ? BCK_HASH_SELF : tokens[s].data;
        uint v = bck_lookup_var(ctx, facts.num_vars, h);
        if (v < BCK_MAX_VARS) {
            ulong vbit = 1UL << v;
            facts.pt_use[pt] |= vbit;
            if ((facts.var_is_move_mask & vbit) != 0UL) {
                facts.pt_moved[pt] |= vbit;
                if (is_let_init && target_var < BCK_MAX_VARS) {
                    facts.var_is_move_mask |= (1UL << target_var);
                }
            }
            if ((facts.var_is_ref_mask & vbit) != 0UL) {
                if (target_var < BCK_MAX_VARS) {
                    facts.var_is_ref_mask |= (1UL << target_var);
                    if ((facts.var_is_mut_ref_mask & vbit) != 0UL) {
                        facts.var_is_mut_ref_mask |= (1UL << target_var);
                    }
                    bck_add_subset(facts, v, target_var);
                }
                if (is_ret_expr) {
                    bck_set_ret_var(facts, pt, v);
                }
            } else if (is_ret_expr && ((facts.fn_flags & BCK_FN_RETURNS_REF) != 0u)) {
                bck_set_ret_var(facts, pt, v);
            }
        }
        return;
    }

    // --- Shape C: General expression scan ---
    // Detect Move-type production for `let target = <non-Copy constructor>`
    // Only apply when the constructor/call spans the ENTIRE RHS expression (so trailing
    // `.unwrap()`, `.len()`, `.field`, `?`, etc. do NOT inherit the receiver's Move type!).
    if (is_let_init && target_var < BCK_MAX_VARS && !has_top_binop) {
        Token t0 = tokens[s];
        if (t0.kind == TOK_IDENT || bck_is_self_ty(t0)) {
            uint after_t0 = s + 1u;
            if (after_t0 < e && tokens[after_t0].kind == TOK_COLON_COLON
                && after_t0 + 1u < e && tokens[after_t0 + 1u].kind == TOK_LT) {
                after_t0 = bck_skip_angles(tokens, after_t0 + 1u, e);
            }
            if (after_t0 < e && tokens[after_t0].kind == TOK_LBRACE) {
                uint end_lit = bck_skip_balanced(tokens, after_t0, e, TOK_LBRACE, TOK_RBRACE);
                // Struct literal `Point { x: 1, y: 2 }` -> Move unless explicitly `#[derive(Copy)]`
                if (end_lit == e && (bck_is_self_ty(t0) || !bck_hashset_contains(copy_hashes, copy_mask, t0.data))) {
                    facts.var_is_move_mask |= (1UL << target_var);
                }
            } else if (s + 1u < e && tokens[s + 1u].kind == TOK_COLON_COLON) {
                uint q = s + 1u;
                for (uint ps = 0u; ps < 8u && q < e; ps++) {
                    if (tokens[q].kind == TOK_COLON_COLON) {
                        q++;
                        if (q < e && tokens[q].kind == TOK_LT) {
                            q = bck_skip_angles(tokens, q, e);
                        } else if (q < e && tokens[q].kind == TOK_IDENT) {
                            q++;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if (q < e && tokens[q].kind == TOK_LPAREN) {
                    q = bck_skip_balanced(tokens, q, e, TOK_LPAREN, TOK_RPAREN);
                } else if (q < e && tokens[q].kind == TOK_LBRACE) {
                    q = bck_skip_balanced(tokens, q, e, TOK_LBRACE, TOK_RBRACE);
                }
                if (q == e && (bck_is_self_ty(t0) || bck_is_noncopy_type_hash(t0.data, noncopy_hashes, noncopy_mask))) {
                    facts.var_is_move_mask |= (1UL << target_var);
                }
            } else if (t0.kind == TOK_IDENT && t0.data == BCK_HASH_VEC_MAC
                       && s + 1u < e && tokens[s + 1u].kind == TOK_BANG) {
                facts.var_is_move_mask |= (1UL << target_var);
            } else if (t0.kind == TOK_IDENT && s + 1u < e && tokens[s + 1u].kind == TOK_LPAREN) {
                uint end_call = bck_skip_balanced(tokens, s + 1u, e, TOK_LPAREN, TOK_RPAREN);
                if (end_call == e) {
                    uint rk = bck_hashmap_lookup(fn_ret_hashes, fn_ret_kinds, fn_ret_mask, t0.data);
                    if (rk == BCK_FNRET_MOVE) {
                        facts.var_is_move_mask |= (1UL << target_var);
                    } else if (rk == BCK_FNRET_REF) {
                        facts.var_is_ref_mask |= (1UL << target_var);
                    }
                }
            }
        }
    }

    // Iterative left-to-right scan tracking call-argument borrow overlap & struct-literal fields
    BckCallFrame call_stack[BCK_MAX_CALL_DEPTH];
    uint call_sp = 0u;
    uint paren_depth = 0u;
    uint brace_depth_rel = 0u;
    ulong struct_brace_mask = 0UL;
    ulong expr_moved_mask = 0UL;
    bool expect_value = true;
    bool at_struct_field_pos = false;
    bool next_is_deref = false;

    uint p = s;
    for (uint step = 0u; step < (e - s) + 2u; step++) {
        if (p >= e) break;
        uint guard = p;
        Token tok = tokens[p];
        uint k = tok.kind;

        // Track closing delimiters
        if (k == TOK_RPAREN) {
            if (call_sp > 0u && call_stack[call_sp - 1u].paren_depth == paren_depth) {
                call_sp = call_sp - 1u;
            }
            if (paren_depth > 0u) paren_depth = paren_depth - 1u;
            expect_value = false;
            next_is_deref = false;
            p++;
            continue;
        }
        if (k == TOK_RBRACE) {
            if (brace_depth_rel > 0u) {
                struct_brace_mask &= ~(1UL << (brace_depth_rel & 63u));
                brace_depth_rel = brace_depth_rel - 1u;
            }
            at_struct_field_pos = false;
            expect_value = false;
            next_is_deref = false;
            p++;
            continue;
        }
        if (k == TOK_RBRACKET) {
            expect_value = false;
            next_is_deref = false;
            p++;
            continue;
        }
        if (k == TOK_COMMA) {
            expect_value = true;
            next_is_deref = false;
            if (brace_depth_rel > 0u && ((struct_brace_mask & (1UL << (brace_depth_rel & 63u))) != 0UL)) {
                at_struct_field_pos = true;
            }
            p++;
            continue;
        }
        if (k == TOK_LPAREN) {
            paren_depth++;
            expect_value = true;
            next_is_deref = false;
            p++;
            continue;
        }
        if (k == TOK_LBRACKET) {
            expect_value = true;
            next_is_deref = false;
            p++;
            continue;
        }
        if (k == TOK_LBRACE) {
            brace_depth_rel++;
            expect_value = true;
            next_is_deref = false;
            p++;
            continue;
        }

        // Skip `as Type`
        if (k == TOK_KW_AS) {
            p++;
            bck_parse_type_flags(tokens, p, e, noncopy_hashes, noncopy_mask);
            expect_value = false;
            next_is_deref = false;
            if (p <= guard) p = guard + 1u;
            continue;
        }

        // Skip field name in struct literal `Point { field: expr }`
        if (at_struct_field_pos && k == TOK_IDENT && p + 1u < e && tokens[p + 1u].kind == TOK_COLON) {
            at_struct_field_pos = false;
            expect_value = true;
            p += 2u;
            continue;
        }
        at_struct_field_pos = false;

        // Unary dereference `*expr`
        if (k == TOK_STAR && expect_value) {
            next_is_deref = true;
            expect_value = true;
            p++;
            continue;
        }

        // Unary borrow `&x` / `&mut x` inside expression or call arguments
        if ((k == TOK_AMP || k == TOK_AMP_AMP) && expect_value) {
            uint amp_tok = p;
            p++;
            bool is_mut = false;
            if (p < e && tokens[p].kind == TOK_KW_MUT) {
                is_mut = true;
                p++;
            }
            bool is_reborrow = false;
            if (p < e && tokens[p].kind == TOK_STAR) {
                is_reborrow = true;
                p++;
            }
            if (p < e && (tokens[p].kind == TOK_IDENT || bck_is_self_val(tokens[p]))) {
                uint h = bck_is_self_val(tokens[p]) ? BCK_HASH_SELF : tokens[p].data;
                uint v = bck_lookup_var(ctx, facts.num_vars, h);
                p++;
                if (v < BCK_MAX_VARS) {
                    ulong vbit = 1UL << v;
                    facts.pt_use[pt] |= vbit;
                    if (!is_reborrow) {
                        if (is_mut) {
                            facts.pt_borrow_mut[pt] |= vbit;
                        } else {
                            facts.pt_borrow_imm[pt] |= vbit;
                        }
                        // Check call-argument borrow overlap (`foo(&mut x, &mut x)`, `foo(&x, &mut x)`)
                        if (call_sp > 0u) {
                            uint ci = call_sp - 1u;
                            if (is_mut) {
                                ulong conflict = (call_stack[ci].arg_mut_mask
                                    | call_stack[ci].arg_imm_mask
                                    | call_stack[ci].arg_use_mask
                                    | call_stack[ci].arg_move_mask) & vbit;
                                if (conflict != 0UL) {
                                    facts.pt_ret_info[pt] |= BCK_RET_IMMEDIATE_CONFLICT;
                                }
                                call_stack[ci].arg_mut_mask |= vbit;
                            } else {
                                ulong conflict = (call_stack[ci].arg_mut_mask
                                    | call_stack[ci].arg_move_mask) & vbit;
                                if (conflict != 0UL) {
                                    facts.pt_ret_info[pt] |= BCK_RET_IMMEDIATE_CONFLICT;
                                }
                                call_stack[ci].arg_imm_mask |= vbit;
                            }
                            // If callee is known to return a reference bound to `target_var`,
                            // attach this loan to `target_var`!
                            uint prop_tgt = call_stack[ci].propagate_ref_target;
                            if (prop_tgt < BCK_MAX_VARS) {
                                bool is_local = ((facts.var_is_param_ref_mask & vbit) == 0UL);
                                uint lid = bck_alloc_loan(facts, v, is_mut, is_local, amp_tok);
                                if (lid != BCK_INVALID_U32) {
                                    facts.pt_loan_issued[pt] |= (1u << lid);
                                    facts.var_init_loans[prop_tgt] |= (1u << lid);
                                    facts.var_is_ref_mask |= (1UL << prop_tgt);
                                }
                            }
                        }
                    }
                }
                // Skip trailing `.field` accesses on borrowed place
                for (uint fstep = 0u; fstep < 8u; fstep++) {
                    if (p + 1u < e && tokens[p].kind == TOK_DOT && tokens[p + 1u].kind == TOK_IDENT) {
                        p += 2u;
                    } else {
                        break;
                    }
                }
            }
            expect_value = false;
            next_is_deref = false;
            continue;
        }

        // Macro call `ident!(...)` or `ident![...]`
        if (k == TOK_IDENT && p + 1u < e && tokens[p + 1u].kind == TOK_BANG) {
            uint mac_hash = tok.data;
            bool is_borr_mac = bck_is_borrow_macro_hash(mac_hash);
            p += 2u;
            if (p < e && (tokens[p].kind == TOK_LPAREN || tokens[p].kind == TOK_LBRACKET)) {
                if (tokens[p].kind == TOK_LPAREN) {
                    paren_depth++;
                    if (call_sp < BCK_MAX_CALL_DEPTH) {
                        call_stack[call_sp].arg_imm_mask = 0UL;
                        call_stack[call_sp].arg_mut_mask = 0UL;
                        call_stack[call_sp].arg_use_mask = 0UL;
                        call_stack[call_sp].arg_move_mask = 0UL;
                        call_stack[call_sp].paren_depth = paren_depth;
                        call_stack[call_sp].is_borrow_macro = is_borr_mac ? 1u : 0u;
                        call_stack[call_sp].propagate_ref_target = BCK_NO_VAR;
                        call_stack[call_sp].pad0 = 0u;
                        call_sp++;
                    }
                }
                p++;
            }
            expect_value = true;
            next_is_deref = false;
            continue;
        }

        // Path expression `Type::Variant` / `Type::method(...)` / `func::<T>(...)`
        if ((k == TOK_IDENT || bck_is_self_ty(tok)) && p + 1u < e && tokens[p + 1u].kind == TOK_COLON_COLON) {
            uint last_name = tok.data;
            p++;
            for (uint seg = 0u; seg < 6u; seg++) {
                if (p < e && tokens[p].kind == TOK_COLON_COLON) {
                    p++;
                    if (p < e && tokens[p].kind == TOK_LT) {
                        p = bck_skip_angles(tokens, p, e);
                    } else if (p < e && tokens[p].kind == TOK_IDENT) {
                        last_name = tokens[p].data;
                        p++;
                    }
                } else {
                    break;
                }
            }
            if (p < e && tokens[p].kind == TOK_LBRACE) {
                brace_depth_rel++;
                struct_brace_mask |= (1UL << (brace_depth_rel & 63u));
                at_struct_field_pos = true;
                expect_value = true;
                p++;
            } else if (p < e && tokens[p].kind == TOK_LPAREN) {
                paren_depth++;
                if (call_sp < BCK_MAX_CALL_DEPTH) {
                    uint prop_tgt = BCK_NO_VAR;
                    if (target_var < BCK_MAX_VARS && paren_depth == 1u) {
                        bool tgt_is_ref = (facts.var_is_ref_mask & (1UL << target_var)) != 0UL;
                        if (tgt_is_ref || bck_hashmap_lookup(fn_ret_hashes, fn_ret_kinds, fn_ret_mask, last_name) == BCK_FNRET_REF) {
                            prop_tgt = target_var;
                        }
                    }
                    call_stack[call_sp].arg_imm_mask = 0UL;
                    call_stack[call_sp].arg_mut_mask = 0UL;
                    call_stack[call_sp].arg_use_mask = 0UL;
                    call_stack[call_sp].arg_move_mask = 0UL;
                    call_stack[call_sp].paren_depth = paren_depth;
                    call_stack[call_sp].is_borrow_macro = 0u;
                    call_stack[call_sp].propagate_ref_target = prop_tgt;
                    call_stack[call_sp].pad0 = 0u;
                    call_sp++;
                }
                expect_value = true;
                p++;
            } else {
                expect_value = false;
            }
            next_is_deref = false;
            continue;
        }

        // Struct literal `Point { x: 1, y: 2 }`
        if ((k == TOK_IDENT || bck_is_self_ty(tok)) && p + 1u < e && tokens[p + 1u].kind == TOK_LBRACE) {
            p += 2u;
            brace_depth_rel++;
            struct_brace_mask |= (1UL << (brace_depth_rel & 63u));
            at_struct_field_pos = true;
            expect_value = true;
            next_is_deref = false;
            continue;
        }

        // Direct function call `foo(args...)`
        if (k == TOK_IDENT && p + 1u < e && tokens[p + 1u].kind == TOK_LPAREN) {
            uint fn_hash = tok.data;
            p += 2u;
            paren_depth++;
            if (call_sp < BCK_MAX_CALL_DEPTH) {
                uint prop_tgt = BCK_NO_VAR;
                if (target_var < BCK_MAX_VARS && paren_depth == 1u) {
                    bool tgt_is_ref = (facts.var_is_ref_mask & (1UL << target_var)) != 0UL;
                    if (tgt_is_ref || bck_hashmap_lookup(fn_ret_hashes, fn_ret_kinds, fn_ret_mask, fn_hash) == BCK_FNRET_REF) {
                        prop_tgt = target_var;
                    }
                }
                call_stack[call_sp].arg_imm_mask = 0UL;
                call_stack[call_sp].arg_mut_mask = 0UL;
                call_stack[call_sp].arg_use_mask = 0UL;
                call_stack[call_sp].arg_move_mask = 0UL;
                call_stack[call_sp].paren_depth = paren_depth;
                call_stack[call_sp].is_borrow_macro = (fn_hash == BCK_HASH_ERIS_WRITE_I64 || fn_hash == BCK_HASH_ERIS_FMT_PUSH || fn_hash == BCK_HASH_ERIS_VEC_STRIDE || fn_hash == BCK_HASH_ERIS_VEC_LOAD || fn_hash == BCK_HASH_ERIS_VEC_STORE) ? 1u : 0u;
                call_stack[call_sp].propagate_ref_target = prop_tgt;
                call_stack[call_sp].pad0 = 0u;
                call_sp++;
            }
            expect_value = true;
            next_is_deref = false;
            continue;
        }

        // Identifier or `self`: variable access, field access, indexing, or method call
        if (k == TOK_IDENT || bck_is_self_val(tok)) {
            uint h = bck_is_self_val(tok) ? BCK_HASH_SELF : tok.data;
            uint v = bck_lookup_var(ctx, facts.num_vars, h);
            p++;
            bool followed_by_dot = (p < e && tokens[p].kind == TOK_DOT);
            bool followed_by_idx = (p < e && tokens[p].kind == TOK_LBRACKET);

            if (v < BCK_MAX_VARS) {
                ulong vbit = 1UL << v;
                facts.pt_use[pt] |= vbit;

                // Check if this is a direct method call `v.method(...)`
                bool is_direct_method = followed_by_dot && (p + 2u < e)
                    && tokens[p + 1u].kind == TOK_IDENT
                    && (tokens[p + 2u].kind == TOK_LPAREN || tokens[p + 2u].kind == TOK_COLON_COLON);

                if (is_direct_method) {
                    uint mhash = tokens[p + 1u].data;
                    uint recv = bck_hashmap_lookup(method_hashes, method_kinds, method_mask, mhash);
                    if (recv == BCK_RECV_NONE && bck_is_mutating_std_method(mhash)) {
                        recv = BCK_RECV_MUT_REF;
                    }
                    if (recv == BCK_RECV_MUT_REF) {
                        bool v_is_ref = (facts.var_is_ref_mask & vbit) != 0UL;
                        if (v_is_ref) {
                            if ((facts.var_is_mut_ref_mask & vbit) == 0UL) {
                                facts.pt_ret_info[pt] |= BCK_RET_IMMEDIATE_CONFLICT;
                            }
                        } else {
                            facts.pt_borrow_mut[pt] |= vbit;
                            facts.pt_mutated[pt] |= vbit;
                        }
                    } else if (recv == BCK_RECV_VALUE) {
                        if ((facts.var_is_move_mask & vbit) != 0UL) {
                            if ((expr_moved_mask & vbit) != 0UL) {
                                facts.pt_ret_info[pt] |= BCK_RET_IMMEDIATE_UAM;
                            }
                            facts.pt_moved[pt] |= vbit;
                            expr_moved_mask |= vbit;
                        }
                    } else {
                        facts.pt_borrow_imm[pt] |= vbit;
                    }
                    // Advance past `.method` (and optional `::<...>`) to `(`
                    p += 2u;
                    if (p + 1u < e && tokens[p].kind == TOK_COLON_COLON && tokens[p + 1u].kind == TOK_LT) {
                        p = bck_skip_angles(tokens, p + 1u, e);
                    }
                    if (p < e && tokens[p].kind == TOK_LPAREN) {
                        paren_depth++;
                        if (call_sp < BCK_MAX_CALL_DEPTH) {
                            call_stack[call_sp].arg_imm_mask = 0UL;
                            call_stack[call_sp].arg_mut_mask = 0UL;
                            call_stack[call_sp].arg_use_mask = 0UL;
                            call_stack[call_sp].arg_move_mask = 0UL;
                            call_stack[call_sp].paren_depth = paren_depth;
                            call_stack[call_sp].is_borrow_macro = 0u;
                            call_stack[call_sp].propagate_ref_target = BCK_NO_VAR;
                            call_stack[call_sp].pad0 = 0u;
                            call_sp++;
                        }
                        p++;
                        expect_value = true;
                        next_is_deref = false;
                        continue;
                    }
                } else if (p < e && tokens[p].kind == TOK_EQ) {
                    facts.pt_mutated[pt] |= vbit;
                } else if (followed_by_dot || followed_by_idx || next_is_deref ||
                           (p < e && (tokens[p].kind == TOK_EQ_EQ || tokens[p].kind == TOK_BANG_EQ ||
                                      tokens[p].kind == TOK_LT || tokens[p].kind == TOK_LE ||
                                      tokens[p].kind == TOK_GT || tokens[p].kind == TOK_GE)) ||
                           (p >= 2u && (tokens[p - 2u].kind == TOK_EQ_EQ || tokens[p - 2u].kind == TOK_BANG_EQ ||
                                        tokens[p - 2u].kind == TOK_LT || tokens[p - 2u].kind == TOK_LE ||
                                        tokens[p - 2u].kind == TOK_GT || tokens[p - 2u].kind == TOK_GE))) {
                    // Field read `p.x`, array index `a[i]`, deref `*r`, or `==`/`!=` (`PartialEq` borrows): does NOT move `v`!
                    if (call_sp > 0u) {
                        uint ci = call_sp - 1u;
                        if ((call_stack[ci].arg_mut_mask & vbit) != 0UL) {
                            facts.pt_ret_info[pt] |= BCK_RET_IMMEDIATE_CONFLICT;
                        }
                        call_stack[ci].arg_use_mask |= vbit;
                    }
                } else {
                    // Bare variable read or by-value move!
                    bool in_borr_macro = (call_sp > 0u && call_stack[call_sp - 1u].is_borrow_macro != 0u);
                    if ((facts.var_is_move_mask & vbit) != 0UL && !in_borr_macro) {
                        if ((expr_moved_mask & vbit) != 0UL) {
                            facts.pt_ret_info[pt] |= BCK_RET_IMMEDIATE_UAM;
                        }
                        facts.pt_moved[pt] |= vbit;
                        expr_moved_mask |= vbit;
                        if (call_sp > 0u) {
                            uint ci = call_sp - 1u;
                            if (((call_stack[ci].arg_imm_mask | call_stack[ci].arg_mut_mask) & vbit) != 0UL) {
                                facts.pt_ret_info[pt] |= BCK_RET_IMMEDIATE_CONFLICT;
                            }
                            call_stack[ci].arg_move_mask |= vbit;
                        }
                    } else if (call_sp > 0u) {
                        uint ci = call_sp - 1u;
                        if ((call_stack[ci].arg_mut_mask & vbit) != 0UL) {
                            facts.pt_ret_info[pt] |= BCK_RET_IMMEDIATE_CONFLICT;
                        }
                        call_stack[ci].arg_use_mask |= vbit;
                        // Passing a ref variable `r` to a ref-returning function propagates `r`'s origin!
                        if ((facts.var_is_ref_mask & vbit) != 0UL) {
                            uint prop_tgt = call_stack[ci].propagate_ref_target;
                            if (prop_tgt < BCK_MAX_VARS) {
                                bck_add_subset(facts, v, prop_tgt);
                            }
                        }
                    }
                }
            }

            // Skip chained `.field` / `.0` accesses so field names aren't confused with locals!
            bool opened_call = false;
            for (uint fstep = 0u; fstep < 8u; fstep++) {
                if (p < e && tokens[p].kind == TOK_DOT) {
                    if (p + 2u < e && tokens[p + 1u].kind == TOK_IDENT && tokens[p + 2u].kind == TOK_LPAREN) {
                        // Chained method call `a.b.foo(...)`
                        p += 3u;
                        paren_depth++;
                        if (call_sp < BCK_MAX_CALL_DEPTH) {
                            call_stack[call_sp].arg_imm_mask = 0UL;
                            call_stack[call_sp].arg_mut_mask = 0UL;
                            call_stack[call_sp].arg_use_mask = 0UL;
                            call_stack[call_sp].arg_move_mask = 0UL;
                            call_stack[call_sp].paren_depth = paren_depth;
                            call_stack[call_sp].is_borrow_macro = 0u;
                            call_stack[call_sp].propagate_ref_target = BCK_NO_VAR;
                            call_stack[call_sp].pad0 = 0u;
                            call_sp++;
                        }
                        opened_call = true;
                        break;
                    } else if (p + 1u < e && (tokens[p + 1u].kind == TOK_IDENT || tokens[p + 1u].kind == TOK_INT)) {
                        p += 2u;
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

        // Any trailing `.field` (e.g. after `a[i].x` or `foo().x`)
        if (k == TOK_DOT) {
            if (p + 1u < e && (tokens[p + 1u].kind == TOK_IDENT || tokens[p + 1u].kind == TOK_INT)) {
                if (p + 2u < e && tokens[p + 1u].kind == TOK_IDENT && tokens[p + 2u].kind == TOK_LPAREN) {
                    p += 3u;
                    paren_depth++;
                    if (call_sp < BCK_MAX_CALL_DEPTH) {
                        call_stack[call_sp].arg_imm_mask = 0UL;
                        call_stack[call_sp].arg_mut_mask = 0UL;
                        call_stack[call_sp].arg_use_mask = 0UL;
                        call_stack[call_sp].arg_move_mask = 0UL;
                        call_stack[call_sp].paren_depth = paren_depth;
                        call_stack[call_sp].is_borrow_macro = 0u;
                        call_stack[call_sp].propagate_ref_target = BCK_NO_VAR;
                        call_stack[call_sp].pad0 = 0u;
                        call_sp++;
                    }
                    expect_value = true;
                } else {
                    p += 2u;
                    expect_value = false;
                }
            } else {
                p++;
                expect_value = false;
            }
            next_is_deref = false;
            continue;
        }

        // Literals
        if (k == TOK_INT || k == TOK_STRING || k == TOK_CHAR || (k >= TOK_FLOAT && k <= TOK_INT_I32)
            || k == TOK_KW_TRUE || k == TOK_KW_FALSE) {
            expect_value = false;
            next_is_deref = false;
            p++;
            continue;
        }

        // Operators / other punctuation
        expect_value = true;
        next_is_deref = false;
        p++;
        if (p <= guard) p = guard + 1u;
    }
}

// Helper: find innermost loop frame on control stack (strictly forward scan!)
inline uint bck_find_innermost_loop(thread const BckExtractCtx& ctx) {
    uint found = BCK_INVALID_U32;
    for (uint i = 0u; i < ctx.ctrl_sp; i++) {
        if (ctx.ctrl[i].kind == BCK_CTRL_LOOP) {
            found = i;
        }
    }
    return found;
}

