// --- Non-inlined Parsing & Extraction Helpers (strictly forward, zero recursion) ---

__attribute__((noinline))
static uint bck_skip_angles(device const Token* tokens, uint pos, uint limit) {
    if (pos >= limit || tokens[pos].kind != TOK_LT) return pos;
    uint depth = 0u;
    uint p = pos;
    for (uint step = 0u; step < (limit - pos); step++) {
        if (p >= limit) break;
        uint k = tokens[p].kind;
        p++;
        if (k == TOK_LT) {
            depth++;
        } else if (k == TOK_GT) {
            if (depth > 0u) depth = depth - 1u;
            if (depth == 0u) return p;
        } else if (k == TOK_SHR) {
            if (depth >= 2u) {
                depth = depth - 2u;
            } else {
                depth = 0u;
            }
            if (depth == 0u) return p;
        } else if (k == TOK_SEMI || k == TOK_LBRACE || k == TOK_RBRACE) {
            return p;
        }
    }
    return p;
}

__attribute__((noinline))
static uint bck_skip_balanced(
    device const Token* tokens,
    uint                pos,
    uint                limit,
    uint                open_kind,
    uint                close_kind
) {
    if (pos >= limit || tokens[pos].kind != open_kind) return pos;
    uint depth = 0u;
    uint p = pos;
    for (uint step = 0u; step < (limit - pos); step++) {
        if (p >= limit) break;
        uint k = tokens[p].kind;
        p++;
        if (k == open_kind) {
            depth++;
        } else if (k == close_kind) {
            if (depth > 0u) depth = depth - 1u;
            if (depth == 0u) return p;
        }
    }
    return p;
}

__attribute__((noinline))
static uint bck_parse_type_flags(
    device const Token* tokens,
    thread uint&        pos,
    uint                limit,
    device const uint*  noncopy_hashes,
    uint                noncopy_mask
) {
    uint flags = 0u;
    if (pos >= limit) return flags;

    uint k = tokens[pos].kind;
    if (k == TOK_AMP || k == TOK_AMP_AMP) {
        flags |= BCK_TY_IS_REF;
        pos++;
        // Skip optional lifetime `'a`
        if (pos < limit && tokens[pos].kind == TOK_APOSTROPHE) {
            pos++;
            if (pos < limit && tokens[pos].kind == TOK_IDENT) pos++;
        }
        if (pos < limit && tokens[pos].kind == TOK_KW_MUT) {
            flags |= BCK_TY_IS_MUT_REF;
            pos++;
        }
        // Skip inner referenced type
        if (pos < limit) {
            uint ik = tokens[pos].kind;
            if (ik == TOK_LBRACKET) {
                pos = bck_skip_balanced(tokens, pos, limit, TOK_LBRACKET, TOK_RBRACKET);
            } else if (ik == TOK_LPAREN) {
                pos = bck_skip_balanced(tokens, pos, limit, TOK_LPAREN, TOK_RPAREN);
            } else if (ik == TOK_IDENT || bck_is_self_ty(tokens[pos])) {
                pos++;
                if (pos < limit && tokens[pos].kind == TOK_LT) {
                    pos = bck_skip_angles(tokens, pos, limit);
                }
            }
        }
        return flags;
    }

    if (k == TOK_LBRACKET) {
        uint end_br = bck_skip_balanced(tokens, pos, limit, TOK_LBRACKET, TOK_RBRACKET);
        uint inner = pos + 1u;
        if (inner < end_br) {
            uint ik = tokens[inner].kind;
            if (ik == TOK_IDENT || bck_is_self_ty(tokens[inner])) {
                if (bck_is_self_ty(tokens[inner])
                    || bck_is_noncopy_type_hash(tokens[inner].data, noncopy_hashes, noncopy_mask)) {
                    flags |= BCK_TY_IS_MOVE;
                }
            }
        }
        pos = end_br;
        return flags;
    }

    if (k == TOK_LPAREN) {
        uint end_p = bck_skip_balanced(tokens, pos, limit, TOK_LPAREN, TOK_RPAREN);
        uint scan = pos + 1u;
        bool saw_amp = false;
        for (uint step = 0u; step < (end_p - pos); step++) {
            if (scan >= end_p) break;
            uint tk = tokens[scan].kind;
            if (tk == TOK_AMP || tk == TOK_AMP_AMP) {
                saw_amp = true;
            } else if (tk == TOK_COMMA) {
                saw_amp = false;
            } else if (!saw_amp && (tk == TOK_IDENT || bck_is_self_ty(tokens[scan]))) {
                if (bck_is_self_ty(tokens[scan])
                    || bck_is_noncopy_type_hash(tokens[scan].data, noncopy_hashes, noncopy_mask)) {
                    flags |= BCK_TY_IS_MOVE;
                }
            }
            scan++;
        }
        pos = end_p;
        return flags;
    }

    if (k == TOK_IDENT || bck_is_self_ty(tokens[pos])) {
        if (bck_is_self_ty(tokens[pos])
            || bck_is_noncopy_type_hash(tokens[pos].data, noncopy_hashes, noncopy_mask)) {
            flags |= BCK_TY_IS_MOVE;
        }
        pos++;
        // Handle path segments `mod::Type<...>`
        for (uint seg = 0u; seg < 4u; seg++) {
            if (pos + 1u < limit && tokens[pos].kind == TOK_COLON_COLON) {
                pos++;
                if (pos < limit && tokens[pos].kind == TOK_IDENT) {
                    if (bck_is_noncopy_type_hash(tokens[pos].data, noncopy_hashes, noncopy_mask)) {
                        flags |= BCK_TY_IS_MOVE;
                    }
                    pos++;
                }
            } else {
                break;
            }
        }
        if (pos < limit && tokens[pos].kind == TOK_LT) {
            pos = bck_skip_angles(tokens, pos, limit);
        }
        return flags;
    }

    if (k == TOK_BANG) {
        pos++;
    }
    return flags;
}

__attribute__((noinline))
static uint bck_find_cond_end(
    device const Token* tokens,
    uint                pos,
    uint                limit,
    device const uint*  noncopy_hashes,
    uint                noncopy_mask
) {
    uint p = pos;
    uint paren = 0u;
    uint brack = 0u;
    uint brace = 0u;
    for (uint step = 0u; step < (limit - pos); step++) {
        if (p >= limit) break;
        uint k = tokens[p].kind;
        if (k == TOK_LPAREN) {
            paren++;
        } else if (k == TOK_RPAREN) {
            if (paren > 0u) paren = paren - 1u;
        } else if (k == TOK_LBRACKET) {
            brack++;
        } else if (k == TOK_RBRACKET) {
            if (brack > 0u) brack = brack - 1u;
        } else if (k == TOK_LBRACE) {
            if (paren == 0u && brack == 0u && brace == 0u) {
                bool is_struct_lit = false;
                if (p > pos) {
                    Token prev = tokens[p - 1u];
                    if ((prev.kind == TOK_IDENT && bck_hashset_contains(noncopy_hashes, noncopy_mask, prev.data))
                        || bck_is_self_ty(prev)) {
                        if (p + 2u < limit && tokens[p + 1u].kind == TOK_IDENT && tokens[p + 2u].kind == TOK_COLON) {
                            is_struct_lit = true;
                        } else if (p + 1u < limit && tokens[p + 1u].kind == TOK_RBRACE) {
                            is_struct_lit = true;
                        }
                    }
                }
                if (!is_struct_lit) {
                    return p;
                }
            }
            brace++;
        } else if (k == TOK_RBRACE) {
            if (brace > 0u) {
                brace = brace - 1u;
            } else {
                return p;
            }
        }
        p++;
    }
    return p;
}

__attribute__((noinline))
static uint bck_find_stmt_end(device const Token* tokens, uint pos, uint limit) {
    uint p = pos;
    uint paren = 0u;
    uint brack = 0u;
    uint brace = 0u;
    for (uint step = 0u; step < (limit - pos); step++) {
        if (p >= limit) break;
        uint k = tokens[p].kind;
        if (k == TOK_LPAREN) {
            paren++;
        } else if (k == TOK_RPAREN) {
            if (paren > 0u) paren = paren - 1u;
        } else if (k == TOK_LBRACKET) {
            brack++;
        } else if (k == TOK_RBRACKET) {
            if (brack > 0u) brack = brack - 1u;
        } else if (k == TOK_LBRACE) {
            brace++;
        } else if (k == TOK_RBRACE) {
            if (brace == 0u && paren == 0u && brack == 0u) {
                return p;
            }
            if (brace > 0u) brace = brace - 1u;
        } else if (k == TOK_SEMI && paren == 0u && brack == 0u && brace == 0u) {
            return p;
        }
        p++;
    }
    return p;
}

__attribute__((noinline))
static bool bck_is_tail_after_if(
    device const Token* tokens,
    uint                if_tok,
    uint                limit,
    device const uint*  noncopy_hashes,
    uint                noncopy_mask
) {
    uint p = if_tok;
    for (uint chain = 0u; chain < 16u; chain++) {
        if (p >= limit || tokens[p].kind != TOK_KW_IF) return false;
        p++;
        p = bck_find_cond_end(tokens, p, limit, noncopy_hashes, noncopy_mask);
        if (p >= limit || tokens[p].kind != TOK_LBRACE) return false;
        p = bck_skip_balanced(tokens, p, limit, TOK_LBRACE, TOK_RBRACE);
        if (p < limit && tokens[p].kind == TOK_KW_ELSE) {
            p++;
            if (p < limit && tokens[p].kind == TOK_KW_IF) {
                continue;
            }
            if (p < limit && tokens[p].kind == TOK_LBRACE) {
                p = bck_skip_balanced(tokens, p, limit, TOK_LBRACE, TOK_RBRACE);
            }
            break;
        }
        break;
    }
    return (p < limit && tokens[p].kind == TOK_RBRACE);
}

__attribute__((noinline))
static bool bck_range_has_ident(device const Token* tokens, uint start, uint end) {
    for (uint p = start; p < end; p++) {
        uint k = tokens[p].kind;
        if (k == TOK_IDENT || k == TOK_KW_SELF_VAL) return true;
    }
    return false;
}

// Scan a flat expression `[expr_start, expr_end)` and record uses, moves, borrows, loans,
// origin subsets, and intra-statement conflicts at program point `pt`.

// ============================================================================
// Stage B0: Parallel Item Discovery, Non-Copy Type Registration & Fn Spans
// ============================================================================

kernel void bck_brace_depth_deltas(
    device const Token* tokens     BCK_BUF(0),
    device uint*        deltas     BCK_BUF(1),
    constant uint&      num_tokens BCK_BUF(2),
    uint gid BCK_GID
) {
    if (gid >= num_tokens) return;
    uint k = tokens[gid].kind;
    deltas[gid] = (k == TOK_LBRACE) ? 1u : ((k == TOK_RBRACE) ? 0xFFFFFFFFu : 0u);
}

// Marks top-level `struct`/`enum` (separated into non-Copy vs explicit `#[derive(Copy)]`)
// and top-level / `impl` `fn` definitions (brace_depth == 0 or 1).
kernel void bck_mark_items(
    device const Token* tokens        BCK_BUF(0),
    device const uint*  brace_depth   BCK_BUF(1),
    device uint*        noncopy_flags BCK_BUF(2),
    device uint*        copy_flags    BCK_BUF(3),
    device uint*        fn_flags      BCK_BUF(4),
    constant uint&      num_tokens    BCK_BUF(5),
    uint gid BCK_GID
) {
    if (gid >= num_tokens) return;
    uint k = tokens[gid].kind;
    uint d = brace_depth[gid];

    uint is_nc = 0u;
    uint is_cp = 0u;
    if ((k == TOK_KW_STRUCT || k == TOK_KW_ENUM) && d == 0u) {
        // Check up to 24 preceding tokens (strictly forward loop!) for `#[derive(...Copy...)]`
        bool has_copy_derive = false;
        uint win_start = (gid > 24u) ? (gid - 24u) : 0u;
        bool in_attr = false;
        bool in_derive = false;
        for (uint p = win_start; p < gid; p++) {
            uint pk = tokens[p].kind;
            if (pk == TOK_HASH && p + 1u < gid && tokens[p + 1u].kind == TOK_LBRACKET) {
                in_attr = true;
                in_derive = false;
            } else if (pk == TOK_RBRACKET) {
                in_attr = false;
                in_derive = false;
            } else if (pk == TOK_RBRACE || pk == TOK_SEMI) {
                // Previous item ended before this attribute window
                has_copy_derive = false;
                in_attr = false;
                in_derive = false;
            } else if (in_attr && pk == TOK_IDENT && tokens[p].data == BCK_HASH_DERIVE) {
                in_derive = true;
            } else if (in_derive && pk == TOK_IDENT && tokens[p].data == BCK_HASH_COPY) {
                has_copy_derive = true;
            }
        }
        if (has_copy_derive) {
            is_cp = 1u;
        } else {
            is_nc = 1u;
        }
    }

    noncopy_flags[gid] = is_nc;
    copy_flags[gid]    = is_cp;
    fn_flags[gid]      = (k == TOK_KW_FN && (d == 0u || d == 1u)) ? 1u : 0u;
}

kernel void bck_scatter_u32(
    device const uint* flags    BCK_BUF(0),
    device const uint* indices  BCK_BUF(1),
    device uint*       out_toks BCK_BUF(2),
    constant uint&     n        BCK_BUF(3),
    uint gid BCK_GID
) {
    if (gid >= n) return;
    if (flags[gid] != 0u) {
        out_toks[indices[gid]] = gid;
    }
}

kernel void bck_register_noncopy_types(
    device const Token* tokens         BCK_BUF(0),
    device const uint*  type_toks      BCK_BUF(1),
    device atomic_uint* type_hashes    BCK_BUF(2),
    constant uint&      num_types      BCK_BUF(3),
    constant uint&      table_mask     BCK_BUF(4),
    constant uint&      num_tokens     BCK_BUF(5),
    device const uint*  exclude_hashes BCK_BUF(6),
    constant uint&      exclude_mask   BCK_BUF(7),
    uint gid BCK_GID
) {
    if (gid >= num_types) return;
    uint kw_tok = type_toks[gid];
    if (kw_tok + 1u < num_tokens && tokens[kw_tok + 1u].kind == TOK_IDENT) {
        uint h = tokens[kw_tok + 1u].data;
        if (exclude_mask != 0u && bck_hashset_contains(exclude_hashes, exclude_mask, h)) {
            return;
        }
        bck_hashset_insert(type_hashes, table_mask, h);
    }
}

kernel void bck_extract_fn_spans(
    device const Token* tokens         BCK_BUF(0),
    device const uint*  brace_depth    BCK_BUF(1),
    device const uint*  fn_start_toks  BCK_BUF(2),
    device BckFnSpan*   fn_spans       BCK_BUF(3),
    device atomic_uint* method_hashes  BCK_BUF(4),
    device atomic_uint* method_kinds   BCK_BUF(5),
    device atomic_uint* fn_ret_hashes  BCK_BUF(6),
    device atomic_uint* fn_ret_kinds   BCK_BUF(7),
    device const uint*  noncopy_hashes BCK_BUF(8),
    constant BckParams& params         BCK_BUF(9),
    uint gid BCK_GID
) {
    if (gid >= params.num_fns) return;
    uint num_tokens = params.num_tokens;
    uint start = fn_start_toks[gid];
    uint base_depth = brace_depth[start];

    BckFnSpan sp;
    sp.start_tok = start;
    sp.end_tok   = start;
    sp.body_tok  = BCK_INVALID_U32;
    sp.name_tok  = start;
    sp.name_hash = 0u;
    sp.flags     = (base_depth == 1u) ? BCK_FN_IS_METHOD : 0u;
    sp.pad0      = 0u;
    sp.pad1      = 0u;

    if (base_depth == 1u) {
        uint max_step = (start < 8192u) ? start : 8192u;
        uint impl_tok = BCK_INVALID_U32;
        for (uint step = 1u; step <= max_step; step++) {
            uint idx = start - step;
            if (brace_depth[idx] == 0u) {
                if (tokens[idx].kind == TOK_KW_IMPL) {
                    impl_tok = idx;
                    break;
                }
                if (tokens[idx].kind == TOK_RBRACE) {
                    break;
                }
            }
        }
        if (impl_tok != BCK_INVALID_U32) {
            uint ip = impl_tok + 1u;
            if (ip < start && tokens[ip].kind == TOK_LT) {
                ip = bck_skip_angles(tokens, ip, start);
            }
            uint target_tok = ip;
            for (uint scan = ip; scan < start && tokens[scan].kind != TOK_LBRACE; scan++) {
                if (tokens[scan].kind == TOK_KW_FOR) {
                    target_tok = scan + 1u;
                    break;
                }
            }
            if (target_tok < start && tokens[target_tok].kind == TOK_IDENT) {
                uint th = tokens[target_tok].data;
                if (bck_is_primitive_copy_hash(th) ||
                    (!bck_is_builtin_noncopy_hash(th) && !bck_hashset_contains(noncopy_hashes, params.noncopy_mask, th))) {
                    sp.flags |= BCK_FN_SELF_COPY;
                }
            }
        }
    }

    uint p = start + 1u;
    if (p < num_tokens && tokens[p].kind == TOK_IDENT) {
        sp.name_tok = p;
        sp.name_hash = tokens[p].data;
        p++;
    } else {
        sp.flags |= BCK_FN_SKIPPED;
        fn_spans[gid] = sp;
        return;
    }

    // Skip optional generic parameter list `<...>`
    if (p < num_tokens && tokens[p].kind == TOK_LT) {
        p = bck_skip_angles(tokens, p, num_tokens);
    }

    // Inspect parameter list `(...)` to detect `impl` method receiver kind
    if (p < num_tokens && tokens[p].kind == TOK_LPAREN) {
        uint rp = bck_skip_balanced(tokens, p, num_tokens, TOK_LPAREN, TOK_RPAREN);
        if (base_depth == 1u && p + 1u < rp) {
            uint q = p + 1u;
            uint recv_kind = BCK_RECV_NONE;
            if (tokens[q].kind == TOK_AMP) {
                q++;
                if (q < rp && tokens[q].kind == TOK_APOSTROPHE) {
                    q++;
                    if (q < rp && tokens[q].kind == TOK_IDENT) q++;
                }
                if (q < rp && tokens[q].kind == TOK_KW_MUT) {
                    q++;
                    if (q < rp && bck_is_self_val(tokens[q])) {
                        recv_kind = BCK_RECV_MUT_REF;
                    }
                } else if (q < rp && bck_is_self_val(tokens[q])) {
                    recv_kind = BCK_RECV_REF;
                }
            } else if (tokens[q].kind == TOK_KW_MUT) {
                if (q + 1u < rp && bck_is_self_val(tokens[q + 1u])) {
                    recv_kind = BCK_RECV_VALUE;
                }
            } else if (bck_is_self_val(tokens[q])) {
                recv_kind = BCK_RECV_VALUE;
            }
            if (recv_kind != BCK_RECV_NONE) {
                bck_hashmap_insert(method_hashes, method_kinds, params.method_mask, sp.name_hash, recv_kind);
            }
        }
        p = rp;
    }

    // Detect return type (`-> &...` or `-> NonCopy`) and locate body `{` (or `;` for trait declaration)
    bool found_body = false;
    for (uint step = 0u; step < 512u; step++) {
        if (p >= num_tokens) break;
        uint k = tokens[p].kind;
        if (k == TOK_ARROW && p + 1u < num_tokens) {
            uint rpos = p + 1u;
            uint rflags = bck_parse_type_flags(tokens, rpos, num_tokens, noncopy_hashes, params.noncopy_mask);
            if ((rflags & BCK_TY_IS_REF) != 0u) {
                sp.flags |= BCK_FN_RETURNS_REF;
                bck_hashmap_insert(fn_ret_hashes, fn_ret_kinds, params.ref_fn_mask, sp.name_hash, BCK_FNRET_REF);
            } else if ((rflags & BCK_TY_IS_MOVE) != 0u) {
                bck_hashmap_insert(fn_ret_hashes, fn_ret_kinds, params.ref_fn_mask, sp.name_hash, BCK_FNRET_MOVE);
            }
            p = (rpos > p) ? rpos : (p + 1u);
            continue;
        } else if (k == TOK_LBRACE) {
            sp.body_tok = p;
            found_body = true;
            break;
        } else if (k == TOK_SEMI) {
            sp.flags |= BCK_FN_SKIPPED;
            fn_spans[gid] = sp;
            return;
        }
        p++;
    }

    if (!found_body) {
        sp.flags |= BCK_FN_SKIPPED;
        fn_spans[gid] = sp;
        return;
    }

    // Locate matching closing `}` of function body using exclusive `brace_depth`
    uint end_tok = num_tokens - 1u;
    for (uint q = sp.body_tok + 1u; q < num_tokens; q++) {
        if (tokens[q].kind == TOK_RBRACE && brace_depth[q] == base_depth + 1u) {
            end_tok = q;
            break;
        }
    }
    sp.end_tok = end_tok;
    fn_spans[gid] = sp;
}

