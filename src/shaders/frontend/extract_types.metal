kernel void fe_brace_depth_deltas(
    device const Token* tokens     [[buffer(0)]],
    device uint*        deltas     [[buffer(1)]],
    constant uint&      num_tokens [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_tokens) return;
    uint k = tokens[gid].kind;
    deltas[gid] = (k == TOK_LBRACE) ? 1u : ((k == TOK_RBRACE) ? 0xFFFFFFFFu : 0u);
}

// Marks top-level `struct`, `enum`, `const`, `impl`, `trait` (depth == 0) and `fn` (depth == 0 or 1).
kernel void fe_mark_items(
    device const Token* tokens       [[buffer(0)]],
    device const uint*  brace_depth  [[buffer(1)]],
    device uint*        struct_flags [[buffer(2)]],
    device uint*        enum_flags   [[buffer(3)]],
    device uint*        const_flags  [[buffer(4)]],
    device uint*        impl_flags   [[buffer(5)]],
    device uint*        fn_flags     [[buffer(6)]],
    device uint*        trait_flags  [[buffer(7)]],
    constant uint&      num_tokens   [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_tokens) return;
    uint k = tokens[gid].kind;
    uint d = brace_depth[gid];
    struct_flags[gid] = (k == TOK_KW_STRUCT && d == 0u) ? 1u : 0u;
    enum_flags[gid]   = (k == TOK_KW_ENUM   && d == 0u) ? 1u : 0u;
    bool is_static = (k == TOK_IDENT && tokens[gid].data == FE_HASH_STATIC &&
                      (gid == 0u || tokens[gid - 1u].kind != TOK_APOSTROPHE));
    const_flags[gid]  = ((k == TOK_KW_CONST || k == TOK_KW_TYPE || is_static) && d == 0u) ? 1u : 0u;
    impl_flags[gid]   = (k == TOK_KW_IMPL   && d == 0u) ? 1u : 0u;
    fn_flags[gid]     = (k == TOK_KW_FN     && (d == 0u || d == 1u)) ? 1u : 0u;
    trait_flags[gid]  = (k == TOK_KW_TRAIT  && d == 0u) ? 1u : 0u;
}

kernel void fe_scatter_u32(
    device const uint* flags    [[buffer(0)]],
    device const uint* indices  [[buffer(1)]],
    device uint*       out_toks [[buffer(2)]],
    constant uint&     n        [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    if (flags[gid] != 0u) {
        out_toks[indices[gid]] = gid;
    }
}

// Pass A1: Register all struct names & bounds into `struct_sym`.
kernel void fe_register_structs(
    device const Token* tokens            [[buffer(0)]],
    device const uint*  brace_depth       [[buffer(1)]],
    device const uint*  struct_start_toks [[buffer(2)]],
    device StructDef*   structs           [[buffer(3)]],
    device atomic_uint* struct_sym_hashes [[buffer(4)]],
    device uint*        struct_sym_ids    [[buffer(5)]],
    constant FeParams&  params            [[buffer(6)]],
    uint sid [[thread_position_in_grid]]
) {
    if (sid >= params.num_structs) return;

    uint start = struct_start_toks[sid];
    uint limit = params.num_tokens;
    uint name_tok = (start + 1u < limit) ? (start + 1u) : start;
    uint name_hash = (tokens[name_tok].kind == TOK_IDENT) ? tokens[name_tok].data : 0u;

    uint p = name_tok + 1u;
    uint end_tok = limit;
    while (p < limit) {
        uint k = tokens[p].kind;
        if (k == TOK_SEMI && brace_depth[p] == 0u) {
            end_tok = p + 1u;
            break;
        }
        if (k == TOK_RBRACE && brace_depth[p] == 1u) {
            end_tok = p + 1u;
            break;
        }
        p++;
    }

    StructDef s;
    s.name_tok = name_tok;
    s.name_hash = name_hash;
    s.start_tok = start;
    s.end_tok = end_tok;
    s.field_start = sid * FE_MAX_STRUCT_FIELDS;
    s.field_count = 0u;
    s.byte_size = 8u;
    s.error_code = (name_hash == 0u) ? ERR_SYNTAX : ERR_NONE;
    structs[sid] = s;

    fe_sym_insert(struct_sym_hashes, struct_sym_ids, params.struct_sym_mask, name_hash, sid);
}

// Pass A1: Register all enum names & bounds into `enum_sym`.
kernel void fe_register_enums(
    device const Token* tokens          [[buffer(0)]],
    device const uint*  brace_depth     [[buffer(1)]],
    device const uint*  enum_start_toks [[buffer(2)]],
    device EnumDef*     enums           [[buffer(3)]],
    device atomic_uint* enum_sym_hashes [[buffer(4)]],
    device uint*        enum_sym_ids    [[buffer(5)]],
    constant FeParams&  params          [[buffer(6)]],
    uint eid [[thread_position_in_grid]]
) {
    if (eid >= params.num_enums) return;

    uint start = enum_start_toks[eid];
    uint limit = params.num_tokens;
    uint name_tok = (start + 1u < limit) ? (start + 1u) : start;
    uint name_hash = (tokens[name_tok].kind == TOK_IDENT) ? tokens[name_tok].data : 0u;

    uint p = name_tok + 1u;
    uint end_tok = limit;
    while (p < limit) {
        if (tokens[p].kind == TOK_RBRACE && brace_depth[p] == 1u) {
            end_tok = p + 1u;
            break;
        }
        p++;
    }

    EnumDef e;
    e.name_tok = name_tok;
    e.name_hash = name_hash;
    e.start_tok = start;
    e.end_tok = end_tok;
    e.variant_start = eid * FE_MAX_ENUM_VARIANTS;
    e.variant_count = 0u;
    e.byte_size = 8u;
    e.error_code = (name_hash == 0u) ? ERR_SYNTAX : ERR_NONE;
    enums[eid] = e;

    fe_sym_insert(enum_sym_hashes, enum_sym_ids, params.enum_sym_mask, name_hash, eid);
}

// Pass A1: Register all top-level `trait Name { ... }` definitions into `trait_sym`.
kernel void fe_register_traits(
    device const Token* tokens           [[buffer(0)]],
    device const uint*  brace_depth      [[buffer(1)]],
    device const uint*  trait_start_toks [[buffer(2)]],
    device TraitDef*    traits           [[buffer(3)]],
    device atomic_uint* trait_sym_hashes [[buffer(4)]],
    device uint*        trait_sym_ids    [[buffer(5)]],
    constant FeParams&  params           [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= params.num_traits) return;

    uint start = trait_start_toks[tid];
    uint limit = params.num_tokens;
    uint name_tok = (start + 1u < limit) ? (start + 1u) : start;
    uint name_hash = (tokens[name_tok].kind == TOK_IDENT) ? tokens[name_tok].data : 0u;

    uint p = name_tok + 1u;
    uint body_tok = limit;
    while (p < limit) {
        if (tokens[p].kind == TOK_LBRACE && brace_depth[p] == 0u) {
            body_tok = p;
            break;
        }
        p++;
    }

    uint end_tok = limit;
    if (body_tok < limit) {
        for (uint q = body_tok + 1u; q < limit; q++) {
            if (tokens[q].kind == TOK_RBRACE && brace_depth[q] == 1u) {
                end_tok = q + 1u;
                break;
            }
        }
    }

    TraitDef td;
    td.name_tok = name_tok;
    td.name_hash = name_hash;
    td.start_tok = start;
    td.end_tok = end_tok;
    td.body_tok = body_tok;
    td.error_code = (name_hash == 0u || body_tok >= limit) ? ERR_SYNTAX : ERR_NONE;
    td.pad0 = 0u;
    td.pad1 = 0u;
    traits[tid] = td;

    fe_sym_insert(trait_sym_hashes, trait_sym_ids, params.trait_sym_mask, name_hash, tid);
}

// Iterative constant-expression evaluator for `const NAME: T = <expr>;`.
inline long fe_eval_const_expr(
    device const Token* tokens,
    device const uint*  tok_hi32,
    uint                start,
    uint                end,
    thread uint&        out_ty_kind,
    thread uint&        err_code
) {
    long vals[16];
    uint ops[16];
    uint precs[16];
    uint vtop = 0u;
    uint otop = 0u;
    bool expect_val = true;
    uint p = start;

    while (p < end && err_code == ERR_NONE) {
        Token tok = tokens[p];
        uint k = tok.kind;
        if (k == TOK_SEMI) break;

        if (expect_val) {
            if (fe_is_int_tok(k)) {
                ulong v = ulong(tok.data) | (ulong(tok_hi32[p]) << 32);
                if (vtop >= 16u) { err_code = ERR_STACK_OVERFLOW; break; }
                vals[vtop++] = as_type<long>(v);
                if (out_ty_kind == FE_TY_UNKNOWN && k != TOK_INT) {
                    out_ty_kind = fe_int_tok_ty(k).kind;
                }
                p++;
                expect_val = false;
            } else if (k == TOK_FLOAT) {
                ulong v = ulong(tok.data) | (ulong(tok_hi32[p]) << 32);
                if (vtop >= 16u) { err_code = ERR_STACK_OVERFLOW; break; }
                vals[vtop++] = as_type<long>(v);
                if (out_ty_kind == FE_TY_UNKNOWN) out_ty_kind = FE_TY_F64;
                p++;
                expect_val = false;
            } else if (k == TOK_CHAR) {
                if (vtop >= 16u) { err_code = ERR_STACK_OVERFLOW; break; }
                vals[vtop++] = long(tok.data);
                p++;
                expect_val = false;
            } else if (k == TOK_KW_TRUE || k == TOK_KW_FALSE) {
                if (vtop >= 16u) { err_code = ERR_STACK_OVERFLOW; break; }
                vals[vtop++] = (k == TOK_KW_TRUE) ? 1L : 0L;
                if (out_ty_kind == FE_TY_UNKNOWN) out_ty_kind = FE_TY_BOOL;
                p++;
                expect_val = false;
            } else if (k == TOK_LPAREN) {
                if (otop >= 16u) { err_code = ERR_STACK_OVERFLOW; break; }
                ops[otop] = TOK_LPAREN;
                precs[otop] = 0u;
                otop++;
                p++;
            } else if (k == TOK_MINUS || k == TOK_BANG || k == TOK_TILDE) {
                if (otop >= 16u) { err_code = ERR_STACK_OVERFLOW; break; }
                ops[otop] = (k == TOK_MINUS) ? 1001u : 1002u;
                precs[otop] = 13u;
                otop++;
                p++;
            } else if (k == TOK_PLUS) {
                p++;
            } else {
                err_code = ERR_SYNTAX;
                break;
            }
        } else {
            if (k == TOK_RPAREN) {
                for (uint g = 0u; g < 16u && otop > 0u; g++) {
                    uint ti = otop - 1u;
                    if (ops[ti] == TOK_LPAREN) {
                        otop--;
                        break;
                    }
                    uint op = ops[ti];
                    otop--;
                    if (op == 1001u) {
                        if (vtop < 1u) { err_code = ERR_SYNTAX; break; }
                        if (out_ty_kind == FE_TY_F64) {
                            vals[vtop - 1u] = as_type<long>(as_type<ulong>(vals[vtop - 1u]) ^ 0x8000000000000000UL);
                        } else {
                            vals[vtop - 1u] = -vals[vtop - 1u];
                        }
                    } else if (op == 1002u) {
                        if (vtop < 1u) { err_code = ERR_SYNTAX; break; }
                        vals[vtop - 1u] = (out_ty_kind == FE_TY_BOOL) ? ((vals[vtop - 1u] == 0L) ? 1L : 0L) : (~vals[vtop - 1u]);
                    } else {
                        if (vtop < 2u) { err_code = ERR_SYNTAX; break; }
                        long r = vals[--vtop];
                        long l = vals[vtop - 1u];
                        if (op == TOK_PLUS) vals[vtop - 1u] = l + r;
                        else if (op == TOK_MINUS) vals[vtop - 1u] = l - r;
                        else if (op == TOK_STAR) vals[vtop - 1u] = l * r;
                        else if (op == TOK_SLASH) vals[vtop - 1u] = (r != 0L) ? (l / r) : 0L;
                        else if (op == TOK_PERCENT) vals[vtop - 1u] = (r != 0L) ? (l % r) : 0L;
                        else if (op == TOK_SHL) vals[vtop - 1u] = as_type<long>(as_type<ulong>(l) << (uint(r) & 63u));
                        else if (op == TOK_SHR) vals[vtop - 1u] = l >> (uint(r) & 63u);
                        else if (op == TOK_AMP) vals[vtop - 1u] = l & r;
                        else if (op == TOK_CARET) vals[vtop - 1u] = l ^ r;
                        else if (op == TOK_PIPE) vals[vtop - 1u] = l | r;
                    }
                }
                p++;
            } else {
                uint prec = 0u;
                if (k == TOK_STAR || k == TOK_SLASH || k == TOK_PERCENT) prec = 11u;
                else if (k == TOK_PLUS || k == TOK_MINUS) prec = 10u;
                else if (k == TOK_SHL || k == TOK_SHR) prec = 9u;
                else if (k == TOK_AMP) prec = 8u;
                else if (k == TOK_CARET) prec = 7u;
                else if (k == TOK_PIPE) prec = 6u;
                else { err_code = ERR_SYNTAX; break; }

                for (uint g = 0u; g < 16u && otop > 0u; g++) {
                    uint ti = otop - 1u;
                    if (precs[ti] < prec) break;
                    uint op = ops[ti];
                    otop--;
                    if (op == 1001u) {
                        if (vtop < 1u) { err_code = ERR_SYNTAX; break; }
                        if (out_ty_kind == FE_TY_F64) {
                            vals[vtop - 1u] = as_type<long>(as_type<ulong>(vals[vtop - 1u]) ^ 0x8000000000000000UL);
                        } else {
                            vals[vtop - 1u] = -vals[vtop - 1u];
                        }
                    } else if (op == 1002u) {
                        if (vtop < 1u) { err_code = ERR_SYNTAX; break; }
                        vals[vtop - 1u] = (out_ty_kind == FE_TY_BOOL) ? ((vals[vtop - 1u] == 0L) ? 1L : 0L) : (~vals[vtop - 1u]);
                    } else {
                        if (vtop < 2u) { err_code = ERR_SYNTAX; break; }
                        long r = vals[--vtop];
                        long l = vals[vtop - 1u];
                        if (op == TOK_PLUS) vals[vtop - 1u] = l + r;
                        else if (op == TOK_MINUS) vals[vtop - 1u] = l - r;
                        else if (op == TOK_STAR) vals[vtop - 1u] = l * r;
                        else if (op == TOK_SLASH) vals[vtop - 1u] = (r != 0L) ? (l / r) : 0L;
                        else if (op == TOK_PERCENT) vals[vtop - 1u] = (r != 0L) ? (l % r) : 0L;
                        else if (op == TOK_SHL) vals[vtop - 1u] = as_type<long>(as_type<ulong>(l) << (uint(r) & 63u));
                        else if (op == TOK_SHR) vals[vtop - 1u] = l >> (uint(r) & 63u);
                        else if (op == TOK_AMP) vals[vtop - 1u] = l & r;
                        else if (op == TOK_CARET) vals[vtop - 1u] = l ^ r;
                        else if (op == TOK_PIPE) vals[vtop - 1u] = l | r;
                    }
                }
                if (otop >= 16u) { err_code = ERR_STACK_OVERFLOW; break; }
                ops[otop] = k;
                precs[otop] = prec;
                otop++;
                p++;
                expect_val = true;
            }
        }
    }

    for (uint g = 0u; g < 16u && otop > 0u && err_code == ERR_NONE; g++) {
        uint ti = otop - 1u;
        uint op = ops[ti];
        otop--;
        if (op == TOK_LPAREN) { err_code = ERR_SYNTAX; break; }
        if (op == 1001u) {
            if (vtop < 1u) { err_code = ERR_SYNTAX; break; }
            if (out_ty_kind == FE_TY_F64) {
                vals[vtop - 1u] = as_type<long>(as_type<ulong>(vals[vtop - 1u]) ^ 0x8000000000000000UL);
            } else {
                vals[vtop - 1u] = -vals[vtop - 1u];
            }
        } else if (op == 1002u) {
            if (vtop < 1u) { err_code = ERR_SYNTAX; break; }
            vals[vtop - 1u] = (out_ty_kind == FE_TY_BOOL) ? ((vals[vtop - 1u] == 0L) ? 1L : 0L) : (~vals[vtop - 1u]);
        } else {
            if (vtop < 2u) { err_code = ERR_SYNTAX; break; }
            long r = vals[--vtop];
            long l = vals[vtop - 1u];
            if (op == TOK_PLUS) vals[vtop - 1u] = l + r;
            else if (op == TOK_MINUS) vals[vtop - 1u] = l - r;
            else if (op == TOK_STAR) vals[vtop - 1u] = l * r;
            else if (op == TOK_SLASH) vals[vtop - 1u] = (r != 0L) ? (l / r) : 0L;
            else if (op == TOK_PERCENT) vals[vtop - 1u] = (r != 0L) ? (l % r) : 0L;
            else if (op == TOK_SHL) vals[vtop - 1u] = as_type<long>(as_type<ulong>(l) << (uint(r) & 63u));
            else if (op == TOK_SHR) vals[vtop - 1u] = l >> (uint(r) & 63u);
            else if (op == TOK_AMP) vals[vtop - 1u] = l & r;
            else if (op == TOK_CARET) vals[vtop - 1u] = l ^ r;
            else if (op == TOK_PIPE) vals[vtop - 1u] = l | r;
        }
    }

    if (out_ty_kind == FE_TY_UNKNOWN) out_ty_kind = FE_TY_I64;
    if (vtop != 1u && err_code == ERR_NONE) err_code = ERR_SYNTAX;
    return (vtop >= 1u) ? vals[0] : 0L;
}

// Pass A2: Extract all top-level `const` definitions in parallel and register in `const_sym`.
kernel void fe_extract_consts(
    device const Token* tokens           [[buffer(0)]],
    device const uint*  tok_hi32         [[buffer(1)]],
    device const uint*  const_start_toks [[buffer(2)]],
    device ConstDef*    consts           [[buffer(3)]],
    device atomic_uint* const_sym_hashes [[buffer(4)]],
    device uint*        const_sym_ids    [[buffer(5)]],
    constant FeParams&  params           [[buffer(6)]],
    uint cid [[thread_position_in_grid]]
) {
    if (cid >= params.num_consts) return;

    uint start = const_start_toks[cid];
    uint limit = params.num_tokens;
    uint name_tok = (start + 1u < limit) ? (start + 1u) : start;
    uint name_hash = (tokens[name_tok].kind == TOK_IDENT) ? tokens[name_tok].data : 0u;

    // Top-level `type Alias = TargetType;` stored in `consts[]` with `ty_kind == FE_TY_TYPE_ALIAS`!
    if (tokens[start].kind == TOK_KW_TYPE) {
        uint p = name_tok + 1u;
        uint err = (name_hash == 0u) ? ERR_SYNTAX : ERR_NONE;
        uint ty_start = p;
        if (p < limit && tokens[p].kind == TOK_EQ) {
            p++;
            ty_start = p;
        } else if (err == ERR_NONE) {
            err = ERR_SYNTAX;
        }
        uint ty_end = limit;
        uint bdepth = 0u;
        while (p < limit) {
            uint tk = tokens[p].kind;
            if (tk == TOK_LPAREN || tk == TOK_LBRACKET) bdepth++;
            else if (tk == TOK_RPAREN || tk == TOK_RBRACKET) { if (bdepth > 0u) bdepth--; }
            else if (tk == TOK_SEMI && bdepth == 0u) {
                ty_end = p;
                break;
            }
            p++;
        }
        ConstDef c;
        c.name_tok = name_tok;
        c.name_hash = name_hash;
        c.start_tok = ty_start;
        c.end_tok = ty_end;
        c.val_lo = 0u;
        c.val_hi = 0u;
        c.ty_kind = FE_TY_TYPE_ALIAS;
        c.error_code = err;
        consts[cid] = c;
        fe_sym_insert(const_sym_hashes, const_sym_ids, params.const_sym_mask, name_hash, cid);
        return;
    }

    uint p = name_tok + 1u;
    uint ty_kind = FE_TY_UNKNOWN;
    uint arr_elem_kind = FE_TY_UNKNOWN;
    uint arr_len = 0u;
    uint err = (name_hash == 0u) ? ERR_SYNTAX : ERR_NONE;

    if (p < limit && tokens[p].kind == TOK_COLON) {
        p++;
        if (p < limit && tokens[p].kind == TOK_LBRACKET) {
            // Top-level `const`/`static` fixed array: `const TABLE: [T; N] = [...];`
            p++; // consume `[`
            if (p < limit && tokens[p].kind == TOK_IDENT) {
                uint th = tokens[p].data;
                if (th == FE_HASH_I64 || th == FE_HASH_ISIZE) arr_elem_kind = FE_TY_I64;
                else if (th == FE_HASH_U64 || th == FE_HASH_USIZE) arr_elem_kind = FE_TY_U64;
                else if (th == FE_HASH_I32) arr_elem_kind = FE_TY_I32;
                else if (th == FE_HASH_U32 || th == FE_HASH_CHAR) arr_elem_kind = FE_TY_U32;
                else if (th == FE_HASH_U8) arr_elem_kind = FE_TY_U8;
                else if (th == FE_HASH_F64 || th == FE_HASH_F32) arr_elem_kind = FE_TY_F64;
                else if (th == FE_HASH_BOOL) arr_elem_kind = FE_TY_BOOL;
                else err = ERR_UNKNOWN_TYPE;
                p++;
            } else {
                err = ERR_SYNTAX;
            }
            if (err == ERR_NONE && p < limit && tokens[p].kind == TOK_SEMI) {
                p++;
                if (p < limit && fe_is_int_tok(tokens[p].kind)) {
                    arr_len = tokens[p].data;
                    p++;
                } else {
                    err = ERR_SYNTAX;
                }
            } else if (err == ERR_NONE) {
                err = ERR_SYNTAX;
            }
            if (err == ERR_NONE && p < limit && tokens[p].kind == TOK_RBRACKET) {
                p++;
                ty_kind = FE_TY_ARRAY;
            } else if (err == ERR_NONE) {
                err = ERR_SYNTAX;
            }
        } else if (p < limit && tokens[p].kind == TOK_AMP) {
            // Top-level `const`/`static` string slice `&str` or byte slice `&[u8]` / `&[u8; N]`
            p++;
            if (p < limit && tokens[p].kind == TOK_APOSTROPHE) {
                p++;
                if (p < limit && tokens[p].kind == TOK_IDENT) p++;
            }
            if (p < limit && tokens[p].kind == TOK_IDENT && tokens[p].data == FE_HASH_STR) {
                ty_kind = FE_TY_STR;
                p++;
            } else if (p < limit && tokens[p].kind == TOK_LBRACKET) {
                p++;
                if (p < limit && tokens[p].kind == TOK_IDENT && tokens[p].data == FE_HASH_U8) {
                    p++;
                    if (p < limit && tokens[p].kind == TOK_SEMI) {
                        p++;
                        if (p < limit && fe_is_int_tok(tokens[p].kind)) p++;
                    }
                    if (p < limit && tokens[p].kind == TOK_RBRACKET) {
                        p++;
                        ty_kind = FE_TY_SLICE;
                    } else if (err == ERR_NONE) {
                        err = ERR_SYNTAX;
                    }
                } else if (err == ERR_NONE) {
                    err = ERR_UNKNOWN_TYPE;
                }
            } else if (err == ERR_NONE) {
                err = ERR_UNKNOWN_TYPE;
            }
        } else if (p < limit && tokens[p].kind == TOK_IDENT) {
            uint th = tokens[p].data;
            if (th == FE_HASH_I64 || th == FE_HASH_ISIZE) ty_kind = FE_TY_I64;
            else if (th == FE_HASH_U64 || th == FE_HASH_USIZE) ty_kind = FE_TY_U64;
            else if (th == FE_HASH_I32) ty_kind = FE_TY_I32;
            else if (th == FE_HASH_U32 || th == FE_HASH_CHAR) ty_kind = FE_TY_U32;
            else if (th == FE_HASH_U8) ty_kind = FE_TY_U8;
            else if (th == FE_HASH_F64 || th == FE_HASH_F32) ty_kind = FE_TY_F64;
            else if (th == FE_HASH_BOOL) ty_kind = FE_TY_BOOL;
            else err = ERR_UNKNOWN_TYPE;
            p++;
        }
        uint bdepth = 0u;
        while (p < limit) {
            uint tk = tokens[p].kind;
            if (tk == TOK_LBRACKET || tk == TOK_LPAREN) bdepth++;
            else if (tk == TOK_RBRACKET || tk == TOK_RPAREN) { if (bdepth > 0u) bdepth--; }
            else if ((tk == TOK_EQ || tk == TOK_SEMI) && bdepth == 0u) break;
            p++;
        }
    }

    uint expr_start = p;
    if (p < limit && tokens[p].kind == TOK_EQ) {
        p++;
        expr_start = p;
    } else if (err == ERR_NONE) {
        err = ERR_SYNTAX;
    }

    uint end_tok = limit;
    uint bdepth = 0u;
    while (p < limit) {
        uint tk = tokens[p].kind;
        if (tk == TOK_LBRACKET || tk == TOK_LPAREN) bdepth++;
        else if (tk == TOK_RBRACKET || tk == TOK_RPAREN) { if (bdepth > 0u) bdepth--; }
        else if (tk == TOK_SEMI && bdepth == 0u) {
            end_tok = p + 1u;
            break;
        }
        p++;
    }

    if (ty_kind == FE_TY_ARRAY) {
        ConstDef c;
        c.name_tok = name_tok;
        c.name_hash = name_hash;
        c.start_tok = start;
        c.end_tok = end_tok;
        c.val_lo = arr_elem_kind;
        c.val_hi = arr_len;
        c.ty_kind = FE_TY_ARRAY;
        c.error_code = err;
        consts[cid] = c;
        fe_sym_insert(const_sym_hashes, const_sym_ids, params.const_sym_mask, name_hash, cid);
        return;
    }
    if (ty_kind == FE_TY_STR || ty_kind == FE_TY_SLICE) {
        uint str_tok = (expr_start < limit && tokens[expr_start].kind == TOK_STRING) ? expr_start : 0u;
        if (err == ERR_NONE && (expr_start >= limit || tokens[expr_start].kind != TOK_STRING)) {
            err = ERR_SYNTAX;
        }
        ConstDef c;
        c.name_tok = name_tok;
        c.name_hash = name_hash;
        c.start_tok = start;
        c.end_tok = end_tok;
        c.val_lo = str_tok;
        c.val_hi = 0u;
        c.ty_kind = ty_kind;
        c.error_code = err;
        consts[cid] = c;
        fe_sym_insert(const_sym_hashes, const_sym_ids, params.const_sym_mask, name_hash, cid);
        return;
    }

    long val = 0L;
    if (err == ERR_NONE) {
        val = fe_eval_const_expr(tokens, tok_hi32, expr_start, end_tok, ty_kind, err);
    }
    ulong uval = as_type<ulong>(val);

    ConstDef c;
    c.name_tok = name_tok;
    c.name_hash = name_hash;
    c.start_tok = start;
    c.end_tok = end_tok;
    c.val_lo = uint(uval & 0xFFFFFFFFUL);
    c.val_hi = uint(uval >> 32);
    c.ty_kind = ty_kind;
    c.error_code = err;
    consts[cid] = c;

    fe_sym_insert(const_sym_hashes, const_sym_ids, params.const_sym_mask, name_hash, cid);
}

// Pass A2: Extract struct fields in parallel (all struct/enum/const tables already populated).
