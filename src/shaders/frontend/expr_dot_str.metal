// Built-in scalar, Option, and `&str`/`String` dot-method handlers.

__attribute__((noinline))
static bool fe_try_dot_scalar_str_method(
    thread FeState&   st,
    thread FeExprCtx& ex,
    FeVal             obj,
    TypeDesc          deref_obj,
    uint              member_hash,
    uint              member_tok,
    thread bool&      handled
) {
    handled = false;
    // Built-in methods for fixed-size arrays `[T; N]` and `&[T; N]`
    if (deref_obj.kind == FE_TY_ARRAY && (member_hash == FE_HASH_LEN || member_hash == FE_HASH_IS_EMPTY)) {
        st.pos += 2u; // consume `method (`
        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
            { handled = true; return false; }
        }
        st.pos++; // consume `)`
        uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top - 1u);
        uchar dst = (uint(obj.reg) >= floor_r) ? obj.reg : fe_alloc_temp(st);
        if (member_hash == FE_HASH_LEN) {
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, int(deref_obj.len)));
            ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
        } else {
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, (deref_obj.len == 0u) ? 1 : 0));
            ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
        }
        st.temp_top = max(floor_r, uint(dst) + 1u);
        ex.expect_operand = false;
        { handled = true; return true; }
    }

    // Built-in methods for `&str` and slices `&[T]` / `&mut [T]`
    if ((deref_obj.kind == FE_TY_STR || deref_obj.kind == FE_TY_SLICE) &&
        (member_hash == FE_HASH_LEN || member_hash == FE_HASH_AS_PTR ||
         member_hash == FE_HASH_IS_EMPTY ||
         (deref_obj.kind == FE_TY_STR && (member_hash == FE_HASH_AS_BYTES || member_hash == FE_HASH_AS_STR)))) {
        st.pos += 2u; // consume `method (`
        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
            { handled = true; return false; }
        }
        st.pos++; // consume `)`
        uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top - 1u);
        if (member_hash == FE_HASH_AS_BYTES) {
            ex.val_stack[ex.val_top - 1u] = fe_val_make(obj.reg, fe_ty_make_slice(fe_ty_u8(), false), 0xFF, obj.is_fresh, 0, 0);
        } else if (member_hash == FE_HASH_AS_STR) {
            ex.val_stack[ex.val_top - 1u] = fe_val_make(obj.reg, fe_ty_str(), 0xFF, obj.is_fresh, 0, 0);
        } else if (member_hash == FE_HASH_LEN) {
            uchar dst = (uint(obj.reg) >= floor_r) ? obj.reg : fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(dst), uint(obj.reg), 0u, 8));
            ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
            st.temp_top = max(floor_r, uint(dst) + 1u);
        } else if (member_hash == FE_HASH_AS_PTR) {
            uchar dst = (uint(obj.reg) >= floor_r) ? obj.reg : fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(dst), uint(obj.reg), 0u, 0));
            ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
            st.temp_top = max(floor_r, uint(dst) + 1u);
        } else {
            // is_empty()
            uchar dst = (uint(obj.reg) >= floor_r) ? obj.reg : fe_alloc_temp(st);
            uchar r_z = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(dst), uint(obj.reg), 0u, 8));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
            fe_emit(st, encode_insn(OP_EQ, uint(dst), uint(dst), uint(r_z), 0));
            ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
            st.temp_top = max(floor_r, uint(dst) + 1u);
        }
        ex.expect_operand = false;
        { handled = true; return true; }
    }

    // Built-in methods for `f64`: `.sqrt()`, `.abs()`, `.floor()`, `.ceil()`, `.round()`, `.trunc()`, `.to_bits()`
    if (deref_obj.kind == FE_TY_F64 &&
        (member_hash == FE_HASH_SQRT || member_hash == FE_HASH_ABS ||
         member_hash == FE_HASH_FLOOR || member_hash == FE_HASH_CEIL ||
         member_hash == FE_HASH_ROUND || member_hash == FE_HASH_TRUNC ||
         member_hash == FE_HASH_TO_BITS)) {
        st.pos += 2u; // consume `method (`
        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
            { handled = true; return false; }
        }
        st.pos++; // consume `)`
        uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top - 1u);
        uchar dst = (uint(obj.reg) >= floor_r) ? obj.reg : fe_alloc_temp(st);
        uchar src_r = obj.reg;
        if (obj.ty.kind == FE_TY_REF) {
            fe_emit(st, encode_insn(OP_LOAD64, uint(dst), uint(obj.reg), 0u, 0));
            src_r = dst;
        }
        if (member_hash == FE_HASH_TO_BITS) {
            if (dst != src_r) {
                fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(src_r), 0u, 0));
            }
            ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, fe_ty_make(FE_TY_U64, 0u, 0u, 0u), 0xFF, 0, 0, 0);
        } else {
            uint fop = OP_FSQRT;
            if (member_hash == FE_HASH_ABS)        fop = OP_FABS;
            else if (member_hash == FE_HASH_FLOOR) fop = OP_FFLOOR;
            else if (member_hash == FE_HASH_CEIL)  fop = OP_FCEIL;
            else if (member_hash == FE_HASH_ROUND) fop = OP_FROUND;
            else if (member_hash == FE_HASH_TRUNC) fop = OP_FTRUNC;
            fe_emit(st, encode_insn(fop, uint(dst), uint(src_r), 0u, 0));
            ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, fe_ty_f64(), 0xFF, 0, 0, 0);
        }
        st.temp_top = max(floor_r, uint(dst) + 1u);
        ex.expect_operand = false;
        { handled = true; return true; }
    }

    // Built-in ASCII character/byte methods on `u8` / `char` (and `&u8` / `&char`)
    if (fe_ty_is_int(deref_obj) &&
        (member_hash == FE_HASH_IS_ASCII || member_hash == FE_HASH_IS_ASCII_DIGIT ||
         member_hash == FE_HASH_IS_ASCII_ALPHABETIC || member_hash == FE_HASH_IS_ASCII_ALPHANUMERIC ||
         member_hash == FE_HASH_IS_ASCII_WHITESPACE || member_hash == FE_HASH_IS_ASCII_HEXDIGIT ||
         member_hash == FE_HASH_IS_ASCII_LOWERCASE || member_hash == FE_HASH_IS_ASCII_UPPERCASE ||
         member_hash == FE_HASH_TO_ASCII_LOWERCASE || member_hash == FE_HASH_TO_ASCII_UPPERCASE)) {
        st.pos += 2u; // consume `method (`
        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
            { handled = true; return false; }
        }
        st.pos++; // consume `)`
        uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top - 1u);
        st.temp_top = max(st.temp_top, max(floor_r, uint(obj.reg) + 1u));
        uchar src_r = obj.reg;
        if (obj.ty.kind == FE_TY_REF) {
            uchar ld = fe_alloc_temp(st);
            fe_emit(st, encode_insn((deref_obj.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64, uint(ld), uint(obj.reg), 0u, 0));
            src_r = ld;
        }
        uchar dst = (uint(obj.reg) >= floor_r && src_r != obj.reg) ? obj.reg : fe_alloc_temp(st);
        uchar t1  = fe_alloc_temp(st);
        uchar t2  = fe_alloc_temp(st);
        if (member_hash == FE_HASH_IS_ASCII) {
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(t2), 0u, 0u, 127));
            fe_emit(st, encode_insn(OP_ULE, uint(dst), uint(src_r), uint(t2), 0));
            ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
        } else if (member_hash == FE_HASH_IS_ASCII_DIGIT) {
            fe_emit(st, encode_insn(OP_ADD_IMM, uint(t1), uint(src_r), 0u, -48));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(t2), 0u, 0u, 9));
            fe_emit(st, encode_insn(OP_ULE, uint(dst), uint(t1), uint(t2), 0));
            ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
        } else if (member_hash == FE_HASH_IS_ASCII_LOWERCASE || member_hash == FE_HASH_IS_ASCII_UPPERCASE) {
            int base_c = (member_hash == FE_HASH_IS_ASCII_LOWERCASE) ? -97 : -65;
            fe_emit(st, encode_insn(OP_ADD_IMM, uint(t1), uint(src_r), 0u, base_c));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(t2), 0u, 0u, 25));
            fe_emit(st, encode_insn(OP_ULE, uint(dst), uint(t1), uint(t2), 0));
            ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
        } else if (member_hash == FE_HASH_IS_ASCII_ALPHABETIC) {
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(t2), 0u, 0u, 32));
            fe_emit(st, encode_insn(OP_BIT_OR, uint(t1), uint(src_r), uint(t2), 0));
            fe_emit(st, encode_insn(OP_ADD_IMM, uint(t1), uint(t1), 0u, -97));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(t2), 0u, 0u, 25));
            fe_emit(st, encode_insn(OP_ULE, uint(dst), uint(t1), uint(t2), 0));
            ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
        } else if (member_hash == FE_HASH_IS_ASCII_ALPHANUMERIC || member_hash == FE_HASH_IS_ASCII_HEXDIGIT) {
            uchar t3 = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_ADD_IMM, uint(t1), uint(src_r), 0u, -48));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(t2), 0u, 0u, 9));
            fe_emit(st, encode_insn(OP_ULE, uint(t3), uint(t1), uint(t2), 0));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(t2), 0u, 0u, 32));
            fe_emit(st, encode_insn(OP_BIT_OR, uint(t1), uint(src_r), uint(t2), 0));
            fe_emit(st, encode_insn(OP_ADD_IMM, uint(t1), uint(t1), 0u, -97));
            int lim = (member_hash == FE_HASH_IS_ASCII_ALPHANUMERIC) ? 25 : 5;
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(t2), 0u, 0u, lim));
            fe_emit(st, encode_insn(OP_ULE, uint(t1), uint(t1), uint(t2), 0));
            fe_emit(st, encode_insn(OP_BIT_OR, uint(dst), uint(t3), uint(t1), 0));
            ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
        } else if (member_hash == FE_HASH_IS_ASCII_WHITESPACE) {
            // Rust `is_ascii_whitespace`: ' '(32), '\t'(9), '\n'(10), '\x0C'(12), '\r'(13)
            uchar t3 = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(t2), 0u, 0u, 32));
            fe_emit(st, encode_insn(OP_EQ, uint(t3), uint(src_r), uint(t2), 0));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(t2), 0u, 0u, 9));
            fe_emit(st, encode_insn(OP_EQ, uint(t1), uint(src_r), uint(t2), 0));
            fe_emit(st, encode_insn(OP_BIT_OR, uint(t3), uint(t3), uint(t1), 0));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(t2), 0u, 0u, 10));
            fe_emit(st, encode_insn(OP_EQ, uint(t1), uint(src_r), uint(t2), 0));
            fe_emit(st, encode_insn(OP_BIT_OR, uint(t3), uint(t3), uint(t1), 0));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(t2), 0u, 0u, 12));
            fe_emit(st, encode_insn(OP_EQ, uint(t1), uint(src_r), uint(t2), 0));
            fe_emit(st, encode_insn(OP_BIT_OR, uint(t3), uint(t3), uint(t1), 0));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(t2), 0u, 0u, 13));
            fe_emit(st, encode_insn(OP_EQ, uint(t1), uint(src_r), uint(t2), 0));
            fe_emit(st, encode_insn(OP_BIT_OR, uint(dst), uint(t3), uint(t1), 0));
            ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
        } else {
            // to_ascii_lowercase / to_ascii_uppercase
            bool to_lo = (member_hash == FE_HASH_TO_ASCII_LOWERCASE);
            fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(src_r), 0u, 0));
            fe_emit(st, encode_insn(OP_ADD_IMM, uint(t1), uint(src_r), 0u, to_lo ? -65 : -97));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(t2), 0u, 0u, 25));
            fe_emit(st, encode_insn(OP_ULE, uint(t1), uint(t1), uint(t2), 0));
            uint j_skip = st.pc;
            fe_emit(st, encode_insn(OP_JZ, uint(t1), 0u, 0u, 0));
            fe_emit(st, encode_insn(OP_ADD_IMM, uint(dst), uint(src_r), 0u, to_lo ? 32 : -32));
            fe_patch_jmp(st, j_skip, st.pc);
            ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, deref_obj, 0xFF, 0, 0, 0);
        }
        st.temp_top = max(floor_r, uint(dst) + 1u);
        ex.expect_operand = false;
        { handled = true; return true; }
    }

    // Built-in `Option<&T>` / `Option<&mut T>` `.copied()` / `.cloned()` -> `Option<T>`
    if (deref_obj.kind == FE_TY_ENUM &&
        (member_hash == FE_HASH_COPIED || member_hash == FE_HASH_CLONED)) {
        st.pos += 2u; // consume `copied (`
        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
            { handled = true; return false; }
        }
        st.pos++; // consume `)`
        uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top - 1u);
        st.temp_top = max(st.temp_top, max(floor_r, uint(obj.reg) + 1u));
        FeVal res = fe_emit_option_copied(st, obj.reg, deref_obj.id, member_tok);
        if (st.error_code != ERR_NONE) { handled = true; return false; }
        ex.val_stack[ex.val_top - 1u] = res;
        st.temp_top = max(floor_r, uint(res.reg) + 1u);
        ex.expect_operand = false;
        { handled = true; return true; }
    }

    // Built-in `&str` / `String` zero-alloc trimming: `trim()`, `trim_start()`, `trim_end()`
    if ((deref_obj.kind == FE_TY_STR || fe_is_string_struct(st, obj.ty)) &&
        (member_hash == FE_HASH_TRIM || member_hash == FE_HASH_TRIM_START ||
         member_hash == FE_HASH_TRIM_END)) {
        st.pos += 2u; // consume `method (`
        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
            { handled = true; return false; }
        }
        st.pos++; // consume `)`
        uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top - 1u);
        st.temp_top = max(st.temp_top, max(floor_r, uint(obj.reg) + 1u));
        uint mode = (member_hash == FE_HASH_TRIM) ? 0u :
                    ((member_hash == FE_HASH_TRIM_START) ? 1u : 2u);
        uchar r_fat = fe_emit_str_trim(st, obj.reg, mode);
        ex.val_stack[ex.val_top - 1u] = fe_val_make(r_fat, fe_ty_str(), 0xFF, 1, 0, 0);
        st.temp_top = max(floor_r, uint(r_fat) + 1u);
        ex.expect_operand = false;
        { handled = true; return true; }
    }

    // Built-in `to_string()` on `&str`, `String`, `bool`, `f64`, and integers
    if (member_hash == FE_HASH_TO_STRING &&
        (deref_obj.kind == FE_TY_STR || fe_is_string_struct(st, obj.ty) ||
         deref_obj.kind == FE_TY_BOOL || deref_obj.kind == FE_TY_F64 || fe_ty_is_int(deref_obj))) {
        st.pos += 2u; // consume `to_string (`
        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
            { handled = true; return false; }
        }
        st.pos++; // consume `)`
        uint str_sid = fe_sym_lookup(st.struct_sym_hashes, st.struct_sym_ids, st.params.struct_sym_mask, FE_HASH_STRING);
        if (str_sid == 0xFFFFFFFFu) {
            fe_set_err(st, ERR_UNKNOWN_TYPE, member_tok);
            { handled = true; return false; }
        }
        uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top - 1u);
        st.temp_top = max(st.temp_top, max(floor_r, uint(obj.reg) + 1u));
        uchar r_out = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_out), 0u, 0u, 24));
        fe_emit_fmt_push(st, r_out, obj.reg, obj.ty, member_tok);
        ex.val_stack[ex.val_top - 1u] = fe_val_make(r_out, fe_ty_make(FE_TY_STRUCT, str_sid, 0u, 0u), 0xFF, 1, 0, 0);
        st.temp_top = max(floor_r, uint(r_out) + 1u);
        ex.expect_operand = false;
        { handled = true; return true; }
    }

    // Built-in `str::parse::<f64>()` (rewritten to `__eris_parse_f64()`)
    if ((deref_obj.kind == FE_TY_STR || fe_is_string_struct(st, obj.ty)) &&
        member_hash == FE_HASH_PARSE_F64) {
        st.pos += 2u; // consume `__eris_parse_f64 (`
        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
            { handled = true; return false; }
        }
        st.pos++; // consume `)`
        uint pfid = fe_sym_lookup(st.fn_sym_hashes, st.fn_sym_ids, st.params.fn_sym_mask, FE_HASH_ERIS_PARSE_F64_STR);
        if (pfid == 0xFFFFFFFFu) {
            fe_set_err(st, ERR_UNKNOWN_FN, member_tok);
            { handled = true; return false; }
        }
        uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top - 1u);
        st.temp_top = max(st.temp_top, max(floor_r, uint(obj.reg) + 1u));
        uchar r_p = 0, r_l = 0;
        bool is_u8 = false;
        TypeDesc et = fe_ty_unknown();
        fe_extract_seq_ptr_len(st, obj.reg, obj.ty, r_p, r_l, is_u8, et);
        uchar r_res = fe_alloc_temp(st);
        uchar r_fat = fe_alloc_temp(st);
        uchar r_a0 = fe_alloc_temp(st);
        uchar r_a1 = fe_alloc_temp(st);
        TypeDesc rty = st.fn_headers[pfid].ret_ty;
        uint rsz = fe_type_byte_size(rty, st.structs, st.enums);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_res), 0u, 0u, int(rsz)));
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_fat), 0u, 0u, 16));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_p), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_l), 0u, 8));
        fe_emit(st, encode_insn(OP_MOV, uint(r_a0), uint(r_fat), 0u, 0));
        fe_emit(st, encode_insn(OP_MOV, uint(r_a1), uint(r_res), 0u, 0));
        fe_emit(st, encode_insn(OP_CALL, uint(r_res), uint(r_a0), 2u, int(pfid)));
        ex.val_stack[ex.val_top - 1u] = fe_val_make(r_res, rty, 0xFF, 1, 0, 0);
        st.temp_top = max(floor_r, uint(r_res) + 1u);
        ex.expect_operand = false;
        { handled = true; return true; }
    }

    // Built-in `&str`/`String` `to_lowercase()` / `to_uppercase()` / `to_ascii_lowercase()` / `to_ascii_uppercase()` -> `String`
    if ((deref_obj.kind == FE_TY_STR || fe_is_string_struct(st, obj.ty)) &&
        (member_hash == FE_HASH_TO_LOWERCASE || member_hash == FE_HASH_TO_UPPERCASE ||
         member_hash == FE_HASH_TO_ASCII_LOWERCASE || member_hash == FE_HASH_TO_ASCII_UPPERCASE)) {
        st.pos += 2u; // consume `to_lowercase (`
        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
            { handled = true; return false; }
        }
        st.pos++; // consume `)`
        uint hfn = (member_hash == FE_HASH_TO_LOWERCASE || member_hash == FE_HASH_TO_ASCII_LOWERCASE)
            ? FE_HASH_ERIS_STR_TO_LOWER
            : FE_HASH_ERIS_STR_TO_UPPER;
        uint pfid = fe_sym_lookup(st.fn_sym_hashes, st.fn_sym_ids, st.params.fn_sym_mask, hfn);
        if (pfid == 0xFFFFFFFFu) {
            fe_set_err(st, ERR_UNKNOWN_FN, member_tok);
            { handled = true; return false; }
        }
        uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top - 1u);
        st.temp_top = max(st.temp_top, max(floor_r, uint(obj.reg) + 1u));
        uchar r_p = 0, r_l = 0;
        bool is_u8 = false;
        TypeDesc et = fe_ty_unknown();
        fe_extract_seq_ptr_len(st, obj.reg, obj.ty, r_p, r_l, is_u8, et);
        uchar r_res = fe_alloc_temp(st);
        uchar r_fat = fe_alloc_temp(st);
        uchar r_a0 = fe_alloc_temp(st);
        uchar r_a1 = fe_alloc_temp(st);
        TypeDesc rty = st.fn_headers[pfid].ret_ty;
        uint rsz = fe_type_byte_size(rty, st.structs, st.enums);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_res), 0u, 0u, int(rsz)));
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_fat), 0u, 0u, 16));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_p), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_l), 0u, 8));
        fe_emit(st, encode_insn(OP_MOV, uint(r_a0), uint(r_fat), 0u, 0));
        fe_emit(st, encode_insn(OP_MOV, uint(r_a1), uint(r_res), 0u, 0));
        fe_emit(st, encode_insn(OP_CALL, uint(r_res), uint(r_a0), 2u, int(pfid)));
        ex.val_stack[ex.val_top - 1u] = fe_val_make(r_res, rty, 0xFF, 1, 0, 0);
        st.temp_top = max(floor_r, uint(r_res) + 1u);
        ex.expect_operand = false;
        { handled = true; return true; }
    }

    // Built-in `str::parse::<i64|i32|isize|u64|u32|usize|u8>()` (rewritten to `__eris_parse_<T>()`)
    if ((deref_obj.kind == FE_TY_STR || fe_is_string_struct(st, obj.ty)) &&
        (member_hash == FE_HASH_PARSE_I64 || member_hash == FE_HASH_PARSE_I32 ||
         member_hash == FE_HASH_PARSE_ISIZE || member_hash == FE_HASH_PARSE_U64 ||
         member_hash == FE_HASH_PARSE_U32 || member_hash == FE_HASH_PARSE_USIZE ||
         member_hash == FE_HASH_PARSE_U8)) {
        st.pos += 2u; // consume `__eris_parse_<T> (`
        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
            { handled = true; return false; }
        }
        st.pos++; // consume `)`
        uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top - 1u);
        st.temp_top = max(st.temp_top, max(floor_r, uint(obj.reg) + 1u));
        uchar r_p = 0, r_l = 0;
        bool is_u8 = false;
        TypeDesc et = fe_ty_unknown();
        fe_extract_seq_ptr_len(st, obj.reg, obj.ty, r_p, r_l, is_u8, et);
        uchar r_res = fe_alloc_temp(st);
        uint ah = FE_HASH_RES_I64;
        bool psign = true;
        uint plo = 0xFFFFFFFFu, phi = 0x7FFFFFFFu, nlo = 0x00000000u, nhi = 0x80000000u;
        if (member_hash == FE_HASH_PARSE_ISIZE) {
            ah = FE_HASH_RES_ISIZE;
        } else if (member_hash == FE_HASH_PARSE_I32) {
            ah = FE_HASH_RES_I32; plo = 0x7FFFFFFFu; phi = 0u; nlo = 0x80000000u; nhi = 0u;
        } else if (member_hash == FE_HASH_PARSE_U64) {
            ah = FE_HASH_RES_U64; psign = false; plo = 0xFFFFFFFFu; phi = 0xFFFFFFFFu; nlo = 0u; nhi = 0u;
        } else if (member_hash == FE_HASH_PARSE_USIZE) {
            ah = FE_HASH_RES_USIZE; psign = false; plo = 0xFFFFFFFFu; phi = 0xFFFFFFFFu; nlo = 0u; nhi = 0u;
        } else if (member_hash == FE_HASH_PARSE_U32) {
            ah = FE_HASH_RES_U32; psign = false; plo = 0xFFFFFFFFu; phi = 0u; nlo = 0u; nhi = 0u;
        } else if (member_hash == FE_HASH_PARSE_U8) {
            ah = FE_HASH_RES_U8; psign = false; plo = 255u; phi = 0u; nlo = 0u; nhi = 0u;
        }
        FeVal rv = fe_emit_str_parse_int(st, r_res, r_p, r_l, ah, psign, plo, phi, nlo, nhi, member_tok);
        if (st.error_code != ERR_NONE) { handled = true; return false; }
        ex.val_stack[ex.val_top - 1u] = rv;
        st.temp_top = max(floor_r, uint(rv.reg) + 1u);
        ex.expect_operand = false;
        { handled = true; return true; }
    }

    // Built-in `is_ascii()` on `&str`, `String`, `&[u8]`, `[u8; N]`
    if ((deref_obj.kind == FE_TY_STR || fe_is_string_struct(st, obj.ty) ||
         ((deref_obj.kind == FE_TY_SLICE || deref_obj.kind == FE_TY_ARRAY) &&
          fe_ty_elem(deref_obj).kind == FE_TY_U8)) &&
        member_hash == FE_HASH_IS_ASCII) {
        st.pos += 2u; // consume `is_ascii (`
        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
            { handled = true; return false; }
        }
        st.pos++; // consume `)`
        uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top - 1u);
        st.temp_top = max(st.temp_top, max(floor_r, uint(obj.reg) + 1u));
        uchar r_p = 0, r_l = 0;
        bool is_u8 = false;
        TypeDesc et = fe_ty_unknown();
        fe_extract_seq_ptr_len(st, obj.reg, obj.ty, r_p, r_l, is_u8, et);
        uchar r_res = fe_emit_is_ascii(st, r_p, r_l);
        uchar dst = (uint(obj.reg) >= floor_r) ? obj.reg : fe_alloc_temp(st);
        if (dst != r_res) {
            fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(r_res), 0u, 0));
        }
        ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
        st.temp_top = max(floor_r, uint(dst) + 1u);
        ex.expect_operand = false;
        { handled = true; return true; }
    }


    return true;
}
