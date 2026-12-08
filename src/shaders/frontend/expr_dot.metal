// Postfix `.field`, `.0` tuple indexing, slice/Vec/int methods, and `impl` method resolution.

__attribute__((noinline))
static bool fe_parse_expr_dot(thread FeState& st, thread FeExprCtx& ex) {
    st.pos++; // consume `.`
    if (st.pos >= st.end_tok || ex.val_top < 1u) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return false;
    }
    FeVal obj = ex.val_stack[ex.val_top - 1u];

    // Tuple & tuple-struct indexing: `t.0`, `t.1`, ... (with auto-deref `&T`!)
    if (st.tokens[st.pos].kind == TOK_INT) {
        uint tidx_tok = st.pos;
        uint tidx = st.tokens[st.pos].data;
        uchar field_mut = (obj.ty.kind == FE_TY_REF) ? (fe_ty_is_mut_ref(obj.ty) ? 1 : 0) : obj.is_mut;
        TypeDesc tty = fe_ty_deref(obj.ty);
        TypeDesc ety = fe_ty_unknown();
        uint eoff = 0u;
        if (tty.kind == FE_TY_TUPLE) {
            if (tidx >= tty.len) {
                fe_set_err(st, ERR_UNKNOWN_FIELD, tidx_tok);
                return false;
            }
            ety = fe_tuple_elem_ty(tty, tidx);
            eoff = fe_tuple_elem_offset(tty, tidx, st.structs, st.enums);
        } else if (tty.kind == FE_TY_STRUCT) {
            StructDef sdef = st.structs[tty.id];
            if (tidx >= sdef.field_count) {
                fe_set_err(st, ERR_UNKNOWN_FIELD, tidx_tok);
                return false;
            }
            FieldDef fd = st.fields[sdef.field_start + tidx];
            ety = fd.ty;
            eoff = fd.byte_offset;
        } else {
            fe_set_err(st, ERR_TYPE_MISMATCH, tidx_tok);
            return false;
        }
        uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top - 1u);
        uchar dst = (uint(obj.reg) >= floor_r) ? obj.reg : fe_alloc_temp(st);
        if (fe_ty_is_aggregate(ety)) {
            fe_emit(st, encode_insn(OP_ADD_IMM, uint(dst), uint(obj.reg), 0u, int(eoff)));
        } else {
            fe_emit(st, encode_insn(OP_LOAD64, uint(dst), uint(obj.reg), 0u, int(eoff)));
        }
        ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, ety, 0xFF, 0, field_mut, 1);
        st.temp_top = max(floor_r, uint(dst) + 1u);
        st.pos++; // consume integer index
        ex.expect_operand = false;
        return true;
    }

    if (st.tokens[st.pos].kind != TOK_IDENT) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return false;
    }
    uint member_tok = st.pos;
    uint member_hash = st.tokens[st.pos].data;
    bool is_method_call = (st.pos + 1u < st.end_tok) && (st.tokens[st.pos + 1u].kind == TOK_LPAREN);

    if (is_method_call) {
        TypeDesc deref_obj = fe_ty_deref(obj.ty);

        bool dot_handled = false;
        bool dot_ok = fe_try_dot_scalar_str_method(st, ex, obj, deref_obj, member_hash, member_tok, dot_handled);
        if (dot_handled) return dot_ok;
        // Built-in `as_slice()` / `as_mut_slice()` on `Vec<T>`, `[T; N]`, `&[T]`, `&mut [T]`
        if ((member_hash == FE_HASH_AS_SLICE || member_hash == FE_HASH_AS_MUT_SLICE) &&
            (deref_obj.kind == FE_TY_ARRAY || deref_obj.kind == FE_TY_SLICE ||
             (deref_obj.kind == FE_TY_STRUCT && fe_vec_elem_ty(st, deref_obj).kind != FE_TY_UNKNOWN))) {
            bool want_mut = (member_hash == FE_HASH_AS_MUT_SLICE);
            bool can_mut = (deref_obj.kind == FE_TY_SLICE)
                ? fe_ty_is_mut_slice(deref_obj)
                : ((obj.ty.kind == FE_TY_REF) ? fe_ty_is_mut_ref(obj.ty) : (obj.is_mut != 0));
            if (want_mut && !can_mut) {
                fe_set_err(st, ERR_IMMUTABLE_ASSIGN, member_tok);
                return false;
            }
            st.pos += 2u; // consume `method (`
            if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
                fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                return false;
            }
            st.pos++; // consume `)`
            uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top - 1u);
            st.temp_top = max(st.temp_top, max(floor_r, uint(obj.reg) + 1u));
            if (deref_obj.kind == FE_TY_SLICE) {
                TypeDesc ety = fe_ty_elem(deref_obj);
                ex.val_stack[ex.val_top - 1u] = fe_val_make(obj.reg, fe_ty_make_slice(ety, want_mut), 0xFF, obj.is_fresh, 0, 0);
            } else if (deref_obj.kind == FE_TY_ARRAY) {
                TypeDesc ety = fe_ty_elem(deref_obj);
                uchar r_fat = fe_alloc_temp(st);
                uchar r_len = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ALLOCA, uint(r_fat), 0u, 0u, 16));
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, int(deref_obj.len)));
                fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(obj.reg), 0u, 0));
                fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_len), 0u, 8));
                ex.val_stack[ex.val_top - 1u] = fe_val_make(r_fat, fe_ty_make_slice(ety, want_mut), 0xFF, 1, 0, 0);
                st.temp_top = max(floor_r, uint(r_fat) + 1u);
            } else {
                TypeDesc ety = fe_vec_elem_ty(st, deref_obj);
                uchar r_fat = fe_alloc_temp(st);
                uchar r_ptr = fe_alloc_temp(st);
                uchar r_len = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(obj.reg), 0u, 0));
                fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(obj.reg), 0u, 8));
                fe_emit(st, encode_insn(OP_ALLOCA, uint(r_fat), 0u, 0u, 16));
                fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_ptr), 0u, 0));
                fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_len), 0u, 8));
                ex.val_stack[ex.val_top - 1u] = fe_val_make(r_fat, fe_ty_make_slice(ety, want_mut), 0xFF, 1, 0, 0);
                st.temp_top = max(floor_r, uint(r_fat) + 1u);
            }
            ex.expect_operand = false;
            return true;
        }

        // Built-in `split_at(mid)` / `split_at_mut(mid)` on `&str`, `String`, `&[T]`, `&mut [T]`, `[T; N]`, `Vec<T>`
        if ((member_hash == FE_HASH_SPLIT_AT || member_hash == FE_HASH_SPLIT_AT_MUT) &&
            (deref_obj.kind == FE_TY_STR || fe_is_string_struct(st, obj.ty) ||
             deref_obj.kind == FE_TY_SLICE || deref_obj.kind == FE_TY_ARRAY ||
             (deref_obj.kind == FE_TY_STRUCT && fe_vec_elem_ty(st, deref_obj).kind != FE_TY_UNKNOWN))) {
            bool want_mut = (member_hash == FE_HASH_SPLIT_AT_MUT);
            bool is_vec_split = (deref_obj.kind == FE_TY_STRUCT && !fe_is_string_struct(st, obj.ty));
            if (want_mut) {
                bool can_mut = (deref_obj.kind == FE_TY_SLICE)
                    ? fe_ty_is_mut_slice(deref_obj)
                    : ((deref_obj.kind == FE_TY_ARRAY || is_vec_split) &&
                       ((obj.ty.kind == FE_TY_REF) ? fe_ty_is_mut_ref(obj.ty) : (obj.is_mut != 0)));
                if (!can_mut) {
                    fe_set_err(st, ERR_IMMUTABLE_ASSIGN, member_tok);
                    return false;
                }
            }
            uint esz = 1u;
            if (is_vec_split) {
                TypeDesc vet = fe_vec_elem_ty(st, deref_obj);
                if (fe_ty_is_aggregate(vet)) {
                    fe_set_err(st, ERR_TYPE_MISMATCH, member_tok);
                    return false;
                }
                esz = fe_elem_stride(vet, st.structs, st.enums);
            } else if (deref_obj.kind != FE_TY_STR && !fe_is_string_struct(st, obj.ty)) {
                TypeDesc ety = fe_ty_elem(deref_obj);
                if (fe_ty_is_aggregate(ety)) {
                    fe_set_err(st, ERR_TYPE_MISMATCH, member_tok);
                    return false;
                }
                esz = fe_elem_stride(ety, st.structs, st.enums);
            }
            ex.val_top--;
            uchar call_dst = fe_alloc_temp(st);
            uchar arg_base = uchar(st.temp_top);
            if (uint(arg_base) >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, member_tok); return false; }
            st.temp_top = uint(arg_base) + 1u;
            if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;
            if (deref_obj.kind == FE_TY_ARRAY) {
                uchar r_len = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ALLOCA, uint(arg_base), 0u, 0u, 16));
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, int(deref_obj.len)));
                fe_emit(st, encode_insn(OP_STORE64, uint(arg_base), uint(obj.reg), 0u, 0));
                fe_emit(st, encode_insn(OP_STORE64, uint(arg_base), uint(r_len), 0u, 8));
            } else if (obj.reg != arg_base) {
                fe_emit(st, encode_insn(OP_MOV, uint(arg_base), uint(obj.reg), 0u, 0));
            }
            st.temp_top = uint(arg_base) + 1u;
            st.pos += 2u; // consume `split_at (`
            if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
            FeOpItem item;
            item.kind = FE_OPK_BUILTIN;
            item.prec = 0u;
            item.a = call_dst;
            item.b = arg_base;
            item.c = 1; // arg 0 (header) already placed
            item.d = uchar(uint(arg_base) + 1u);
            item.aux = FE_BI_SPLIT_AT;
            item.aux2 = (esz << 1) | (want_mut ? 1u : 0u);
            item.ty = deref_obj;
            ex.op_stack[ex.op_top++] = item;
            ex.nested_depth++;
            ex.expect_operand = true;
            return true;
        }

        // Built-in `&str` / `String` / `&[T]` / `[T; N]` / `Vec<T>` predicate & search/strip/repeat/replace methods:
        // `starts_with`, `ends_with`, `contains`, plus `&str`/`String` `find`, `rfind`, `strip_prefix`, `strip_suffix`, `repeat`, `replace`
        if (((deref_obj.kind == FE_TY_STR || fe_is_string_struct(st, obj.ty) ||
              deref_obj.kind == FE_TY_SLICE || deref_obj.kind == FE_TY_ARRAY ||
              (deref_obj.kind == FE_TY_STRUCT && fe_vec_elem_ty(st, deref_obj).kind != FE_TY_UNKNOWN)) &&
             (member_hash == FE_HASH_STARTS_WITH || member_hash == FE_HASH_ENDS_WITH ||
              member_hash == FE_HASH_CONTAINS)) ||
            ((deref_obj.kind == FE_TY_STR || fe_is_string_struct(st, obj.ty)) &&
             (member_hash == FE_HASH_FIND || member_hash == FE_HASH_RFIND ||
              member_hash == FE_HASH_STRIP_PREFIX || member_hash == FE_HASH_STRIP_SUFFIX ||
              member_hash == FE_HASH_REPEAT || member_hash == FE_HASH_REPLACE ||
              member_hash == FE_HASH_SPLIT_ONCE || member_hash == FE_HASH_RSPLIT_ONCE ||
              member_hash == FE_HASH_EQ_IGNORE_ASCII_CASE))) {
            bool is_u8 = (deref_obj.kind == FE_TY_STR || fe_is_string_struct(st, obj.ty) ||
                          ((deref_obj.kind == FE_TY_SLICE || deref_obj.kind == FE_TY_ARRAY) &&
                           fe_ty_elem(deref_obj).kind == FE_TY_U8) ||
                          (deref_obj.kind == FE_TY_STRUCT && fe_vec_elem_ty(st, deref_obj).kind == FE_TY_U8));
            uint bi = FE_BI_STARTS_WITH;
            if (member_hash == FE_HASH_ENDS_WITH)         bi = FE_BI_ENDS_WITH;
            else if (member_hash == FE_HASH_CONTAINS)     bi = FE_BI_CONTAINS;
            else if (member_hash == FE_HASH_FIND)         bi = FE_BI_STR_FIND;
            else if (member_hash == FE_HASH_RFIND)        bi = FE_BI_STR_RFIND;
            else if (member_hash == FE_HASH_STRIP_PREFIX) bi = FE_BI_STR_STRIP_PRE;
            else if (member_hash == FE_HASH_STRIP_SUFFIX) bi = FE_BI_STR_STRIP_SUF;
            else if (member_hash == FE_HASH_REPEAT)       bi = FE_BI_STR_REPEAT;
            else if (member_hash == FE_HASH_REPLACE)      bi = FE_BI_STR_REPLACE;
            else if (member_hash == FE_HASH_SPLIT_ONCE || member_hash == FE_HASH_RSPLIT_ONCE ||
                     member_hash == FE_HASH_EQ_IGNORE_ASCII_CASE) bi = FE_BI_STR_SPLIT_ONCE;
            ex.val_top--;
            uchar call_dst = fe_alloc_temp(st);
            uchar arg_base = uchar(st.temp_top);
            if (uint(arg_base) >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, member_tok); return false; }
            st.temp_top = uint(arg_base) + 1u;
            if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;
            if (deref_obj.kind == FE_TY_ARRAY) {
                uchar r_len = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ALLOCA, uint(arg_base), 0u, 0u, 16));
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, int(deref_obj.len)));
                fe_emit(st, encode_insn(OP_STORE64, uint(arg_base), uint(obj.reg), 0u, 0));
                fe_emit(st, encode_insn(OP_STORE64, uint(arg_base), uint(r_len), 0u, 8));
            } else if (obj.reg != arg_base) {
                fe_emit(st, encode_insn(OP_MOV, uint(arg_base), uint(obj.reg), 0u, 0));
            }
            st.temp_top = uint(arg_base) + 1u;
            st.pos += 2u; // consume `method (`
            if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
            FeOpItem item;
            item.kind = FE_OPK_BUILTIN;
            item.prec = 0u;
            item.a = call_dst;
            item.b = arg_base;
            item.c = 1; // arg 0 (receiver) already placed!
            item.d = uchar(uint(arg_base) + 1u);
            item.aux = bi;
            item.aux2 = (bi == FE_BI_STR_SPLIT_ONCE)
                ? ((member_hash == FE_HASH_EQ_IGNORE_ASCII_CASE) ? 2u : ((member_hash == FE_HASH_RSPLIT_ONCE) ? 1u : 0u))
                : (is_u8 ? 1u : 0u);
            item.ty = deref_obj;
            ex.op_stack[ex.op_top++] = item;
            ex.nested_depth++;
            ex.expect_operand = true;
            return true;
        }

        // Built-in `sort()`, `is_sorted()`, & `binary_search(&x) -> Result<usize, usize>`
        // on `[T; N]`, `&[T; N]`, `&mut [T; N]`, `&[T]`, `&mut [T]`, `Vec<T>`, `&Vec<T>`, `&mut Vec<T>`
        if ((member_hash == FE_HASH_SORT || member_hash == FE_HASH_IS_SORTED || member_hash == FE_HASH_BINARY_SEARCH) &&
            (deref_obj.kind == FE_TY_SLICE || deref_obj.kind == FE_TY_ARRAY ||
             (deref_obj.kind == FE_TY_STRUCT && fe_vec_elem_ty(st, deref_obj).kind != FE_TY_UNKNOWN))) {
            bool is_vec_seq = (deref_obj.kind == FE_TY_STRUCT);
            TypeDesc elem_ty = is_vec_seq ? fe_vec_elem_ty(st, deref_obj) : fe_ty_elem(deref_obj);
            bool is_u8 = (elem_ty.kind == FE_TY_U8);
            if (member_hash == FE_HASH_IS_SORTED) {
                if (!fe_ty_is_int(elem_ty) && elem_ty.kind != FE_TY_BOOL && elem_ty.kind != FE_TY_F64) {
                    fe_set_err(st, ERR_TYPE_MISMATCH, member_tok);
                    return false;
                }
                st.pos += 2u; // consume `is_sorted (`
                if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
                    fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                    return false;
                }
                st.pos++; // consume `)`
                uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top - 1u);
                st.temp_top = max(st.temp_top, max(floor_r, uint(obj.reg) + 1u));
                uchar dst = fe_alloc_temp(st);
                uchar r_p = fe_alloc_temp(st);
                uchar r_l = fe_alloc_temp(st);
                if (deref_obj.kind == FE_TY_ARRAY) {
                    fe_emit(st, encode_insn(OP_MOV, uint(r_p), uint(obj.reg), 0u, 0));
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_l), 0u, 0u, int(deref_obj.len)));
                } else {
                    fe_emit(st, encode_insn(OP_LOAD64, uint(r_p), uint(obj.reg), 0u, 0));
                    fe_emit(st, encode_insn(OP_LOAD64, uint(r_l), uint(obj.reg), 0u, 8));
                }
                fe_emit_seq_is_sorted(st, dst, r_p, r_l, is_u8, elem_ty);
                ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
                st.temp_top = max(floor_r, uint(dst) + 1u);
                ex.expect_operand = false;
                return true;
            }
            if (member_hash == FE_HASH_SORT) {
                bool can_mut = (deref_obj.kind == FE_TY_SLICE)
                    ? fe_ty_is_mut_slice(deref_obj)
                    : ((obj.ty.kind == FE_TY_REF) ? fe_ty_is_mut_ref(obj.ty) : (obj.is_mut != 0));
                if (!can_mut) {
                    fe_set_err(st, ERR_IMMUTABLE_ASSIGN, member_tok);
                    return false;
                }
                if (!fe_ty_is_int(elem_ty) && elem_ty.kind != FE_TY_BOOL) {
                    fe_set_err(st, ERR_TYPE_MISMATCH, member_tok);
                    return false;
                }
                st.pos += 2u; // consume `sort (`
                if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
                    fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                    return false;
                }
                st.pos++; // consume `)`
                uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top - 1u);
                st.temp_top = max(st.temp_top, max(floor_r, uint(obj.reg) + 1u));
                uchar r_p = fe_alloc_temp(st);
                uchar r_l = fe_alloc_temp(st);
                if (deref_obj.kind == FE_TY_ARRAY) {
                    fe_emit(st, encode_insn(OP_MOV, uint(r_p), uint(obj.reg), 0u, 0));
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_l), 0u, 0u, int(deref_obj.len)));
                } else {
                    fe_emit(st, encode_insn(OP_LOAD64, uint(r_p), uint(obj.reg), 0u, 0));
                    fe_emit(st, encode_insn(OP_LOAD64, uint(r_l), uint(obj.reg), 0u, 8));
                }
                bool is_unsigned = (elem_ty.kind == FE_TY_BOOL) ||
                                   (fe_ty_is_unsigned(elem_ty) && !fe_ty_is_untyped_int(elem_ty));
                fe_emit_seq_sort(st, r_p, r_l, is_u8, is_unsigned);
                uchar dst = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, 0));
                ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, fe_ty_unit(), 0xFF, 0, 0, 0);
                st.temp_top = max(floor_r, uint(dst) + 1u);
                ex.expect_operand = false;
                return true;
            }
            if (!fe_ty_is_int(elem_ty) && elem_ty.kind != FE_TY_BOOL && elem_ty.kind != FE_TY_F64) {
                fe_set_err(st, ERR_TYPE_MISMATCH, member_tok);
                return false;
            }
            ex.val_top--;
            uchar call_dst = fe_alloc_temp(st);
            uchar arg_base = uchar(st.temp_top);
            if (uint(arg_base) >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, member_tok); return false; }
            st.temp_top = uint(arg_base) + 1u;
            if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;
            if (deref_obj.kind == FE_TY_ARRAY) {
                uchar r_len = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ALLOCA, uint(arg_base), 0u, 0u, 16));
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, int(deref_obj.len)));
                fe_emit(st, encode_insn(OP_STORE64, uint(arg_base), uint(obj.reg), 0u, 0));
                fe_emit(st, encode_insn(OP_STORE64, uint(arg_base), uint(r_len), 0u, 8));
            } else if (obj.reg != arg_base) {
                fe_emit(st, encode_insn(OP_MOV, uint(arg_base), uint(obj.reg), 0u, 0));
            }
            st.temp_top = uint(arg_base) + 1u;
            st.pos += 2u; // consume `binary_search (`
            if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
            FeOpItem item;
            item.kind = FE_OPK_BUILTIN;
            item.prec = 0u;
            item.a = call_dst;
            item.b = arg_base;
            item.c = 1; // arg 0 (receiver header) already placed!
            item.d = uchar(uint(arg_base) + 1u);
            item.aux = FE_BI_BINARY_SEARCH;
            item.aux2 = is_u8 ? 1u : 0u;
            item.ty = elem_ty;
            ex.op_stack[ex.op_top++] = item;
            ex.nested_depth++;
            ex.expect_operand = true;
            return true;
        }

        // Built-in mutable slice/array/Vec in-place methods: `swap(a, b)`, `reverse()`, `fill(val)`, `rotate_left(k)`, `rotate_right(k)`
        if (((deref_obj.kind == FE_TY_SLICE || deref_obj.kind == FE_TY_ARRAY) &&
             (member_hash == FE_HASH_SWAP || member_hash == FE_HASH_REVERSE ||
              member_hash == FE_HASH_FILL || member_hash == FE_HASH_ROTATE_LEFT ||
              member_hash == FE_HASH_ROTATE_RIGHT)) ||
            (deref_obj.kind == FE_TY_STRUCT && fe_vec_elem_ty(st, deref_obj).kind != FE_TY_UNKNOWN &&
             (member_hash == FE_HASH_FILL || member_hash == FE_HASH_ROTATE_LEFT ||
              member_hash == FE_HASH_ROTATE_RIGHT))) {
            bool can_mut = (deref_obj.kind == FE_TY_SLICE)
                ? fe_ty_is_mut_slice(deref_obj)
                : ((obj.ty.kind == FE_TY_REF) ? fe_ty_is_mut_ref(obj.ty) : (obj.is_mut != 0));
            if (!can_mut) {
                fe_set_err(st, ERR_IMMUTABLE_ASSIGN, member_tok);
                return false;
            }
            TypeDesc elem_ty = (deref_obj.kind == FE_TY_STRUCT) ? fe_vec_elem_ty(st, deref_obj) : fe_ty_elem(deref_obj);
            uint esz = fe_elem_stride(elem_ty, st.structs, st.enums);
            bool is_u8 = (elem_ty.kind == FE_TY_U8);
            if (member_hash == FE_HASH_REVERSE) {
                st.pos += 2u; // consume `reverse (`
                if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
                    fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                    return false;
                }
                st.pos++; // consume `)`
                uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top - 1u);
                st.temp_top = max(st.temp_top, max(floor_r, uint(obj.reg) + 1u));
                uchar hdr_r = obj.reg;
                if (deref_obj.kind == FE_TY_ARRAY) {
                    hdr_r = fe_alloc_temp(st);
                    uchar r_len = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_ALLOCA, uint(hdr_r), 0u, 0u, 16));
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, int(deref_obj.len)));
                    fe_emit(st, encode_insn(OP_STORE64, uint(hdr_r), uint(obj.reg), 0u, 0));
                    fe_emit(st, encode_insn(OP_STORE64, uint(hdr_r), uint(r_len), 0u, 8));
                }
                fe_emit_seq_reverse(st, hdr_r, esz, is_u8);
                uchar dst = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, 0));
                ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, fe_ty_unit(), 0xFF, 0, 0, 0);
                st.temp_top = max(floor_r, uint(dst) + 1u);
                ex.expect_operand = false;
                return true;
            }
            uint bi = FE_BI_SEQ_SWAP;
            if (member_hash == FE_HASH_FILL) bi = FE_BI_SEQ_FILL;
            else if (member_hash == FE_HASH_ROTATE_LEFT) bi = FE_BI_SEQ_ROTATE_LEFT;
            else if (member_hash == FE_HASH_ROTATE_RIGHT) bi = FE_BI_SEQ_ROTATE_RIGHT;
            ex.val_top--;
            uchar call_dst = fe_alloc_temp(st);
            uchar arg_base = uchar(st.temp_top);
            if (uint(arg_base) >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, member_tok); return false; }
            st.temp_top = uint(arg_base) + 1u;
            if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;
            if (deref_obj.kind == FE_TY_ARRAY) {
                uchar r_len = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ALLOCA, uint(arg_base), 0u, 0u, 16));
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, int(deref_obj.len)));
                fe_emit(st, encode_insn(OP_STORE64, uint(arg_base), uint(obj.reg), 0u, 0));
                fe_emit(st, encode_insn(OP_STORE64, uint(arg_base), uint(r_len), 0u, 8));
            } else if (obj.reg != arg_base) {
                fe_emit(st, encode_insn(OP_MOV, uint(arg_base), uint(obj.reg), 0u, 0));
            }
            st.temp_top = uint(arg_base) + 1u;
            st.pos += 2u; // consume `method (`
            if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
            FeOpItem item;
            item.kind = FE_OPK_BUILTIN;
            item.prec = 0u;
            item.a = call_dst;
            item.b = arg_base;
            item.c = 1; // arg 0 (header) already placed!
            item.d = uchar(uint(arg_base) + 1u);
            item.aux = bi;
            item.aux2 = (esz << 1) | (is_u8 ? 1u : 0u);
            item.ty = deref_obj;
            ex.op_stack[ex.op_top++] = item;
            ex.nested_depth++;
            ex.expect_operand = true;
            return true;
        }

        // Built-in 0-arg integer methods: signed `.abs()`, bit ops `.count_ones()`, `.leading_zeros()`,
        // `.trailing_zeros()`, `.swap_bytes()`
        if ((deref_obj.kind == FE_TY_U64 || deref_obj.kind == FE_TY_I64 ||
             deref_obj.kind == FE_TY_U32 || deref_obj.kind == FE_TY_I32 ||
             deref_obj.kind == FE_TY_U8) &&
            ((member_hash == FE_HASH_ABS && (deref_obj.kind == FE_TY_I64 || deref_obj.kind == FE_TY_I32)) ||
             member_hash == FE_HASH_COUNT_ONES || member_hash == FE_HASH_LEADING_ZEROS ||
             member_hash == FE_HASH_TRAILING_ZEROS || member_hash == FE_HASH_SWAP_BYTES)) {
            st.pos += 2u; // consume `method (`
            if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
                fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                return false;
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
            if (member_hash == FE_HASH_ABS) {
                uchar r_z = fe_alloc_temp(st);
                uchar r_c = fe_alloc_temp(st);
                uchar r_neg = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
                fe_emit(st, encode_insn(OP_LT, uint(r_c), uint(src_r), uint(r_z), 0));
                fe_emit(st, encode_insn(OP_NEG, uint(r_neg), uint(src_r), 0u, 0));
                fe_emit_int_narrow(st, r_neg, deref_obj);
                fe_emit(st, encode_insn(OP_SELECT, uint(dst), uint(r_neg), uint(src_r), int(r_c)));
                ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, deref_obj, 0xFF, 0, 0, 0);
            } else {
                uint op_k = (member_hash == FE_HASH_COUNT_ONES) ? 0u :
                            ((member_hash == FE_HASH_LEADING_ZEROS) ? 1u :
                            ((member_hash == FE_HASH_TRAILING_ZEROS) ? 2u : 3u));
                fe_emit_bit_intrinsic(st, dst, src_r, deref_obj, op_k);
                TypeDesc rty = (op_k == 3u) ? deref_obj : fe_ty_make(FE_TY_U32, 0u, 0u, 0u);
                ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, rty, 0xFF, 0, 0, 0);
            }
            st.temp_top = max(floor_r, uint(dst) + 1u);
            ex.expect_operand = false;
            return true;
        }

        // Built-in integer/float `min`/`max`/`clamp`/`mul_add`, wrapping/saturating arithmetic & bit-rotation methods
        if ((deref_obj.kind == FE_TY_U64 || deref_obj.kind == FE_TY_I64 ||
             deref_obj.kind == FE_TY_U32 || deref_obj.kind == FE_TY_I32 ||
             deref_obj.kind == FE_TY_U8 || deref_obj.kind == FE_TY_F64) &&
            (member_hash == FE_HASH_MIN || member_hash == FE_HASH_MAX || member_hash == FE_HASH_CLAMP ||
             (deref_obj.kind == FE_TY_F64 && member_hash == FE_HASH_MUL_ADD) ||
             (deref_obj.kind != FE_TY_F64 &&
              (member_hash == FE_HASH_WRAPPING_ADD || member_hash == FE_HASH_WRAPPING_SUB ||
               member_hash == FE_HASH_WRAPPING_MUL || member_hash == FE_HASH_SATURATING_ADD ||
               member_hash == FE_HASH_SATURATING_SUB || member_hash == FE_HASH_POW)) ||
             ((deref_obj.kind == FE_TY_U64 || deref_obj.kind == FE_TY_U32) &&
              (member_hash == FE_HASH_ROTATE_LEFT || member_hash == FE_HASH_ROTATE_RIGHT)))) {
            uint bi = FE_BI_WRAPPING_ADD;
            if (member_hash == FE_HASH_MIN) bi = FE_BI_MIN;
            else if (member_hash == FE_HASH_MAX) bi = FE_BI_MAX;
            else if (member_hash == FE_HASH_CLAMP) bi = FE_BI_CLAMP;
            else if (member_hash == FE_HASH_MUL_ADD) bi = FE_BI_FMADD;
            else if (member_hash == FE_HASH_POW) bi = FE_BI_POW;
            else if (member_hash == FE_HASH_WRAPPING_SUB) bi = FE_BI_WRAPPING_SUB;
            else if (member_hash == FE_HASH_WRAPPING_MUL) bi = FE_BI_WRAPPING_MUL;
            else if (member_hash == FE_HASH_SATURATING_ADD) bi = FE_BI_SAT_ADD;
            else if (member_hash == FE_HASH_SATURATING_SUB) bi = FE_BI_SAT_SUB;
            else if (member_hash == FE_HASH_ROTATE_LEFT) bi = FE_BI_ROTL64;
            else if (member_hash == FE_HASH_ROTATE_RIGHT) bi = FE_BI_ROTR64;
            ex.val_top--;
            uchar call_dst = fe_alloc_temp(st);
            uchar arg_base = uchar(st.temp_top);
            if (uint(arg_base) >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, member_tok); return false; }
            if (obj.ty.kind == FE_TY_REF) {
                fe_emit(st, encode_insn((deref_obj.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64, uint(arg_base), uint(obj.reg), 0u, 0));
            } else if (obj.reg != arg_base) {
                fe_emit(st, encode_insn(OP_MOV, uint(arg_base), uint(obj.reg), 0u, 0));
            }
            st.temp_top = uint(arg_base) + 1u;
            if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;
            st.pos += 2u; // consume `method (`
            if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
            FeOpItem item;
            item.kind = FE_OPK_BUILTIN;
            item.prec = 0u;
            item.a = call_dst;
            item.b = arg_base;
            item.c = 1; // receiver already placed at arg_base + 0
            item.d = uchar(uint(arg_base) + 1u);
            item.aux = bi;
            item.aux2 = 0u;
            item.ty = deref_obj;
            ex.op_stack[ex.op_top++] = item;
            ex.nested_depth++;
            ex.expect_operand = true;
            return true;
        }

        // Resolve `impl` / `impl Trait for Type` method via `fnv1a_combine(type_hash, method_hash)`
        uint type_hash = 0u;
        if (deref_obj.kind == FE_TY_STRUCT) type_hash = st.structs[deref_obj.id].name_hash;
        else if (deref_obj.kind == FE_TY_ENUM) type_hash = st.enums[deref_obj.id].name_hash;
        else if (fe_ty_is_char(deref_obj)) type_hash = FE_HASH_CHAR;
        else if (deref_obj.kind == FE_TY_I64) type_hash = FE_HASH_I64;
        else if (deref_obj.kind == FE_TY_U64) type_hash = FE_HASH_U64;
        else if (deref_obj.kind == FE_TY_I32) type_hash = FE_HASH_I32;
        else if (deref_obj.kind == FE_TY_U32) type_hash = FE_HASH_U32;
        else if (deref_obj.kind == FE_TY_U8)  type_hash = FE_HASH_U8;
        else if (deref_obj.kind == FE_TY_F64) type_hash = FE_HASH_F64;
        else if (deref_obj.kind == FE_TY_BOOL) type_hash = FE_HASH_BOOL;
        else {
            fe_set_err(st, ERR_TYPE_MISMATCH, member_tok);
            return false;
        }

        uint mangled = fnv1a_combine(type_hash, member_hash);
        uint callee_id = fe_sym_lookup(st.fn_sym_hashes, st.fn_sym_ids, st.params.fn_sym_mask, mangled);
        if (callee_id == 0xFFFFFFFFu) {
            fe_set_err(st, ERR_UNKNOWN_FN, member_tok);
            return false;
        }
        FeFnHeader chdr = st.fn_headers[callee_id];
        if ((chdr.flags & FE_FN_FLAG_HAS_SELF) == 0u || chdr.param_count == 0u) {
            fe_set_err(st, ERR_SYNTAX, member_tok);
            return false;
        }
        // Check `&mut self` receiver mutability!
        TypeDesc self_param_ty = st.fn_param_tys[callee_id * FE_MAX_FN_PARAMS + 0u];
        if (fe_ty_is_mut_ref(self_param_ty)) {
            bool can_mut = (obj.ty.kind == FE_TY_REF) ? fe_ty_is_mut_ref(obj.ty) : (obj.is_mut != 0 || obj.is_lval == 0);
            if (!can_mut) {
                fe_set_err(st, ERR_IMMUTABLE_ASSIGN, member_tok);
                return false;
            }
        }

        // Pop receiver and emit call frame with receiver in `arg_base + 0`
        ex.val_top--;
        uchar call_dst = fe_alloc_temp(st);
        if ((chdr.flags & FE_FN_FLAG_HAS_SRET) != 0u) {
            fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, int(chdr.ret_byte_size)));
        }
        uchar arg_base = uchar(st.temp_top);
        if (uint(arg_base) >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, member_tok); return false; }
        if (self_param_ty.kind == FE_TY_REF && obj.ty.kind != FE_TY_REF && !fe_ty_is_aggregate(deref_obj)) {
            // Primitive receiver passed to `&self`: spill to 8B stack slot!
            fe_emit(st, encode_insn(OP_ALLOCA, uint(arg_base), 0u, 0u, 8));
            fe_emit(st, encode_insn(OP_STORE64, uint(arg_base), uint(obj.reg), 0u, 0));
        } else if (self_param_ty.kind != FE_TY_REF && obj.ty.kind == FE_TY_REF && !fe_ty_is_aggregate(deref_obj)) {
            // Primitive `&T` receiver passed to `self` by value: auto-deref load!
            fe_emit(st, encode_insn((deref_obj.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64, uint(arg_base), uint(obj.reg), 0u, 0));
        } else if (obj.reg != arg_base) {
            fe_emit(st, encode_insn(OP_MOV, uint(arg_base), uint(obj.reg), 0u, 0));
        }
        st.temp_top = uint(arg_base) + 1u;
        if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;

        st.pos += 2u; // consume `method (`
        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
            FeVal res = fe_finish_call(st, call_dst, arg_base, 1, callee_id, st.pos);
            if (st.error_code != ERR_NONE) return false;
            st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(call_dst) + 1u);
            if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
            ex.val_stack[ex.val_top++] = res;
            st.pos++; // consume `)`
            ex.expect_operand = false;
        } else {
            if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
            FeOpItem item;
            item.kind = FE_OPK_CALL;
            item.prec = 0u;
            item.a = call_dst;
            item.b = arg_base;
            item.c = 1; // receiver already placed at arg_base + 0
            item.d = uchar(uint(arg_base) + 1u);
            item.aux = callee_id;
            item.aux2 = 0u;
            item.ty = chdr.ret_ty;
            ex.op_stack[ex.op_top++] = item;
            ex.nested_depth++;
            ex.expect_operand = true;
        }
    } else {
        // Struct field access `.field` (auto-deref `&Struct` / `&mut Struct`!)
        uchar field_mut = (obj.ty.kind == FE_TY_REF) ? (fe_ty_is_mut_ref(obj.ty) ? 1 : 0) : obj.is_mut;
        TypeDesc sty = fe_ty_deref(obj.ty);
        if (sty.kind != FE_TY_STRUCT) {
            fe_set_err(st, ERR_TYPE_MISMATCH, member_tok);
            return false;
        }
        int fi = fe_find_field(st, sty.id, member_hash);
        if (fi < 0) {
            fe_set_err(st, ERR_UNKNOWN_FIELD, member_tok);
            return false;
        }
        FieldDef fd = st.fields[st.structs[sty.id].field_start + uint(fi)];
        uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top - 1u);
        uchar dst = (uint(obj.reg) >= floor_r) ? obj.reg : fe_alloc_temp(st);
        if (fe_ty_is_aggregate(fd.ty)) {
            fe_emit(st, encode_insn(OP_ADD_IMM, uint(dst), uint(obj.reg), 0u, int(fd.byte_offset)));
        } else {
            fe_emit(st, encode_insn(OP_LOAD64, uint(dst), uint(obj.reg), 0u, int(fd.byte_offset)));
        }
        ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, fd.ty, 0xFF, 0, field_mut, 1);
        st.temp_top = max(floor_r, uint(dst) + 1u);
        st.pos++; // consume field name
        ex.expect_operand = false;
    }

    return true;
}
