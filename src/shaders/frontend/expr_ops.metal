inline bool fe_is_addr_taken(thread const FeState& st, uint hash) {
    for (uint i = 0u; i < st.addr_taken_count; i++) {
        if (st.addr_taken_hashes[i] == hash) return true;
    }
    return false;
}

inline int fe_find_field(thread const FeState& st, uint struct_id, uint field_hash) {
    StructDef s = st.structs[struct_id];
    for (uint i = 0u; i < s.field_count; i++) {
        if (st.fields[s.field_start + i].name_hash == field_hash) {
            return int(i);
        }
    }
    return -1;
}

inline bool fe_is_assign_op(uint k, thread uint& out_alu_op) {
    if (k == TOK_EQ)         { out_alu_op = 0u;         return true; }
    if (k == TOK_PLUS_EQ)    { out_alu_op = OP_ADD;     return true; }
    if (k == TOK_MINUS_EQ)   { out_alu_op = OP_SUB;     return true; }
    if (k == TOK_STAR_EQ)    { out_alu_op = OP_MUL;     return true; }
    if (k == TOK_SLASH_EQ)   { out_alu_op = OP_DIV;     return true; }
    if (k == TOK_PERCENT_EQ) { out_alu_op = OP_MOD;     return true; }
    if (k == TOK_AMP_EQ)     { out_alu_op = OP_BIT_AND; return true; }
    if (k == TOK_PIPE_EQ)    { out_alu_op = OP_BIT_OR;  return true; }
    if (k == TOK_CARET_EQ)   { out_alu_op = OP_BIT_XOR; return true; }
    if (k == TOK_SHL_EQ)     { out_alu_op = OP_SHL;     return true; }
    if (k == TOK_SHR_EQ)     { out_alu_op = OP_SHR;     return true; }
    out_alu_op = 0u;
    return false;
}

inline bool fe_map_binary_op(uint k, thread uchar& out_op, thread uint& out_prec) {
    if (k == TOK_STAR)    { out_op = uchar(OP_MUL);     out_prec = 11u; return true; }
    if (k == TOK_SLASH)   { out_op = uchar(OP_DIV);     out_prec = 11u; return true; }
    if (k == TOK_PERCENT) { out_op = uchar(OP_MOD);     out_prec = 11u; return true; }
    if (k == TOK_PLUS)    { out_op = uchar(OP_ADD);     out_prec = 10u; return true; }
    if (k == TOK_MINUS)   { out_op = uchar(OP_SUB);     out_prec = 10u; return true; }
    if (k == TOK_SHL)     { out_op = uchar(OP_SHL);     out_prec = 9u;  return true; }
    if (k == TOK_SHR)     { out_op = uchar(OP_SHR);     out_prec = 9u;  return true; }
    if (k == TOK_AMP)     { out_op = uchar(OP_BIT_AND); out_prec = 8u;  return true; }
    if (k == TOK_CARET)   { out_op = uchar(OP_BIT_XOR); out_prec = 7u;  return true; }
    if (k == TOK_PIPE)    { out_op = uchar(OP_BIT_OR);  out_prec = 6u;  return true; }
    if (k == TOK_EQ_EQ)   { out_op = uchar(OP_EQ);      out_prec = 5u;  return true; }
    if (k == TOK_BANG_EQ) { out_op = uchar(OP_NE);      out_prec = 5u;  return true; }
    if (k == TOK_LT)      { out_op = uchar(OP_LT);      out_prec = 5u;  return true; }
    if (k == TOK_LE)      { out_op = uchar(OP_LE);      out_prec = 5u;  return true; }
    if (k == TOK_GT)      { out_op = uchar(OP_GT);      out_prec = 5u;  return true; }
    if (k == TOK_GE)      { out_op = uchar(OP_GE);      out_prec = 5u;  return true; }
    return false;
}

inline bool fe_is_cmp_op(uint op) {
    return op == OP_EQ || op == OP_NE || op == OP_LT || op == OP_LE || op == OP_GT || op == OP_GE;
}

// Returns true if the nearest enclosing prec==0 delimiter on `op_stack` is `FE_OPK_IF_COND`.
// Prevents `if cond { ... }` from mistaking `cond {` for a struct literal!
inline bool fe_in_if_cond(thread const FeOpItem* op_stack, uint op_top) {
    bool res = false;
    for (uint i = 0u; i < op_top; i++) {
        if (op_stack[i].prec == 0u) {
            res = (op_stack[i].kind == FE_OPK_IF_COND);
        }
    }
    return res;
}

// Compute the minimum safe `temp_top` floor so active op_stack & val_stack registers are never clobbered.
inline uint fe_safe_temp_floor(
    thread const FeState&   st,
    thread const FeOpItem*  op_stack,
    uint                    op_top,
    thread const FeVal*     val_stack,
    uint                    val_top
) {
    uint floor_reg = max(st.local_count, st.pinned_temp_floor);
    for (uint i = 0u; i < op_top; i++) {
        uint f = uint(op_stack[i].d);
        if (f > floor_reg) floor_reg = f;
        uint k = op_stack[i].kind;
        if (k == FE_OPK_CALL || k == FE_OPK_BUILTIN || k == FE_OPK_CLOSURE_CALL) {
            uint need = uint(op_stack[i].b) + uint(op_stack[i].c);
            if (need > floor_reg) floor_reg = need;
        } else if (k == FE_OPK_STRUCT_LIT || k == FE_OPK_ARRAY_LIT || k == FE_OPK_VARIANT ||
                   k == FE_OPK_INDEX || k == FE_OPK_SLICE_RANGE || k == FE_OPK_TUPLE ||
                   k == FE_OPK_TUPLE_STRUCT) {
            uint need = uint(op_stack[i].a) + 1u;
            if (need > floor_reg) floor_reg = need;
        } else if (k == FE_OPK_AND || k == FE_OPK_OR ||
                   k == FE_OPK_IF_COND || k == FE_OPK_IF_THEN || k == FE_OPK_IF_ELSE) {
            uint need = uint(op_stack[i].a) + 1u;
            if (need > floor_reg) floor_reg = need;
        }
    }
    for (uint i = 0u; i < val_top; i++) {
        uint r = uint(val_stack[i].reg);
        if (r >= st.local_count && (r + 1u) > floor_reg) {
            floor_reg = r + 1u;
        }
    }
    return floor_reg;
}

// Emit return instruction (including `sret` aggregate copy if function returns an aggregate).
inline void fe_emit_return(thread FeState& st, FeVal val, uint tok) {
    if (st.error_code != ERR_NONE) return;
    if (st.ret_ty.kind != FE_TY_UNIT && st.ret_ty.kind != FE_TY_UNKNOWN) {
        TypeDesc merged = st.ret_ty;
        if (!fe_check_assignable(st.ret_ty, val.ty, merged)) {
            fe_set_err(st, fe_is_mut_mismatch(st.ret_ty, val.ty) ? ERR_IMMUTABLE_ASSIGN : ERR_TYPE_MISMATCH, tok);
            return;
        }
        val = fe_coerce_to_slice(st, st.ret_ty, val, st.temp_top);
    }
    if (st.has_sret != 0u) {
        fe_emit_memcpy_qwords(st, st.sret_reg, 0u, val.reg, 0u, st.ret_byte_size);
        fe_emit(st, encode_insn(OP_RET, uint(st.sret_reg), 0u, 0u, 0));
    } else {
        fe_emit(st, encode_insn(OP_RET, uint(val.reg), 0u, 0u, 0));
    }
}

// Emit the final `OP_CALL` (including hidden `sret` pointer if callee returns an aggregate).
__attribute__((noinline))
static FeVal fe_finish_call(
    thread FeState& st,
    uchar           call_dst,
    uchar           arg_base,
    uchar           vis_argc,
    uint            callee_id,
    uint            tok
) {
    FeFnHeader hdr = st.fn_headers[callee_id];
    if (uint(vis_argc) != hdr.param_count) {
        fe_set_err(st, ERR_ARITY_MISMATCH, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    uint total_argc = uint(vis_argc);
    if ((hdr.flags & FE_FN_FLAG_HAS_SRET) != 0u) {
        uint sret_slot = uint(arg_base) + total_argc;
        if (sret_slot >= FE_MAX_REGS) {
            fe_set_err(st, ERR_REG_OVERFLOW, tok);
            return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
        }
        fe_emit(st, encode_insn(OP_MOV, sret_slot, uint(call_dst), 0u, 0));
        total_argc++;
        if (sret_slot + 1u > st.max_regs) st.max_regs = sret_slot + 1u;
    }
    fe_emit(st, encode_insn(OP_CALL, uint(call_dst), uint(arg_base), total_argc, int(callee_id)));
    uchar is_fresh = fe_ty_is_aggregate(hdr.ret_ty) ? 1 : 0;
    return fe_val_make(call_dst, hdr.ret_ty, 0xFF, is_fresh, 0, 0);
}

// Check & place one call argument into `arg_base + arg_idx`.
__attribute__((noinline))
static void fe_place_call_arg(
    thread FeState& st,
    uint            callee_id,
    uchar           arg_base,
    uchar           arg_idx,
    FeVal           arg,
    uint            tok
) {
    FeFnHeader hdr = st.fn_headers[callee_id];
    if (uint(arg_idx) >= hdr.param_count) {
        fe_set_err(st, ERR_ARITY_MISMATCH, tok);
        return;
    }
    TypeDesc expected = st.fn_param_tys[callee_id * FE_MAX_FN_PARAMS + uint(arg_idx)];
    TypeDesc merged = expected;
    if (!fe_check_assignable(expected, arg.ty, merged)) {
        if (fe_is_mut_mismatch(expected, arg.ty)) {
            fe_set_err(st, ERR_IMMUTABLE_ASSIGN, tok);
        } else {
            fe_set_err(st, ERR_TYPE_MISMATCH, tok);
        }
        return;
    }
    if (arg.tv != 0xFF && fe_ty_is_untyped_int(arg.ty) && fe_ty_is_int(expected)) {
        fe_uf_unify_desc(st, arg.tv, expected, tok);
    }
    uint slot_reg = uint(arg_base) + uint(arg_idx);
    arg = fe_coerce_to_slice(st, expected, arg, slot_reg + 1u);
    if (slot_reg >= FE_MAX_REGS) {
        fe_set_err(st, ERR_REG_OVERFLOW, tok);
        return;
    }
    if (uint(arg.reg) != slot_reg) {
        fe_emit(st, encode_insn(OP_MOV, slot_reg, uint(arg.reg), 0u, 0));
    }
    if (slot_reg + 1u > st.max_regs) st.max_regs = slot_reg + 1u;
}

// Store a value `val` into `[base_ptr + byte_offset]` with type check against `expected_ty`.
inline void fe_store_typed(
    thread FeState& st,
    uchar           base_ptr,
    uint            byte_offset,
    TypeDesc        expected_ty,
    FeVal           val,
    uint            tok
) {
    TypeDesc merged = expected_ty;
    if (!fe_check_assignable(expected_ty, val.ty, merged)) {
        fe_set_err(st, fe_is_mut_mismatch(expected_ty, val.ty) ? ERR_IMMUTABLE_ASSIGN : ERR_TYPE_MISMATCH, tok);
        return;
    }
    val = fe_coerce_to_slice(st, expected_ty, val, max(st.temp_top, uint(base_ptr) + 1u));
    if (fe_ty_is_aggregate(expected_ty)) {
        uint sz = fe_type_byte_size(expected_ty, st.structs, st.enums);
        fe_emit_memcpy_qwords(st, base_ptr, byte_offset, val.reg, 0u, sz);
    } else {
        fe_emit(st, encode_insn(OP_STORE64, uint(base_ptr), uint(val.reg), 0u, int(byte_offset)));
    }
}

// Lexicographical relational comparison (`<`, `<=`, `>`, `>=`) on scalar sequences / `&str` / `String`.
__attribute__((noinline))
static uchar fe_emit_seq_cmp(
    thread FeState& st,
    uchar           ptr1,
    uchar           len1,
    uchar           ptr2,
    uchar           len2,
    bool            is_u8_1,
    bool            is_u8_2,
    TypeDesc        elem_ty,
    uint            cmp_op
) {
    uchar r_res = fe_alloc_temp(st);
    uchar r_min = fe_alloc_temp(st);
    uchar r_i   = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_e1  = fe_alloc_temp(st);
    uchar r_e2  = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(len1), uint(len2), 0));
    fe_emit(st, encode_insn(OP_SELECT, uint(r_min), uint(len1), uint(len2), int(r_cmp)));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
    uint loop_pc = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_i), uint(r_min), 0));
    uint j_eq_prefix = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(is_u8_1 ? OP_LOAD_IDX8 : OP_LOAD_IDX64, uint(r_e1), uint(ptr1), uint(r_i), 0));
    fe_emit(st, encode_insn(is_u8_2 ? OP_LOAD_IDX8 : OP_LOAD_IDX64, uint(r_e2), uint(ptr2), uint(r_i), 0));
    uint eq_op = (elem_ty.kind == FE_TY_F64) ? OP_FEQ : OP_EQ;
    fe_emit(st, encode_insn(eq_op, uint(r_cmp), uint(r_e1), uint(r_e2), 0));
    uint j_diff = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(loop_pc) - int(st.pc)));
    fe_patch_jmp(st, j_eq_prefix, st.pc);
    uint len_op = fe_typed_bin_op(cmp_op, fe_ty_make(FE_TY_U64, 0u, 0u, 0u));
    fe_emit(st, encode_insn(len_op, uint(r_res), uint(len1), uint(len2), 0));
    uint j_done = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
    fe_patch_jmp(st, j_diff, st.pc);
    uint el_op = fe_typed_bin_op(cmp_op, elem_ty);
    fe_emit(st, encode_insn(el_op, uint(r_res), uint(r_e1), uint(r_e2), 0));
    fe_patch_jmp(st, j_done, st.pc);
    return r_res;
}

// Lexicographical relational comparison (`<`, `<=`, `>`, `>=`) on flat tuples of scalars & `&str`/`String`.
__attribute__((noinline))
static uchar fe_emit_tuple_cmp(
    thread FeState& st,
    uchar           l_ptr,
    uchar           r_ptr,
    TypeDesc        tup_ty,
    uint            cmp_op,
    uint            tok
) {
    uchar r_res = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, (cmp_op == OP_LE || cmp_op == OP_GE) ? 1 : 0));
    uint done_jmps[8];
    uint num_done = 0u;
    for (uint fi = 0u; fi < tup_ty.len; fi++) {
        TypeDesc ety = fe_tuple_elem_ty(tup_ty, fi);
        uint eoff = fe_tuple_elem_offset(tup_ty, fi, st.structs, st.enums);
        bool is_last = (fi + 1u == tup_ty.len);
        bool is_str = (ety.kind == FE_TY_STR || fe_is_string_struct(st, ety));
        if (is_str) {
            uchar p1 = fe_alloc_temp(st);
            uchar l1 = fe_alloc_temp(st);
            uchar p2 = fe_alloc_temp(st);
            uchar l2 = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(p1), uint(l_ptr), 0u, int(eoff)));
            fe_emit(st, encode_insn(OP_LOAD64, uint(l1), uint(l_ptr), 0u, int(eoff + 8u)));
            fe_emit(st, encode_insn(OP_LOAD64, uint(p2), uint(r_ptr), 0u, int(eoff)));
            fe_emit(st, encode_insn(OP_LOAD64, uint(l2), uint(r_ptr), 0u, int(eoff + 8u)));
            uint j_next = 0xFFFFFFFFu;
            if (!is_last) {
                uchar r_eq = fe_emit_seq_eq(st, p1, l1, p2, l2, true, true, false, false);
                j_next = st.pc;
                fe_emit(st, encode_insn(OP_JNZ, uint(r_eq), 0u, 0u, 0));
            }
            uchar r_c = fe_emit_seq_cmp(st, p1, l1, p2, l2, true, true, fe_ty_u8(), cmp_op);
            fe_emit(st, encode_insn(OP_MOV, uint(r_res), uint(r_c), 0u, 0));
            if (!is_last && num_done < 8u) {
                done_jmps[num_done++] = st.pc;
                fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
                fe_patch_jmp(st, j_next, st.pc);
            }
        } else if (!fe_ty_is_aggregate(ety) && ety.kind != FE_TY_REF) {
            uchar r_a = fe_alloc_temp(st);
            uchar r_b = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(r_a), uint(l_ptr), 0u, int(eoff)));
            fe_emit(st, encode_insn(OP_LOAD64, uint(r_b), uint(r_ptr), 0u, int(eoff)));
            uint j_next = 0xFFFFFFFFu;
            if (!is_last) {
                uchar r_eq = fe_alloc_temp(st);
                fe_emit(st, encode_insn((ety.kind == FE_TY_F64) ? OP_FEQ : OP_EQ, uint(r_eq), uint(r_a), uint(r_b), 0));
                j_next = st.pc;
                fe_emit(st, encode_insn(OP_JNZ, uint(r_eq), 0u, 0u, 0));
            }
            fe_emit(st, encode_insn(fe_typed_bin_op(cmp_op, ety), uint(r_res), uint(r_a), uint(r_b), 0));
            if (!is_last && num_done < 8u) {
                done_jmps[num_done++] = st.pc;
                fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
                fe_patch_jmp(st, j_next, st.pc);
            }
        } else {
            fe_set_err(st, ERR_TYPE_MISMATCH, tok);
            return r_res;
        }
    }
    for (uint k = 0u; k < num_done; k++) {
        fe_patch_jmp(st, done_jmps[k], st.pc);
    }
    return r_res;
}

// Apply a reduced unary, deref, ref, binary, or short-circuit operator.
__attribute__((noinline))
static void fe_apply_op(
    thread FeState&  st,
    FeOpItem         item,
    thread FeOpItem* op_stack,
    uint             op_top,
    thread FeVal*    val_stack,
    thread uint&     val_top
) {
    if (st.error_code != ERR_NONE) return;

    if (item.kind == FE_OPK_UNARY) {
        if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
        FeVal v = val_stack[val_top - 1u];
        uint op = uint(item.a);
        TypeDesc res_ty = v.ty;
        if (op == OP_NOT) {
            // `!`: logical NOT on bool, bitwise NOT on integers!
            if (v.ty.kind == FE_TY_BOOL) {
                op = OP_NOT;
                res_ty = fe_ty_bool();
            } else if (fe_ty_is_int(v.ty)) {
                op = OP_BIT_NOT;
                res_ty = v.ty;
            } else if (v.ty.kind == FE_TY_UNKNOWN) {
                op = OP_NOT;
                res_ty = fe_ty_bool();
            } else {
                fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                return;
            }
        } else if (op == OP_BIT_NOT) {
            if (!fe_ty_is_int(v.ty) && v.ty.kind != FE_TY_UNKNOWN) {
                fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                return;
            }
        } else if (op == OP_NEG) {
            if (v.ty.kind == FE_TY_F64) {
                op = OP_FNEG;
                res_ty = fe_ty_f64();
            } else if (!fe_ty_is_int(v.ty) && v.ty.kind != FE_TY_UNKNOWN) {
                fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                return;
            }
        }
        uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
        uchar dst = (uint(v.reg) >= floor_r) ? v.reg : fe_alloc_temp(st);
        fe_emit(st, encode_insn(op, uint(dst), uint(v.reg), 0u, 0));
        if (op == OP_BIT_NOT) {
            if (res_ty.kind == FE_TY_U32) {
                fe_emit(st, encode_insn(OP_AND_MASK, uint(dst), uint(dst), 0u, 32));
            } else if (res_ty.kind == FE_TY_U8) {
                fe_emit(st, encode_insn(OP_AND_MASK, uint(dst), uint(dst), 0u, 8));
            }
        }
        val_stack[val_top - 1u] = fe_val_make(dst, res_ty, 0xFF, 0, 0, 0);
        st.temp_top = max(floor_r, uint(dst) + 1u);
    } else if (item.kind == FE_OPK_DEREF) {
        if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
        FeVal v = val_stack[val_top - 1u];
        if (v.ty.kind != FE_TY_REF) {
            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
            return;
        }
        TypeDesc inner = fe_ty_deref(v.ty);
        uchar imut = fe_ty_is_mut_ref(v.ty) ? 1 : 0;
        if (fe_ty_is_aggregate(inner)) {
            // Pointer already points to aggregate; unwrap type!
            val_stack[val_top - 1u] = fe_val_make(v.reg, inner, 0xFF, 0, imut, 1);
        } else {
            uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
            uchar dst = (uint(v.reg) >= floor_r) ? v.reg : fe_alloc_temp(st);
            fe_emit(st, encode_insn((inner.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64, uint(dst), uint(v.reg), 0u, 0));
            val_stack[val_top - 1u] = fe_val_make(dst, inner, 0xFF, 0, imut, 1);
            st.temp_top = max(floor_r, uint(dst) + 1u);
        }
    } else if (item.kind == FE_OPK_REF) {
        if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
        FeVal v = val_stack[val_top - 1u];
        bool want_mut = (item.a != 0);
        if (want_mut && v.is_lval != 0 && v.is_mut == 0) {
            fe_set_err(st, ERR_IMMUTABLE_ASSIGN, st.pos);
            return;
        }
        TypeDesc rty = fe_ty_make_ref(v.ty, want_mut);
        if (fe_ty_is_aggregate(v.ty)) {
            val_stack[val_top - 1u] = fe_val_make(v.reg, rty, 0xFF, 0, 0, 0);
        } else {
            // Temporary rvalue reference (e.g. `&42` or `&(a + b)`)
            uchar slot = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_ALLOCA, uint(slot), 0u, 0u, 8));
            fe_emit(st, encode_insn(OP_STORE64, uint(slot), uint(v.reg), 0u, 0));
            val_stack[val_top - 1u] = fe_val_make(slot, rty, 0xFF, 0, 0, 0);
        }
    } else if (item.kind == FE_OPK_BIN) {
        if (val_top < 2u) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
        FeVal rhs = val_stack[val_top - 1u];
        FeVal lhs = val_stack[val_top - 2u];
        val_top--;

        uint op = uint(item.a);
        uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);

        // Special case: structural & sequence equality (`==` / `!=`) on `&str`, `String`,
        // `&[T]`, `[T; N]`, `Vec<T>`, Tuples, Structs, and Payload Enums (incl. `&T == &T`).
        if (op == OP_EQ || op == OP_NE) {
            TypeDesc ld = (lhs.ty.kind == FE_TY_REF) ? fe_ty_deref(lhs.ty) : lhs.ty;
            TypeDesc rd = (rhs.ty.kind == FE_TY_REF) ? fe_ty_deref(rhs.ty) : rhs.ty;
            bool l_str = (ld.kind == FE_TY_STR || fe_is_string_struct(st, lhs.ty));
            bool r_str = (rd.kind == FE_TY_STR || fe_is_string_struct(st, rhs.ty));
            TypeDesc l_vet = (ld.kind == FE_TY_STRUCT) ? fe_vec_elem_ty(st, ld) : fe_ty_unknown();
            TypeDesc r_vet = (rd.kind == FE_TY_STRUCT) ? fe_vec_elem_ty(st, rd) : fe_ty_unknown();
            bool l_seq = (ld.kind == FE_TY_SLICE || ld.kind == FE_TY_ARRAY || l_vet.kind != FE_TY_UNKNOWN);
            bool r_seq = (rd.kind == FE_TY_SLICE || rd.kind == FE_TY_ARRAY || r_vet.kind != FE_TY_UNKNOWN);
            if ((l_str && r_str) || (l_seq && r_seq)) {
                st.temp_top = max(st.temp_top, max(uint(lhs.reg) + 1u, uint(rhs.reg) + 1u));
                uchar p1 = 0, l1 = 0, p2 = 0, l2 = 0;
                bool u8_1 = false, u8_2 = false;
                TypeDesc et1 = fe_ty_unknown(), et2 = fe_ty_unknown();
                if (fe_extract_seq_ptr_len(st, lhs.reg, lhs.ty, p1, l1, u8_1, et1) &&
                    fe_extract_seq_ptr_len(st, rhs.reg, rhs.ty, p2, l2, u8_2, et2)) {
                    bool e_ok = (l_str && r_str);
                    TypeDesc u_et = et1;
                    if (!e_ok) {
                        u_et = fe_unify_types(et1, et2, e_ok);
                    }
                    if (!e_ok) {
                        fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                        return;
                    }
                    bool is_f64 = (u_et.kind == FE_TY_F64);
                    uchar r_res = fe_emit_seq_eq(st, p1, l1, p2, l2, u8_1, u8_2, is_f64, (op == OP_NE));
                    uchar dst = (uint(lhs.reg) >= floor_r) ? lhs.reg : fe_alloc_temp(st);
                    if (dst != r_res) {
                        fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(r_res), 0u, 0));
                    }
                    val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
                    st.temp_top = max(floor_r, uint(dst) + 1u);
                    return;
                }
                // Aggregate-element sequence equality (`Vec<Point>`, `Vec<(i64, i64)>`, `Vec<&str>`, `&[Point]`, etc.)
                TypeDesc a_et1 = (l_vet.kind != FE_TY_UNKNOWN) ? l_vet : fe_ty_elem(ld);
                TypeDesc a_et2 = (r_vet.kind != FE_TY_UNKNOWN) ? r_vet : fe_ty_elem(rd);
                if (fe_ty_is_aggregate(a_et1) && fe_ty_is_aggregate(a_et2)) {
                    bool e_ok = false;
                    TypeDesc u_et = fe_unify_types(a_et1, a_et2, e_ok);
                    if (!e_ok) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return; }
                    uchar ap1 = (ld.kind == FE_TY_ARRAY) ? lhs.reg : fe_alloc_temp(st);
                    uchar al1 = fe_alloc_temp(st);
                    uchar ap2 = (rd.kind == FE_TY_ARRAY) ? rhs.reg : fe_alloc_temp(st);
                    uchar al2 = fe_alloc_temp(st);
                    if (ld.kind == FE_TY_ARRAY) {
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(al1), 0u, 0u, int(ld.len)));
                    } else {
                        fe_emit(st, encode_insn(OP_LOAD64, uint(ap1), uint(lhs.reg), 0u, 0));
                        fe_emit(st, encode_insn(OP_LOAD64, uint(al1), uint(lhs.reg), 0u, 8));
                    }
                    if (rd.kind == FE_TY_ARRAY) {
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(al2), 0u, 0u, int(rd.len)));
                    } else {
                        fe_emit(st, encode_insn(OP_LOAD64, uint(ap2), uint(rhs.reg), 0u, 0));
                        fe_emit(st, encode_insn(OP_LOAD64, uint(al2), uint(rhs.reg), 0u, 8));
                    }
                    uchar r_res = fe_emit_agg_seq_eq(st, ap1, al1, ap2, al2, u_et, (op == OP_NE), st.pos);
                    uchar dst = (uint(lhs.reg) >= floor_r) ? lhs.reg : fe_alloc_temp(st);
                    if (dst != r_res) {
                        fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(r_res), 0u, 0));
                    }
                    val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
                    st.temp_top = max(floor_r, uint(dst) + 1u);
                    return;
                }
            }
            if ((ld.kind == FE_TY_STRUCT && !l_str && l_vet.kind == FE_TY_UNKNOWN &&
                 rd.kind == FE_TY_STRUCT && !r_str && r_vet.kind == FE_TY_UNKNOWN) ||
                (ld.kind == FE_TY_ENUM && rd.kind == FE_TY_ENUM) ||
                (ld.kind == FE_TY_TUPLE && rd.kind == FE_TY_TUPLE)) {
                // Polymorphic bare `None` comparison: `opt == None` / `opt != None` / `None == opt` for ANY `Option<T>`!
                if (ld.kind == FE_TY_ENUM && rd.kind == FE_TY_ENUM &&
                    (ld.id == 0xFFFFFFFFu || rd.id == 0xFFFFFFFFu)) {
                    if (ld.id == 0xFFFFFFFFu && rd.id == 0xFFFFFFFFu) {
                        uchar dst = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, (op == OP_EQ) ? 1 : 0));
                        val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
                        st.temp_top = max(floor_r, uint(dst) + 1u);
                        return;
                    }
                    uint eid = (ld.id != 0xFFFFFFFFu) ? ld.id : rd.id;
                    uchar ere = (ld.id != 0xFFFFFFFFu) ? lhs.reg : rhs.reg;
                    EnumDef ed = st.enums[eid];
                    uint none_tag = 0xFFFFFFFFu;
                    for (uint vi = 0u; vi < ed.variant_count; vi++) {
                        VariantDef vd = st.variants[ed.variant_start + vi];
                        if (vd.name_hash == FE_HASH_NONE && vd.field_count == 0u) {
                            none_tag = vd.tag;
                            break;
                        }
                    }
                    if (none_tag == 0xFFFFFFFFu) {
                        fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                        return;
                    }
                    st.temp_top = max(st.temp_top, max(floor_r, uint(ere) + 1u));
                    uchar r_tag = fe_alloc_temp(st);
                    uchar r_nt  = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD64, uint(r_tag), uint(ere), 0u, 0));
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_nt), 0u, 0u, int(none_tag)));
                    uchar dst = (uint(lhs.reg) >= floor_r) ? lhs.reg : fe_alloc_temp(st);
                    fe_emit(st, encode_insn(op, uint(dst), uint(r_tag), uint(r_nt), 0));
                    val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
                    st.temp_top = max(floor_r, uint(dst) + 1u);
                    return;
                }
                bool agg_ok = false;
                TypeDesc eq_ty = ld;
                if (ld.kind == FE_TY_TUPLE) {
                    eq_ty = fe_unify_types(ld, rd, agg_ok);
                } else {
                    agg_ok = (ld.id == rd.id);
                }
                if (!agg_ok) {
                    fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                    return;
                }
                st.temp_top = max(st.temp_top, max(floor_r, max(uint(lhs.reg) + 1u, uint(rhs.reg) + 1u)));
                uchar r_res = fe_emit_aggregate_eq(st, lhs.reg, rhs.reg, eq_ty, (op == OP_NE), st.pos);
                if (st.error_code != ERR_NONE) return;
                uchar dst = (uint(lhs.reg) >= floor_r) ? lhs.reg : fe_alloc_temp(st);
                if (dst != r_res) {
                    fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(r_res), 0u, 0));
                }
                val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
                st.temp_top = max(floor_r, uint(dst) + 1u);
                return;
            }
        }

        // Lexicographical relational ordering (`<`, `<=`, `>`, `>=`) on `&str`, `String`,
        // scalar slices/arrays/Vecs, and flat tuples.
        if (op == OP_LT || op == OP_LE || op == OP_GT || op == OP_GE) {
            TypeDesc ld = (lhs.ty.kind == FE_TY_REF) ? fe_ty_deref(lhs.ty) : lhs.ty;
            TypeDesc rd = (rhs.ty.kind == FE_TY_REF) ? fe_ty_deref(rhs.ty) : rhs.ty;
            bool l_str = (ld.kind == FE_TY_STR || fe_is_string_struct(st, lhs.ty));
            bool r_str = (rd.kind == FE_TY_STR || fe_is_string_struct(st, rhs.ty));
            TypeDesc l_vet = (ld.kind == FE_TY_STRUCT) ? fe_vec_elem_ty(st, ld) : fe_ty_unknown();
            TypeDesc r_vet = (rd.kind == FE_TY_STRUCT) ? fe_vec_elem_ty(st, rd) : fe_ty_unknown();
            bool l_seq = (ld.kind == FE_TY_SLICE || ld.kind == FE_TY_ARRAY || l_vet.kind != FE_TY_UNKNOWN);
            bool r_seq = (rd.kind == FE_TY_SLICE || rd.kind == FE_TY_ARRAY || r_vet.kind != FE_TY_UNKNOWN);
            if ((l_str && r_str) || (l_seq && r_seq)) {
                st.temp_top = max(st.temp_top, max(floor_r, max(uint(lhs.reg) + 1u, uint(rhs.reg) + 1u)));
                uchar p1 = 0, l1 = 0, p2 = 0, l2 = 0;
                bool u8_1 = false, u8_2 = false;
                TypeDesc et1 = fe_ty_unknown(), et2 = fe_ty_unknown();
                if (fe_extract_seq_ptr_len(st, lhs.reg, lhs.ty, p1, l1, u8_1, et1) &&
                    fe_extract_seq_ptr_len(st, rhs.reg, rhs.ty, p2, l2, u8_2, et2)) {
                    bool e_ok = (l_str && r_str);
                    TypeDesc u_et = e_ok ? fe_ty_u8() : fe_unify_types(et1, et2, e_ok);
                    if (!e_ok) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return; }
                    uchar r_res = fe_emit_seq_cmp(st, p1, l1, p2, l2, u8_1, u8_2, u_et, op);
                    uchar dst = (uint(lhs.reg) >= floor_r) ? lhs.reg : fe_alloc_temp(st);
                    if (dst != r_res) fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(r_res), 0u, 0));
                    val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
                    st.temp_top = max(floor_r, uint(dst) + 1u);
                    return;
                }
            }
            if (ld.kind == FE_TY_TUPLE && rd.kind == FE_TY_TUPLE) {
                bool tok_ok = false;
                TypeDesc u_tup = fe_unify_types(ld, rd, tok_ok);
                if (!tok_ok) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return; }
                st.temp_top = max(st.temp_top, max(floor_r, max(uint(lhs.reg) + 1u, uint(rhs.reg) + 1u)));
                uchar r_res = fe_emit_tuple_cmp(st, lhs.reg, rhs.reg, u_tup, op, st.pos);
                if (st.error_code != ERR_NONE) return;
                uchar dst = (uint(lhs.reg) >= floor_r) ? lhs.reg : fe_alloc_temp(st);
                if (dst != r_res) fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(r_res), 0u, 0));
                val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
                st.temp_top = max(floor_r, uint(dst) + 1u);
                return;
            }
        }

        // Rust `core::ops` impls allow `&T` / `&mut T` primitive operands in binary arithmetic/bitwise/shift/cmp ops!
        if (lhs.ty.kind == FE_TY_REF || rhs.ty.kind == FE_TY_REF) {
            st.temp_top = max(st.temp_top, max(floor_r, max(uint(lhs.reg) + 1u, uint(rhs.reg) + 1u)));
            if (lhs.ty.kind == FE_TY_REF) {
                TypeDesc ld = fe_ty_deref(lhs.ty);
                if (!fe_ty_is_aggregate(ld) && ld.kind != FE_TY_REF) {
                    uchar lr = (uint(lhs.reg) >= floor_r) ? lhs.reg : fe_alloc_temp(st);
                    fe_emit(st, encode_insn((ld.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64, uint(lr), uint(lhs.reg), 0u, 0));
                    lhs = fe_val_make(lr, ld, 0xFF, 0, 0, 0);
                }
            }
            if (rhs.ty.kind == FE_TY_REF) {
                TypeDesc rd = fe_ty_deref(rhs.ty);
                if (!fe_ty_is_aggregate(rd) && rd.kind != FE_TY_REF) {
                    uchar rr = (uint(rhs.reg) >= floor_r && rhs.reg != lhs.reg) ? rhs.reg : fe_alloc_temp(st);
                    fe_emit(st, encode_insn((rd.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64, uint(rr), uint(rhs.reg), 0u, 0));
                    rhs = fe_val_make(rr, rd, 0xFF, 0, 0, 0);
                }
            }
        }

        // Unify operand types (shifts allow mixed integer widths, e.g. `u64 >> u32`)
        bool ok = false;
        TypeDesc unified = fe_ty_unknown();
        if (op == OP_SHL || op == OP_SHR) {
            bool lhs_ok = fe_ty_is_int(lhs.ty) || lhs.ty.kind == FE_TY_UNKNOWN;
            bool rhs_ok = fe_ty_is_int(rhs.ty) || rhs.ty.kind == FE_TY_UNKNOWN;
            if (!lhs_ok || !rhs_ok) {
                fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                return;
            }
            unified = lhs.ty;
        } else {
            unified = fe_unify_types(lhs.ty, rhs.ty, ok);
            if (!ok || fe_ty_is_aggregate(unified)) {
                fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                return;
            }
            // Propagate concrete int type back to untyped-int locals via Union-Find
            if (lhs.tv != 0xFF && fe_ty_is_untyped_int(lhs.ty) && !fe_ty_is_untyped_int(unified)) {
                fe_uf_unify_desc(st, lhs.tv, unified, st.pos);
            }
            if (rhs.tv != 0xFF && fe_ty_is_untyped_int(rhs.ty) && !fe_ty_is_untyped_int(unified)) {
                fe_uf_unify_desc(st, rhs.tv, unified, st.pos);
            }
        }

        TypeDesc res_ty = fe_is_cmp_op(op) ? fe_ty_bool() : unified;
        if (!fe_is_cmp_op(op) && !fe_ty_is_int(unified) && unified.kind != FE_TY_UNKNOWN) {
            bool f64_arith = (unified.kind == FE_TY_F64) &&
                             (op == OP_ADD || op == OP_SUB || op == OP_MUL || op == OP_DIV);
            // Bitwise &, |, ^ also allowed on bool
            bool bool_bitop = (unified.kind == FE_TY_BOOL) &&
                              (op == OP_BIT_AND || op == OP_BIT_OR || op == OP_BIT_XOR);
            if (!f64_arith && !bool_bitop) {
                fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                return;
            }
        }
        op = fe_typed_bin_op(op, unified);

        uchar dst;
        if (uint(lhs.reg) >= floor_r) {
            dst = lhs.reg;
        } else if (uint(rhs.reg) >= floor_r) {
            dst = rhs.reg;
        } else {
            dst = fe_alloc_temp(st);
        }
        fe_emit(st, encode_insn(op, uint(dst), uint(lhs.reg), uint(rhs.reg), 0));
        val_stack[val_top - 1u] = fe_val_make(dst, res_ty, 0xFF, 0, 0, 0);
        st.temp_top = max(floor_r, uint(dst) + 1u);
    } else if (item.kind == FE_OPK_AND || item.kind == FE_OPK_OR) {
        if (val_top < 2u) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
        FeVal rhs = val_stack[val_top - 1u];
        uchar res = item.a;
        val_top--;
        fe_emit(st, encode_insn(OP_BOOL_NORM, uint(res), uint(rhs.reg), 0u, 0));
        fe_patch_jmp(st, item.aux, st.pc);
        uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
        val_stack[val_top - 1u] = fe_val_make(res, fe_ty_bool(), 0xFF, 0, 0, 0);
        st.temp_top = max(floor_r, uint(res) + 1u);
    }
}

// Helper: parse `field_name :` inside a struct literal, handling shorthand `Point { x, y }`.
// Returns field index (0..field_count-1) or -1 if shorthand was already stored (or error).
inline int fe_struct_lit_next_field(
    thread FeState& st,
    uint            sid,
    uchar           r_struct,
    thread bool&    did_shorthand
) {
    did_shorthand = false;
    if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_IDENT) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return -1;
    }
    uint fhash = st.tokens[st.pos].data;
    int fi = fe_find_field(st, sid, fhash);
    if (fi < 0) {
        fe_set_err(st, ERR_UNKNOWN_FIELD, st.pos);
        return -1;
    }
    uint ftok = st.pos;
    st.pos++; // consume field name
    if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_COLON) {
        st.pos++; // consume `:`
        return fi;
    }
    // Field init shorthand: `Point { x, y }` where local `x` exists.
    if (st.pos < st.end_tok && (st.tokens[st.pos].kind == TOK_COMMA || st.tokens[st.pos].kind == TOK_RBRACE)) {
        int li = fe_find_local(st, fhash);
        if (li < 0) {
            fe_set_err(st, ERR_UNKNOWN_VAR, ftok);
            return -1;
        }
        TypeDesc lty = fe_uf_resolve(st, st.local_tv[li]);
        uchar vreg = st.local_reg[li];
        if (st.local_in_mem[li] != 0) {
            uchar tmp = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(vreg), 0u, 0));
            vreg = tmp;
        }
        FieldDef fd = st.fields[st.structs[sid].field_start + uint(fi)];
        fe_store_typed(st, r_struct, fd.byte_offset, fd.ty, fe_val_make(vreg, lty, st.local_tv[li], 0, 0, 1), ftok);
        did_shorthand = true;
        return fi;
    }
    fe_set_err(st, ERR_SYNTAX, st.pos);
    return -1;
}

// Helper: look ahead from `[` at `st.pos` to determine if array literal is `[val; N]` or `[e0, e1, ...]`
// and compute its static element count `out_len`. Strictly forward-striding loop.
inline void fe_scan_array_lit(
    thread const FeState& st,
    uint                  lbrack_pos,
    thread uint&          out_is_repeat,
    thread uint&          out_len,
    thread uint&          out_err
) {
    out_is_repeat = 0u;
    out_len = 0u;
    out_err = ERR_NONE;

    uint p = lbrack_pos + 1u;
    if (p < st.end_tok && st.tokens[p].kind == TOK_RBRACKET) {
        out_len = 0u;
        return;
    }

    uint depth = 1u;
    uint count = 0u;
    bool has_elem = false;
    while (p < st.end_tok && depth > 0u) {
        uint k = st.tokens[p].kind;
        if (k == TOK_LBRACKET || k == TOK_LPAREN || k == TOK_LBRACE) {
            if (depth == 1u) has_elem = true;
            depth++;
        } else if (k == TOK_RBRACKET || k == TOK_RPAREN || k == TOK_RBRACE) {
            depth--;
            if (depth == 0u) {
                if (has_elem) count++;
                break;
            }
        } else if (depth == 1u && k == TOK_SEMI) {
            out_is_repeat = 1u;
            uint q = p + 1u;
            if (q < st.end_tok && fe_is_int_tok(st.tokens[q].kind)) {
                out_len = st.tokens[q].data;
            } else if (q < st.end_tok && st.tokens[q].kind == TOK_IDENT) {
                uint cid = fe_sym_lookup(st.const_sym_hashes, st.const_sym_ids, st.params.const_sym_mask, st.tokens[q].data);
                if (cid == 0xFFFFFFFFu || st.consts[cid].ty_kind == FE_TY_TYPE_ALIAS) { out_err = ERR_UNKNOWN_VAR; return; }
                out_len = st.consts[cid].val_lo;
            } else {
                out_err = ERR_SYNTAX;
            }
            return;
        } else if (depth == 1u && k == TOK_COMMA) {
            if (has_elem) count++;
            has_elem = false;
        } else if (depth == 1u) {
            has_elem = true;
        }
        p++;
    }
    out_len = count;
}

// Unified 100%-iterative Shunting-Yard expression parser & bytecode emitter.
