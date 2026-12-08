__attribute__((noinline))
static uchar fe_emit_seq_eq(
    thread FeState& st,
    uchar           ptr1,
    uchar           len1,
    uchar           ptr2,
    uchar           len2,
    bool            is_u8_1,
    bool            is_u8_2,
    bool            is_f64,
    bool            is_ne
) {
    uchar r_res = fe_alloc_temp(st);
    uchar r_i   = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_e1  = fe_alloc_temp(st);
    uchar r_e2  = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(len1), uint(len2), 0));
    uint j_len_ne = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
    uint loop_pc = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_i), uint(len1), 0));
    uint j_matched = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(is_u8_1 ? OP_LOAD_IDX8 : OP_LOAD_IDX64, uint(r_e1), uint(ptr1), uint(r_i), 0));
    fe_emit(st, encode_insn(is_u8_2 ? OP_LOAD_IDX8 : OP_LOAD_IDX64, uint(r_e2), uint(ptr2), uint(r_i), 0));
    fe_emit(st, encode_insn(is_f64 ? OP_FEQ : OP_EQ, uint(r_cmp), uint(r_e1), uint(r_e2), 0));
    uint j_elem_ne = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(loop_pc) - int(st.pc)));
    fe_patch_jmp(st, j_matched, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, 1));
    fe_patch_jmp(st, j_len_ne, st.pc);
    fe_patch_jmp(st, j_elem_ne, st.pc);
    if (is_ne) {
        fe_emit(st, encode_insn(OP_NOT, uint(r_res), uint(r_res), 0u, 0));
    }
    return r_res;
}

struct FeEqFrame {
    TypeDesc ty;
    uchar    l_ptr;
    uchar    r_ptr;
    uchar    tag_reg;
    uchar    from_ref;
    uint     off;
    uint     idx;
    uint     sub_idx;
    uint     skip_jmp;
    uint     done_head;
    uint     saved_temp;
};

// Strictly iterative (AGX-safe, zero recursion) structural equality emitter for
// Tuples, Structs (named & tuple), Payload Enums (`Option`, `Result`, user enums),
// and arbitrary nested combinations up to depth 8 (including nested `&str`, `String`,
// `&[T]`, `[T; N]`, `Vec<T>`, `f64`, and `&T` fields).
__attribute__((noinline))
static uchar fe_emit_aggregate_eq(
    thread FeState& st,
    uchar           l_base,
    uchar           r_base,
    TypeDesc        root_ty,
    bool            is_ne,
    uint            tok
) {
    uchar r_res = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, 0));
    uint fail_head = 0u;

    FeEqFrame stack[8];
    uint sp = 1u;
    stack[0].ty = root_ty;
    stack[0].l_ptr = l_base;
    stack[0].r_ptr = r_base;
    stack[0].tag_reg = 0;
    stack[0].from_ref = 0;
    stack[0].off = 0u;
    stack[0].idx = 0u;
    stack[0].sub_idx = 0xFFFFFFFFu;
    stack[0].skip_jmp = 0xFFFFFFFFu;
    stack[0].done_head = 0u;
    stack[0].saved_temp = st.temp_top;

    for (uint step = 0u; step < 512u && sp > 0u && st.error_code == ERR_NONE; step++) {
        uint top = sp - 1u;
        FeEqFrame f = stack[top];
        TypeDesc ft = f.ty;

        if (ft.kind == FE_TY_UNIT) {
            sp--;
            st.temp_top = f.saved_temp;
            continue;
        }

        if (ft.kind == FE_TY_REF) {
            TypeDesc inner = fe_ty_deref(ft);
            uchar lp = fe_alloc_temp(st);
            uchar rp = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(lp), uint(f.l_ptr), 0u, int(f.off)));
            fe_emit(st, encode_insn(OP_LOAD64, uint(rp), uint(f.r_ptr), 0u, int(f.off)));
            stack[top].ty = inner;
            stack[top].l_ptr = lp;
            stack[top].r_ptr = rp;
            stack[top].off = 0u;
            stack[top].idx = 0u;
            stack[top].sub_idx = 0xFFFFFFFFu;
            stack[top].skip_jmp = 0xFFFFFFFFu;
            stack[top].done_head = 0u;
            stack[top].from_ref = 1;
            continue;
        }

        bool is_str_or_s = (ft.kind == FE_TY_STR || fe_is_string_struct(st, ft));
        TypeDesc vec_et = (ft.kind == FE_TY_STRUCT) ? fe_vec_elem_ty(st, ft) : fe_ty_unknown();
        bool is_seq_f = (is_str_or_s || ft.kind == FE_TY_SLICE || ft.kind == FE_TY_ARRAY ||
                         vec_et.kind != FE_TY_UNKNOWN);
        if (is_seq_f) {
            sp--;
            uchar p1 = 0, l1 = 0, p2 = 0, l2 = 0;
            bool is_u8 = false;
            bool is_f64 = false;
            if (ft.kind == FE_TY_ARRAY) {
                TypeDesc et = fe_ty_elem(ft);
                if (fe_ty_is_aggregate(et)) { fe_set_err(st, ERR_TYPE_MISMATCH, tok); break; }
                is_u8 = (et.kind == FE_TY_U8);
                is_f64 = (et.kind == FE_TY_F64);
                if (f.off == 0u) {
                    p1 = f.l_ptr;
                    p2 = f.r_ptr;
                } else {
                    p1 = fe_alloc_temp(st);
                    p2 = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_ADD_IMM, uint(p1), uint(f.l_ptr), 0u, int(f.off)));
                    fe_emit(st, encode_insn(OP_ADD_IMM, uint(p2), uint(f.r_ptr), 0u, int(f.off)));
                }
                l1 = fe_alloc_temp(st);
                l2 = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(l1), 0u, 0u, int(ft.len)));
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(l2), 0u, 0u, int(ft.len)));
            } else {
                if (is_str_or_s) {
                    is_u8 = true;
                } else if (ft.kind == FE_TY_SLICE) {
                    TypeDesc et = fe_ty_elem(ft);
                    if (fe_ty_is_aggregate(et)) { fe_set_err(st, ERR_TYPE_MISMATCH, tok); break; }
                    is_u8 = (et.kind == FE_TY_U8);
                    is_f64 = (et.kind == FE_TY_F64);
                } else {
                    if (fe_ty_is_aggregate(vec_et)) { fe_set_err(st, ERR_TYPE_MISMATCH, tok); break; }
                    is_u8 = (vec_et.kind == FE_TY_U8);
                    is_f64 = (vec_et.kind == FE_TY_F64);
                }
                p1 = fe_alloc_temp(st);
                l1 = fe_alloc_temp(st);
                p2 = fe_alloc_temp(st);
                l2 = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD64, uint(p1), uint(f.l_ptr), 0u, int(f.off)));
                fe_emit(st, encode_insn(OP_LOAD64, uint(l1), uint(f.l_ptr), 0u, int(f.off + 8u)));
                fe_emit(st, encode_insn(OP_LOAD64, uint(p2), uint(f.r_ptr), 0u, int(f.off)));
                fe_emit(st, encode_insn(OP_LOAD64, uint(l2), uint(f.r_ptr), 0u, int(f.off + 8u)));
            }
            uchar r_seq = fe_emit_seq_eq(st, p1, l1, p2, l2, is_u8, is_u8, is_f64, false);
            uint jpc = st.pc;
            fe_emit(st, encode_insn(OP_JZ, uint(r_seq), 0u, 0u, int(fail_head)));
            fail_head = jpc + 1u;
            st.temp_top = f.saved_temp;
            continue;
        }

        if (!fe_ty_is_aggregate(ft)) {
            sp--;
            uchar r_a = fe_alloc_temp(st);
            uchar r_b = fe_alloc_temp(st);
            uchar r_c = fe_alloc_temp(st);
            uint ld_op = (ft.kind == FE_TY_U8 && f.from_ref != 0) ? OP_LOAD8 : OP_LOAD64;
            fe_emit(st, encode_insn(ld_op, uint(r_a), uint(f.l_ptr), 0u, int(f.off)));
            fe_emit(st, encode_insn(ld_op, uint(r_b), uint(f.r_ptr), 0u, int(f.off)));
            uint cmp_op = (ft.kind == FE_TY_F64) ? OP_FEQ : OP_EQ;
            fe_emit(st, encode_insn(cmp_op, uint(r_c), uint(r_a), uint(r_b), 0));
            uint jpc = st.pc;
            fe_emit(st, encode_insn(OP_JZ, uint(r_c), 0u, 0u, int(fail_head)));
            fail_head = jpc + 1u;
            st.temp_top = f.saved_temp;
            continue;
        }

        if (ft.kind == FE_TY_TUPLE) {
            if (f.idx >= ft.len) {
                sp--;
                st.temp_top = f.saved_temp;
                continue;
            }
            if (sp >= 8u) { fe_set_err(st, ERR_STACK_OVERFLOW, tok); break; }
            uint fi = f.idx;
            stack[top].idx = fi + 1u;
            TypeDesc ety = fe_tuple_elem_ty(ft, fi);
            uint eoff = fe_tuple_elem_offset(ft, fi, st.structs, st.enums);
            stack[sp].ty = ety;
            stack[sp].l_ptr = f.l_ptr;
            stack[sp].r_ptr = f.r_ptr;
            stack[sp].tag_reg = 0;
            stack[sp].from_ref = 0;
            stack[sp].off = f.off + eoff;
            stack[sp].idx = 0u;
            stack[sp].sub_idx = 0xFFFFFFFFu;
            stack[sp].skip_jmp = 0xFFFFFFFFu;
            stack[sp].done_head = 0u;
            stack[sp].saved_temp = st.temp_top;
            sp++;
            continue;
        }

        if (ft.kind == FE_TY_STRUCT) {
            StructDef sd = st.structs[ft.id];
            if (f.idx >= sd.field_count) {
                sp--;
                st.temp_top = f.saved_temp;
                continue;
            }
            if (sp >= 8u) { fe_set_err(st, ERR_STACK_OVERFLOW, tok); break; }
            uint fi = f.idx;
            stack[top].idx = fi + 1u;
            FieldDef fd = st.fields[sd.field_start + fi];
            stack[sp].ty = fd.ty;
            stack[sp].l_ptr = f.l_ptr;
            stack[sp].r_ptr = f.r_ptr;
            stack[sp].tag_reg = 0;
            stack[sp].from_ref = 0;
            stack[sp].off = f.off + fd.byte_offset;
            stack[sp].idx = 0u;
            stack[sp].sub_idx = 0xFFFFFFFFu;
            stack[sp].skip_jmp = 0xFFFFFFFFu;
            stack[sp].done_head = 0u;
            stack[sp].saved_temp = st.temp_top;
            sp++;
            continue;
        }

        if (ft.kind == FE_TY_ENUM) {
            EnumDef ed = st.enums[ft.id];
            if (f.sub_idx == 0xFFFFFFFFu) {
                // First visit: compare enum tags at `[ptr + f.off]`
                uchar r_lt = fe_alloc_temp(st);
                uchar r_rt = fe_alloc_temp(st);
                uchar r_c  = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD64, uint(r_lt), uint(f.l_ptr), 0u, int(f.off)));
                fe_emit(st, encode_insn(OP_LOAD64, uint(r_rt), uint(f.r_ptr), 0u, int(f.off)));
                fe_emit(st, encode_insn(OP_EQ, uint(r_c), uint(r_lt), uint(r_rt), 0));
                uint jpc = st.pc;
                fe_emit(st, encode_insn(OP_JZ, uint(r_c), 0u, 0u, int(fail_head)));
                fail_head = jpc + 1u;
                st.temp_top = uint(r_lt) + 1u;
                stack[top].tag_reg = r_lt;
                stack[top].sub_idx = 0u;
                continue;
            }
            if (f.skip_jmp == 0xFFFFFFFFu) {
                // Find next variant with payload fields
                uint vi = f.idx;
                while (vi < ed.variant_count && st.variants[ed.variant_start + vi].field_count == 0u) {
                    vi++;
                }
                if (vi >= ed.variant_count) {
                    fe_patch_chain(st, f.done_head, st.pc);
                    sp--;
                    st.temp_top = f.saved_temp;
                    continue;
                }
                VariantDef vd = st.variants[ed.variant_start + vi];
                uchar r_vt = fe_alloc_temp(st);
                uchar r_vc = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_vt), 0u, 0u, int(vd.tag)));
                fe_emit(st, encode_insn(OP_EQ, uint(r_vc), uint(f.tag_reg), uint(r_vt), 0));
                uint sjmp = st.pc;
                fe_emit(st, encode_insn(OP_JZ, uint(r_vc), 0u, 0u, 0));
                st.temp_top = uint(f.tag_reg) + 1u;
                stack[top].idx = vi;
                stack[top].skip_jmp = sjmp;
                stack[top].sub_idx = 0u;
                continue;
            }
            VariantDef vd = st.variants[ed.variant_start + f.idx];
            if (f.sub_idx < vd.field_count) {
                if (sp >= 8u) { fe_set_err(st, ERR_STACK_OVERFLOW, tok); break; }
                uint fi = f.sub_idx;
                stack[top].sub_idx = fi + 1u;
                stack[sp].ty = vd.field_tys[fi];
                stack[sp].l_ptr = f.l_ptr;
                stack[sp].r_ptr = f.r_ptr;
                stack[sp].tag_reg = 0;
                stack[sp].from_ref = 0;
                stack[sp].off = f.off + vd.field_offsets[fi];
                stack[sp].idx = 0u;
                stack[sp].sub_idx = 0xFFFFFFFFu;
                stack[sp].skip_jmp = 0xFFFFFFFFu;
                stack[sp].done_head = 0u;
                stack[sp].saved_temp = st.temp_top;
                sp++;
                continue;
            }
            // All payload fields of variant `f.idx` matched -> jump past remaining variants
            uint dpc = st.pc;
            fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(stack[top].done_head)));
            stack[top].done_head = dpc + 1u;
            fe_patch_jmp(st, f.skip_jmp, st.pc);
            stack[top].skip_jmp = 0xFFFFFFFFu;
            stack[top].idx = f.idx + 1u;
            stack[top].sub_idx = 0u;
            continue;
        }

        fe_set_err(st, ERR_TYPE_MISMATCH, tok);
        break;
    }

    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, 1));
    fe_patch_chain(st, fail_head, st.pc);
    if (is_ne) {
        fe_emit(st, encode_insn(OP_NOT, uint(r_res), uint(r_res), 0u, 0));
    }
    return r_res;
}

// Element-wise sequence equality for aggregate-element sequences (`Vec<Point>`, `Vec<(i64, i64)>`,
// `Vec<&str>`, `Vec<String>`, `Vec<Option<i64>>`, `&[Point]`, `&[(i64, i64)]`, `[Point; N]`).
__attribute__((noinline))
static uchar fe_emit_agg_seq_eq(
    thread FeState& st,
    uchar           p1,
    uchar           l1,
    uchar           p2,
    uchar           l2,
    TypeDesc        elem_ty,
    bool            is_ne,
    uint            tok
) {
    uchar r_res = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_i   = fe_alloc_temp(st);
    uchar r_sz  = fe_alloc_temp(st);
    uchar r_off = fe_alloc_temp(st);
    uchar r_e1  = fe_alloc_temp(st);
    uchar r_e2  = fe_alloc_temp(st);
    uint esz = fe_elem_stride(elem_ty, st.structs, st.enums);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, is_ne ? 1 : 0));
    fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(l1), uint(l2), 0));
    uint j_len_ne = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
    uint loop_pc = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_i), uint(l1), 0));
    uint j_all_eq = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(r_i), uint(r_sz), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_e1), uint(p1), uint(r_off), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_e2), uint(p2), uint(r_off), 0));
    uint saved_top = st.temp_top;
    uchar r_eeq = fe_emit_aggregate_eq(st, r_e1, r_e2, elem_ty, false, tok);
    uint j_elem_ne = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_eeq), 0u, 0u, 0));
    st.temp_top = saved_top;
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(loop_pc) - int(st.pc)));
    fe_patch_jmp(st, j_all_eq, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, is_ne ? 0 : 1));
    fe_patch_jmp(st, j_len_ne, st.pc);
    fe_patch_jmp(st, j_elem_ne, st.pc);
    return r_res;
}

// Zero-allocation ASCII whitespace trim on `&str` / `String`:
// mode: 0 = trim(), 1 = trim_start(), 2 = trim_end(). Returns fresh 16B `&str` fat pointer.
__attribute__((noinline))
static uchar fe_emit_str_trim(
    thread FeState& st,
    uchar           src_reg,
    uint            mode
) {
    uchar r_ptr   = fe_alloc_temp(st);
    uchar r_end   = fe_alloc_temp(st);
    uchar r_start = fe_alloc_temp(st);
    uchar r_cmp   = fe_alloc_temp(st);
    uchar r_b     = fe_alloc_temp(st);
    uchar r_t1    = fe_alloc_temp(st);
    uchar r_t2    = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(src_reg), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_end), uint(src_reg), 0u, 8));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_start), 0u, 0u, 0));

    if (mode == 0u || mode == 1u) {
        uint lp1 = st.pc;
        fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_start), uint(r_end), 0));
        uint j1_done = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b), uint(r_ptr), uint(r_start), 0));
        // ASCII whitespace: ' '(32) or 9..=13 (\t, \n, \x0B, \x0C, \r)
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_t2), 0u, 0u, 32));
        fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_b), uint(r_t2), 0));
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_t1), uint(r_b), 0u, -9));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_t2), 0u, 0u, 4));
        fe_emit(st, encode_insn(OP_ULE, uint(r_t1), uint(r_t1), uint(r_t2), 0));
        fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cmp), uint(r_cmp), uint(r_t1), 0));
        uint j1_stop = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_start), uint(r_start), 0u, 1));
        fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lp1) - int(st.pc)));
        fe_patch_jmp(st, j1_done, st.pc);
        fe_patch_jmp(st, j1_stop, st.pc);
    }

    if (mode == 0u || mode == 2u) {
        uint lp2 = st.pc;
        fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_start), uint(r_end), 0));
        uint j2_done = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_t1), uint(r_end), 0u, -1));
        fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b), uint(r_ptr), uint(r_t1), 0));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_t2), 0u, 0u, 32));
        fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_b), uint(r_t2), 0));
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_t1), uint(r_b), 0u, -9));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_t2), 0u, 0u, 4));
        fe_emit(st, encode_insn(OP_ULE, uint(r_t1), uint(r_t1), uint(r_t2), 0));
        fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cmp), uint(r_cmp), uint(r_t1), 0));
        uint j2_stop = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_end), uint(r_end), 0u, -1));
        fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lp2) - int(st.pc)));
        fe_patch_jmp(st, j2_done, st.pc);
        fe_patch_jmp(st, j2_stop, st.pc);
    }

    fe_emit(st, encode_insn(OP_ADD, uint(r_ptr), uint(r_ptr), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_end), uint(r_end), uint(r_start), 0));
    uchar r_fat = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_ALLOCA, uint(r_fat), 0u, 0u, 16));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_ptr), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_end), 0u, 8));
    return r_fat;
}

// Check if all bytes in `(ptr, len)` are valid 7-bit ASCII (`b < 128`).
__attribute__((noinline))
static uchar fe_emit_is_ascii(
    thread FeState& st,
    uchar           r_ptr,
    uchar           r_len
) {
    uchar r_res = fe_alloc_temp(st);
    uchar r_i   = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_b   = fe_alloc_temp(st);
    uchar r_128 = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_128), 0u, 0u, 128));
    uint lp = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_i), uint(r_len), 0));
    uint j_ok = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b), uint(r_ptr), uint(r_i), 0));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_b), uint(r_128), 0));
    uint j_fail = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lp) - int(st.pc)));
    fe_patch_jmp(st, j_ok, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, 1));
    fe_patch_jmp(st, j_fail, st.pc);
    return r_res;
}

// Bounds-checked `split_at(mid)` / `split_at_mut(mid)`: allocates 32B tuple
// `(fat_left, fat_right)` into `dst` where `hdr_reg` holds `[ptr, len]`.
__attribute__((noinline))
static void fe_emit_split_at(
    thread FeState& st,
    uchar           dst,
    uchar           hdr_reg,
    uchar           mid_reg,
    uint            esz
) {
    uchar r_ptr   = fe_alloc_temp(st);
    uchar r_len   = fe_alloc_temp(st);
    uchar r_ok    = fe_alloc_temp(st);
    uchar r_rptr  = fe_alloc_temp(st);
    uchar r_rlen  = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(hdr_reg), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(hdr_reg), 0u, 8));
    // Bounds check: `mid <=u len` else trap(1)
    fe_emit(st, encode_insn(OP_ULE, uint(r_ok), uint(mid_reg), uint(r_len), 0));
    uint j_ok = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_ok), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_TRAP, 0u, 0u, 0u, 1));
    fe_patch_jmp(st, j_ok, st.pc);

    if (esz == 1u) {
        fe_emit(st, encode_insn(OP_ADD, uint(r_rptr), uint(r_ptr), uint(mid_reg), 0));
    } else {
        uchar r_sz  = fe_alloc_temp(st);
        uchar r_off = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
        fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(mid_reg), uint(r_sz), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(r_rptr), uint(r_ptr), uint(r_off), 0));
    }
    fe_emit(st, encode_insn(OP_SUB, uint(r_rlen), uint(r_len), uint(mid_reg), 0));

    fe_emit(st, encode_insn(OP_ALLOCA, uint(dst), 0u, 0u, 32));
    fe_emit(st, encode_insn(OP_STORE64, uint(dst), uint(r_ptr), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(dst), uint(mid_reg), 0u, 8));
    fe_emit(st, encode_insn(OP_STORE64, uint(dst), uint(r_rptr), 0u, 16));
    fe_emit(st, encode_insn(OP_STORE64, uint(dst), uint(r_rlen), 0u, 24));
}

// 64-bit hash for `HashMap<K, V>` / `HashSet<K>` keys:
//   - `&str`, `String`, `&[u8]`, `[u8; N]`: FNV-1a 64-bit over bytes + avalanche
//   - Scalars (`i64`, `u64`, `i32`, `u32`, `u8`, `bool`, `char`, `f64`): SplitMix64 finalizer
//   - Value aggregates (tuples, structs, enums): FNV-1a 64-bit over inline qwords + avalanche
__attribute__((noinline))
static void fe_emit_hash_key(
    thread FeState& st,
    uchar           dst,
    uchar           val_reg,
    TypeDesc        val_ty
) {
    TypeDesc d = (val_ty.kind == FE_TY_REF) ? fe_ty_deref(val_ty) : val_ty;
    bool is_bytes = (d.kind == FE_TY_STR || fe_is_string_struct(st, val_ty) ||
                     ((d.kind == FE_TY_SLICE || d.kind == FE_TY_ARRAY) && fe_ty_elem(d).kind == FE_TY_U8));
    if (is_bytes) {
        uchar r_ptr = 0, r_len = 0;
        bool is_u8 = true;
        TypeDesc et = fe_ty_u8();
        fe_extract_seq_ptr_len(st, val_reg, val_ty, r_ptr, r_len, is_u8, et);
        uchar r_h     = fe_alloc_temp(st);
        uchar r_prime = fe_alloc_temp(st);
        uchar r_i     = fe_alloc_temp(st);
        uchar r_cmp   = fe_alloc_temp(st);
        uchar r_b     = fe_alloc_temp(st);
        uchar r_sh    = fe_alloc_temp(st);
        fe_emit_const_i64(st, r_h, 0x84222325u, 0xcbf29ce4u);
        fe_emit_const_i64(st, r_prime, 0x000001b3u, 0x00000100u);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
        uint lp = st.pc;
        fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_i), uint(r_len), 0));
        uint j_end = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b), uint(r_ptr), uint(r_i), 0));
        fe_emit(st, encode_insn(OP_BIT_XOR, uint(r_h), uint(r_h), uint(r_b), 0));
        fe_emit(st, encode_insn(OP_MUL, uint(r_h), uint(r_h), uint(r_prime), 0));
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
        fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lp) - int(st.pc)));
        fe_patch_jmp(st, j_end, st.pc);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sh), 0u, 0u, 33));
        fe_emit(st, encode_insn(OP_LSHR, uint(r_b), uint(r_h), uint(r_sh), 0));
        fe_emit(st, encode_insn(OP_BIT_XOR, uint(dst), uint(r_h), uint(r_b), 0));
        return;
    }

    if (fe_ty_is_aggregate(d)) {
        uint sz = fe_type_byte_size(d, st.structs, st.enums);
        uint nq = (sz + 7u) / 8u;
        if (nq > 8u) nq = 8u;
        uchar r_h     = fe_alloc_temp(st);
        uchar r_prime = fe_alloc_temp(st);
        uchar r_q     = fe_alloc_temp(st);
        uchar r_sh    = fe_alloc_temp(st);
        fe_emit_const_i64(st, r_h, 0x84222325u, 0xcbf29ce4u);
        fe_emit_const_i64(st, r_prime, 0x000001b3u, 0x00000100u);
        for (uint qi = 0u; qi < nq; qi++) {
            fe_emit(st, encode_insn(OP_LOAD64, uint(r_q), uint(val_reg), 0u, int(qi * 8u)));
            fe_emit(st, encode_insn(OP_BIT_XOR, uint(r_h), uint(r_h), uint(r_q), 0));
            fe_emit(st, encode_insn(OP_MUL, uint(r_h), uint(r_h), uint(r_prime), 0));
        }
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sh), 0u, 0u, 33));
        fe_emit(st, encode_insn(OP_LSHR, uint(r_q), uint(r_h), uint(r_sh), 0));
        fe_emit(st, encode_insn(OP_BIT_XOR, uint(dst), uint(r_h), uint(r_q), 0));
        return;
    }

    // Scalar key: SplitMix64 finalizer
    uchar r_h  = fe_alloc_temp(st);
    uchar r_t  = fe_alloc_temp(st);
    uchar r_c  = fe_alloc_temp(st);
    uchar r_sh = fe_alloc_temp(st);
    if (val_ty.kind == FE_TY_REF) {
        uint ld_op = (d.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64;
        fe_emit(st, encode_insn(ld_op, uint(r_h), uint(val_reg), 0u, 0));
    } else {
        fe_emit(st, encode_insn(OP_MOV, uint(r_h), uint(val_reg), 0u, 0));
    }
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sh), 0u, 0u, 33));
    fe_emit(st, encode_insn(OP_LSHR, uint(r_t), uint(r_h), uint(r_sh), 0));
    fe_emit(st, encode_insn(OP_BIT_XOR, uint(r_h), uint(r_h), uint(r_t), 0));
    fe_emit_const_i64(st, r_c, 0xed558ccdu, 0xff51afd7u);
    fe_emit(st, encode_insn(OP_MUL, uint(r_h), uint(r_h), uint(r_c), 0));
    fe_emit(st, encode_insn(OP_LSHR, uint(r_t), uint(r_h), uint(r_sh), 0));
    fe_emit(st, encode_insn(OP_BIT_XOR, uint(r_h), uint(r_h), uint(r_t), 0));
    fe_emit_const_i64(st, r_c, 0x1a85ec53u, 0xc4ceb9feu);
    fe_emit(st, encode_insn(OP_MUL, uint(r_h), uint(r_h), uint(r_c), 0));
    fe_emit(st, encode_insn(OP_LSHR, uint(r_t), uint(r_h), uint(r_sh), 0));
    fe_emit(st, encode_insn(OP_BIT_XOR, uint(dst), uint(r_h), uint(r_t), 0));
}

// Convert `Option<&T>` / `Option<&mut T>` into `Option<T>` for `.copied()` / `.cloned()`.
__attribute__((noinline))
static FeVal fe_emit_option_copied(
    thread FeState& st,
    uchar           obj_reg,
    uint            src_eid,
    uint            tok
) {
    EnumDef src_ed = st.enums[src_eid];
    if (src_ed.variant_count != 2u) {
        fe_set_err(st, ERR_TYPE_MISMATCH, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    uint src_none_idx = 0xFFFFFFFFu;
    uint src_some_idx = 0xFFFFFFFFu;
    for (uint vi = 0u; vi < 2u; vi++) {
        VariantDef vd = st.variants[src_ed.variant_start + vi];
        if (vd.name_hash == FE_HASH_NONE && vd.field_count == 0u) src_none_idx = src_ed.variant_start + vi;
        if (vd.name_hash == FE_HASH_SOME && vd.field_count == 1u) src_some_idx = src_ed.variant_start + vi;
    }
    if (src_none_idx == 0xFFFFFFFFu || src_some_idx == 0xFFFFFFFFu) {
        fe_set_err(st, ERR_TYPE_MISMATCH, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    VariantDef src_some = st.variants[src_some_idx];
    if (src_some.field_tys[0].kind != FE_TY_REF) {
        fe_set_err(st, ERR_TYPE_MISMATCH, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    TypeDesc inner = fe_ty_deref(src_some.field_tys[0]);

    // Locate target `Option<inner>` enum in `st.enums[]`.
    uint dst_eid = 0xFFFFFFFFu;
    uint dst_none_idx = 0xFFFFFFFFu;
    uint dst_some_idx = 0xFFFFFFFFu;
    for (uint ei = 0u; ei < st.params.num_enums; ei++) {
        EnumDef cand = st.enums[ei];
        if (cand.variant_count != 2u) continue;
        uint c_none = 0xFFFFFFFFu;
        uint c_some = 0xFFFFFFFFu;
        for (uint vi = 0u; vi < 2u; vi++) {
            VariantDef vd = st.variants[cand.variant_start + vi];
            if (vd.name_hash == FE_HASH_NONE && vd.field_count == 0u) c_none = cand.variant_start + vi;
            if (vd.name_hash == FE_HASH_SOME && vd.field_count == 1u) c_some = cand.variant_start + vi;
        }
        if (c_none == 0xFFFFFFFFu || c_some == 0xFFFFFFFFu) continue;
        TypeDesc cty = st.variants[c_some].field_tys[0];
        bool uok = false;
        fe_unify_types(cty, inner, uok);
        if (uok && cty.kind == inner.kind) {
            dst_eid = ei;
            dst_none_idx = c_none;
            dst_some_idx = c_some;
            break;
        }
    }
    if (dst_eid == 0xFFFFFFFFu) {
        fe_set_err(st, ERR_UNKNOWN_TYPE, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }

    EnumDef dst_ed = st.enums[dst_eid];
    VariantDef dst_none = st.variants[dst_none_idx];
    VariantDef dst_some = st.variants[dst_some_idx];

    uchar r_out = fe_alloc_temp(st);
    uchar r_tag = fe_alloc_temp(st);
    uchar r_exp = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_ALLOCA, uint(r_out), 0u, 0u, int(dst_ed.byte_size)));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_exp), 0u, 0u, int(dst_none.tag)));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_out), uint(r_exp), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_tag), uint(obj_reg), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_exp), 0u, 0u, int(src_some.tag)));
    fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_tag), uint(r_exp), 0));
    uint j_none = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_exp), 0u, 0u, int(dst_some.tag)));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_out), uint(r_exp), 0u, 0));
    uchar r_ptr = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(obj_reg), 0u, int(src_some.field_offsets[0])));
    if (fe_ty_is_aggregate(inner)) {
        uint sz = fe_type_byte_size(inner, st.structs, st.enums);
        fe_emit_memcpy_qwords(st, r_out, dst_some.field_offsets[0], r_ptr, 0u, sz);
    } else {
        uchar r_val = fe_alloc_temp(st);
        uint ld_op = (inner.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64;
        fe_emit(st, encode_insn(ld_op, uint(r_val), uint(r_ptr), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_out), uint(r_val), 0u, int(dst_some.field_offsets[0])));
    }
    fe_patch_jmp(st, j_none, st.pc);
    return fe_val_make(r_out, fe_ty_make(FE_TY_ENUM, dst_eid, 0u, 0u), 0xFF, 1, 0, 0);
}

// `std::mem::swap(&mut a, &mut b)` and `std::mem::replace(&mut dst, src)` for ANY type `T`.
__attribute__((noinline))
static FeVal fe_emit_mem_swap_or_replace(
    thread FeState& st,
    uchar           call_dst,
    uchar           arg_base,
    TypeDesc        arg0_ty,
    bool            is_replace,
    uint            tok
) {
    if (arg0_ty.kind != FE_TY_REF || !fe_ty_is_mut_ref(arg0_ty)) {
        fe_set_err(st, (arg0_ty.kind == FE_TY_REF) ? ERR_IMMUTABLE_ASSIGN : ERR_TYPE_MISMATCH, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    TypeDesc inner = fe_ty_deref(arg0_ty);
    uchar r_a = arg_base;
    uchar r_b = uchar(uint(arg_base) + 1u);
    if (is_replace) {
        if (fe_ty_is_aggregate(inner)) {
            uint sz = fe_type_byte_size(inner, st.structs, st.enums);
            fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, int(sz)));
            fe_emit_memcpy_qwords(st, call_dst, 0u, r_a, 0u, sz);
            fe_emit_memcpy_qwords(st, r_a, 0u, r_b, 0u, sz);
            return fe_val_make(call_dst, inner, 0xFF, 1, 0, 0);
        } else {
            uint ld_op = (inner.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64;
            uint st_op = (inner.kind == FE_TY_U8) ? OP_STORE8 : OP_STORE64;
            fe_emit(st, encode_insn(ld_op, uint(call_dst), uint(r_a), 0u, 0));
            fe_emit(st, encode_insn(st_op, uint(r_a), uint(r_b), 0u, 0));
            return fe_val_make(call_dst, inner, 0xFF, 0, 0, 0);
        }
    } else {
        if (fe_ty_is_aggregate(inner)) {
            uint sz = fe_type_byte_size(inner, st.structs, st.enums);
            uchar r_tmp = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_ALLOCA, uint(r_tmp), 0u, 0u, int(sz)));
            fe_emit_memcpy_qwords(st, r_tmp, 0u, r_a, 0u, sz);
            fe_emit_memcpy_qwords(st, r_a, 0u, r_b, 0u, sz);
            fe_emit_memcpy_qwords(st, r_b, 0u, r_tmp, 0u, sz);
        } else {
            uint ld_op = (inner.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64;
            uint st_op = (inner.kind == FE_TY_U8) ? OP_STORE8 : OP_STORE64;
            uchar r_t1 = fe_alloc_temp(st);
            uchar r_t2 = fe_alloc_temp(st);
            fe_emit(st, encode_insn(ld_op, uint(r_t1), uint(r_a), 0u, 0));
            fe_emit(st, encode_insn(ld_op, uint(r_t2), uint(r_b), 0u, 0));
            fe_emit(st, encode_insn(st_op, uint(r_a), uint(r_t2), 0u, 0));
            fe_emit(st, encode_insn(st_op, uint(r_b), uint(r_t1), 0u, 0));
        }
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 0));
        return fe_val_make(call_dst, fe_ty_unit(), 0xFF, 0, 0, 0);
    }
}
