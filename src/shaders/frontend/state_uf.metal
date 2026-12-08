struct FeClosureDef {
    uint     name_hash;
    uint     param_count;
    uint     param_hashes[FE_MAX_CLOSURE_PARAMS];
    uchar    param_mut[FE_MAX_CLOSURE_PARAMS];
    TypeDesc param_tys[FE_MAX_CLOSURE_PARAMS];
    TypeDesc ret_ty;
    uint     body_start;
    uint     body_end;
    uint     is_block;
};

struct FeClRetFrame {
    uint     saved_pos;
    uint     saved_end_tok;
    uint     saved_local_count;
    uint     saved_nested_depth;
    uint     saved_stop_at_lbrace;
    TypeDesc ret_ty;
};

struct FeVal {
    uchar    reg;
    uchar    tv;        // 0xFF = none, else Union-Find node id
    uchar    is_fresh;  // 1 if freshly allocated aggregate temporary
    uchar    is_mut;    // 1 if mutable lvalue
    uchar    is_lval;   // 1 if local/lvalue
    uchar    pad0;
    uchar    pad1;
    uchar    pad2;
    TypeDesc ty;
};

struct FeOpItem {
    uint     kind;
    uint     prec;
    uchar    a;         // opcode / dst reg / struct_reg / arr_reg / enum_reg / want_mut
    uchar    b;         // arg_base / field_idx / cur_elem_idx / is_repeat
    uchar    c;         // arg_count / base_is_mut
    uchar    d;         // temp_floor
    uint     aux;       // callee_id / sid / vidx / jmp_pc / arr_len
    uint     aux2;      // alloca_pc
    TypeDesc ty;
};

struct FeCtrlFrame {
    uint  kind;
    uchar saved_locals;
    uchar is_tail;
    uchar target_reg;   // 0xFF = none
    uchar target_tv;    // 0xFF = none
    uchar expect_semi;
    uchar aux_reg;      // for loop var / match scrutinee reg
    uchar aux_reg2;     // for end reg / match tag reg
    uchar slot_reg;     // 0xFF = none, else stack slot for address-taken let-if/let-match
    uchar flags;        // bit 0: has_wildcard (match); bit 1: store_to_slot
    uint  loop_start_pc;
    uint  false_jmp_pc; // JZ patch for IF/WHILE/FOR/MATCH_ARM
    uint  aux_u32;      // match scrut_ty.kind / parent match idx
    uint  aux_u32_2;    // match enum_id
    uint  covered_mask; // bitmask of covered enum variants in match
};

struct FePatchItem {
    uint ctrl_idx;
    uint jmp_pc;
};

struct FeState {
    device const Token*      tokens;
    device const uint*       tok_hi32;
    device const FeFnHeader* fn_headers;
    device const TypeDesc*   fn_param_tys;
    device const uint*       fn_sym_hashes;
    device const uint*       fn_sym_ids;
    device const StructDef*  structs;
    device const FieldDef*   fields;
    device const uint*       struct_sym_hashes;
    device const uint*       struct_sym_ids;
    device const EnumDef*    enums;
    device const VariantDef* variants;
    device const uint*       enum_sym_hashes;
    device const uint*       enum_sym_ids;
    device const uint*       variant_sym_hashes;
    device const uint*       variant_sym_ids;
    device const ConstDef*   consts;
    device const uint*       const_sym_hashes;
    device const uint*       const_sym_ids;
    device const ImplHeader* impls;
    device const uint*       tok_rodata_off;
    device const uint*       tok_rodata_len;
    device ulong*            out_code;

    FeParams params;
    TypeDesc self_ty;
    TypeDesc ret_ty;
    TypeDesc hint_ty;
    uint     has_sret;
    uint     ret_byte_size;
    uchar    sret_reg;

    uint end_tok;
    uint code_base;
    uint code_cap;
    uint pc;
    uint pos;
    uint error_code;
    uint error_tok;

    uint  local_count;
    uint  temp_top;
    uint  pinned_temp_floor;
    uint  max_regs;
    uint  local_hash[FE_MAX_LOCALS];
    uchar local_reg[FE_MAX_LOCALS];
    uchar local_mut[FE_MAX_LOCALS];
    uchar local_in_mem[FE_MAX_LOCALS];
    uchar local_tv[FE_MAX_LOCALS];

    // Union-Find local type inference table
    uint     uf_count;
    uchar    uf_parent[FE_MAX_TY_VARS];
    TypeDesc uf_ty[FE_MAX_TY_VARS];

    // Address-taken local variable 512-bit O(1) bitset (pre-scanned once per function; never overflows!)
    uint addr_taken_bits[FE_ADDR_TAKEN_WORDS];

    // Local closures table (inline-evaluated with zero extra GPU passes and full local capture!)
    uint         closure_count;
    FeClosureDef closures[FE_MAX_CLOSURES];
};


struct FeExprCtx {
    FeOpItem     op_stack[FE_MAX_OP_STACK];
    FeVal        val_stack[FE_MAX_VAL_STACK];
    FeClRetFrame cl_stack[FE_MAX_CL_CALL_DEPTH];
    uint         op_top;
    uint         val_top;
    uint         cl_depth;
    uint         nested_depth;
    bool         expect_operand;
    bool         stop_at_lbrace;
};

struct FeCtrlCtx {
    FeCtrlFrame ctrl_stack[FE_MAX_CTRL_STACK];
    FePatchItem break_patches[FE_MAX_PATCHES];
    FePatchItem cont_patches[FE_MAX_PATCHES];
    FePatchItem if_end_patches[FE_MAX_PATCHES];
    uint        ctrl_top;
    uint        break_top;
    uint        cont_top;
    uint        if_end_top;
};

inline void fe_set_err(thread FeState& st, uint code, uint tok) {
    if (st.error_code == ERR_NONE) {
        st.error_code = code;
        st.error_tok = tok;
    }
}

inline void fe_emit(thread FeState& st, ulong insn) {
    if (st.error_code != ERR_NONE) return;
    if (st.pc >= st.code_cap) {
        fe_set_err(st, ERR_CODE_OVERFLOW, st.pos);
        return;
    }
    st.out_code[st.code_base + st.pc] = insn;
    st.pc++;
}

inline void fe_patch_imm(thread FeState& st, uint target_pc, int imm32) {
    if (st.error_code != ERR_NONE) return;
    ulong old = st.out_code[st.code_base + target_pc];
    st.out_code[st.code_base + target_pc] = (old & 0xFFFFFFFFUL) | (ulong(as_type<uint>(imm32)) << 32);
}

inline void fe_patch_jmp(thread FeState& st, uint jmp_pc, uint target_pc) {
    int rel = int(target_pc) - int(jmp_pc);
    fe_patch_imm(st, jmp_pc, rel);
}

inline void fe_patch_chain(thread FeState& st, uint head, uint target_pc) {
    uint cur = head;
    for (uint g = 0u; g < 1024u && cur != 0u; g++) {
        uint jpc = cur - 1u;
        uint prev_next = uint(st.out_code[st.code_base + jpc] >> 32);
        fe_patch_jmp(st, jpc, target_pc);
        cur = prev_next;
    }
}

inline uchar fe_alloc_temp(thread FeState& st) {
    if (st.temp_top >= FE_MAX_REGS) {
        fe_set_err(st, ERR_REG_OVERFLOW, st.pos);
        return 0;
    }
    uchar r = uchar(st.temp_top);
    st.temp_top++;
    if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;
    return r;
}

inline void fe_emit_const_i64(thread FeState& st, uchar dst, uint lo, uint hi) {
    int lo_s = as_type<int>(lo);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, lo_s));
    uint expected_hi = (lo_s < 0) ? 0xFFFFFFFFu : 0u;
    if (hi != expected_hi) {
        fe_emit(st, encode_insn(OP_LOAD_HI32, uint(dst), 0u, 0u, as_type<int>(hi)));
    }
}

// Copy `byte_size` bytes (multiple of 8) from `[src_ptr + src_off]` to `[dst_ptr + dst_off]`.
__attribute__((noinline))
static void fe_emit_memcpy_qwords(
    thread FeState& st,
    uchar           dst_ptr,
    uint            dst_off,
    uchar           src_ptr,
    uint            src_off,
    uint            byte_size
) {
    uint qwords = (byte_size + 7u) >> 3;
    if (qwords == 0u) qwords = 1u;
    uchar saved_top = uchar(st.temp_top);
    if (qwords <= 16u) {
        uchar tmp = fe_alloc_temp(st);
        for (uint q = 0u; q < qwords; q++) {
            int so = int(src_off + q * 8u);
            int doff = int(dst_off + q * 8u);
            fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(src_ptr), 0u, so));
            fe_emit(st, encode_insn(OP_STORE64, uint(dst_ptr), uint(tmp), 0u, doff));
        }
    } else {
        uchar r_sb = fe_alloc_temp(st);
        uchar r_db = fe_alloc_temp(st);
        uchar r_i  = fe_alloc_temp(st);
        uchar r_n  = fe_alloc_temp(st);
        uchar r_c  = fe_alloc_temp(st);
        uchar r_v  = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_sb), uint(src_ptr), 0u, int(src_off)));
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_db), uint(dst_ptr), 0u, int(dst_off)));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_n), 0u, 0u, int(qwords)));
        uint lpc = st.pc;
        fe_emit(st, encode_insn(OP_LT, uint(r_c), uint(r_i), uint(r_n), 0));
        uint exit_pc = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_c), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(r_v), uint(r_sb), uint(r_i), 0));
        fe_emit(st, encode_insn(OP_STORE_IDX64, uint(r_db), uint(r_i), uint(r_v), 0));
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
        fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lpc) - int(st.pc)));
        fe_patch_jmp(st, exit_pc, st.pc);
    }
    st.temp_top = uint(saved_top);
}

// Emit array bounds check: `if (ulong)idx >= (ulong)arr_len { OP_TRAP(TRAP_BOUNDS) }`.
inline void fe_emit_bounds_check(thread FeState& st, uchar idx_reg, uint arr_len) {
    fe_emit(st, encode_insn(OP_BOUNDS_CHK, uint(idx_reg), 0u, 1u, int(arr_len)));
}

// Emit runtime slice/str bounds check: `if (ulong)idx >= (ulong)len_reg { OP_TRAP(TRAP_BOUNDS) }`.
inline void fe_emit_bounds_check_reg(thread FeState& st, uchar idx_reg, uchar len_reg) {
    fe_emit(st, encode_insn(OP_BOUNDS_CHK, uint(idx_reg), uint(len_reg), 0u, 0));
}

// Emit sub-slice range check: `if start < 0 || end < start || end > base_len { OP_TRAP(TRAP_BOUNDS) }`.
inline void fe_emit_slice_range_check(
    thread FeState& st,
    uchar           start_reg,
    uchar           end_reg,
    uchar           base_len_reg
) {
    uchar saved_top = uchar(st.temp_top);
    uchar r_zero = fe_alloc_temp(st);
    uchar r_bad  = fe_alloc_temp(st);
    uchar r_t    = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_zero), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LT, uint(r_bad), uint(start_reg), uint(r_zero), 0));
    fe_emit(st, encode_insn(OP_LT, uint(r_t), uint(end_reg), uint(start_reg), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_bad), uint(r_bad), uint(r_t), 0));
    fe_emit(st, encode_insn(OP_GT, uint(r_t), uint(end_reg), uint(base_len_reg), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_bad), uint(r_bad), uint(r_t), 0));
    fe_emit(st, encode_insn(OP_JZ, uint(r_bad), 0u, 0u, 2));
    fe_emit(st, encode_insn(OP_TRAP, 0u, 0u, 0u, TRAP_BOUNDS));
    st.temp_top = uint(saved_top);
}

// --- Parallel Union-Find Type Inference Helpers (100% iterative, AGX-safe) ---

inline uchar fe_uf_new(thread FeState& st, TypeDesc ty) {
    if (st.uf_count >= FE_MAX_TY_VARS) {
        fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
        return 0;
    }
    uchar id = uchar(st.uf_count);
    st.uf_count++;
    st.uf_parent[id] = id;
    st.uf_ty[id] = ty;
    return id;
}

inline uchar fe_uf_find(thread FeState& st, uchar x) {
    uchar root = x;
    for (uint g = 0u; g < FE_MAX_TY_VARS; g++) {
        uchar p = st.uf_parent[root];
        if (p == root) break;
        root = p;
    }
    // Path compression (forward walk from x to root)
    uchar cur = x;
    for (uint g = 0u; g < FE_MAX_TY_VARS; g++) {
        uchar p = st.uf_parent[cur];
        if (p == root) break;
        st.uf_parent[cur] = root;
        cur = p;
    }
    return root;
}

inline TypeDesc fe_uf_resolve(thread FeState& st, uchar x) {
    if (x == 0xFF) return fe_ty_unknown();
    uchar r = fe_uf_find(st, x);
    return st.uf_ty[r];
}

// Non-recursive leaf unification helper (for tuple elements & simple types).
inline TypeDesc fe_unify_leaf(TypeDesc a, TypeDesc b, thread bool& ok) {
    ok = true;
    if (a.kind == FE_TY_UNKNOWN) return b;
    if (b.kind == FE_TY_UNKNOWN) return a;
    if (fe_ty_is_untyped_int(a) && fe_ty_is_int(b)) return b;
    if (fe_ty_is_untyped_int(b) && fe_ty_is_int(a)) return a;
    if (a.kind != b.kind) { ok = false; return a; }
    if (a.kind == FE_TY_STRUCT || a.kind == FE_TY_ENUM) {
        if (a.id != b.id) ok = false;
        return a;
    }
    if (a.kind == FE_TY_SLICE) {
        if ((a.flags & 0xFFu) != (b.flags & 0xFFu) || a.id != b.id) ok = false;
        return a;
    }
    if (a.kind == FE_TY_REF) {
        if ((a.flags & 0xFFFFu) != (b.flags & 0xFFFFu) || a.id != b.id || a.len != b.len) ok = false;
        return a;
    }
    return a;
}

// Unify two `TypeDesc` values; returns the unified `TypeDesc` or sets `ok = false` on mismatch.
__attribute__((noinline))
static TypeDesc fe_unify_types(TypeDesc a, TypeDesc b, thread bool& ok) {
    ok = true;
    if (a.kind == FE_TY_UNKNOWN) return b;
    if (b.kind == FE_TY_UNKNOWN) return a;

    // Untyped integer literals unify with any concrete integer type.
    if (fe_ty_is_untyped_int(a) && fe_ty_is_int(b)) return b;
    if (fe_ty_is_untyped_int(b) && fe_ty_is_int(a)) return a;

    if (a.kind != b.kind) {
        ok = false;
        return a;
    }
    if (a.kind == FE_TY_STRUCT || a.kind == FE_TY_ENUM) {
        if (a.id != b.id) { ok = false; }
        return a;
    }
    if (a.kind == FE_TY_ARRAY) {
        uint ek_a = a.flags & 0xFFu;
        uint ek_b = b.flags & 0xFFu;
        if (a.len != b.len || ek_a != ek_b || a.id != b.id) {
            ok = false;
        } else if ((ek_a == FE_TY_ARRAY || ek_a == FE_TY_TUPLE) && a.flags != b.flags) {
            ok = false;
        } else if (ek_a == FE_TY_SLICE && ((a.flags & 0xFFFFu) != (b.flags & 0xFFFFu))) {
            ok = false;
        } else if (ek_a == FE_TY_U32 && ((a.flags & FE_TY_FLAG_CHAR) != (b.flags & FE_TY_FLAG_CHAR))) {
            ok = false;
        }
        return a;
    }
    if (a.kind == FE_TY_SLICE) {
        uint ek_a = a.flags & 0xFFu;
        uint ek_b = b.flags & 0xFFu;
        if (ek_a != ek_b || a.id != b.id) {
            ok = false;
        } else if (ek_a == FE_TY_ARRAY && ((a.flags & ~FE_TY_FLAG_REF_MUT) != (b.flags & ~FE_TY_FLAG_REF_MUT))) {
            ok = false;
        } else if (ek_a == FE_TY_TUPLE && (a.len != b.len || (a.flags & ~FE_TY_FLAG_REF_MUT) != (b.flags & ~FE_TY_FLAG_REF_MUT))) {
            ok = false;
        } else if (ek_a == FE_TY_SLICE && ((a.flags & 0xFFFFu) != (b.flags & 0xFFFFu))) {
            ok = false;
        } else if (ek_a == FE_TY_U32 && ((a.flags & FE_TY_FLAG_CHAR) != (b.flags & FE_TY_FLAG_CHAR))) {
            ok = false;
        }
        return a;
    }
    if (a.kind == FE_TY_TUPLE) {
        if (a.len != b.len) {
            ok = false;
            return a;
        }
        TypeDesc out = fe_ty_make(FE_TY_TUPLE, 0u, a.len, 0u);
        for (uint i = 0u; i < a.len && i < FE_MAX_TUPLE_ELEMS; i++) {
            bool eok = false;
            TypeDesc em = fe_unify_leaf(fe_tuple_elem_ty(a, i), fe_tuple_elem_ty(b, i), eok);
            if (!eok) { ok = false; return a; }
            fe_tuple_set_elem(out, i, em);
        }
        return out;
    }
    if (a.kind == FE_TY_REF) {
        uint ik_a = a.flags & 0xFFFFu;
        uint ik_b = b.flags & 0xFFFFu;
        if (ik_a != ik_b || a.id != b.id || a.len != b.len) {
            ok = false;
        }
        if ((a.flags & 0xFFu) == FE_TY_TUPLE) {
            if ((a.flags >> 24) != (b.flags >> 24)) ok = false;
        }
        if ((a.flags & 0xFFu) == FE_TY_ARRAY && ((a.flags >> 8) & 0xFu) == FE_TY_TUPLE) {
            if ((a.flags & ~FE_TY_FLAG_REF_MUT) != (b.flags & ~FE_TY_FLAG_REF_MUT)) ok = false;
        }
        return a;
    }
    return a;
}

// Check whether `actual` can be assigned/passed to a slot expecting `expected`.
inline bool fe_check_assignable(TypeDesc expected, TypeDesc actual, thread TypeDesc& out_ty) {
    if (expected.kind == FE_TY_REF && actual.kind == FE_TY_REF) {
        bool exp_mut = fe_ty_is_mut_ref(expected);
        bool act_mut = fe_ty_is_mut_ref(actual);
        if (exp_mut && !act_mut) {
            out_ty = expected;
            return false; // cannot pass `&T` where `&mut T` is required
        }
        bool inner_ok = false;
        fe_unify_types(fe_ty_deref(expected), fe_ty_deref(actual), inner_ok);
        out_ty = expected;
        return inner_ok;
    }
    if (expected.kind == FE_TY_SLICE && actual.kind == FE_TY_SLICE) {
        bool exp_mut = fe_ty_is_mut_slice(expected);
        bool act_mut = fe_ty_is_mut_slice(actual);
        if (exp_mut && !act_mut) {
            out_ty = expected;
            return false; // cannot pass `&[T]` where `&mut [T]` is required
        }
        bool elem_ok = false;
        fe_unify_types(fe_ty_elem(expected), fe_ty_elem(actual), elem_ok);
        out_ty = expected;
        return elem_ok;
    }
    // Coercion: `&str` -> `&&str` (immutable borrow ergonomics for `HashMap<&str, V>::get("key")`)
    if (expected.kind == FE_TY_REF && (expected.flags & 0xFFu) == FE_TY_STR &&
        !fe_ty_is_mut_ref(expected) && actual.kind == FE_TY_STR) {
        out_ty = expected;
        return true;
    }
    // Coercion: `&[T; N]` -> `&[T]` and `&mut [T; N]` -> `&mut [T]` / `&[T]`
    if (expected.kind == FE_TY_SLICE && actual.kind == FE_TY_REF && (actual.flags & 0xFFu) == FE_TY_ARRAY) {
        bool exp_mut = fe_ty_is_mut_slice(expected);
        bool act_mut = fe_ty_is_mut_ref(actual);
        if (exp_mut && !act_mut) {
            out_ty = expected;
            return false;
        }
        bool elem_ok = false;
        fe_unify_types(fe_ty_elem(expected), fe_ty_elem(fe_ty_deref(actual)), elem_ok);
        out_ty = expected;
        return elem_ok;
    }
    bool ok = false;
    out_ty = fe_unify_types(expected, actual, ok);
    return ok;
}

inline bool fe_is_mut_mismatch(TypeDesc expected, TypeDesc actual) {
    if (expected.kind == FE_TY_REF && actual.kind == FE_TY_REF) {
        return fe_ty_is_mut_ref(expected) && !fe_ty_is_mut_ref(actual);
    }
    if (expected.kind == FE_TY_SLICE && actual.kind == FE_TY_SLICE) {
        return fe_ty_is_mut_slice(expected) && !fe_ty_is_mut_slice(actual);
    }
    if (expected.kind == FE_TY_SLICE && actual.kind == FE_TY_REF && (actual.flags & 0xFFu) == FE_TY_ARRAY) {
        return fe_ty_is_mut_slice(expected) && !fe_ty_is_mut_ref(actual);
    }
    return false;
}

inline TypeDesc fe_uf_unify_desc(thread FeState& st, uchar tv, TypeDesc ty, uint tok) {
    if (tv == 0xFF) return ty;
    uchar r = fe_uf_find(st, tv);
    TypeDesc cur = st.uf_ty[r];
    TypeDesc merged = cur;
    if (!fe_check_assignable(cur, ty, merged)) {
        if (fe_is_mut_mismatch(cur, ty)) {
            fe_set_err(st, ERR_IMMUTABLE_ASSIGN, tok);
        } else {
            fe_set_err(st, ERR_TYPE_MISMATCH, tok);
        }
        return cur;
    }
    st.uf_ty[r] = merged;
    return merged;
}

inline void fe_uf_union(thread FeState& st, uchar tv_a, uchar tv_b, uint tok) {
    if (tv_a == 0xFF || tv_b == 0xFF) return;
    uchar ra = fe_uf_find(st, tv_a);
    uchar rb = fe_uf_find(st, tv_b);
    if (ra == rb) return;
    bool ok = false;
    TypeDesc merged = fe_unify_types(st.uf_ty[ra], st.uf_ty[rb], ok);
    if (!ok) {
        fe_set_err(st, ERR_TYPE_MISMATCH, tok);
        return;
    }
    uchar root = (ra < rb) ? ra : rb;
    uchar child = (ra < rb) ? rb : ra;
    st.uf_parent[child] = root;
    st.uf_ty[root] = merged;
}

// Reclaim inner-scope Union-Find type variables on block/loop/match-arm exit.
// Sound because `fe_uf_union` enforces `uf_parent[x] <= x`, so no surviving outer
// `tv < max_live` can ever point to a reclaimed `tv >= max_live`.
inline void fe_reclaim_uf(thread FeState& st, thread const FeCtrlFrame* ctrl_stack, uint ctrl_top) {
    uint max_live = 0u;
    for (uint i = 0u; i < st.local_count; i++) {
        uchar tv = st.local_tv[i];
        if (tv != 0xFF && (uint(tv) + 1u) > max_live) max_live = uint(tv) + 1u;
    }
    for (uint i = 0u; i < ctrl_top; i++) {
        uchar tv = ctrl_stack[i].target_tv;
        if (tv != 0xFF && (uint(tv) + 1u) > max_live) max_live = uint(tv) + 1u;
    }
    if (max_live < st.uf_count) {
        st.uf_count = max_live;
    }
}

// Strictly forward-striding local lookup (finds latest shadowed local matching `hash`).
inline int fe_find_local(thread const FeState& st, uint hash) {
    int found = -1;
    for (uint i = 0u; i < st.local_count; i++) {
        if (st.local_hash[i] == hash) {
            found = int(i);
        }
    }
    return found;
}

// Strictly forward-striding closure lookup (finds latest shadowed closure matching `hash`).
inline int fe_find_closure(thread const FeState& st, uint hash) {
    int found = -1;
    for (uint i = 0u; i < st.closure_count; i++) {
        if (st.closures[i].name_hash == hash) {
            found = int(i);
        }
    }
    return found;
}

inline FeVal fe_val_make(uchar reg, TypeDesc ty, uchar tv, uchar is_fresh, uchar is_mut, uchar is_lval) {
    FeVal v;
    v.reg = reg;
    v.tv = tv;
    v.is_fresh = is_fresh;
    v.is_mut = is_mut;
    v.is_lval = is_lval;
    v.pad0 = 0;
    v.pad1 = 0;
    v.pad2 = 0;
    v.ty = ty;
    return v;
}

// Recognize exact FNV-1a hashes of the 13 runtime builtin intrinsics (zero symbol-table lookup!).
inline uint fe_lookup_builtin(uint hash) {
    if (hash == FE_HASH_BI_PRINT_I64)  return FE_BI_PRINT_I64;
    if (hash == FE_HASH_BI_WRITE_I64)  return FE_BI_WRITE_I64;
    if (hash == FE_HASH_BI_WRITE_STR)  return FE_BI_WRITE_STR;
    if (hash == FE_HASH_BI_WRITE_NL)   return FE_BI_WRITE_NL;
    if (hash == FE_HASH_BI_ALLOC)      return FE_BI_ALLOC;
    if (hash == FE_HASH_BI_REALLOC)    return FE_BI_REALLOC;
    if (hash == FE_HASH_BI_DEALLOC)    return FE_BI_DEALLOC;
    if (hash == FE_HASH_BI_EXIT)       return FE_BI_EXIT;
    if (hash == FE_HASH_BI_LOAD64)     return FE_BI_LOAD64;
    if (hash == FE_HASH_BI_STORE64)    return FE_BI_STORE64;
    if (hash == FE_HASH_BI_LOAD8)      return FE_BI_LOAD8;
    if (hash == FE_HASH_BI_STORE8)     return FE_BI_STORE8;
    if (hash == FE_HASH_BI_TRAP)       return FE_BI_TRAP;
    if (hash == FE_HASH_BI_MAKE_STR)   return FE_BI_MAKE_STR;
    if (hash == FE_HASH_BI_MAKE_BYTES) return FE_BI_MAKE_BYTES;
    if (hash == FE_HASH_BI_HASH_KEY)   return FE_BI_HASH_KEY;
    if (hash == FE_HASH_BI_SLOT_STORE) return FE_BI_SLOT_STORE;
    if (hash == FE_HASH_BI_SLOT_EQ)    return FE_BI_SLOT_EQ;
    if (hash == FE_HASH_BI_SLOT_CMP)   return FE_BI_SLOT_CMP;
    if (hash == FE_HASH_BI_RAW_REF)    return FE_BI_RAW_REF;
    if (hash == FE_HASH_BI_OPT_SOME_FROM_SLOT) return FE_BI_OPT_SOME_FROM_SLOT;
    if (hash == FE_HASH_BI_MEM_SWAP)   return FE_BI_MEM_SWAP;
    if (hash == FE_HASH_BI_MEM_REPLACE) return FE_BI_MEM_REPLACE;
    if (hash == FE_HASH_BI_CMP_MIN)    return FE_BI_MIN;
    if (hash == FE_HASH_BI_CMP_MAX)    return FE_BI_MAX;
    if (hash == FE_HASH_BI_FMT_PUSH)   return FE_BI_FMT_PUSH;
    if (hash == FE_HASH_BI_VEC_STRIDE) return FE_BI_VEC_STRIDE;
    if (hash == FE_HASH_BI_VEC_LOAD)   return FE_BI_VEC_LOAD;
    if (hash == FE_HASH_BI_VEC_STORE)  return FE_BI_VEC_STORE;
    if (hash == FE_HASH_BI_ENUM_AS_REF) return FE_BI_ENUM_AS_REF;
    return 0xFFFFFFFFu;
}

inline uint fe_builtin_arity(uint bi) {
    if (bi == FE_BI_WRITE_NL) return 0u;
    if (bi == FE_BI_PRINT_I64 || bi == FE_BI_WRITE_I64 || bi == FE_BI_ALLOC ||
        bi == FE_BI_DEALLOC || bi == FE_BI_EXIT || bi == FE_BI_TRAP || bi == FE_BI_F64_FROM_BITS ||
        bi == FE_BI_HASH_KEY || bi == FE_BI_RAW_REF ||
        bi == FE_BI_VEC_STRIDE || bi == FE_BI_ENUM_AS_REF) return 1u;
    if (bi == FE_BI_WRITE_STR || bi == FE_BI_LOAD64 || bi == FE_BI_LOAD8 ||
        bi == FE_BI_MAKE_STR || bi == FE_BI_MAKE_BYTES ||
        (bi >= FE_BI_WRAPPING_ADD && bi <= FE_BI_ROTR64) ||
        (bi >= FE_BI_MIN && bi <= FE_BI_CONTAINS) ||
        bi == FE_BI_SAT_ADD || bi == FE_BI_SAT_SUB || bi == FE_BI_SEQ_FILL || bi == FE_BI_SPLIT_AT ||
        bi == FE_BI_OPT_SOME_FROM_SLOT || bi == FE_BI_MEM_SWAP || bi == FE_BI_MEM_REPLACE ||
        (bi >= FE_BI_POW && bi <= FE_BI_STR_REPEAT) || bi == FE_BI_STR_SPLIT_ONCE ||
        bi == FE_BI_VEC_LOAD || bi == FE_BI_SEQ_ROTATE_LEFT || bi == FE_BI_SEQ_ROTATE_RIGHT) return 2u;
    if (bi == FE_BI_REALLOC || bi == FE_BI_STORE64 || bi == FE_BI_STORE8 ||
        bi == FE_BI_CLAMP || bi == FE_BI_SEQ_SWAP ||
        bi == FE_BI_SLOT_STORE || bi == FE_BI_SLOT_EQ || bi == FE_BI_SLOT_CMP || bi == FE_BI_FMADD ||
        bi == FE_BI_STR_REPLACE || bi == FE_BI_VEC_STORE) return 3u;
    return 0u;
}

inline bool fe_is_string_struct(thread const FeState& st, TypeDesc ty) {
    TypeDesc d = (ty.kind == FE_TY_REF) ? fe_ty_deref(ty) : ty;
    return (d.kind == FE_TY_STRUCT && d.id < st.params.num_structs &&
            st.structs[d.id].name_hash == FE_HASH_STRING);
}

// Detect `Vec<T>` / `VecI64` (`struct { ptr, len, cap }` with a `get` method) and return `T`.
inline TypeDesc fe_vec_elem_ty(thread const FeState& st, TypeDesc ty) {
    if (ty.kind != FE_TY_STRUCT || ty.id >= st.params.num_structs) return fe_ty_unknown();
    StructDef sd = st.structs[ty.id];
    if (sd.field_count != 3u) return fe_ty_unknown();
    if (st.fields[sd.field_start].name_hash != FE_HASH_PTR ||
        st.fields[sd.field_start + 1u].name_hash != FE_HASH_LEN) {
        return fe_ty_unknown();
    }
    uint mhash = fnv1a_combine(sd.name_hash, FE_HASH_GET);
    uint fid = fe_sym_lookup(st.fn_sym_hashes, st.fn_sym_ids, st.params.fn_sym_mask, mhash);
    if (fid == 0xFFFFFFFFu) return fe_ty_unknown();
    return st.fn_headers[fid].ret_ty;
}

// Extract `(ptr_reg, len_reg, is_u8_stride, elem_ty)` from `&str`, `String`, `&String`,
// `&[T]`, `[T; N]`, `&[T; N]`, `Vec<T>`, or `&Vec<T>`.
// Returns false if `ty` is not a supported scalar-element sequence.
inline bool fe_extract_seq_ptr_len(
    thread FeState&  st,
    uchar            val_reg,
    TypeDesc         ty,
    thread uchar&    out_ptr,
    thread uchar&    out_len,
    thread bool&     out_is_u8,
    thread TypeDesc& out_elem_ty
) {
    TypeDesc d = (ty.kind == FE_TY_REF) ? fe_ty_deref(ty) : ty;
    if (d.kind == FE_TY_STR || fe_is_string_struct(st, ty)) {
        out_ptr = fe_alloc_temp(st);
        out_len = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(out_ptr), uint(val_reg), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(out_len), uint(val_reg), 0u, 8));
        out_is_u8 = true;
        out_elem_ty = fe_ty_u8();
        return true;
    }
    if (d.kind == FE_TY_SLICE) {
        TypeDesc ety = fe_ty_elem(d);
        if (fe_ty_is_aggregate(ety)) return false;
        out_ptr = fe_alloc_temp(st);
        out_len = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(out_ptr), uint(val_reg), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(out_len), uint(val_reg), 0u, 8));
        out_is_u8 = (ety.kind == FE_TY_U8);
        out_elem_ty = ety;
        return true;
    }
    if (d.kind == FE_TY_ARRAY) {
        TypeDesc ety = fe_ty_elem(d);
        if (fe_ty_is_aggregate(ety)) return false;
        out_ptr = val_reg;
        out_len = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(out_len), 0u, 0u, int(d.len)));
        out_is_u8 = (ety.kind == FE_TY_U8);
        out_elem_ty = ety;
        return true;
    }
    if (d.kind == FE_TY_STRUCT) {
        TypeDesc vet = fe_vec_elem_ty(st, d);
        if (vet.kind != FE_TY_UNKNOWN && !fe_ty_is_aggregate(vet)) {
            out_ptr = fe_alloc_temp(st);
            out_len = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(out_ptr), uint(val_reg), 0u, 0));
            fe_emit(st, encode_insn(OP_LOAD64, uint(out_len), uint(val_reg), 0u, 8));
            // `Vec<T>` stores packed elements at `fe_elem_stride(T)` (1B for `Vec<u8>`, 8B for scalars)
            out_is_u8 = (vet.kind == FE_TY_U8);
            out_elem_ty = vet;
            return true;
        }
    }
    return false;
}

