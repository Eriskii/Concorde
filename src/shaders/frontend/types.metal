// --- TypeDesc & Symbol-Table Inline Helpers ---

inline TypeDesc fe_ty_make(uint kind, uint id, uint len, uint flags) {
    TypeDesc t;
    t.kind = kind;
    t.id = id;
    t.len = len;
    t.flags = flags;
    return t;
}

inline TypeDesc fe_ty_unknown() { return fe_ty_make(FE_TY_UNKNOWN, 0u, 0u, 0u); }
inline TypeDesc fe_ty_i64()     { return fe_ty_make(FE_TY_I64, 0u, 0u, 0u); }
inline TypeDesc fe_ty_u8()      { return fe_ty_make(FE_TY_U8, 0u, 0u, 0u); }
inline TypeDesc fe_ty_u8_lit()  { return fe_ty_make(FE_TY_U8, 0u, 0u, FE_TY_FLAG_UNTYPED_INT); }
inline TypeDesc fe_ty_int_lit() { return fe_ty_make(FE_TY_I64, 0u, 0u, FE_TY_FLAG_UNTYPED_INT); }
inline TypeDesc fe_ty_bool()    { return fe_ty_make(FE_TY_BOOL, 0u, 0u, 0u); }
inline TypeDesc fe_ty_unit()    { return fe_ty_make(FE_TY_UNIT, 0u, 0u, 0u); }
inline TypeDesc fe_ty_str()     { return fe_ty_make(FE_TY_STR, 0u, 0u, 0u); }
inline TypeDesc fe_ty_f64()     { return fe_ty_make(FE_TY_F64, 0u, 0u, 0u); }
inline TypeDesc fe_ty_char()    { return fe_ty_make(FE_TY_U32, 0u, 0u, FE_TY_FLAG_CHAR); }
inline bool fe_ty_is_char(TypeDesc t) { return t.kind == FE_TY_U32 && ((t.flags & FE_TY_FLAG_CHAR) != 0u); }

inline bool fe_ty_is_int(TypeDesc t) {
    return t.kind == FE_TY_I64 || t.kind == FE_TY_U64 ||
           t.kind == FE_TY_I32 || t.kind == FE_TY_U32 || t.kind == FE_TY_U8;
}

inline bool fe_is_int_tok(uint k) {
    return k == TOK_INT || (k >= TOK_INT_U64 && k <= TOK_INT_I32);
}

inline TypeDesc fe_int_tok_ty(uint k) {
    if (k == TOK_INT_U64) return fe_ty_make(FE_TY_U64, 0u, 0u, 0u);
    if (k == TOK_INT_U32) return fe_ty_make(FE_TY_U32, 0u, 0u, 0u);
    if (k == TOK_INT_U8)  return fe_ty_u8();
    if (k == TOK_INT_I32) return fe_ty_make(FE_TY_I32, 0u, 0u, 0u);
    return fe_ty_int_lit();
}

inline bool fe_ty_is_unsigned(TypeDesc t) {
    return t.kind == FE_TY_U64 || t.kind == FE_TY_U32 || t.kind == FE_TY_U8;
}

inline bool fe_ty_is_untyped_int(TypeDesc t) {
    return fe_ty_is_int(t) && ((t.flags & FE_TY_FLAG_UNTYPED_INT) != 0u);
}

inline uint fe_typed_bin_op(uint op, TypeDesc ty) {
    if (ty.kind == FE_TY_F64) {
        if (op == OP_ADD) return OP_FADD;
        if (op == OP_SUB) return OP_FSUB;
        if (op == OP_MUL) return OP_FMUL;
        if (op == OP_DIV) return OP_FDIV;
        if (op == OP_EQ)  return OP_FEQ;
        if (op == OP_NE)  return OP_FNE;
        if (op == OP_LT)  return OP_FLT;
        if (op == OP_LE)  return OP_FLE;
        if (op == OP_GT)  return OP_FGT;
        if (op == OP_GE)  return OP_FGE;
        return op;
    }
    if (fe_ty_is_unsigned(ty)) {
        if (op == OP_DIV) return OP_UDIV;
        if (op == OP_MOD) return OP_UMOD;
        if (op == OP_SHR) return OP_LSHR;
        if (op == OP_LT)  return OP_ULT;
        if (op == OP_LE)  return OP_ULE;
        if (op == OP_GT)  return OP_UGT;
        if (op == OP_GE)  return OP_UGE;
    }
    return op;
}

inline bool fe_ty_is_aggregate(TypeDesc t) {
    return t.kind == FE_TY_STRUCT || t.kind == FE_TY_ENUM || t.kind == FE_TY_ARRAY ||
           t.kind == FE_TY_STR || t.kind == FE_TY_SLICE || t.kind == FE_TY_TUPLE;
}

inline bool fe_ty_is_mut_ref(TypeDesc t) {
    return t.kind == FE_TY_REF && ((t.flags & FE_TY_FLAG_REF_MUT) != 0u);
}

inline bool fe_ty_is_mut_slice(TypeDesc t) {
    return t.kind == FE_TY_SLICE && ((t.flags & FE_TY_FLAG_REF_MUT) != 0u);
}

inline TypeDesc fe_ty_make_slice(TypeDesc elem, bool is_mut) {
    uint mbit = is_mut ? FE_TY_FLAG_REF_MUT : 0u;
    if (elem.kind == FE_TY_ARRAY) {
        return fe_ty_make(FE_TY_SLICE, elem.id, 0u,
                          mbit | FE_TY_ARRAY | ((elem.flags & 0xFFu) << 8) | ((elem.len & 0xFFFu) << 20));
    }
    if (elem.kind == FE_TY_SLICE) {
        uint sm = ((elem.flags & FE_TY_FLAG_REF_MUT) != 0u) ? (1u << 17) : 0u;
        return fe_ty_make(FE_TY_SLICE, elem.id, 0u, mbit | sm | FE_TY_SLICE | ((elem.flags & 0xFFu) << 8));
    }
    if (elem.kind == FE_TY_TUPLE) {
        uint k0 = elem.flags & 0xFu;
        uint k1 = (elem.flags >> 8) & 0xFu;
        uint k2 = (elem.flags >> 16) & 0xFu;
        uint k3 = (elem.flags >> 24) & 0xFu;
        return fe_ty_make(FE_TY_SLICE, elem.id, elem.len,
                          mbit | FE_TY_TUPLE | (k0 << 8) | (k1 << 12) | (k2 << 24) | (k3 << 28));
    }
    return fe_ty_make(FE_TY_SLICE, elem.id, 0u, mbit | (fe_ty_is_char(elem) ? FE_TY_FLAG_CHAR : 0u) | (elem.kind & 0xFFu));
}

inline TypeDesc fe_ty_make_ref(TypeDesc inner, bool is_mut) {
    uint mbit = is_mut ? FE_TY_FLAG_REF_MUT : 0u;
    if (inner.kind == FE_TY_ARRAY) {
        if ((inner.flags & 0xFFu) == FE_TY_TUPLE) {
            uint k0 = (inner.flags >> 8) & 0xFu;
            uint k1 = (inner.flags >> 12) & 0xFu;
            uint tlen = (inner.flags >> 18) & 0x7u;
            uint k2 = (inner.flags >> 24) & 0xFu;
            uint k3 = (inner.flags >> 28) & 0xFu;
            return fe_ty_make(FE_TY_REF, inner.id, inner.len,
                              mbit | FE_TY_ARRAY | (FE_TY_TUPLE << 8) | (k0 << 12) |
                              (tlen << 17) | (k1 << 20) | (k2 << 24) | (k3 << 28));
        }
        return fe_ty_make(FE_TY_REF, inner.id, inner.len, mbit | (inner.flags & FE_TY_FLAG_CHAR) | FE_TY_ARRAY | ((inner.flags & 0xFFu) << 8));
    }
    if (inner.kind == FE_TY_TUPLE) {
        uint k0 = inner.flags & 0xFu;
        uint k1 = (inner.flags >> 8) & 0xFu;
        uint k2 = (inner.flags >> 16) & 0xFu;
        uint k3 = (inner.flags >> 24) & 0xFu;
        return fe_ty_make(FE_TY_REF, inner.id, inner.len,
                          mbit | FE_TY_TUPLE | (k0 << 8) | (k1 << 12) | (k2 << 24) | (k3 << 28));
    }
    if (inner.kind == FE_TY_SLICE) {
        uint sm = ((inner.flags & FE_TY_FLAG_REF_MUT) != 0u) ? (1u << 17) : 0u;
        return fe_ty_make(FE_TY_REF, inner.id, 0u, mbit | sm | (inner.flags & FE_TY_FLAG_CHAR) | FE_TY_SLICE | ((inner.flags & 0xFFu) << 8));
    }
    uint ubit = (fe_ty_is_untyped_int(inner) ? FE_TY_FLAG_UNTYPED_INT : 0u) | (fe_ty_is_char(inner) ? FE_TY_FLAG_CHAR : 0u);
    return fe_ty_make(FE_TY_REF, inner.id, 0u, mbit | ubit | (inner.kind & 0xFFu));
}

inline TypeDesc fe_ty_deref(TypeDesc t) {
    if (t.kind != FE_TY_REF) return t;
    uint inner_kind = t.flags & 0xFFu;
    if (inner_kind == FE_TY_ARRAY) {
        if (((t.flags >> 8) & 0xFu) == FE_TY_TUPLE) {
            uint k0 = (t.flags >> 12) & 0xFu;
            uint tlen = (t.flags >> 17) & 0x7u;
            uint k1 = (t.flags >> 20) & 0xFu;
            uint k2 = (t.flags >> 24) & 0xFu;
            uint k3 = (t.flags >> 28) & 0xFu;
            return fe_ty_make(FE_TY_ARRAY, t.id, t.len,
                              FE_TY_TUPLE | (k0 << 8) | (k1 << 12) | (tlen << 18) | (k2 << 24) | (k3 << 28));
        }
        return fe_ty_make(FE_TY_ARRAY, t.id, t.len, (t.flags & FE_TY_FLAG_CHAR) | ((t.flags >> 8) & 0xFFu));
    }
    if (inner_kind == FE_TY_TUPLE) {
        uint k0 = (t.flags >> 8) & 0xFu;
        uint k1 = (t.flags >> 12) & 0xFu;
        uint k2 = (t.flags >> 24) & 0xFu;
        uint k3 = (t.flags >> 28) & 0xFu;
        return fe_ty_make(FE_TY_TUPLE, t.id, t.len, k0 | (k1 << 8) | (k2 << 16) | (k3 << 24));
    }
    if (inner_kind == FE_TY_SLICE) {
        uint sm = ((t.flags & (1u << 17)) != 0u) ? FE_TY_FLAG_REF_MUT : 0u;
        return fe_ty_make(FE_TY_SLICE, t.id, 0u, sm | (t.flags & FE_TY_FLAG_CHAR) | ((t.flags >> 8) & 0xFFu));
    }
    uint ubit = t.flags & (FE_TY_FLAG_UNTYPED_INT | FE_TY_FLAG_CHAR);
    return fe_ty_make(inner_kind, t.id, 0u, ubit);
}

inline TypeDesc fe_ty_elem(TypeDesc arr_or_slice_ty) {
    if (arr_or_slice_ty.kind != FE_TY_ARRAY && arr_or_slice_ty.kind != FE_TY_SLICE) return fe_ty_unknown();
    uint ek = arr_or_slice_ty.flags & 0xFFu;
    if (ek == FE_TY_ARRAY) {
        return fe_ty_make(FE_TY_ARRAY, arr_or_slice_ty.id, (arr_or_slice_ty.flags >> 20) & 0xFFFu, (arr_or_slice_ty.flags >> 8) & 0xFFu);
    }
    if (ek == FE_TY_SLICE) {
        uint sm = ((arr_or_slice_ty.flags & (1u << 17)) != 0u) ? FE_TY_FLAG_REF_MUT : 0u;
        return fe_ty_make(FE_TY_SLICE, arr_or_slice_ty.id, 0u, sm | ((arr_or_slice_ty.flags >> 8) & 0xFFu));
    }
    if (ek == FE_TY_TUPLE) {
        uint k0 = (arr_or_slice_ty.flags >> 8) & 0xFu;
        uint k1 = (arr_or_slice_ty.flags >> 12) & 0xFu;
        uint k2 = (arr_or_slice_ty.flags >> 24) & 0xFu;
        uint k3 = (arr_or_slice_ty.flags >> 28) & 0xFu;
        uint tlen = (arr_or_slice_ty.kind == FE_TY_SLICE) ? arr_or_slice_ty.len : ((arr_or_slice_ty.flags >> 18) & 0x7u);
        return fe_ty_make(FE_TY_TUPLE, arr_or_slice_ty.id, tlen, k0 | (k1 << 8) | (k2 << 16) | (k3 << 24));
    }
    return fe_ty_make(ek, arr_or_slice_ty.id, 0u, (ek == FE_TY_U32) ? (arr_or_slice_ty.flags & FE_TY_FLAG_CHAR) : 0u);
}

inline TypeDesc fe_ty_make_array(TypeDesc elem, uint arr_len) {
    if (elem.kind == FE_TY_ARRAY) {
        return fe_ty_make(FE_TY_ARRAY, elem.id, arr_len,
                          FE_TY_ARRAY | ((elem.flags & 0xFFu) << 8) | ((elem.len & 0xFFFu) << 20));
    }
    if (elem.kind == FE_TY_SLICE) {
        uint sm = ((elem.flags & FE_TY_FLAG_REF_MUT) != 0u) ? (1u << 17) : 0u;
        return fe_ty_make(FE_TY_ARRAY, elem.id, arr_len, FE_TY_SLICE | sm | ((elem.flags & 0xFFu) << 8));
    }
    if (elem.kind == FE_TY_TUPLE) {
        uint k0 = elem.flags & 0xFu;
        uint k1 = (elem.flags >> 8) & 0xFu;
        uint k2 = (elem.flags >> 16) & 0xFu;
        uint k3 = (elem.flags >> 24) & 0xFu;
        return fe_ty_make(FE_TY_ARRAY, elem.id, arr_len,
                          FE_TY_TUPLE | (k0 << 8) | (k1 << 12) | ((elem.len & 0x7u) << 18) | (k2 << 24) | (k3 << 28));
    }
    return fe_ty_make(FE_TY_ARRAY, elem.id, arr_len, (fe_ty_is_char(elem) ? FE_TY_FLAG_CHAR : 0u) | (elem.kind & 0xFFu));
}

inline TypeDesc fe_tuple_elem_ty(TypeDesc tup, uint idx) {
    if (tup.kind != FE_TY_TUPLE || idx >= tup.len) return fe_ty_unknown();
    uint shift = idx * 8u;
    uint raw_k = (tup.flags >> shift) & 0xFFu;
    uint ek = raw_k & 0x7Fu;
    uint eid = (tup.id >> shift) & 0xFFu;
    if (ek == FE_TY_STRUCT || ek == FE_TY_ENUM) {
        return fe_ty_make(ek, eid, 0u, 0u);
    }
    if (ek == FE_TY_REF || ek == FE_TY_SLICE) {
        uint mbit = ((eid & 0x80u) != 0u) ? FE_TY_FLAG_REF_MUT : 0u;
        return fe_ty_make(ek, 0u, 0u, mbit | (eid & 0x7Fu));
    }
    uint ubit = ((raw_k & 0x80u) != 0u) ? FE_TY_FLAG_UNTYPED_INT : 0u;
    return fe_ty_make(ek, 0u, 0u, ubit);
}

inline void fe_tuple_set_elem(thread TypeDesc& tup, uint idx, TypeDesc elem) {
    if (idx >= FE_MAX_TUPLE_ELEMS) return;
    uint shift = idx * 8u;
    uint raw_k = (elem.kind & 0x7Fu) | (fe_ty_is_untyped_int(elem) ? 0x80u : 0u);
    uint eid = 0u;
    if (elem.kind == FE_TY_STRUCT || elem.kind == FE_TY_ENUM) {
        eid = elem.id & 0xFFu;
    } else if (elem.kind == FE_TY_REF || elem.kind == FE_TY_SLICE) {
        eid = (elem.flags & 0x7Fu) | (((elem.flags & FE_TY_FLAG_REF_MUT) != 0u) ? 0x80u : 0u);
    }
    tup.flags = (tup.flags & ~(0xFFu << shift)) | (raw_k << shift);
    tup.id    = (tup.id    & ~(0xFFu << shift)) | (eid   << shift);
}

inline bool fe_is_underscore(Token t) {
    return t.kind == TOK_UNDERSCORE || (t.kind == TOK_IDENT && t.data == FE_HASH_UNDERSCORE);
}

inline bool fe_is_self_val(Token t) {
    return t.kind == TOK_KW_SELF_VAL || (t.kind == TOK_IDENT && t.data == FE_HASH_SELF);
}

inline bool fe_is_self_ty(Token t) {
    return t.kind == TOK_KW_SELF_TY || (t.kind == TOK_IDENT && t.data == FE_HASH_SELF_TY);
}

inline void fe_sym_insert(
    device atomic_uint* hashes,
    device uint*        ids,
    uint                mask,
    uint                hash,
    uint                id
) {
    if (hash == 0u) return;
    uint slot = hash & mask;
    for (uint probe = 0u; probe <= mask; probe++) {
        uint expected = 0u;
        if (atomic_compare_exchange_weak_explicit(
                &hashes[slot], &expected, hash,
                memory_order_relaxed, memory_order_relaxed)) {
            ids[slot] = id;
            return;
        }
        if (expected == hash) return;
        slot = (slot + 1u) & mask;
    }
}

inline uint fe_sym_lookup(
    device const uint* hashes,
    device const uint* ids,
    uint               mask,
    uint               hash
) {
    if (hash == 0u) return 0xFFFFFFFFu;
    uint slot = hash & mask;
    for (uint probe = 0u; probe <= mask; probe++) {
        uint h = hashes[slot];
        if (h == 0u) return 0xFFFFFFFFu;
        if (h == hash) return ids[slot];
        slot = (slot + 1u) & mask;
    }
    return 0xFFFFFFFFu;
}

// Non-recursive leaf byte-size helper (for elements inside arrays/tuples/structs/enums).
inline uint fe_simple_type_byte_size(
    TypeDesc               ty,
    device const StructDef* structs,
    device const EnumDef*   enums
) {
    if (ty.kind == FE_TY_STRUCT) {
        uint sz = structs[ty.id].byte_size;
        return (sz >= 8u) ? sz : 8u;
    }
    if (ty.kind == FE_TY_ENUM) {
        uint sz = enums[ty.id].byte_size;
        return (sz >= 8u) ? sz : 8u;
    }
    if (ty.kind == FE_TY_STR || ty.kind == FE_TY_SLICE) {
        return 16u;
    }
    if (ty.kind == FE_TY_TUPLE) {
        uint total = 0u;
        for (uint ti = 0u; ti < ty.len && ti < FE_MAX_TUPLE_ELEMS; ti++) {
            TypeDesc te = fe_tuple_elem_ty(ty, ti);
            uint esz = (te.kind == FE_TY_STRUCT) ? ((structs[te.id].byte_size >= 8u) ? structs[te.id].byte_size : 8u)
                     : (te.kind == FE_TY_ENUM)   ? ((enums[te.id].byte_size >= 8u) ? enums[te.id].byte_size : 8u)
                     : (te.kind == FE_TY_STR || te.kind == FE_TY_SLICE) ? 16u : 8u;
            total += esz;
        }
        return (total >= 8u) ? total : 8u;
    }
    if (ty.kind == FE_TY_ARRAY) {
        TypeDesc inner_el = fe_ty_elem(ty);
        if (inner_el.kind == FE_TY_U8) {
            uint total = (ty.len + 7u) & ~7u;
            return (total >= 8u) ? total : 8u;
        }
        uint esz = (inner_el.kind == FE_TY_STRUCT) ? ((structs[inner_el.id].byte_size >= 8u) ? structs[inner_el.id].byte_size : 8u)
                 : (inner_el.kind == FE_TY_ENUM)   ? ((enums[inner_el.id].byte_size >= 8u) ? enums[inner_el.id].byte_size : 8u)
                 : (inner_el.kind == FE_TY_STR || inner_el.kind == FE_TY_SLICE) ? 16u : 8u;
        uint total = esz * ty.len;
        return (total >= 8u) ? total : 8u;
    }
    return 8u;
}

inline uint fe_tuple_elem_offset(
    TypeDesc               tup,
    uint                   idx,
    device const StructDef* structs,
    device const EnumDef*   enums
) {
    uint off = 0u;
    uint n = (idx < tup.len) ? idx : tup.len;
    for (uint i = 0u; i < n; i++) {
        off += fe_simple_type_byte_size(fe_tuple_elem_ty(tup, i), structs, enums);
    }
    return off;
}

inline uint fe_type_byte_size(
    TypeDesc               ty,
    device const StructDef* structs,
    device const EnumDef*   enums
) {
    if (ty.kind == FE_TY_STRUCT || ty.kind == FE_TY_ENUM || ty.kind == FE_TY_STR || ty.kind == FE_TY_SLICE) {
        return fe_simple_type_byte_size(ty, structs, enums);
    }
    if (ty.kind == FE_TY_TUPLE) {
        uint total = 0u;
        for (uint i = 0u; i < ty.len && i < FE_MAX_TUPLE_ELEMS; i++) {
            total += fe_simple_type_byte_size(fe_tuple_elem_ty(ty, i), structs, enums);
        }
        return (total >= 8u) ? total : 8u;
    }
    if (ty.kind == FE_TY_ARRAY) {
        TypeDesc elem = fe_ty_elem(ty);
        if (elem.kind == FE_TY_U8) {
            uint total = (ty.len + 7u) & ~7u;
            return (total >= 8u) ? total : 8u;
        }
        uint esz = fe_simple_type_byte_size(elem, structs, enums);
        uint total = esz * ty.len;
        return (total >= 8u) ? total : 8u;
    }
    return 8u;
}

inline uint fe_elem_stride(
    TypeDesc               elem,
    device const StructDef* structs,
    device const EnumDef*   enums
) {
    if (elem.kind == FE_TY_U8) return 1u;
    return fe_type_byte_size(elem, structs, enums);
}

// Non-recursive base type parser: `Self`, `()`, primitives (`i64`..`u8`, `char`, `bool`), struct names, enum names.
__attribute__((noinline))
static TypeDesc fe_parse_base_type(
    device const Token* tokens,
    thread uint&        pos,
    uint                limit,
    device const uint*  struct_sym_hashes,
    device const uint*  struct_sym_ids,
    uint                struct_sym_mask,
    device const uint*  enum_sym_hashes,
    device const uint*  enum_sym_ids,
    uint                enum_sym_mask,
    TypeDesc            self_ty,
    thread uint&        err_code
) {
    if (pos >= limit) {
        err_code = ERR_SYNTAX;
        return fe_ty_unknown();
    }
    Token tok = tokens[pos];
    if (tok.kind == TOK_LPAREN) {
        if (pos + 1u < limit && tokens[pos + 1u].kind == TOK_RPAREN) {
            pos += 2u;
            return fe_ty_unit();
        }
        err_code = ERR_SYNTAX;
        return fe_ty_unknown();
    }
    if (fe_is_self_ty(tok)) {
        pos++;
        if (self_ty.kind == FE_TY_UNKNOWN) {
            err_code = ERR_UNKNOWN_TYPE;
            return fe_ty_unknown();
        }
        return self_ty;
    }
    if (tok.kind == TOK_IDENT) {
        uint h = tok.data;
        pos++;
        if (h == FE_HASH_I64 || h == FE_HASH_ISIZE) return fe_ty_make(FE_TY_I64, 0u, 0u, 0u);
        if (h == FE_HASH_U64 || h == FE_HASH_USIZE) return fe_ty_make(FE_TY_U64, 0u, 0u, 0u);
        if (h == FE_HASH_I32) return fe_ty_make(FE_TY_I32, 0u, 0u, 0u);
        if (h == FE_HASH_U32) return fe_ty_make(FE_TY_U32, 0u, 0u, 0u);
        if (h == FE_HASH_CHAR) return fe_ty_char();
        if (h == FE_HASH_U8) return fe_ty_u8();
        if (h == FE_HASH_F64 || h == FE_HASH_F32) return fe_ty_f64();
        if (h == FE_HASH_BOOL) return fe_ty_bool();

        uint sid = fe_sym_lookup(struct_sym_hashes, struct_sym_ids, struct_sym_mask, h);
        if (sid != 0xFFFFFFFFu) {
            return fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u);
        }
        uint eid = fe_sym_lookup(enum_sym_hashes, enum_sym_ids, enum_sym_mask, h);
        if (eid != 0xFFFFFFFFu) {
            return fe_ty_make(FE_TY_ENUM, eid, 0u, 0u);
        }
        err_code = ERR_UNKNOWN_TYPE;
        return fe_ty_unknown();
    }
    err_code = ERR_SYNTAX;
    return fe_ty_unknown();
}

// Non-recursive tuple type parser: `()`, `(T)`, `(T0, T1, ...)` up to `FE_MAX_TUPLE_ELEMS`.
__attribute__((noinline))
static TypeDesc fe_parse_tuple_type(
    device const Token*    tokens,
    thread uint&           pos,
    uint                   limit,
    device const uint*     struct_sym_hashes,
    device const uint*     struct_sym_ids,
    uint                   struct_sym_mask,
    device const uint*     enum_sym_hashes,
    device const uint*     enum_sym_ids,
    uint                   enum_sym_mask,
    device const ConstDef* consts,
    device const uint*     const_sym_hashes,
    device const uint*     const_sym_ids,
    uint                   const_sym_mask,
    TypeDesc               self_ty,
    thread uint&           err_code
) {
    if (pos + 1u < limit && tokens[pos + 1u].kind == TOK_RPAREN) {
        pos += 2u;
        return fe_ty_unit();
    }
    pos++; // consume `(`
    TypeDesc tup = fe_ty_make(FE_TY_TUPLE, 0u, 0u, 0u);
    TypeDesc first_elem = fe_ty_unknown();
    uint count = 0u;
    bool saw_comma = false;
    while (pos < limit && tokens[pos].kind != TOK_RPAREN && err_code == ERR_NONE) {
        if (count >= FE_MAX_TUPLE_ELEMS) { err_code = ERR_STACK_OVERFLOW; break; }
        bool eref = false;
        bool emut = false;
        TypeDesc ety = fe_ty_unknown();
        if (tokens[pos].kind == TOK_AMP_AMP) {
            uint sp = pos + 1u;
            if (sp < limit && tokens[sp].kind == TOK_IDENT && tokens[sp].data == FE_HASH_STR) {
                pos = sp + 1u;
                ety = fe_ty_make_ref(fe_ty_str(), false);
            }
        }
        if (ety.kind == FE_TY_UNKNOWN && tokens[pos].kind == TOK_AMP) {
            eref = true;
            pos++;
            if (pos < limit && tokens[pos].kind == TOK_APOSTROPHE) {
                pos++;
                if (pos < limit && tokens[pos].kind == TOK_IDENT) pos++;
            }
            if (pos < limit && tokens[pos].kind == TOK_KW_MUT) { emut = true; pos++; }
            if (pos < limit && tokens[pos].kind == TOK_AMP && pos + 1u < limit &&
                tokens[pos + 1u].kind == TOK_IDENT && tokens[pos + 1u].data == FE_HASH_STR) {
                pos += 2u;
                ety = fe_ty_make_ref(fe_ty_str(), emut);
            }
        }
        if (ety.kind != FE_TY_UNKNOWN) {
        } else if (eref && pos < limit && tokens[pos].kind == TOK_IDENT && tokens[pos].data == FE_HASH_STR) {
            pos++;
            ety = fe_ty_str();
        } else if (eref && pos < limit && tokens[pos].kind == TOK_LBRACKET) {
            pos++;
            TypeDesc se = fe_parse_base_type(
                tokens, pos, limit,
                struct_sym_hashes, struct_sym_ids, struct_sym_mask,
                enum_sym_hashes, enum_sym_ids, enum_sym_mask,
                self_ty, err_code
            );
            if (err_code != ERR_NONE) break;
            if (pos >= limit || tokens[pos].kind != TOK_RBRACKET) { err_code = ERR_SYNTAX; break; }
            pos++;
            ety = fe_ty_make_slice(se, emut);
        } else {
            uint alias_cid = (pos < limit && tokens[pos].kind == TOK_IDENT)
                ? fe_sym_lookup(const_sym_hashes, const_sym_ids, const_sym_mask, tokens[pos].data)
                : 0xFFFFFFFFu;
            if (alias_cid != 0xFFFFFFFFu && consts[alias_cid].ty_kind == FE_TY_TYPE_ALIAS) {
                pos++;
                uint ap = consts[alias_cid].start_tok;
                uint alim = consts[alias_cid].end_tok;
                bool aref = false;
                bool amut = false;
                if (ap < alim && tokens[ap].kind == TOK_AMP) {
                    aref = true;
                    ap++;
                    if (ap < alim && tokens[ap].kind == TOK_APOSTROPHE) {
                        ap++;
                        if (ap < alim && tokens[ap].kind == TOK_IDENT) ap++;
                    }
                    if (ap < alim && tokens[ap].kind == TOK_KW_MUT) { amut = true; ap++; }
                }
                TypeDesc aty = fe_ty_unknown();
                if (aref && ap < alim && tokens[ap].kind == TOK_IDENT && tokens[ap].data == FE_HASH_STR) {
                    aty = fe_ty_str();
                } else if (aref && ap < alim && tokens[ap].kind == TOK_LBRACKET) {
                    ap++;
                    TypeDesc se = fe_parse_base_type(
                        tokens, ap, alim,
                        struct_sym_hashes, struct_sym_ids, struct_sym_mask,
                        enum_sym_hashes, enum_sym_ids, enum_sym_mask,
                        self_ty, err_code
                    );
                    if (err_code != ERR_NONE) break;
                    aty = fe_ty_make_slice(se, amut);
                } else {
                    TypeDesc ab = fe_parse_base_type(
                        tokens, ap, alim,
                        struct_sym_hashes, struct_sym_ids, struct_sym_mask,
                        enum_sym_hashes, enum_sym_ids, enum_sym_mask,
                        self_ty, err_code
                    );
                    if (err_code != ERR_NONE) break;
                    aty = aref ? fe_ty_make_ref(ab, amut) : ab;
                }
                ety = eref ? fe_ty_make_ref(aty, emut) : aty;
            } else {
                TypeDesc eb = fe_parse_base_type(
                    tokens, pos, limit,
                    struct_sym_hashes, struct_sym_ids, struct_sym_mask,
                    enum_sym_hashes, enum_sym_ids, enum_sym_mask,
                    self_ty, err_code
                );
                if (err_code != ERR_NONE) break;
                ety = eref ? fe_ty_make_ref(eb, emut) : eb;
            }
        }
        if (count == 0u) first_elem = ety;
        fe_tuple_set_elem(tup, count, ety);
        count++;
        if (pos < limit && tokens[pos].kind == TOK_COMMA) {
            saw_comma = true;
            pos++;
        } else {
            break;
        }
    }
    if (err_code != ERR_NONE) return fe_ty_unknown();
    if (pos >= limit || tokens[pos].kind != TOK_RPAREN) {
        err_code = ERR_SYNTAX;
        return fe_ty_unknown();
    }
    pos++; // consume `)`
    if (count == 1u && !saw_comma) {
        return first_elem;
    }
    tup.len = count;
    return tup;
}

// Non-recursive core type parser: handles `&str`, `&[T]`, `&mut [T]`, `(A, B, ...)`,
// `&T`, `&mut T`, `[T; N]`, `[T; CONST]`, `&[mut] [T; N]`, `Self`, `()`, primitives, structs, enums.
__attribute__((noinline))
static TypeDesc fe_parse_type_core(
    device const Token*    tokens,
    thread uint&           pos,
    uint                   limit,
    device const uint*     struct_sym_hashes,
    device const uint*     struct_sym_ids,
    uint                   struct_sym_mask,
    device const uint*     enum_sym_hashes,
    device const uint*     enum_sym_ids,
    uint                   enum_sym_mask,
    device const ConstDef* consts,
    device const uint*     const_sym_hashes,
    device const uint*     const_sym_ids,
    uint                   const_sym_mask,
    TypeDesc               self_ty,
    thread uint&           err_code
) {
    // `&&str` (lexed as `TOK_AMP_AMP` + `str`, e.g. `Option<&&str>` / `BTreeSet<&str>::first()`)
    if (pos < limit && tokens[pos].kind == TOK_AMP_AMP) {
        uint sp = pos + 1u;
        if (sp < limit && tokens[sp].kind == TOK_APOSTROPHE) {
            sp++;
            if (sp < limit && tokens[sp].kind == TOK_IDENT) sp++;
        }
        if (sp < limit && tokens[sp].kind == TOK_IDENT && tokens[sp].data == FE_HASH_STR) {
            pos = sp + 1u;
            return fe_ty_make_ref(fe_ty_str(), false);
        }
    }

    bool is_ref = false;
    bool is_mut = false;
    if (pos < limit && tokens[pos].kind == TOK_AMP) {
        is_ref = true;
        pos++;
        // Optional lifetime `'a`
        if (pos < limit && tokens[pos].kind == TOK_APOSTROPHE) {
            pos++;
            if (pos < limit && tokens[pos].kind == TOK_IDENT) pos++;
        }
        if (pos < limit && tokens[pos].kind == TOK_KW_MUT) {
            is_mut = true;
            pos++;
        }
    }

    // `&str` fat pointer, plus `& &str` / `&mut &str`
    if (is_ref && pos < limit && tokens[pos].kind == TOK_AMP) {
        uint sp = pos + 1u;
        if (sp < limit && tokens[sp].kind == TOK_APOSTROPHE) {
            sp++;
            if (sp < limit && tokens[sp].kind == TOK_IDENT) sp++;
        }
        if (sp < limit && tokens[sp].kind == TOK_IDENT && tokens[sp].data == FE_HASH_STR) {
            pos = sp + 1u;
            return fe_ty_make_ref(fe_ty_str(), is_mut);
        }
    }
    if (is_ref && pos < limit && tokens[pos].kind == TOK_IDENT && tokens[pos].data == FE_HASH_STR) {
        pos++;
        return fe_ty_str();
    }

    TypeDesc inner = fe_ty_unknown();
    if (pos < limit && tokens[pos].kind == TOK_LBRACKET) {
        pos++; // consume `[`
        TypeDesc elem = fe_ty_unknown();
        // Allow `[&str; N]` / `&[&str]` and `[&[T]; N]` / `&[&[T]]`
        if (pos < limit && tokens[pos].kind == TOK_AMP) {
            uint sp = pos + 1u;
            bool in_mut = false;
            if (sp < limit && tokens[sp].kind == TOK_APOSTROPHE) {
                sp++;
                if (sp < limit && tokens[sp].kind == TOK_IDENT) sp++;
            }
            if (sp < limit && tokens[sp].kind == TOK_KW_MUT) {
                in_mut = true;
                sp++;
            }
            if (!in_mut && sp < limit && tokens[sp].kind == TOK_IDENT && tokens[sp].data == FE_HASH_STR) {
                pos = sp + 1u;
                elem = fe_ty_str();
            } else if (sp < limit && tokens[sp].kind == TOK_LBRACKET) {
                uint ip = sp + 1u;
                TypeDesc se = fe_parse_base_type(
                    tokens, ip, limit,
                    struct_sym_hashes, struct_sym_ids, struct_sym_mask,
                    enum_sym_hashes, enum_sym_ids, enum_sym_mask,
                    self_ty, err_code
                );
                if (err_code != ERR_NONE) return fe_ty_unknown();
                if (ip >= limit || tokens[ip].kind != TOK_RBRACKET) {
                    err_code = ERR_SYNTAX;
                    return fe_ty_unknown();
                }
                pos = ip + 1u;
                elem = fe_ty_make_slice(se, in_mut);
            }
        }
        // Allow 2D fixed arrays `[[T; M]; N]` and `&[[T; M]]` (non-recursive 1-level)
        if (elem.kind == FE_TY_UNKNOWN && pos < limit && tokens[pos].kind == TOK_LBRACKET) {
            pos++; // consume inner `[`
            TypeDesc ie = fe_ty_unknown();
            if (pos < limit && tokens[pos].kind == TOK_AMP) {
                uint sp = pos + 1u;
                if (sp < limit && tokens[sp].kind == TOK_APOSTROPHE) {
                    sp++;
                    if (sp < limit && tokens[sp].kind == TOK_IDENT) sp++;
                }
                if (sp < limit && tokens[sp].kind == TOK_IDENT && tokens[sp].data == FE_HASH_STR) {
                    pos = sp + 1u;
                    ie = fe_ty_str();
                }
            }
            if (ie.kind == FE_TY_UNKNOWN) {
                ie = fe_parse_base_type(
                    tokens, pos, limit,
                    struct_sym_hashes, struct_sym_ids, struct_sym_mask,
                    enum_sym_hashes, enum_sym_ids, enum_sym_mask,
                    self_ty, err_code
                );
                if (err_code != ERR_NONE) return fe_ty_unknown();
            }
            if (pos >= limit || tokens[pos].kind != TOK_SEMI) {
                err_code = ERR_SYNTAX;
                return fe_ty_unknown();
            }
            pos++; // consume inner `;`
            uint inner_len = 0u;
            if (pos < limit && fe_is_int_tok(tokens[pos].kind)) {
                inner_len = tokens[pos].data;
                pos++;
            } else if (pos < limit && tokens[pos].kind == TOK_IDENT) {
                uint cid = fe_sym_lookup(const_sym_hashes, const_sym_ids, const_sym_mask, tokens[pos].data);
                if (cid == 0xFFFFFFFFu || consts[cid].ty_kind == FE_TY_TYPE_ALIAS) {
                    err_code = ERR_UNKNOWN_VAR;
                    return fe_ty_unknown();
                }
                inner_len = consts[cid].val_lo;
                pos++;
            } else {
                err_code = ERR_SYNTAX;
                return fe_ty_unknown();
            }
            if (pos >= limit || tokens[pos].kind != TOK_RBRACKET) {
                err_code = ERR_SYNTAX;
                return fe_ty_unknown();
            }
            pos++; // consume inner `]`
            elem = fe_ty_make_array(ie, inner_len);
        }
        // Allow tuple elements `[(T0, T1); N]` and `&[(T0, T1)]`
        if (elem.kind == FE_TY_UNKNOWN && pos < limit && tokens[pos].kind == TOK_LPAREN) {
            elem = fe_parse_tuple_type(
                tokens, pos, limit,
                struct_sym_hashes, struct_sym_ids, struct_sym_mask,
                enum_sym_hashes, enum_sym_ids, enum_sym_mask,
                consts, const_sym_hashes, const_sym_ids, const_sym_mask,
                self_ty, err_code
            );
            if (err_code != ERR_NONE) return fe_ty_unknown();
        }
        if (elem.kind == FE_TY_UNKNOWN && pos < limit && tokens[pos].kind == TOK_IDENT) {
            uint alias_cid = fe_sym_lookup(const_sym_hashes, const_sym_ids, const_sym_mask, tokens[pos].data);
            if (alias_cid != 0xFFFFFFFFu && consts[alias_cid].ty_kind == FE_TY_TYPE_ALIAS) {
                pos++;
                uint ap = consts[alias_cid].start_tok;
                uint alim = consts[alias_cid].end_tok;
                if (ap < alim && tokens[ap].kind == TOK_AMP) {
                    uint sp = ap + 1u;
                    bool in_mut = false;
                    if (sp < alim && tokens[sp].kind == TOK_APOSTROPHE) {
                        sp++;
                        if (sp < alim && tokens[sp].kind == TOK_IDENT) sp++;
                    }
                    if (sp < alim && tokens[sp].kind == TOK_KW_MUT) { in_mut = true; sp++; }
                    if (!in_mut && sp < alim && tokens[sp].kind == TOK_IDENT && tokens[sp].data == FE_HASH_STR) {
                        elem = fe_ty_str();
                    } else if (sp < alim && tokens[sp].kind == TOK_LBRACKET) {
                        uint ip = sp + 1u;
                        TypeDesc se = fe_parse_base_type(
                            tokens, ip, alim,
                            struct_sym_hashes, struct_sym_ids, struct_sym_mask,
                            enum_sym_hashes, enum_sym_ids, enum_sym_mask,
                            self_ty, err_code
                        );
                        if (err_code != ERR_NONE) return fe_ty_unknown();
                        elem = fe_ty_make_slice(se, in_mut);
                    }
                } else if (ap < alim && tokens[ap].kind == TOK_LPAREN) {
                    elem = fe_parse_tuple_type(
                        tokens, ap, alim,
                        struct_sym_hashes, struct_sym_ids, struct_sym_mask,
                        enum_sym_hashes, enum_sym_ids, enum_sym_mask,
                        consts, const_sym_hashes, const_sym_ids, const_sym_mask,
                        self_ty, err_code
                    );
                    if (err_code != ERR_NONE) return fe_ty_unknown();
                }
                if (elem.kind == FE_TY_UNKNOWN) {
                    elem = fe_parse_base_type(
                        tokens, ap, alim,
                        struct_sym_hashes, struct_sym_ids, struct_sym_mask,
                        enum_sym_hashes, enum_sym_ids, enum_sym_mask,
                        self_ty, err_code
                    );
                    if (err_code != ERR_NONE) return fe_ty_unknown();
                }
            }
        }
        if (elem.kind == FE_TY_UNKNOWN) {
            elem = fe_parse_base_type(
                tokens, pos, limit,
                struct_sym_hashes, struct_sym_ids, struct_sym_mask,
                enum_sym_hashes, enum_sym_ids, enum_sym_mask,
                self_ty, err_code
            );
            if (err_code != ERR_NONE) return fe_ty_unknown();
        }
        // Slice `&[T]` / `&mut [T]` if immediately followed by `]`!
        if (pos < limit && tokens[pos].kind == TOK_RBRACKET) {
            if (!is_ref) {
                err_code = ERR_SYNTAX;
                return fe_ty_unknown();
            }
            pos++; // consume `]`
            return fe_ty_make_slice(elem, is_mut);
        }
        if (pos >= limit || tokens[pos].kind != TOK_SEMI) {
            err_code = ERR_SYNTAX;
            return fe_ty_unknown();
        }
        pos++; // consume `;`
        uint arr_len = 0u;
        if (pos < limit && fe_is_int_tok(tokens[pos].kind)) {
            arr_len = tokens[pos].data;
            pos++;
        } else if (pos < limit && tokens[pos].kind == TOK_IDENT) {
            uint cid = fe_sym_lookup(const_sym_hashes, const_sym_ids, const_sym_mask, tokens[pos].data);
            if (cid == 0xFFFFFFFFu || consts[cid].ty_kind == FE_TY_TYPE_ALIAS) {
                err_code = ERR_UNKNOWN_VAR;
                return fe_ty_unknown();
            }
            arr_len = consts[cid].val_lo;
            pos++;
        } else {
            err_code = ERR_SYNTAX;
            return fe_ty_unknown();
        }
        if (pos >= limit || tokens[pos].kind != TOK_RBRACKET) {
            err_code = ERR_SYNTAX;
            return fe_ty_unknown();
        }
        pos++; // consume `]`
        inner = fe_ty_make_array(elem, arr_len);
    } else if (pos < limit && tokens[pos].kind == TOK_LPAREN) {
        inner = fe_parse_tuple_type(
            tokens, pos, limit,
            struct_sym_hashes, struct_sym_ids, struct_sym_mask,
            enum_sym_hashes, enum_sym_ids, enum_sym_mask,
            consts, const_sym_hashes, const_sym_ids, const_sym_mask,
            self_ty, err_code
        );
        if (err_code != ERR_NONE) return fe_ty_unknown();
    } else {
        inner = fe_parse_base_type(
            tokens, pos, limit,
            struct_sym_hashes, struct_sym_ids, struct_sym_mask,
            enum_sym_hashes, enum_sym_ids, enum_sym_mask,
            self_ty, err_code
        );
        if (err_code != ERR_NONE) return fe_ty_unknown();
    }

    if (is_ref) {
        return fe_ty_make_ref(inner, is_mut);
    }
    return inner;
}

// Top-level non-recursive type parser with 1-level `type Alias = TargetType;` resolution.
__attribute__((noinline))
static TypeDesc fe_parse_type(
    device const Token*    tokens,
    thread uint&           pos,
    uint                   limit,
    device const uint*     struct_sym_hashes,
    device const uint*     struct_sym_ids,
    uint                   struct_sym_mask,
    device const uint*     enum_sym_hashes,
    device const uint*     enum_sym_ids,
    uint                   enum_sym_mask,
    device const ConstDef* consts,
    device const uint*     const_sym_hashes,
    device const uint*     const_sym_ids,
    uint                   const_sym_mask,
    TypeDesc               self_ty,
    thread uint&           err_code
) {
    uint saved_pos = pos;
    bool is_ref = false;
    bool is_mut = false;
    if (pos < limit && tokens[pos].kind == TOK_AMP) {
        is_ref = true;
        pos++;
        if (pos < limit && tokens[pos].kind == TOK_APOSTROPHE) {
            pos++;
            if (pos < limit && tokens[pos].kind == TOK_IDENT) pos++;
        }
        if (pos < limit && tokens[pos].kind == TOK_KW_MUT) {
            is_mut = true;
            pos++;
        }
    }
    if (pos < limit && tokens[pos].kind == TOK_IDENT) {
        uint cid = fe_sym_lookup(const_sym_hashes, const_sym_ids, const_sym_mask, tokens[pos].data);
        if (cid != 0xFFFFFFFFu && consts[cid].ty_kind == FE_TY_TYPE_ALIAS) {
            pos++;
            uint ap = consts[cid].start_tok;
            uint alim = consts[cid].end_tok;
            TypeDesc resolved = fe_parse_type_core(
                tokens, ap, alim,
                struct_sym_hashes, struct_sym_ids, struct_sym_mask,
                enum_sym_hashes, enum_sym_ids, enum_sym_mask,
                consts, const_sym_hashes, const_sym_ids, const_sym_mask,
                self_ty, err_code
            );
            if (err_code != ERR_NONE) return fe_ty_unknown();
            return is_ref ? fe_ty_make_ref(resolved, is_mut) : resolved;
        }
    }
    pos = saved_pos;
    return fe_parse_type_core(
        tokens, pos, limit,
        struct_sym_hashes, struct_sym_ids, struct_sym_mask,
        enum_sym_hashes, enum_sym_ids, enum_sym_mask,
        consts, const_sym_hashes, const_sym_ids, const_sym_mask,
        self_ty, err_code
    );
}

// ============================================================================
// Stage A: Parallel Item Discovery, Registration, Const Eval & Layout
// ============================================================================

