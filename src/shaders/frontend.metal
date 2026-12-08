// Track 1: Extensible Multi-Stage GPU Rust Frontend (Metal Compute Shaders).
//
// Supports: structs (including nested), enums with payloads, `match` (enum destructuring,
// integers, consts, wildcards, expressions & statements), fixed arrays `[T; N]` with bounds
// checking, `&`/`&mut` references & dereferencing, `impl` methods & `Self::new` associated
// functions, `for i in a..b` / `a..=b`, top-level `const`, `as` casts, bitwise/logical NOT,
// and per-function parallel Union-Find local type inference & checking.
//
// Apple M5 AGX Safety Rules strictly enforced throughout:
//   - Never pass nullptr as a `device T*` pointer.
//   - Never write backwards-decrementing loops indexing `buf[k - 1u]` with `k--`.
//   - Zero recursion (strictly iterative stacks & bounded loops).
//   - Never `switch` on `uchar` (all switches/branches operate on `uint`).

// --- Table Limits & Constants (mirrors src/ir.rs 1:1) ---

constant uint FE_MAX_STRUCT_FIELDS  = 16;
constant uint FE_MAX_ENUM_VARIANTS  = 16;
constant uint FE_MAX_VARIANT_FIELDS = 4;
constant uint FE_MAX_FN_PARAMS      = 16;
constant uint FE_MAX_TUPLE_ELEMS    = 4;

constant uint FE_TY_UNKNOWN = 0;
constant uint FE_TY_I64     = 1;
constant uint FE_TY_U64     = 2;
constant uint FE_TY_I32     = 3;
constant uint FE_TY_U32     = 4;
constant uint FE_TY_BOOL    = 5;
constant uint FE_TY_UNIT    = 6;
constant uint FE_TY_STRUCT  = 7;
constant uint FE_TY_ENUM    = 8;
constant uint FE_TY_ARRAY   = 9;
constant uint FE_TY_REF     = 10;
constant uint FE_TY_STR     = 11;
constant uint FE_TY_SLICE   = 12;
constant uint FE_TY_TUPLE   = 13;
constant uint FE_TY_U8      = 14;
constant uint FE_TY_F64     = 15;
constant uint FE_TY_TYPE_ALIAS = 255;

constant uint FE_TY_FLAG_UNTYPED_INT = (1u << 24);
constant uint FE_TY_FLAG_CHAR        = (1u << 25);
constant uint FE_TY_FLAG_REF_MUT     = (1u << 16);

constant uint FE_FN_FLAG_IS_METHOD     = (1u << 0);
constant uint FE_FN_FLAG_HAS_SELF      = (1u << 1);
constant uint FE_FN_FLAG_HAS_SRET      = (1u << 2);
constant uint FE_FN_FLAG_IS_TRAIT_DECL = (1u << 3);

constant uint FE_HASH_I64        = 0xc69b2266u;
constant uint FE_HASH_U64        = 0x79fae712u;
constant uint FE_HASH_I32        = 0xcaa7f4a5u;
constant uint FE_HASH_U32        = 0x05f374b1u;
constant uint FE_HASH_ISIZE      = 0x298e017du;
constant uint FE_HASH_USIZE      = 0x6b9c7a61u;
constant uint FE_HASH_BOOL       = 0xc894953du;
constant uint FE_HASH_U8         = 0x0b42b2f8u;
constant uint FE_HASH_CHAR       = 0xa84c031du;
constant uint FE_HASH_STR        = 0xc24bd190u;
constant uint FE_HASH_UNDERSCORE = 0xda0c196eu;
constant uint FE_HASH_SELF       = 0x645ba277u;
constant uint FE_HASH_SELF_TY    = 0xe4898197u;
constant uint FE_HASH_LEN        = 0x366adb0cu;
constant uint FE_HASH_AS_PTR     = 0x168b88a0u;
constant uint FE_HASH_AS_BYTES   = 0xd4ba7cfdu;
constant uint FE_HASH_IS_EMPTY   = 0x194e36d3u;
constant uint FE_HASH_OK         = 0x65e485cfu;
constant uint FE_HASH_ERR        = 0xd19c73ccu;
constant uint FE_HASH_SOME       = 0x738d6891u;
constant uint FE_HASH_NONE       = 0x304ff7fbu;
constant uint FE_HASH_F64        = 0x00435aebu;
constant uint FE_HASH_F32        = 0x84375ec4u;
constant uint FE_HASH_SQRT       = 0x7dee3bcfu;
constant uint FE_HASH_ABS        = 0x2a48023bu;
constant uint FE_HASH_TO_BITS    = 0xe0906e6du;
constant uint FE_HASH_FROM_BITS  = 0xecdb7e6eu;
constant uint FE_HASH_WRAPPING_ADD = 0x7acdc259u;
constant uint FE_HASH_WRAPPING_SUB = 0x66f1c0c0u;
constant uint FE_HASH_WRAPPING_MUL = 0xb7fe065cu;
constant uint FE_HASH_ROTATE_LEFT  = 0x2839d9c6u;
constant uint FE_HASH_ROTATE_RIGHT = 0xd4e90c7bu;
constant uint FE_HASH_STATIC       = 0xd290c23bu;
constant uint FE_HASH_STRING       = 0x604f4858u;
constant uint FE_HASH_PTR          = 0x55764c09u;
constant uint FE_HASH_GET          = 0x540ca757u;
constant uint FE_HASH_AS_SLICE     = 0xc6cbb374u;
constant uint FE_HASH_AS_MUT_SLICE = 0x68c0f791u;
constant uint FE_HASH_STARTS_WITH           = 0xc25bd2d5u;
constant uint FE_HASH_ENDS_WITH             = 0xde03f644u;
constant uint FE_HASH_CONTAINS              = 0x6ccaf138u;
constant uint FE_HASH_IS_ASCII_DIGIT        = 0xb6bf7553u;
constant uint FE_HASH_IS_ASCII_ALPHABETIC   = 0x0ba274a5u;
constant uint FE_HASH_IS_ASCII_ALPHANUMERIC = 0xb4d94631u;
constant uint FE_HASH_IS_ASCII_WHITESPACE   = 0x77d96b3fu;
constant uint FE_HASH_IS_ASCII_HEXDIGIT     = 0x7d6c2eb8u;
constant uint FE_HASH_IS_ASCII_LOWERCASE    = 0xd7371897u;
constant uint FE_HASH_IS_ASCII_UPPERCASE    = 0x01254586u;
constant uint FE_HASH_TO_ASCII_LOWERCASE    = 0x7e6fc332u;
constant uint FE_HASH_TO_ASCII_UPPERCASE    = 0x64ad2db7u;
constant uint FE_HASH_ITER                  = 0xba385e67u;
constant uint FE_HASH_ITER_MUT              = 0xfd69e41eu;
constant uint FE_HASH_ENUMERATE             = 0x3efba905u;
constant uint FE_HASH_BYTES                 = 0x65b1d004u;
constant uint FE_HASH_LINES                 = 0xe1e4263cu;
constant uint FE_HASH_SPLIT_WHITESPACE      = 0xb87f8961u;
constant uint FE_HASH_CHARS                 = 0x5da9662au;
constant uint FE_HASH_SPLIT                 = 0x87b82de3u;
constant uint FE_HASH_SORT                  = 0x042bc8d1u;
constant uint FE_HASH_BINARY_SEARCH         = 0x1457d8a5u;
constant uint FE_HASH_REV                   = 0x32f46ad2u;
constant uint FE_HASH_REPEAT                = 0xd99ba82au;
constant uint FE_HASH_REPLACE               = 0xa13884c3u;
constant uint FE_HASH_IS_SORTED             = 0xabb706cfu;
constant uint FE_HASH_WINDOWS               = 0xd59726eau;
constant uint FE_HASH_CHUNKS                = 0x5e0e1da3u;
constant uint FE_HASH_CHUNKS_MUT            = 0x3dc6ed7au;
constant uint FE_HASH_MIN                   = 0xc98f4557u;
constant uint FE_HASH_MAX                   = 0xd7a2e319u;
constant uint FE_HASH_SWAP                  = 0x64ed874eu;
constant uint FE_HASH_REVERSE               = 0x21506c05u;
constant uint FE_HASH_FILL                  = 0xb1ea6248u;
constant uint FE_HASH_CLAMP                 = 0xa82efcbcu;
constant uint FE_HASH_SATURATING_ADD        = 0x2e2792cbu;
constant uint FE_HASH_SATURATING_SUB        = 0x3d5fad2au;
constant uint FE_HASH_COUNT_ONES            = 0xc5694578u;
constant uint FE_HASH_LEADING_ZEROS         = 0x8b4a68f9u;
constant uint FE_HASH_TRAILING_ZEROS        = 0x17c5599du;
constant uint FE_HASH_SWAP_BYTES            = 0x597d2376u;
constant uint FE_HASH_TRIM                  = 0x75943bc9u;
constant uint FE_HASH_TRIM_START            = 0xe40cdc3au;
constant uint FE_HASH_TRIM_END              = 0xc66192cfu;
constant uint FE_HASH_IS_ASCII              = 0xd1c2a12du;
constant uint FE_HASH_AS_STR                = 0xa9b47019u;
constant uint FE_HASH_SPLIT_AT              = 0x7aed1721u;
constant uint FE_HASH_SPLIT_AT_MUT          = 0xa95e3cbcu;
constant uint FE_HASH_COPIED                = 0x45342fe5u;
constant uint FE_HASH_CLONED                = 0x6da8ab12u;
constant uint FE_HASH_MUL_ADD               = 0xb9e01881u;
constant uint FE_HASH_FLOOR                 = 0xb8e70c1du;
constant uint FE_HASH_CEIL                  = 0x62e4e208u;
constant uint FE_HASH_ROUND                 = 0x4f0be23bu;
constant uint FE_HASH_TRUNC                 = 0xd55e61e5u;
constant uint FE_HASH_POW                   = 0x58336ad5u;
constant uint FE_HASH_FIND                  = 0xbdf0855au;
constant uint FE_HASH_RFIND                 = 0xbe02cceau;
constant uint FE_HASH_STRIP_PREFIX          = 0x715758aeu;
constant uint FE_HASH_STRIP_SUFFIX          = 0x21034fdfu;
constant uint FE_HASH_TO_LOWERCASE          = 0x6ccf45e2u;
constant uint FE_HASH_TO_UPPERCASE          = 0x8cdebfa7u;
constant uint FE_HASH_SPLIT_ONCE            = 0x66ae4fcdu;
constant uint FE_HASH_RSPLIT_ONCE           = 0x9654865du;

// Runtime builtin intrinsic FNV-1a hashes (matching Track 3A & Track 3C)
constant uint FE_HASH_BI_PRINT_I64  = 0x7cc61826u;
constant uint FE_HASH_BI_WRITE_I64  = 0xe5db0862u;
constant uint FE_HASH_BI_WRITE_STR  = 0xc7306c74u;
constant uint FE_HASH_BI_WRITE_NL   = 0x77a0f32bu;
constant uint FE_HASH_BI_ALLOC      = 0xace07e46u;
constant uint FE_HASH_BI_REALLOC    = 0xc8189f55u;
constant uint FE_HASH_BI_DEALLOC    = 0x130c3023u;
constant uint FE_HASH_BI_EXIT       = 0xffe20095u;
constant uint FE_HASH_BI_LOAD64     = 0x680447cbu;
constant uint FE_HASH_BI_STORE64    = 0x1a6fc9c4u;
constant uint FE_HASH_BI_LOAD8      = 0xd65d4dd3u;
constant uint FE_HASH_BI_STORE8     = 0x38b73672u;
constant uint FE_HASH_BI_TRAP       = 0x12a1c532u;
constant uint FE_HASH_BI_MAKE_STR   = 0x4c77d18fu;
constant uint FE_HASH_BI_MAKE_BYTES = 0x1af87f2bu;
constant uint FE_HASH_BI_HASH_KEY   = 0x90ae5931u;
constant uint FE_HASH_BI_SLOT_STORE = 0xca83bc3bu;
constant uint FE_HASH_BI_SLOT_EQ    = 0x60765c74u;
constant uint FE_HASH_BI_SLOT_CMP   = 0x4cba76f6u;
constant uint FE_HASH_BI_RAW_REF    = 0xfe5f57d3u;
constant uint FE_HASH_BI_OPT_SOME_FROM_SLOT = 0x9ae06f0du;
constant uint FE_HASH_BI_MEM_SWAP   = 0x2f359694u;
constant uint FE_HASH_BI_MEM_REPLACE = 0xfb7a4d3du;
constant uint FE_HASH_BI_CMP_MIN    = 0x10b4c334u;
constant uint FE_HASH_BI_CMP_MAX    = 0xfec82e96u;
constant uint FE_HASH_BI_FMT_PUSH   = 0xbbaa532du;
constant uint FE_HASH_TO_STRING     = 0x069d491cu;
constant uint FE_HASH_PARSE_I64     = 0x06832c12u;
constant uint FE_HASH_PARSE_I32     = 0x927bb9b1u;
constant uint FE_HASH_PARSE_ISIZE   = 0x8a62c761u;
constant uint FE_HASH_PARSE_U64     = 0x53236766u;
constant uint FE_HASH_PARSE_U32     = 0x573039a5u;
constant uint FE_HASH_PARSE_USIZE   = 0x48544e7du;
constant uint FE_HASH_PARSE_U8      = 0xe80ec2b4u;
constant uint FE_HASH_PARSE_F64     = 0xe5a4bf6fu;
constant uint FE_HASH_RES_I64       = 0xb036b783u;
constant uint FE_HASH_RES_I32       = 0x342abb5cu;
constant uint FE_HASH_RES_ISIZE     = 0xce4644a0u;
constant uint FE_HASH_RES_U64       = 0xda548bb7u;
constant uint FE_HASH_RES_U32       = 0x465bf180u;
constant uint FE_HASH_RES_USIZE     = 0xad93ec8cu;
constant uint FE_HASH_RES_U8        = 0xb6d143b7u;
constant uint FE_HASH_RES_F64       = 0xc823af0eu;
constant uint FE_HASH_RES_USIZE_USIZE = 0xc21a908du;
constant uint FE_HASH_ERIS_FMT_F64         = 0x0d700bfbu;
constant uint FE_HASH_ERIS_PARSE_F64_STR   = 0x519c4abfu;
constant uint FE_HASH_ERIS_STR_TO_LOWER    = 0x99e97faau;
constant uint FE_HASH_ERIS_STR_TO_UPPER    = 0xd43a6cefu;
constant uint FE_HASH_ERIS_STR_SPLIT_ONCE  = 0xf47e6465u;
constant uint FE_HASH_ERIS_STR_RSPLIT_ONCE = 0x242a7185u;
constant uint FE_HASH_UPPER_MIN     = 0x0e45f4b7u;
constant uint FE_HASH_UPPER_MAX     = 0x1c599279u;
constant uint FE_HASH_UPPER_BITS    = 0x4e9646b9u;
constant uint FE_HASH_INFINITY      = 0x870b68b9u;
constant uint FE_HASH_NEG_INFINITY  = 0x2d63e6fau;
constant uint FE_HASH_NAN           = 0xb1cbbedau;

constant uint FE_BI_PRINT_I64 = 0u;
constant uint FE_BI_WRITE_I64 = 1u;
constant uint FE_BI_WRITE_STR = 2u;
constant uint FE_BI_WRITE_NL  = 3u;
constant uint FE_BI_ALLOC     = 4u;
constant uint FE_BI_REALLOC   = 5u;
constant uint FE_BI_DEALLOC   = 6u;
constant uint FE_BI_EXIT      = 7u;
constant uint FE_BI_LOAD64    = 8u;
constant uint FE_BI_STORE64   = 9u;
constant uint FE_BI_LOAD8     = 10u;
constant uint FE_BI_STORE8    = 11u;
constant uint FE_BI_TRAP         = 12u;
constant uint FE_BI_F64_FROM_BITS = 13u;
constant uint FE_BI_WRAPPING_ADD = 14u;
constant uint FE_BI_WRAPPING_SUB = 15u;
constant uint FE_BI_WRAPPING_MUL = 16u;
constant uint FE_BI_ROTL64       = 17u;
constant uint FE_BI_ROTR64       = 18u;
constant uint FE_BI_MAKE_STR     = 19u;
constant uint FE_BI_MAKE_BYTES   = 20u;
constant uint FE_BI_MIN          = 21u;
constant uint FE_BI_MAX          = 22u;
constant uint FE_BI_STARTS_WITH  = 23u;
constant uint FE_BI_ENDS_WITH    = 24u;
constant uint FE_BI_CONTAINS     = 25u;
constant uint FE_BI_CLAMP        = 26u;
constant uint FE_BI_SAT_ADD      = 27u;
constant uint FE_BI_SAT_SUB      = 28u;
constant uint FE_BI_SEQ_SWAP     = 29u;
constant uint FE_BI_SEQ_FILL            = 30u;
constant uint FE_BI_SPLIT_AT            = 31u;
constant uint FE_BI_HASH_KEY            = 32u;
constant uint FE_BI_SLOT_STORE          = 33u;
constant uint FE_BI_SLOT_EQ             = 34u;
constant uint FE_BI_RAW_REF             = 35u;
constant uint FE_BI_OPT_SOME_FROM_SLOT  = 36u;
constant uint FE_BI_MEM_SWAP            = 37u;
constant uint FE_BI_MEM_REPLACE         = 38u;
constant uint FE_BI_FMADD               = 39u;
constant uint FE_BI_POW                 = 40u;
constant uint FE_BI_STR_FIND            = 41u;
constant uint FE_BI_STR_RFIND           = 42u;
constant uint FE_BI_STR_STRIP_PRE       = 43u;
constant uint FE_BI_STR_STRIP_SUF       = 44u;
constant uint FE_BI_FMT_PUSH            = 45u;
constant uint FE_BI_BINARY_SEARCH       = 46u;
constant uint FE_BI_STR_REPEAT          = 47u;
constant uint FE_BI_STR_REPLACE         = 48u;
constant uint FE_BI_SLOT_CMP            = 49u;
constant uint FE_BI_STR_SPLIT_ONCE      = 50u;

// --- Shared Flat GPU IR Structs (byte-for-byte parity with src/ir.rs) ---

struct TypeDesc {
    uint kind;
    uint id;
    uint len;
    uint flags;
};

struct StructDef {
    uint name_tok;
    uint name_hash;
    uint start_tok;
    uint end_tok;
    uint field_start;
    uint field_count;
    uint byte_size;
    uint error_code;
};

struct FieldDef {
    uint     name_hash;
    uint     byte_offset;
    uint     field_idx;
    uint     pad;
    TypeDesc ty;
};

struct EnumDef {
    uint name_tok;
    uint name_hash;
    uint start_tok;
    uint end_tok;
    uint variant_start;
    uint variant_count;
    uint byte_size;
    uint error_code;
};

struct VariantDef {
    uint     enum_id;
    uint     tag;
    uint     name_hash;
    uint     field_count;
    uint     field_offsets[FE_MAX_VARIANT_FIELDS];
    TypeDesc field_tys[FE_MAX_VARIANT_FIELDS];
};

struct ConstDef {
    uint name_tok;
    uint name_hash;
    uint start_tok;
    uint end_tok;
    uint val_lo;
    uint val_hi;
    uint ty_kind;
    uint error_code;
};

struct TraitDef {
    uint name_tok;
    uint name_hash;
    uint start_tok;
    uint end_tok;
    uint body_tok;
    uint error_code;
    uint pad0;
    uint pad1;
};

struct ImplHeader {
    uint start_tok;
    uint end_tok;
    uint body_tok;
    uint target_name_tok;
    uint target_hash;
    uint target_kind;
    uint target_id;
    uint error_code;
    uint trait_id;
    uint trait_name_tok;
    uint pad0;
    uint pad1;
};

struct MethodInfo {
    uint fn_id;
    uint impl_id;
    uint target_hash;
    uint method_hash;
    uint mangled_hash;
    uint has_self;
    uint self_is_ref;
    uint self_is_mut;
};

struct FeFnHeader {
    uint     start_tok;
    uint     end_tok;
    uint     body_tok;
    uint     name_tok;
    uint     name_hash;
    uint     raw_name_hash;
    uint     param_count;
    uint     flags;
    uint     impl_id;
    uint     scratch_offset;
    uint     scratch_cap;
    uint     ret_byte_size;
    TypeDesc ret_ty;
};

struct FeParams {
    uint num_tokens;
    uint num_structs;
    uint num_enums;
    uint num_consts;
    uint num_impls;
    uint num_fns;
    uint fn_sym_mask;
    uint struct_sym_mask;
    uint enum_sym_mask;
    uint variant_sym_mask;
    uint const_sym_mask;
    uint num_traits;
    uint trait_sym_mask;
    uint has_rodata;
    uint pad0;
    uint pad1;
};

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
    return fe_ty_make(FE_TY_SLICE, elem.id, 0u, mbit | (elem.kind & 0xFFu));
}

inline TypeDesc fe_ty_make_ref(TypeDesc inner, bool is_mut) {
    uint mbit = is_mut ? FE_TY_FLAG_REF_MUT : 0u;
    if (inner.kind == FE_TY_ARRAY) {
        return fe_ty_make(FE_TY_REF, inner.id, inner.len, mbit | FE_TY_ARRAY | ((inner.flags & 0xFFu) << 8));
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
        return fe_ty_make(FE_TY_REF, inner.id, 0u, mbit | sm | FE_TY_SLICE | ((inner.flags & 0xFFu) << 8));
    }
    uint ubit = (fe_ty_is_untyped_int(inner) ? FE_TY_FLAG_UNTYPED_INT : 0u) | (fe_ty_is_char(inner) ? FE_TY_FLAG_CHAR : 0u);
    return fe_ty_make(FE_TY_REF, inner.id, 0u, mbit | ubit | (inner.kind & 0xFFu));
}

inline TypeDesc fe_ty_deref(TypeDesc t) {
    if (t.kind != FE_TY_REF) return t;
    uint inner_kind = t.flags & 0xFFu;
    if (inner_kind == FE_TY_ARRAY) {
        return fe_ty_make(FE_TY_ARRAY, t.id, t.len, (t.flags >> 8) & 0xFFu);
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
        return fe_ty_make(FE_TY_SLICE, t.id, 0u, sm | ((t.flags >> 8) & 0xFFu));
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
    return fe_ty_make(ek, arr_or_slice_ty.id, 0u, 0u);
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
    return fe_ty_make(FE_TY_ARRAY, elem.id, arr_len, elem.kind & 0xFFu);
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
        if (elem.kind == FE_TY_UNKNOWN && pos < limit && tokens[pos].kind == TOK_IDENT) {
            uint alias_cid = fe_sym_lookup(const_sym_hashes, const_sym_ids, const_sym_mask, tokens[pos].data);
            if (alias_cid != 0xFFFFFFFFu && consts[alias_cid].ty_kind == FE_TY_TYPE_ALIAS) {
                pos++;
                uint ap = consts[alias_cid].start_tok;
                uint alim = consts[alias_cid].end_tok;
                if (ap < alim && tokens[ap].kind == TOK_AMP) {
                    uint sp = ap + 1u;
                    if (sp < alim && tokens[sp].kind == TOK_APOSTROPHE) {
                        sp++;
                        if (sp < alim && tokens[sp].kind == TOK_IDENT) sp++;
                    }
                    if (sp < alim && tokens[sp].kind == TOK_IDENT && tokens[sp].data == FE_HASH_STR) {
                        elem = fe_ty_str();
                    }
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
        if (pos + 1u < limit && tokens[pos + 1u].kind == TOK_RPAREN) {
            pos += 2u;
            inner = fe_ty_unit();
        } else {
            // Tuple type `(T0, T1, ...)` up to FE_MAX_TUPLE_ELEMS (strictly non-recursive!)
            pos++; // consume `(`
            TypeDesc tup = fe_ty_make(FE_TY_TUPLE, 0u, 0u, 0u);
            TypeDesc first_elem = fe_ty_unknown();
            uint count = 0u;
            bool saw_comma = false;
            while (pos < limit && tokens[pos].kind != TOK_RPAREN && err_code == ERR_NONE) {
                if (count >= FE_MAX_TUPLE_ELEMS) { err_code = ERR_STACK_OVERFLOW; break; }
                bool eref = false;
                bool emut = false;
                if (tokens[pos].kind == TOK_AMP) {
                    eref = true;
                    pos++;
                    if (pos < limit && tokens[pos].kind == TOK_APOSTROPHE) {
                        pos++;
                        if (pos < limit && tokens[pos].kind == TOK_IDENT) pos++;
                    }
                    if (pos < limit && tokens[pos].kind == TOK_KW_MUT) { emut = true; pos++; }
                }
                TypeDesc ety = fe_ty_unknown();
                if (eref && pos < limit && tokens[pos].kind == TOK_IDENT && tokens[pos].data == FE_HASH_STR) {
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
                    // Resolve 1-level `type Alias = TargetType;` inside tuple elements (non-recursive, AGX-safe)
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
                inner = first_elem;
            } else {
                tup.len = count;
                inner = tup;
            }
        }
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
kernel void fe_extract_structs(
    device const Token*    tokens            [[buffer(0)]],
    device StructDef*      structs           [[buffer(1)]],
    device FieldDef*       fields            [[buffer(2)]],
    device const uint*     struct_sym_hashes [[buffer(3)]],
    device const uint*     struct_sym_ids    [[buffer(4)]],
    device const uint*     enum_sym_hashes   [[buffer(5)]],
    device const uint*     enum_sym_ids      [[buffer(6)]],
    device const ConstDef* consts            [[buffer(7)]],
    device const uint*     const_sym_hashes  [[buffer(8)]],
    device const uint*     const_sym_ids     [[buffer(9)]],
    constant FeParams&     params            [[buffer(10)]],
    uint sid [[thread_position_in_grid]]
) {
    if (sid >= params.num_structs) return;

    StructDef s = structs[sid];
    if (s.error_code != ERR_NONE) return;

    uint p = s.name_tok + 1u;
    uint end = s.end_tok;
    while (p < end && tokens[p].kind != TOK_LBRACE && tokens[p].kind != TOK_LPAREN && tokens[p].kind != TOK_SEMI) p++;
    if (p >= end || tokens[p].kind == TOK_SEMI) {
        // Unit struct `struct Foo;`
        s.field_count = 0u;
        s.byte_size = 8u;
        structs[sid] = s;
        return;
    }

    uint fcount = 0u;
    uint off = 0u;
    uint err = ERR_NONE;
    TypeDesc no_self = fe_ty_unknown();

    if (tokens[p].kind == TOK_LPAREN) {
        // Tuple struct: `struct Name(T0, T1, ...);`
        p++; // consume `(`
        while (p < end && tokens[p].kind != TOK_RPAREN && err == ERR_NONE) {
            if (tokens[p].kind == TOK_KW_PUB) p++;
            if (p >= end || tokens[p].kind == TOK_RPAREN) break;
            TypeDesc fty = fe_parse_type(
                tokens, p, end,
                struct_sym_hashes, struct_sym_ids, params.struct_sym_mask,
                enum_sym_hashes, enum_sym_ids, params.enum_sym_mask,
                consts, const_sym_hashes, const_sym_ids, params.const_sym_mask,
                no_self, err
            );
            if (err != ERR_NONE) break;
            if (fcount >= FE_MAX_STRUCT_FIELDS) { err = ERR_STACK_OVERFLOW; break; }
            FieldDef fd;
            fd.name_hash = 0x80000000u | fcount;
            fd.byte_offset = off;
            fd.field_idx = fcount;
            fd.pad = 0u;
            fd.ty = fty;
            fields[s.field_start + fcount] = fd;
            fcount++;
            off += 8u;
            if (p < end && tokens[p].kind == TOK_COMMA) p++;
        }
        s.field_count = fcount;
        s.byte_size = (off >= 8u) ? off : 8u;
        s.error_code = err;
        structs[sid] = s;
        return;
    }

    p++; // consume `{`

    while (p < end && tokens[p].kind != TOK_RBRACE && err == ERR_NONE) {
        if (tokens[p].kind == TOK_KW_PUB) p++;
        if (p >= end || tokens[p].kind == TOK_RBRACE) break;
        if (tokens[p].kind != TOK_IDENT) { err = ERR_SYNTAX; break; }
        uint fhash = tokens[p].data;
        p++;
        if (p >= end || tokens[p].kind != TOK_COLON) { err = ERR_SYNTAX; break; }
        p++; // consume `:`

        TypeDesc fty = fe_parse_type(
            tokens, p, end,
            struct_sym_hashes, struct_sym_ids, params.struct_sym_mask,
            enum_sym_hashes, enum_sym_ids, params.enum_sym_mask,
            consts, const_sym_hashes, const_sym_ids, params.const_sym_mask,
            no_self, err
        );
        if (err != ERR_NONE) break;

        if (fcount >= FE_MAX_STRUCT_FIELDS) { err = ERR_STACK_OVERFLOW; break; }
        FieldDef fd;
        fd.name_hash = fhash;
        fd.byte_offset = off;
        fd.field_idx = fcount;
        fd.pad = 0u;
        fd.ty = fty;
        fields[s.field_start + fcount] = fd;
        fcount++;
        off += 8u; // preliminary offset; refined in `fe_finalize_layouts` for nested aggregates

        if (p < end && tokens[p].kind == TOK_COMMA) p++;
    }

    s.field_count = fcount;
    s.byte_size = (off >= 8u) ? off : 8u;
    s.error_code = err;
    structs[sid] = s;
}

// Pass A2: Extract enum variants in parallel and register `Enum::Variant` in `variant_sym`.
kernel void fe_extract_enums(
    device const Token*    tokens             [[buffer(0)]],
    device EnumDef*        enums              [[buffer(1)]],
    device VariantDef*     variants           [[buffer(2)]],
    device const uint*     struct_sym_hashes  [[buffer(3)]],
    device const uint*     struct_sym_ids     [[buffer(4)]],
    device const uint*     enum_sym_hashes    [[buffer(5)]],
    device const uint*     enum_sym_ids       [[buffer(6)]],
    device atomic_uint*    variant_sym_hashes [[buffer(7)]],
    device uint*           variant_sym_ids    [[buffer(8)]],
    device const ConstDef* consts             [[buffer(9)]],
    device const uint*     const_sym_hashes   [[buffer(10)]],
    device const uint*     const_sym_ids      [[buffer(11)]],
    constant FeParams&     params             [[buffer(12)]],
    uint eid [[thread_position_in_grid]]
) {
    if (eid >= params.num_enums) return;

    EnumDef e = enums[eid];
    if (e.error_code != ERR_NONE) return;

    uint p = e.name_tok + 1u;
    uint end = e.end_tok;
    while (p < end && tokens[p].kind != TOK_LBRACE) p++;
    if (p >= end) {
        e.error_code = ERR_SYNTAX;
        enums[eid] = e;
        return;
    }
    p++; // consume `{`

    uint vcount = 0u;
    uint next_tag = 0u;
    uint max_sz = 8u;
    uint err = ERR_NONE;
    TypeDesc no_self = fe_ty_unknown();

    while (p < end && tokens[p].kind != TOK_RBRACE && err == ERR_NONE) {
        if (tokens[p].kind != TOK_IDENT) { err = ERR_SYNTAX; break; }
        uint vhash = tokens[p].data;
        p++;

        if (vcount >= FE_MAX_ENUM_VARIANTS) { err = ERR_STACK_OVERFLOW; break; }

        VariantDef v;
        v.enum_id = eid;
        v.tag = next_tag;
        v.name_hash = vhash;
        v.field_count = 0u;
        for (uint k = 0u; k < FE_MAX_VARIANT_FIELDS; k++) {
            v.field_offsets[k] = 0u;
            v.field_tys[k] = fe_ty_unknown();
        }

        uint voff = 8u; // offset 0 reserved for discriminant tag
        if (p < end && tokens[p].kind == TOK_LPAREN) {
            p++; // consume `(`
            while (p < end && tokens[p].kind != TOK_RPAREN && err == ERR_NONE) {
                if (v.field_count >= FE_MAX_VARIANT_FIELDS) { err = ERR_STACK_OVERFLOW; break; }
                TypeDesc pty = fe_parse_type(
                    tokens, p, end,
                    struct_sym_hashes, struct_sym_ids, params.struct_sym_mask,
                    enum_sym_hashes, enum_sym_ids, params.enum_sym_mask,
                    consts, const_sym_hashes, const_sym_ids, params.const_sym_mask,
                    no_self, err
                );
                if (err != ERR_NONE) break;
                uint fi = v.field_count;
                v.field_tys[fi] = pty;
                v.field_offsets[fi] = voff;
                v.field_count = fi + 1u;
                voff += 8u;
                if (p < end && tokens[p].kind == TOK_COMMA) p++;
            }
            if (p < end && tokens[p].kind == TOK_RPAREN) p++;
            else if (err == ERR_NONE) err = ERR_SYNTAX;
        }
        if (p < end && tokens[p].kind == TOK_EQ && err == ERR_NONE) {
            p++; // consume `=`
            if (p < end && tokens[p].kind == TOK_MINUS) {
                p++;
                if (p < end && fe_is_int_tok(tokens[p].kind)) {
                    next_tag = uint(-int(tokens[p].data));
                    p++;
                } else {
                    err = ERR_SYNTAX;
                }
            } else if (p < end && fe_is_int_tok(tokens[p].kind)) {
                next_tag = tokens[p].data;
                p++;
            } else if (p < end && tokens[p].kind == TOK_IDENT) {
                uint cid = fe_sym_lookup(const_sym_hashes, const_sym_ids, params.const_sym_mask, tokens[p].data);
                if (cid != 0xFFFFFFFFu && consts[cid].ty_kind != FE_TY_TYPE_ALIAS) {
                    next_tag = consts[cid].val_lo;
                    p++;
                } else {
                    err = ERR_SYNTAX;
                }
            } else {
                err = ERR_SYNTAX;
            }
            v.tag = next_tag;
        }
        next_tag = v.tag + 1u;

        uint vidx = e.variant_start + vcount;
        variants[vidx] = v;
        if (voff > max_sz) max_sz = voff;

        uint mangled = fnv1a_combine(e.name_hash, vhash);
        fe_sym_insert(variant_sym_hashes, variant_sym_ids, params.variant_sym_mask, mangled, vidx);

        vcount++;
        if (p < end && tokens[p].kind == TOK_COMMA) p++;
    }

    e.variant_count = vcount;
    e.byte_size = max_sz;
    e.error_code = err;
    enums[eid] = e;
}

// Pass A2: Extract all `impl TypeName { ... }` and `impl TraitName for TypeName { ... }` headers in parallel.
kernel void fe_extract_impls(
    device const Token* tokens            [[buffer(0)]],
    device const uint*  brace_depth       [[buffer(1)]],
    device const uint*  impl_start_toks   [[buffer(2)]],
    device ImplHeader*  impls             [[buffer(3)]],
    device const uint*  struct_sym_hashes [[buffer(4)]],
    device const uint*  struct_sym_ids    [[buffer(5)]],
    device const uint*  enum_sym_hashes   [[buffer(6)]],
    device const uint*  enum_sym_ids      [[buffer(7)]],
    device const uint*  trait_sym_hashes  [[buffer(8)]],
    device const uint*  trait_sym_ids     [[buffer(9)]],
    constant FeParams&  params            [[buffer(10)]],
    uint iid [[thread_position_in_grid]]
) {
    if (iid >= params.num_impls) return;

    uint start = impl_start_toks[iid];
    uint limit = params.num_tokens;
    uint first_tok = (start + 1u < limit) ? (start + 1u) : start;
    uint name_tok = first_tok;
    uint trait_id = 0xFFFFFFFFu;
    uint trait_name_tok = first_tok;
    uint err = ERR_NONE;

    // Detect `impl TraitName for TargetType { ... }`
    if (first_tok + 2u < limit && tokens[first_tok].kind == TOK_IDENT &&
        tokens[first_tok + 1u].kind == TOK_KW_FOR) {
        uint trait_hash = tokens[first_tok].data;
        trait_name_tok = first_tok;
        uint tid = fe_sym_lookup(trait_sym_hashes, trait_sym_ids, params.trait_sym_mask, trait_hash);
        if (tid == 0xFFFFFFFFu) {
            err = ERR_UNKNOWN_TRAIT;
        } else {
            trait_id = tid;
        }
        name_tok = first_tok + 2u;
    }

    uint target_hash = (name_tok < limit && tokens[name_tok].kind == TOK_IDENT) ? tokens[name_tok].data : 0u;
    uint target_kind = FE_TY_UNKNOWN;
    uint target_id = 0xFFFFFFFFu;

    if (err == ERR_NONE) {
        uint sid = fe_sym_lookup(struct_sym_hashes, struct_sym_ids, params.struct_sym_mask, target_hash);
        if (sid != 0xFFFFFFFFu) {
            target_kind = FE_TY_STRUCT;
            target_id = sid;
        } else {
            uint eid = fe_sym_lookup(enum_sym_hashes, enum_sym_ids, params.enum_sym_mask, target_hash);
            if (eid != 0xFFFFFFFFu) {
                target_kind = FE_TY_ENUM;
                target_id = eid;
            } else if (target_hash == FE_HASH_I64 || target_hash == FE_HASH_ISIZE) {
                target_kind = FE_TY_I64; target_id = 0u;
            } else if (target_hash == FE_HASH_U64 || target_hash == FE_HASH_USIZE) {
                target_kind = FE_TY_U64; target_id = 0u;
            } else if (target_hash == FE_HASH_I32) {
                target_kind = FE_TY_I32; target_id = 0u;
            } else if (target_hash == FE_HASH_U32) {
                target_kind = FE_TY_U32; target_id = 0u;
            } else if (target_hash == FE_HASH_U8) {
                target_kind = FE_TY_U8; target_id = 0u;
            } else if (target_hash == FE_HASH_F64 || target_hash == FE_HASH_F32) {
                target_kind = FE_TY_F64; target_id = 0u;
            } else if (target_hash == FE_HASH_BOOL) {
                target_kind = FE_TY_BOOL; target_id = 0u;
            } else {
                err = ERR_UNKNOWN_TYPE;
            }
        }
    }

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

    ImplHeader ih;
    ih.start_tok = start;
    ih.end_tok = end_tok;
    ih.body_tok = body_tok;
    ih.target_name_tok = name_tok;
    ih.target_hash = target_hash;
    ih.target_kind = target_kind;
    ih.target_id = target_id;
    ih.error_code = err;
    ih.trait_id = trait_id;
    ih.trait_name_tok = trait_name_tok;
    ih.pad0 = 0u;
    ih.pad1 = 0u;
    impls[iid] = ih;
}

// Pass A3: Resolve exact inline byte sizes & offsets for nested structs, enums, and arrays.
// Dispatched across `max(num_structs, num_enums)` threads; run 4 iterations in one command batch.
kernel void fe_finalize_layouts(
    device StructDef*  structs [[buffer(0)]],
    device FieldDef*   fields  [[buffer(1)]],
    device EnumDef*    enums   [[buffer(2)]],
    device VariantDef* variants[[buffer(3)]],
    constant FeParams& params  [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < params.num_structs) {
        StructDef s = structs[gid];
        uint off = 0u;
        for (uint fi = 0u; fi < s.field_count; fi++) {
            uint idx = s.field_start + fi;
            FieldDef fd = fields[idx];
            fd.byte_offset = off;
            fields[idx] = fd;
            off += fe_type_byte_size(fd.ty, structs, enums);
        }
        s.byte_size = (off >= 8u) ? off : 8u;
        structs[gid] = s;
    }

    if (gid < params.num_enums) {
        EnumDef e = enums[gid];
        uint max_sz = 8u;
        for (uint vi = 0u; vi < e.variant_count; vi++) {
            uint vidx = e.variant_start + vi;
            VariantDef v = variants[vidx];
            uint off = 8u;
            for (uint k = 0u; k < v.field_count; k++) {
                v.field_offsets[k] = off;
                off += fe_type_byte_size(v.field_tys[k], structs, enums);
            }
            variants[vidx] = v;
            if (off > max_sz) max_sz = off;
        }
        e.byte_size = max_sz;
        enums[gid] = e;
    }
}

// Pass A4: Extract all free functions AND `impl` methods (incl. default trait methods) in parallel,
// compute sret & scratch caps, record parameter types, and insert into lock-free `fn_sym`.
kernel void fe_extract_fns(
    device const Token*      tokens            [[buffer(0)]],
    device const uint*       brace_depth       [[buffer(1)]],
    device const uint*       fn_start_toks     [[buffer(2)]],
    device const ImplHeader* impls             [[buffer(3)]],
    device const StructDef*  structs           [[buffer(4)]],
    device const EnumDef*    enums             [[buffer(5)]],
    device const uint*       struct_sym_hashes [[buffer(6)]],
    device const uint*       struct_sym_ids    [[buffer(7)]],
    device const uint*       enum_sym_hashes   [[buffer(8)]],
    device const uint*       enum_sym_ids      [[buffer(9)]],
    device const ConstDef*   consts            [[buffer(10)]],
    device const uint*       const_sym_hashes  [[buffer(11)]],
    device const uint*       const_sym_ids     [[buffer(12)]],
    device FeFnHeader*       fn_headers        [[buffer(13)]],
    device TypeDesc*         fn_param_tys      [[buffer(14)]],
    device MethodInfo*       methods           [[buffer(15)]],
    device uint*             scratch_caps      [[buffer(16)]],
    device atomic_uint*      fn_sym_hashes     [[buffer(17)]],
    device uint*             fn_sym_ids        [[buffer(18)]],
    device const uint*       fn_forced_impl_ids[[buffer(19)]],
    constant FeParams&       params            [[buffer(20)]],
    uint fid [[thread_position_in_grid]]
) {
    if (fid >= params.num_fns) return;

    uint start = fn_start_toks[fid];
    uint limit = params.num_tokens;
    uint fn_depth = brace_depth[start];

    // Determine if this `fn` sits inside an `impl` block (or is a synthesized default trait method).
    uint impl_id = 0xFFFFFFFFu;
    TypeDesc self_ty = fe_ty_unknown();
    uint target_hash = 0u;
    uint flags = 0u;

    uint forced_iid = (params.num_traits > 0u) ? fn_forced_impl_ids[fid] : 0xFFFFFFFFu;
    if (forced_iid != 0xFFFFFFFFu && forced_iid < params.num_impls) {
        ImplHeader ih = impls[forced_iid];
        impl_id = forced_iid;
        flags |= FE_FN_FLAG_IS_METHOD;
        target_hash = ih.target_hash;
        if (ih.target_kind != FE_TY_UNKNOWN) {
            self_ty = fe_ty_make(ih.target_kind, (ih.target_kind == FE_TY_STRUCT || ih.target_kind == FE_TY_ENUM) ? ih.target_id : 0u, 0u, 0u);
        }
    } else if (fn_depth == 1u && params.num_impls > 0u) {
        // Upper-bound binary search for last impl with `start_tok < start`.
        uint lo = 0u;
        uint hi = params.num_impls;
        while (lo < hi) {
            uint mid = (lo + hi) >> 1;
            if (impls[mid].start_tok < start) lo = mid + 1u;
            else hi = mid;
        }
        if (lo > 0u) {
            uint cand = lo - 1u;
            ImplHeader ih = impls[cand];
            if (start > ih.body_tok && start < ih.end_tok) {
                impl_id = cand;
                flags |= FE_FN_FLAG_IS_METHOD;
                target_hash = ih.target_hash;
                if (ih.target_kind != FE_TY_UNKNOWN) {
                    self_ty = fe_ty_make(ih.target_kind, (ih.target_kind == FE_TY_STRUCT || ih.target_kind == FE_TY_ENUM) ? ih.target_id : 0u, 0u, 0u);
                }
            }
        }
    }

    uint name_tok = (start + 1u < limit) ? (start + 1u) : start;
    uint raw_hash = (tokens[name_tok].kind == TOK_IDENT) ? tokens[name_tok].data : 0u;
    uint mangled_hash = (impl_id != 0xFFFFFFFFu && target_hash != 0u && raw_hash != 0u)
        ? fnv1a_combine(target_hash, raw_hash)
        : raw_hash;

    // Parse parameter list `(...)`
    uint p = name_tok + 1u;
    uint param_count = 0u;
    uint self_is_ref = 0u;
    uint self_is_mut = 0u;
    uint sig_err = ERR_NONE;

    uint pbase = fid * FE_MAX_FN_PARAMS;
    for (uint k = 0u; k < FE_MAX_FN_PARAMS; k++) {
        fn_param_tys[pbase + k] = fe_ty_unknown();
    }

    if (p < limit && tokens[p].kind == TOK_LPAREN) {
        p++; // consume `(`
        while (p < limit && tokens[p].kind != TOK_RPAREN) {
            uint param_start = p;
            if (param_count >= FE_MAX_FN_PARAMS) { sig_err = ERR_STACK_OVERFLOW; break; }

            // Check receiver forms: `self`, `mut self`, `&self`, `&mut self`
            if (tokens[p].kind == TOK_AMP && (p + 1u < limit)) {
                uint q = p + 1u;
                bool rmut = false;
                if (tokens[q].kind == TOK_APOSTROPHE) {
                    q++;
                    if (q < limit && tokens[q].kind == TOK_IDENT) q++;
                }
                if (q < limit && tokens[q].kind == TOK_KW_MUT) {
                    rmut = true;
                    q++;
                }
                if (q < limit && fe_is_self_val(tokens[q])) {
                    flags |= FE_FN_FLAG_HAS_SELF;
                    self_is_ref = 1u;
                    self_is_mut = rmut ? 1u : 0u;
                    fn_param_tys[pbase + param_count] = fe_ty_make_ref(self_ty, rmut);
                    param_count++;
                    p = q + 1u;
                    if (p < limit && tokens[p].kind == TOK_COMMA) p++;
                    continue;
                }
            }
            if (fe_is_self_val(tokens[p]) ||
                (tokens[p].kind == TOK_KW_MUT && p + 1u < limit && fe_is_self_val(tokens[p + 1u]))) {
                if (tokens[p].kind == TOK_KW_MUT) {
                    self_is_mut = 1u;
                    p++;
                }
                flags |= FE_FN_FLAG_HAS_SELF;
                fn_param_tys[pbase + param_count] = self_ty;
                param_count++;
                p++;
                if (p < limit && tokens[p].kind == TOK_COMMA) p++;
                continue;
            }

            // Standard parameter: `[mut] ident : Type`
            if (tokens[p].kind == TOK_KW_MUT) p++;
            if (p < limit && (tokens[p].kind == TOK_IDENT || fe_is_underscore(tokens[p]))) {
                p++;
            }
            if (p < limit && tokens[p].kind == TOK_COLON) {
                p++;
                uint perr = ERR_NONE;
                TypeDesc pty = fe_parse_type(
                    tokens, p, limit,
                    struct_sym_hashes, struct_sym_ids, params.struct_sym_mask,
                    enum_sym_hashes, enum_sym_ids, params.enum_sym_mask,
                    consts, const_sym_hashes, const_sym_ids, params.const_sym_mask,
                    self_ty, perr
                );
                if (perr != ERR_NONE && sig_err == ERR_NONE) sig_err = perr;
                fn_param_tys[pbase + param_count] = pty;
                param_count++;
            }
            // Skip any remaining tokens in this param up to depth-0 `,` or `)`
            uint pdepth = 0u;
            while (p < limit) {
                uint pk = tokens[p].kind;
                if (pk == TOK_LPAREN || pk == TOK_LBRACKET) pdepth++;
                else if (pk == TOK_RPAREN) {
                    if (pdepth == 0u) break;
                    pdepth--;
                } else if (pk == TOK_RBRACKET) {
                    if (pdepth > 0u) pdepth--;
                } else if (pk == TOK_COMMA && pdepth == 0u) {
                    break;
                }
                p++;
            }
            if (p < limit && tokens[p].kind == TOK_COMMA) p++;
            if (p == param_start) {
                if (sig_err == ERR_NONE) sig_err = ERR_SYNTAX;
                break;
            }
        }
        if (p < limit && tokens[p].kind == TOK_RPAREN) p++;
    }

    // Parse optional return type `-> Type`
    TypeDesc ret_ty = fe_ty_unit();
    if (p < limit && tokens[p].kind == TOK_ARROW) {
        p++;
        uint rerr = ERR_NONE;
        ret_ty = fe_parse_type(
            tokens, p, limit,
            struct_sym_hashes, struct_sym_ids, params.struct_sym_mask,
            enum_sym_hashes, enum_sym_ids, params.enum_sym_mask,
            consts, const_sym_hashes, const_sym_ids, params.const_sym_mask,
            self_ty, rerr
        );
        if (rerr != ERR_NONE && sig_err == ERR_NONE) sig_err = rerr;
    }

    uint ret_byte_size = 0u;
    if (fe_ty_is_aggregate(ret_ty)) {
        flags |= FE_FN_FLAG_HAS_SRET;
        ret_byte_size = fe_type_byte_size(ret_ty, structs, enums);
    }

    // Find opening `{` at `brace_depth == fn_depth`
    uint body_tok = limit;
    while (p < limit) {
        if (tokens[p].kind == TOK_LBRACE && brace_depth[p] == fn_depth) {
            body_tok = p;
            break;
        }
        p++;
    }

    // Find matching closing `}` at `brace_depth == fn_depth + 1`
    uint end_tok = limit;
    if (body_tok < limit) {
        for (uint q = body_tok + 1u; q < limit; q++) {
            if (tokens[q].kind == TOK_RBRACE && brace_depth[q] == fn_depth + 1u) {
                end_tok = q + 1u;
                break;
            }
        }
    }

    uint tok_len = (end_tok > start) ? (end_tok - start) : 0u;
    uint cap = tok_len * 14u + 256u;

    FeFnHeader h;
    h.start_tok = start;
    h.end_tok = end_tok;
    h.body_tok = body_tok;
    h.name_tok = name_tok;
    h.name_hash = mangled_hash;
    h.raw_name_hash = raw_hash;
    h.param_count = param_count;
    h.flags = flags | ((sig_err & 0xFFu) << 24);
    h.impl_id = impl_id;
    h.scratch_offset = 0u;
    h.scratch_cap = cap;
    h.ret_byte_size = ret_byte_size;
    h.ret_ty = ret_ty;
    fn_headers[fid] = h;
    scratch_caps[fid] = cap;

    MethodInfo mi;
    mi.fn_id = fid;
    mi.impl_id = impl_id;
    mi.target_hash = target_hash;
    mi.method_hash = raw_hash;
    mi.mangled_hash = mangled_hash;
    mi.has_self = ((flags & FE_FN_FLAG_HAS_SELF) != 0u) ? 1u : 0u;
    mi.self_is_ref = self_is_ref;
    mi.self_is_mut = self_is_mut;
    methods[fid] = mi;

    fe_sym_insert(fn_sym_hashes, fn_sym_ids, params.fn_sym_mask, mangled_hash, fid);
}

// ============================================================================
// Stage B: Parallel Function Compilation + Union-Find Type Inference & Lowering
// ============================================================================

constant uint FE_MAX_LOCALS         = 96;
constant uint FE_MAX_TY_VARS        = 240;
constant uint FE_MAX_OP_STACK       = 32;
constant uint FE_MAX_VAL_STACK      = 32;
constant uint FE_MAX_CTRL_STACK     = 24;
constant uint FE_MAX_PATCHES        = 64;
constant uint FE_MAX_ADDR_TAKEN     = 24;
constant uint FE_MAX_REGS           = 254;
constant uint FE_MAX_CLOSURES       = 8;
constant uint FE_MAX_CLOSURE_PARAMS = 4;
constant uint FE_MAX_CL_CALL_DEPTH  = 4;

// Operator / Expression-frame kinds (uint, never uchar switch!)
constant uint FE_OPK_LPAREN       = 1;
constant uint FE_OPK_CALL         = 2;
constant uint FE_OPK_VARIANT      = 3;
constant uint FE_OPK_STRUCT_LIT   = 4;
constant uint FE_OPK_ARRAY_LIT    = 5;
constant uint FE_OPK_INDEX        = 6;
constant uint FE_OPK_UNARY        = 7;
constant uint FE_OPK_DEREF        = 8;
constant uint FE_OPK_REF          = 9;
constant uint FE_OPK_BIN          = 10;
constant uint FE_OPK_AND          = 11;
constant uint FE_OPK_OR           = 12;
constant uint FE_OPK_BUILTIN      = 13;
constant uint FE_OPK_TUPLE        = 14;
constant uint FE_OPK_SLICE_RANGE  = 15;
constant uint FE_OPK_CLOSURE_CALL = 16;
constant uint FE_OPK_CLOSURE_BODY = 17;
constant uint FE_OPK_IF_COND      = 18;
constant uint FE_OPK_IF_THEN      = 19;
constant uint FE_OPK_IF_ELSE      = 20;
constant uint FE_OPK_TUPLE_STRUCT = 21;
constant uint FE_OPK_BLOCK        = 22;
constant uint FE_OPK_LET_INIT     = 23;

// Control-flow frame kinds
constant uint FE_CTRL_FN             = 0;
constant uint FE_CTRL_BLOCK          = 1;
constant uint FE_CTRL_IF             = 2;
constant uint FE_CTRL_ELSE           = 3;
constant uint FE_CTRL_WHILE          = 4;
constant uint FE_CTRL_LOOP           = 5;
constant uint FE_CTRL_FOR            = 6;
constant uint FE_CTRL_MATCH          = 7;
constant uint FE_CTRL_MATCH_ARM      = 8;
constant uint FE_CTRL_CLOSURE_INLINE = 9;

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

    // Address-taken local variable hashes (pre-scanned once per function)
    uint addr_taken_count;
    uint addr_taken_hashes[FE_MAX_ADDR_TAKEN];

    // Local closures table (inline-evaluated with zero extra GPU passes and full local capture!)
    uint         closure_count;
    FeClosureDef closures[FE_MAX_CLOSURES];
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
        } else if (ek_a == FE_TY_ARRAY && a.flags != b.flags) {
            ok = false;
        } else if (ek_a == FE_TY_SLICE && ((a.flags & 0xFFFFu) != (b.flags & 0xFFFFu))) {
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
        } else if (ek_a == FE_TY_SLICE && ((a.flags & 0xFFFFu) != (b.flags & 0xFFFFu))) {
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
        fe_unify_leaf(fe_ty_elem(expected), fe_ty_elem(actual), elem_ok);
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
        fe_unify_leaf(fe_ty_elem(expected), fe_ty_elem(fe_ty_deref(actual)), elem_ok);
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
    return 0xFFFFFFFFu;
}

inline uint fe_builtin_arity(uint bi) {
    if (bi == FE_BI_WRITE_NL) return 0u;
    if (bi == FE_BI_PRINT_I64 || bi == FE_BI_WRITE_I64 || bi == FE_BI_ALLOC ||
        bi == FE_BI_DEALLOC || bi == FE_BI_EXIT || bi == FE_BI_TRAP || bi == FE_BI_F64_FROM_BITS ||
        bi == FE_BI_HASH_KEY || bi == FE_BI_RAW_REF) return 1u;
    if (bi == FE_BI_WRITE_STR || bi == FE_BI_LOAD64 || bi == FE_BI_LOAD8 ||
        bi == FE_BI_MAKE_STR || bi == FE_BI_MAKE_BYTES ||
        (bi >= FE_BI_WRAPPING_ADD && bi <= FE_BI_ROTR64) ||
        (bi >= FE_BI_MIN && bi <= FE_BI_CONTAINS) ||
        bi == FE_BI_SAT_ADD || bi == FE_BI_SAT_SUB || bi == FE_BI_SEQ_FILL || bi == FE_BI_SPLIT_AT ||
        bi == FE_BI_OPT_SOME_FROM_SLOT || bi == FE_BI_MEM_SWAP || bi == FE_BI_MEM_REPLACE ||
        (bi >= FE_BI_POW && bi <= FE_BI_STR_REPEAT) || bi == FE_BI_STR_SPLIT_ONCE) return 2u;
    if (bi == FE_BI_REALLOC || bi == FE_BI_STORE64 || bi == FE_BI_STORE8 ||
        bi == FE_BI_CLAMP || bi == FE_BI_SEQ_SWAP ||
        bi == FE_BI_SLOT_STORE || bi == FE_BI_SLOT_EQ || bi == FE_BI_SLOT_CMP || bi == FE_BI_FMADD ||
        bi == FE_BI_STR_REPLACE) return 3u;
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
            // `PRELUDE_VEC` stores all scalar elements in 8-byte slots (stride 8 even for Vec<u8>)!
            out_is_u8 = false;
            out_elem_ty = vet;
            return true;
        }
    }
    return false;
}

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
                    is_u8 = false; // `Vec<T>` stores 8-byte slots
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

// mode: 0 = starts_with, 1 = ends_with, 2 = contains
__attribute__((noinline))
static uchar fe_emit_seq_pred(
    thread FeState& st,
    uchar           obj_ptr,
    uchar           obj_len,
    uchar           pat_ptr,
    uchar           pat_len,
    uint            mode,
    bool            is_u8
) {
    uchar r_res  = fe_alloc_temp(st);
    uchar r_base = fe_alloc_temp(st);
    uchar r_i    = fe_alloc_temp(st);
    uchar r_cmp  = fe_alloc_temp(st);
    uchar r_e1   = fe_alloc_temp(st);
    uchar r_e2   = fe_alloc_temp(st);

    if (mode == 0u || mode == 1u) {
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(obj_len), uint(pat_len), 0));
        uint j_short = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        if (mode == 0u) {
            fe_emit(st, encode_insn(OP_MOV, uint(r_base), uint(obj_ptr), 0u, 0));
        } else {
            fe_emit(st, encode_insn(OP_SUB, uint(r_base), uint(obj_len), uint(pat_len), 0));
            if (!is_u8) {
                fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_base), uint(r_base), 0u, 3));
            }
            fe_emit(st, encode_insn(OP_ADD, uint(r_base), uint(obj_ptr), uint(r_base), 0));
        }
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
        uint loop_pc = st.pc;
        fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_i), uint(pat_len), 0));
        uint j_hit = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        if (is_u8) {
            fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_e1), uint(r_base), uint(r_i), 0));
            fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_e2), uint(pat_ptr), uint(r_i), 0));
        } else {
            fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(r_e1), uint(r_base), uint(r_i), 0));
            fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(r_e2), uint(pat_ptr), uint(r_i), 0));
        }
        fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_e1), uint(r_e2), 0));
        uint j_ne = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
        fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(loop_pc) - int(st.pc)));
        fe_patch_jmp(st, j_hit, st.pc);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, 1));
        fe_patch_jmp(st, j_short, st.pc);
        fe_patch_jmp(st, j_ne, st.pc);
        return r_res;
    }

    // mode == 2u: `contains`
    uchar r_s   = fe_alloc_temp(st);
    uchar r_lim = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, 1));
    uint j_empty_pat = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(pat_len), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(obj_len), uint(pat_len), 0));
    uint j_short2 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_lim), uint(obj_len), uint(pat_len), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_s), 0u, 0u, 0));
    uint outer_pc = st.pc;
    fe_emit(st, encode_insn(OP_ULE, uint(r_cmp), uint(r_s), uint(r_lim), 0));
    uint j_not_found = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    if (is_u8) {
        fe_emit(st, encode_insn(OP_ADD, uint(r_base), uint(obj_ptr), uint(r_s), 0));
    } else {
        fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_base), uint(r_s), 0u, 3));
        fe_emit(st, encode_insn(OP_ADD, uint(r_base), uint(obj_ptr), uint(r_base), 0));
    }
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
    uint inner_pc = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_i), uint(pat_len), 0));
    uint j_found = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    if (is_u8) {
        fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_e1), uint(r_base), uint(r_i), 0));
        fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_e2), uint(pat_ptr), uint(r_i), 0));
    } else {
        fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(r_e1), uint(r_base), uint(r_i), 0));
        fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(r_e2), uint(pat_ptr), uint(r_i), 0));
    }
    fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_e1), uint(r_e2), 0));
    uint j_next_s = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(inner_pc) - int(st.pc)));
    fe_patch_jmp(st, j_next_s, st.pc);
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_s), uint(r_s), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(outer_pc) - int(st.pc)));
    fe_patch_jmp(st, j_found, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, 1));
    fe_patch_jmp(st, j_empty_pat, st.pc);
    fe_patch_jmp(st, j_short2, st.pc);
    fe_patch_jmp(st, j_not_found, st.pc);
    return r_res;
}

// Narrow a 64-bit integer register to exact width for `u8`, `u32`, `i32`.
inline void fe_emit_int_narrow(thread FeState& st, uchar reg, TypeDesc ty) {
    if (ty.kind == FE_TY_U8) {
        fe_emit(st, encode_insn(OP_AND_MASK, uint(reg), uint(reg), 0u, 8));
    } else if (ty.kind == FE_TY_U32) {
        fe_emit(st, encode_insn(OP_AND_MASK, uint(reg), uint(reg), 0u, 32));
    } else if (ty.kind == FE_TY_I32) {
        fe_emit(st, encode_insn(OP_SHL_IMM, uint(reg), uint(reg), 0u, 32));
        fe_emit(st, encode_insn(OP_SHR_IMM, uint(reg), uint(reg), 0u, 32));
    }
}

// Bounds-checked in-place swap `seq.swap(a, b)` for `u8`, 8B scalars, and aggregate elements.
__attribute__((noinline))
static void fe_emit_seq_swap(
    thread FeState& st,
    uchar           hdr_reg,
    uchar           idx_a,
    uchar           idx_b,
    uint            esz,
    bool            is_u8
) {
    uint need = max(uint(hdr_reg), max(uint(idx_a), uint(idx_b))) + 1u;
    if (st.temp_top < need) st.temp_top = need;
    uchar r_ptr = fe_alloc_temp(st);
    uchar r_len = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(hdr_reg), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(hdr_reg), 0u, 8));
    fe_emit_bounds_check_reg(st, idx_a, r_len);
    fe_emit_bounds_check_reg(st, idx_b, r_len);
    if (is_u8) {
        uchar pa = fe_alloc_temp(st);
        uchar pb = fe_alloc_temp(st);
        uchar va = fe_alloc_temp(st);
        uchar vb = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ADD, uint(pa), uint(r_ptr), uint(idx_a), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(pb), uint(r_ptr), uint(idx_b), 0));
        fe_emit(st, encode_insn(OP_LOAD8, uint(va), uint(pa), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD8, uint(vb), uint(pb), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE8, uint(pa), uint(vb), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE8, uint(pb), uint(va), 0u, 0));
    } else if (esz == 8u) {
        uchar va = fe_alloc_temp(st);
        uchar vb = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(va), uint(r_ptr), uint(idx_a), 0));
        fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(vb), uint(r_ptr), uint(idx_b), 0));
        fe_emit(st, encode_insn(OP_STORE_IDX64, uint(r_ptr), uint(idx_a), uint(vb), 0));
        fe_emit(st, encode_insn(OP_STORE_IDX64, uint(r_ptr), uint(idx_b), uint(va), 0));
    } else {
        uchar r_sz = fe_alloc_temp(st);
        uchar pa = fe_alloc_temp(st);
        uchar pb = fe_alloc_temp(st);
        uchar va = fe_alloc_temp(st);
        uchar vb = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
        fe_emit(st, encode_insn(OP_MUL, uint(pa), uint(idx_a), uint(r_sz), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(pa), uint(r_ptr), uint(pa), 0));
        fe_emit(st, encode_insn(OP_MUL, uint(pb), uint(idx_b), uint(r_sz), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(pb), uint(r_ptr), uint(pb), 0));
        uint qwords = (esz + 7u) >> 3;
        for (uint qi = 0u; qi < qwords; qi++) {
            int off = int(qi * 8u);
            fe_emit(st, encode_insn(OP_LOAD64, uint(va), uint(pa), 0u, off));
            fe_emit(st, encode_insn(OP_LOAD64, uint(vb), uint(pb), 0u, off));
            fe_emit(st, encode_insn(OP_STORE64, uint(pa), uint(vb), 0u, off));
            fe_emit(st, encode_insn(OP_STORE64, uint(pb), uint(va), 0u, off));
        }
    }
}

// In-place reverse `seq.reverse()` for `u8`, 8B scalars, and aggregate elements.
__attribute__((noinline))
static void fe_emit_seq_reverse(
    thread FeState& st,
    uchar           hdr_reg,
    uint            esz,
    bool            is_u8
) {
    if (st.temp_top < uint(hdr_reg) + 1u) st.temp_top = uint(hdr_reg) + 1u;
    uchar r_ptr = fe_alloc_temp(st);
    uchar r_lo  = fe_alloc_temp(st);
    uchar r_hi  = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(hdr_reg), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_hi), uint(hdr_reg), 0u, 8));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_lo), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_hi), uint(r_hi), 0u, -1));
    uint lpc = st.pc;
    fe_emit(st, encode_insn(OP_LT, uint(r_cmp), uint(r_lo), uint(r_hi), 0));
    uint j_done = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    if (is_u8) {
        uchar pa = fe_alloc_temp(st);
        uchar pb = fe_alloc_temp(st);
        uchar va = fe_alloc_temp(st);
        uchar vb = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ADD, uint(pa), uint(r_ptr), uint(r_lo), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(pb), uint(r_ptr), uint(r_hi), 0));
        fe_emit(st, encode_insn(OP_LOAD8, uint(va), uint(pa), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD8, uint(vb), uint(pb), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE8, uint(pa), uint(vb), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE8, uint(pb), uint(va), 0u, 0));
    } else if (esz == 8u) {
        uchar va = fe_alloc_temp(st);
        uchar vb = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(va), uint(r_ptr), uint(r_lo), 0));
        fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(vb), uint(r_ptr), uint(r_hi), 0));
        fe_emit(st, encode_insn(OP_STORE_IDX64, uint(r_ptr), uint(r_lo), uint(vb), 0));
        fe_emit(st, encode_insn(OP_STORE_IDX64, uint(r_ptr), uint(r_hi), uint(va), 0));
    } else {
        uchar r_sz = fe_alloc_temp(st);
        uchar pa = fe_alloc_temp(st);
        uchar pb = fe_alloc_temp(st);
        uchar va = fe_alloc_temp(st);
        uchar vb = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
        fe_emit(st, encode_insn(OP_MUL, uint(pa), uint(r_lo), uint(r_sz), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(pa), uint(r_ptr), uint(pa), 0));
        fe_emit(st, encode_insn(OP_MUL, uint(pb), uint(r_hi), uint(r_sz), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(pb), uint(r_ptr), uint(pb), 0));
        uint qwords = (esz + 7u) >> 3;
        for (uint qi = 0u; qi < qwords; qi++) {
            int off = int(qi * 8u);
            fe_emit(st, encode_insn(OP_LOAD64, uint(va), uint(pa), 0u, off));
            fe_emit(st, encode_insn(OP_LOAD64, uint(vb), uint(pb), 0u, off));
            fe_emit(st, encode_insn(OP_STORE64, uint(pa), uint(vb), 0u, off));
            fe_emit(st, encode_insn(OP_STORE64, uint(pb), uint(va), 0u, off));
        }
    }
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_lo), uint(r_lo), 0u, 1));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_hi), uint(r_hi), 0u, -1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lpc) - int(st.pc)));
    fe_patch_jmp(st, j_done, st.pc);
}

// In-place fill `seq.fill(val)` for `u8`, 8B scalars, and aggregate elements.
__attribute__((noinline))
static void fe_emit_seq_fill(
    thread FeState& st,
    uchar           hdr_reg,
    uchar           val_reg,
    uint            esz,
    bool            is_u8
) {
    uint need = max(uint(hdr_reg), uint(val_reg)) + 1u;
    if (st.temp_top < need) st.temp_top = need;
    uchar r_ptr = fe_alloc_temp(st);
    uchar r_len = fe_alloc_temp(st);
    uchar r_i   = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(hdr_reg), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(hdr_reg), 0u, 8));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
    uint lpc = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_i), uint(r_len), 0));
    uint j_done = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    if (is_u8) {
        uchar p = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ADD, uint(p), uint(r_ptr), uint(r_i), 0));
        fe_emit(st, encode_insn(OP_STORE8, uint(p), uint(val_reg), 0u, 0));
    } else if (esz == 8u) {
        fe_emit(st, encode_insn(OP_STORE_IDX64, uint(r_ptr), uint(r_i), uint(val_reg), 0));
    } else {
        uchar r_sz = fe_alloc_temp(st);
        uchar p = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
        fe_emit(st, encode_insn(OP_MUL, uint(p), uint(r_i), uint(r_sz), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(p), uint(r_ptr), uint(p), 0));
        fe_emit_memcpy_qwords(st, p, 0u, val_reg, 0u, esz);
    }
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lpc) - int(st.pc)));
    fe_patch_jmp(st, j_done, st.pc);
}

// Emit bit manipulation intrinsics (`op_kind`: 0=count_ones, 1=leading_zeros, 2=trailing_zeros, 3=swap_bytes).
__attribute__((noinline))
static void fe_emit_bit_intrinsic(
    thread FeState& st,
    uchar           dst,
    uchar           src_r,
    TypeDesc        ty,
    uint            op_kind
) {
    uint need = max(uint(dst), uint(src_r)) + 1u;
    if (st.temp_top < need) st.temp_top = need;
    uint bits = (ty.kind == FE_TY_U8) ? 8u : ((ty.kind == FE_TY_U32 || ty.kind == FE_TY_I32) ? 32u : 64u);
    if (op_kind == 0u) {
        // count_ones -> hardware SIMD CNT + ADDV
        if (bits == 8u) {
            uchar r_x = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_AND_MASK, uint(r_x), uint(src_r), 0u, 8));
            fe_emit(st, encode_insn(OP_POPCNT, uint(dst), uint(r_x), 1u, 0));
        } else {
            fe_emit(st, encode_insn(OP_POPCNT, uint(dst), uint(src_r), (bits == 32u) ? 1u : 0u, 0));
        }
    } else if (op_kind == 1u) {
        // leading_zeros -> 1-insn hardware ARM64 CLZ
        if (bits == 8u) {
            uchar r_x = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_AND_MASK, uint(r_x), uint(src_r), 0u, 8));
            fe_emit(st, encode_insn(OP_CLZ, uint(dst), uint(r_x), 1u, 0));
            fe_emit(st, encode_insn(OP_ADD_IMM, uint(dst), uint(dst), 0u, -24));
        } else {
            fe_emit(st, encode_insn(OP_CLZ, uint(dst), uint(src_r), (bits == 32u) ? 1u : 0u, 0));
        }
    } else if (op_kind == 2u) {
        // trailing_zeros -> 2-insn hardware ARM64 RBIT + CLZ
        if (bits == 8u) {
            uchar r_x = fe_alloc_temp(st);
            uchar r_m = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_AND_MASK, uint(r_x), uint(src_r), 0u, 8));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_m), 0u, 0u, 256));
            fe_emit(st, encode_insn(OP_BIT_OR, uint(r_x), uint(r_x), uint(r_m), 0));
            fe_emit(st, encode_insn(OP_CTZ, uint(dst), uint(r_x), 1u, 0));
        } else {
            fe_emit(st, encode_insn(OP_CTZ, uint(dst), uint(src_r), (bits == 32u) ? 1u : 0u, 0));
        }
    } else {
        // swap_bytes -> 1-insn hardware ARM64 REV
        if (bits == 8u) {
            fe_emit(st, encode_insn(OP_AND_MASK, uint(dst), uint(src_r), 0u, 8));
        } else {
            fe_emit(st, encode_insn(OP_BSWAP, uint(dst), uint(src_r), (bits == 32u) ? 1u : 0u, 0));
            if (ty.kind == FE_TY_I32) {
                fe_emit_int_narrow(st, dst, ty);
            }
        }
    }
}

// Exact saturating_add / saturating_sub for `u8`, `u32`, `u64`, `i32`, `i64`.
__attribute__((noinline))
static void fe_emit_sat_arith(
    thread FeState& st,
    uchar           dst,
    uchar           r_a,
    uchar           r_b,
    TypeDesc        ty,
    bool            is_sub
) {
    uint need = max(uint(dst), max(uint(r_a), uint(r_b))) + 1u;
    if (st.temp_top < need) st.temp_top = need;
    uchar r_cmp = fe_alloc_temp(st);
    if (ty.kind == FE_TY_U8 || ty.kind == FE_TY_U32) {
        if (is_sub) {
            fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_a), uint(r_b), 0));
            uint j_ok = st.pc;
            fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, 0));
            uint j_done = st.pc;
            fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
            fe_patch_jmp(st, j_ok, st.pc);
            fe_emit(st, encode_insn(OP_SUB, uint(dst), uint(r_a), uint(r_b), 0));
            fe_patch_jmp(st, j_done, st.pc);
        } else {
            uchar r_max = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_ADD, uint(dst), uint(r_a), uint(r_b), 0));
            if (ty.kind == FE_TY_U8) {
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_max), 0u, 0u, 255));
            } else {
                fe_emit_const_i64(st, r_max, 0xFFFFFFFFu, 0u);
            }
            fe_emit(st, encode_insn(OP_UGT, uint(r_cmp), uint(dst), uint(r_max), 0));
            uint j_ok = st.pc;
            fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
            fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(r_max), 0u, 0));
            fe_patch_jmp(st, j_ok, st.pc);
        }
    } else if (ty.kind == FE_TY_U64) {
        if (is_sub) {
            fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_a), uint(r_b), 0));
            uint j_ok = st.pc;
            fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, 0));
            uint j_done = st.pc;
            fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
            fe_patch_jmp(st, j_ok, st.pc);
            fe_emit(st, encode_insn(OP_SUB, uint(dst), uint(r_a), uint(r_b), 0));
            fe_patch_jmp(st, j_done, st.pc);
        } else {
            uchar r_sum = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_ADD, uint(r_sum), uint(r_a), uint(r_b), 0));
            fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_sum), uint(r_a), 0));
            uint j_ok = st.pc;
            fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sum), 0u, 0u, -1));
            fe_patch_jmp(st, j_ok, st.pc);
            fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(r_sum), 0u, 0));
        }
    } else if (ty.kind == FE_TY_I32) {
        uchar r_lim = fe_alloc_temp(st);
        fe_emit(st, encode_insn(is_sub ? OP_SUB : OP_ADD, uint(dst), uint(r_a), uint(r_b), 0));
        fe_emit_const_i64(st, r_lim, 0x7FFFFFFFu, 0u);
        fe_emit(st, encode_insn(OP_GT, uint(r_cmp), uint(dst), uint(r_lim), 0));
        uint j1 = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(r_lim), 0u, 0));
        fe_patch_jmp(st, j1, st.pc);
        fe_emit_const_i64(st, r_lim, 0x80000000u, 0xFFFFFFFFu);
        fe_emit(st, encode_insn(OP_LT, uint(r_cmp), uint(dst), uint(r_lim), 0));
        uint j2 = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(r_lim), 0u, 0));
        fe_patch_jmp(st, j2, st.pc);
    } else {
        // Signed 64-bit i64 exact saturation
        uchar r_res = fe_alloc_temp(st);
        uchar r_t1  = fe_alloc_temp(st);
        uchar r_t2  = fe_alloc_temp(st);
        uchar r_z   = fe_alloc_temp(st);
        fe_emit(st, encode_insn(is_sub ? OP_SUB : OP_ADD, uint(r_res), uint(r_a), uint(r_b), 0));
        if (is_sub) {
            fe_emit(st, encode_insn(OP_BIT_XOR, uint(r_t1), uint(r_a), uint(r_b), 0));
            fe_emit(st, encode_insn(OP_BIT_XOR, uint(r_t2), uint(r_a), uint(r_res), 0));
        } else {
            fe_emit(st, encode_insn(OP_BIT_XOR, uint(r_t1), uint(r_a), uint(r_res), 0));
            fe_emit(st, encode_insn(OP_BIT_XOR, uint(r_t2), uint(r_b), uint(r_res), 0));
        }
        fe_emit(st, encode_insn(OP_BIT_AND, uint(r_t1), uint(r_t1), uint(r_t2), 0));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_LT, uint(r_cmp), uint(r_t1), uint(r_z), 0));
        uint j_ok = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_LT, uint(r_cmp), uint(r_a), uint(r_z), 0));
        uint j_pos = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        fe_emit_const_i64(st, r_res, 0x00000000u, 0x80000000u);
        uint j_done = st.pc;
        fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
        fe_patch_jmp(st, j_pos, st.pc);
        fe_emit_const_i64(st, r_res, 0xFFFFFFFFu, 0x7FFFFFFFu);
        fe_patch_jmp(st, j_done, st.pc);
        fe_patch_jmp(st, j_ok, st.pc);
        fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(r_res), 0u, 0));
    }
}

// Find the monomorphized 2-variant `Option<inner_ty>` enum in `st.enums[]`.
inline bool fe_find_option_enum(
    thread const FeState& st,
    TypeDesc              inner_ty,
    thread uint&          out_eid,
    thread uint&          out_none_idx,
    thread uint&          out_some_idx
) {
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
        fe_unify_types(cty, inner_ty, uok);
        if (uok && cty.kind == inner_ty.kind) {
            out_eid = ei;
            out_none_idx = c_none;
            out_some_idx = c_some;
            return true;
        }
    }
    return false;
}

// Encode a UTF-8 `char` (Unicode scalar in `ch_reg`) into a stack 16B `&str` fat-pointer header `[ptr, len]`.
__attribute__((noinline))
static uchar fe_emit_char_to_str_hdr(
    thread FeState& st,
    uchar           ch_reg
) {
    if (st.temp_top <= uint(ch_reg)) st.temp_top = uint(ch_reg) + 1u;
    uchar r_hdr = fe_alloc_temp(st);
    uchar r_buf = fe_alloc_temp(st);
    uchar r_len = fe_alloc_temp(st);
    uchar r_lim = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_t1  = fe_alloc_temp(st);
    uchar r_t2  = fe_alloc_temp(st);
    uchar r_c   = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_ALLOCA, uint(r_buf), 0u, 0u, 16));
    fe_emit(st, encode_insn(OP_ALLOCA, uint(r_hdr), 0u, 0u, 16));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_hdr), uint(r_buf), 0u, 0));

    // if cp < 128: 1 byte
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_lim), 0u, 0u, 128));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(ch_reg), uint(r_lim), 0));
    uint j_not1 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_STORE8, uint(r_buf), uint(ch_reg), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, 1));
    uint j_done1 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    // else if cp < 2048: 2 bytes
    fe_patch_jmp(st, j_not1, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_lim), 0u, 0u, 2048));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(ch_reg), uint(r_lim), 0));
    uint j_not2 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LSHR_IMM, uint(r_t1), uint(ch_reg), 0u, 6));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_c), 0u, 0u, 0xC0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_t1), uint(r_t1), uint(r_c), 0));
    fe_emit(st, encode_insn(OP_STORE8, uint(r_buf), uint(r_t1), 0u, 0));
    fe_emit(st, encode_insn(OP_AND_MASK, uint(r_t2), uint(ch_reg), 0u, 6));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_c), 0u, 0u, 0x80));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_t2), uint(r_t2), uint(r_c), 0));
    fe_emit(st, encode_insn(OP_STORE8, uint(r_buf), uint(r_t2), 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, 2));
    uint j_done2 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    // else if cp < 65536: 3 bytes
    fe_patch_jmp(st, j_not2, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_lim), 0u, 0u, 65536));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(ch_reg), uint(r_lim), 0));
    uint j_not3 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LSHR_IMM, uint(r_t1), uint(ch_reg), 0u, 12));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_c), 0u, 0u, 0xE0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_t1), uint(r_t1), uint(r_c), 0));
    fe_emit(st, encode_insn(OP_STORE8, uint(r_buf), uint(r_t1), 0u, 0));
    fe_emit(st, encode_insn(OP_LSHR_IMM, uint(r_t1), uint(ch_reg), 0u, 6));
    fe_emit(st, encode_insn(OP_AND_MASK, uint(r_t1), uint(r_t1), 0u, 6));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_c), 0u, 0u, 0x80));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_t1), uint(r_t1), uint(r_c), 0));
    fe_emit(st, encode_insn(OP_STORE8, uint(r_buf), uint(r_t1), 0u, 1));
    fe_emit(st, encode_insn(OP_AND_MASK, uint(r_t2), uint(ch_reg), 0u, 6));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_t2), uint(r_t2), uint(r_c), 0));
    fe_emit(st, encode_insn(OP_STORE8, uint(r_buf), uint(r_t2), 0u, 2));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, 3));
    uint j_done3 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    // else: 4 bytes
    fe_patch_jmp(st, j_not3, st.pc);
    fe_emit(st, encode_insn(OP_LSHR_IMM, uint(r_t1), uint(ch_reg), 0u, 18));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_c), 0u, 0u, 0xF0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_t1), uint(r_t1), uint(r_c), 0));
    fe_emit(st, encode_insn(OP_STORE8, uint(r_buf), uint(r_t1), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_c), 0u, 0u, 0x80));
    fe_emit(st, encode_insn(OP_LSHR_IMM, uint(r_t1), uint(ch_reg), 0u, 12));
    fe_emit(st, encode_insn(OP_AND_MASK, uint(r_t1), uint(r_t1), 0u, 6));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_t1), uint(r_t1), uint(r_c), 0));
    fe_emit(st, encode_insn(OP_STORE8, uint(r_buf), uint(r_t1), 0u, 1));
    fe_emit(st, encode_insn(OP_LSHR_IMM, uint(r_t1), uint(ch_reg), 0u, 6));
    fe_emit(st, encode_insn(OP_AND_MASK, uint(r_t1), uint(r_t1), 0u, 6));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_t1), uint(r_t1), uint(r_c), 0));
    fe_emit(st, encode_insn(OP_STORE8, uint(r_buf), uint(r_t1), 0u, 2));
    fe_emit(st, encode_insn(OP_AND_MASK, uint(r_t2), uint(ch_reg), 0u, 6));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_t2), uint(r_t2), uint(r_c), 0));
    fe_emit(st, encode_insn(OP_STORE8, uint(r_buf), uint(r_t2), 0u, 3));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, 4));

    fe_patch_jmp(st, j_done1, st.pc);
    fe_patch_jmp(st, j_done2, st.pc);
    fe_patch_jmp(st, j_done3, st.pc);
    fe_emit(st, encode_insn(OP_STORE64, uint(r_hdr), uint(r_len), 0u, 8));
    return r_hdr;
}

// Binary exponentiation by squaring: `base.pow(exp: u32)` for all integer widths.
__attribute__((noinline))
static void fe_emit_int_pow(
    thread FeState& st,
    uchar           dst,
    uchar           r_base,
    uchar           r_exp,
    TypeDesc        val_ty
) {
    uchar r_res = fe_alloc_temp(st);
    uchar r_b   = fe_alloc_temp(st);
    uchar r_e   = fe_alloc_temp(st);
    uchar r_bit = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, 1));
    fe_emit(st, encode_insn(OP_MOV, uint(r_b), uint(r_base), 0u, 0));
    fe_emit(st, encode_insn(OP_AND_MASK, uint(r_e), uint(r_exp), 0u, 32));
    uint lp = st.pc;
    uint j_done = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_e), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_AND_MASK, uint(r_bit), uint(r_e), 0u, 1));
    uint j_skip = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_bit), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_MUL, uint(r_res), uint(r_res), uint(r_b), 0));
    fe_patch_jmp(st, j_skip, st.pc);
    fe_emit(st, encode_insn(OP_LSHR_IMM, uint(r_e), uint(r_e), 0u, 1));
    uint j_done2 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_e), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_MUL, uint(r_b), uint(r_b), uint(r_b), 0));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lp) - int(st.pc)));
    fe_patch_jmp(st, j_done, st.pc);
    fe_patch_jmp(st, j_done2, st.pc);
    fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(r_res), 0u, 0));
    fe_emit_int_narrow(st, dst, val_ty);
}

// `&str::find(pat)` / `&str::rfind(pat)` returning `Option<usize>`.
__attribute__((noinline))
static FeVal fe_emit_str_find(
    thread FeState& st,
    uchar           call_dst,
    uchar           p1,
    uchar           l1,
    uchar           p2,
    uchar           l2,
    bool            is_rfind,
    uint            tok
) {
    uint dst_eid = 0xFFFFFFFFu, dst_none_idx = 0xFFFFFFFFu, dst_some_idx = 0xFFFFFFFFu;
    if (!fe_find_option_enum(st, fe_ty_make(FE_TY_U64, 0u, 0u, 0u), dst_eid, dst_none_idx, dst_some_idx)) {
        fe_set_err(st, ERR_UNKNOWN_TYPE, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    EnumDef ed = st.enums[dst_eid];
    VariantDef v_none = st.variants[dst_none_idx];
    VariantDef v_some = st.variants[dst_some_idx];

    uchar r_tag = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_lim = fe_alloc_temp(st);
    uchar r_i   = fe_alloc_temp(st);
    uchar r_j   = fe_alloc_temp(st);
    uchar r_idx = fe_alloc_temp(st);
    uchar r_b1  = fe_alloc_temp(st);
    uchar r_b2  = fe_alloc_temp(st);
    uchar r_z   = fe_alloc_temp(st);

    fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, int(ed.byte_size)));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tag), 0u, 0u, int(v_none.tag)));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tag), 0u, 0));

    // If l2 > l1: return None
    fe_emit(st, encode_insn(OP_UGT, uint(r_cmp), uint(l2), uint(l1), 0));
    uint j_too_long = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, 0));

    fe_emit(st, encode_insn(OP_SUB, uint(r_lim), uint(l1), uint(l2), 0));
    if (is_rfind) {
        fe_emit(st, encode_insn(OP_MOV, uint(r_i), uint(r_lim), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
    } else {
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
    }

    uint outer_lp = st.pc;
    if (is_rfind) {
        fe_emit(st, encode_insn(OP_GE, uint(r_cmp), uint(r_i), uint(r_z), 0));
    } else {
        fe_emit(st, encode_insn(OP_ULE, uint(r_cmp), uint(r_i), uint(r_lim), 0));
    }
    uint j_outer_done = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));

    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_j), 0u, 0u, 0));
    uint inner_lp = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_j), uint(l2), 0));
    uint j_matched = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_idx), uint(r_i), uint(r_j), 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(p1), uint(r_idx), 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b2), uint(p2), uint(r_j), 0));
    fe_emit(st, encode_insn(OP_NE, uint(r_cmp), uint(r_b1), uint(r_b2), 0));
    uint j_mismatch = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_j), uint(r_j), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(inner_lp) - int(st.pc)));

    fe_patch_jmp(st, j_matched, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tag), 0u, 0u, int(v_some.tag)));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tag), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_i), 0u, int(v_some.field_offsets[0])));
    uint j_found = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    fe_patch_jmp(st, j_mismatch, st.pc);
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, is_rfind ? -1 : 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(outer_lp) - int(st.pc)));

    fe_patch_jmp(st, j_too_long, st.pc);
    fe_patch_jmp(st, j_outer_done, st.pc);
    fe_patch_jmp(st, j_found, st.pc);
    return fe_val_make(call_dst, fe_ty_make(FE_TY_ENUM, dst_eid, 0u, 0u), 0xFF, 1, 0, 0);
}

// `&str::strip_prefix(pat)` / `&str::strip_suffix(pat)` returning `Option<&str>`.
__attribute__((noinline))
static FeVal fe_emit_str_strip(
    thread FeState& st,
    uchar           call_dst,
    uchar           p1,
    uchar           l1,
    uchar           p2,
    uchar           l2,
    bool            is_suffix,
    uint            tok
) {
    uint dst_eid = 0xFFFFFFFFu, dst_none_idx = 0xFFFFFFFFu, dst_some_idx = 0xFFFFFFFFu;
    if (!fe_find_option_enum(st, fe_ty_str(), dst_eid, dst_none_idx, dst_some_idx)) {
        fe_set_err(st, ERR_UNKNOWN_TYPE, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    EnumDef ed = st.enums[dst_eid];
    VariantDef v_none = st.variants[dst_none_idx];
    VariantDef v_some = st.variants[dst_some_idx];

    uchar r_tag = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, int(ed.byte_size)));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tag), 0u, 0u, int(v_none.tag)));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tag), 0u, 0));

    uchar r_ok = fe_emit_seq_pred(st, p1, l1, p2, l2, is_suffix ? 1u : 0u, true);
    uint j_no = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_ok), 0u, 0u, 0));

    uchar r_np = fe_alloc_temp(st);
    uchar r_nl = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tag), 0u, 0u, int(v_some.tag)));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tag), 0u, 0));
    if (is_suffix) {
        fe_emit(st, encode_insn(OP_MOV, uint(r_np), uint(p1), 0u, 0));
    } else {
        fe_emit(st, encode_insn(OP_ADD, uint(r_np), uint(p1), uint(l2), 0));
    }
    fe_emit(st, encode_insn(OP_SUB, uint(r_nl), uint(l1), uint(l2), 0));
    int soff = int(v_some.field_offsets[0]);
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_np), 0u, soff));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_nl), 0u, soff + 8));

    fe_patch_jmp(st, j_no, st.pc);
    return fe_val_make(call_dst, fe_ty_make(FE_TY_ENUM, dst_eid, 0u, 0u), 0xFF, 1, 0, 0);
}

// Emit next-line scan for `for line in s.lines()`, writing `{ptr, len}` into `r_var` and returning exit_jmp PC.
__attribute__((noinline))
static uint fe_emit_str_lines_step(
    thread FeState& st,
    uchar           r_ptr,
    uchar           r_len,
    uchar           r_pos,
    uchar           r_var
) {
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_start = fe_alloc_temp(st);
    uchar r_end = fe_alloc_temp(st);
    uchar r_b = fe_alloc_temp(st);
    uchar r_k = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint exit_jmp = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));

    fe_emit(st, encode_insn(OP_MOV, uint(r_start), uint(r_pos), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 10)); // '\n'
    uint scan_pc = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint j_scan_eof = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_b), uint(r_k), 0));
    uint j_scan_nl = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(scan_pc) - int(st.pc)));
    fe_patch_jmp(st, j_scan_eof, st.pc);
    fe_patch_jmp(st, j_scan_nl, st.pc);

    fe_emit(st, encode_insn(OP_MOV, uint(r_end), uint(r_pos), 0u, 0));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint j_no_nl = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_UGT, uint(r_cmp), uint(r_end), uint(r_start), 0));
    uint j_no_cr = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    uchar r_prev = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_prev), uint(r_end), 0u, -1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b), uint(r_ptr), uint(r_prev), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 13)); // '\r'
    fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_b), uint(r_k), 0));
    fe_emit(st, encode_insn(OP_SELECT, uint(r_end), uint(r_prev), uint(r_end), int(r_cmp)));
    fe_patch_jmp(st, j_no_nl, st.pc);
    fe_patch_jmp(st, j_no_cr, st.pc);

    uchar r_lp = fe_alloc_temp(st);
    uchar r_ll = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_ADD, uint(r_lp), uint(r_ptr), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_ll), uint(r_end), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_lp), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_ll), 0u, 8));
    return exit_jmp;
}

// Emit next-word scan for `for w in s.split_whitespace()`, writing `{ptr, len}` into `r_var` and returning exit_jmp PC.
__attribute__((noinline))
static uint fe_emit_str_ws_step(
    thread FeState& st,
    uchar           r_ptr,
    uchar           r_len,
    uchar           r_pos,
    uchar           r_var
) {
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_b = fe_alloc_temp(st);
    uchar r_sp = fe_alloc_temp(st);
    uchar r_c5 = fe_alloc_temp(st);
    uchar r_t1 = fe_alloc_temp(st);
    uchar r_t2 = fe_alloc_temp(st);
    uchar r_start = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sp), 0u, 0u, 32)); // ' '
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_c5), 0u, 0u, 5));  // 9..=13 (\t,\n,\x0b,\x0c,\r)

    // Skip leading ASCII whitespace
    uint skip_pc = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint j_skip_eof = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_EQ, uint(r_t1), uint(r_b), uint(r_sp), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_t2), uint(r_b), 0u, -9));
    fe_emit(st, encode_insn(OP_ULT, uint(r_t2), uint(r_t2), uint(r_c5), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cmp), uint(r_t1), uint(r_t2), 0));
    uint j_skip_nonws = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(skip_pc) - int(st.pc)));
    fe_patch_jmp(st, j_skip_eof, st.pc);
    fe_patch_jmp(st, j_skip_nonws, st.pc);

    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint exit_jmp = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));

    // Scan contiguous non-whitespace word
    fe_emit(st, encode_insn(OP_MOV, uint(r_start), uint(r_pos), 0u, 0));
    uint word_pc = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint j_word_eof = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_EQ, uint(r_t1), uint(r_b), uint(r_sp), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_t2), uint(r_b), 0u, -9));
    fe_emit(st, encode_insn(OP_ULT, uint(r_t2), uint(r_t2), uint(r_c5), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cmp), uint(r_t1), uint(r_t2), 0));
    uint j_word_ws = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(word_pc) - int(st.pc)));
    fe_patch_jmp(st, j_word_eof, st.pc);
    fe_patch_jmp(st, j_word_ws, st.pc);

    uchar r_wp = fe_alloc_temp(st);
    uchar r_wl = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_ADD, uint(r_wp), uint(r_ptr), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_wl), uint(r_pos), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_wp), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_wl), 0u, 8));
    return exit_jmp;
}

// Emit next UTF-8 codepoint decode for `for ch in s.chars()`, writing `char` (`u32`) into `r_var` and returning exit_jmp PC.
__attribute__((noinline))
static uint fe_emit_str_chars_step(
    thread FeState& st,
    uchar           r_ptr,
    uchar           r_len,
    uchar           r_pos,
    uchar           r_var,
    bool            spill_scalar
) {
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_b0 = fe_alloc_temp(st);
    uchar r_k = fe_alloc_temp(st);
    uchar r_cp = fe_alloc_temp(st);
    uchar r_b1 = fe_alloc_temp(st);
    uchar r_m3f = fe_alloc_temp(st);

    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint exit_jmp = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));

    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b0), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0x80));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_b0), uint(r_k), 0));
    uint j_non_ascii = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    // 1-byte ASCII
    fe_emit(st, encode_insn(OP_MOV, uint(r_cp), uint(r_b0), 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    uint j_done1 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    fe_patch_jmp(st, j_non_ascii, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_m3f), 0u, 0u, 0x3F));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0xE0));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_b0), uint(r_k), 0));
    uint j_not2 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    // 2-byte UTF-8
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0x1F));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cp), uint(r_b0), uint(r_k), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    uint j_done2 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    fe_patch_jmp(st, j_not2, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0xF0));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_b0), uint(r_k), 0));
    uint j_not3 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    // 3-byte UTF-8
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0x0F));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cp), uint(r_b0), uint(r_k), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    uint j_done3 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    fe_patch_jmp(st, j_not3, st.pc);
    // 4-byte UTF-8
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0x07));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cp), uint(r_b0), uint(r_k), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));

    fe_patch_jmp(st, j_done1, st.pc);
    fe_patch_jmp(st, j_done2, st.pc);
    fe_patch_jmp(st, j_done3, st.pc);
    if (spill_scalar) {
        fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_cp), 0u, 0));
    } else {
        fe_emit(st, encode_insn(OP_MOV, uint(r_var), uint(r_cp), 0u, 0));
    }
    return exit_jmp;
}

// Emit next-token scan for `for part in s.split(pat)`, writing `{ptr, len}` into `r_var` and returning exit_jmp PC.
__attribute__((noinline))
static uint fe_emit_str_split_step(
    thread FeState& st,
    uchar           r_ptr,
    uchar           r_len,
    uchar           r_pos,
    uchar           r_pat_hdr,
    uchar           r_var
) {
    uchar r_pp = fe_alloc_temp(st);
    uchar r_pl = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_len_p1 = fe_alloc_temp(st);
    uchar r_max_pos = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_pp), uint(r_pat_hdr), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_pl), uint(r_pat_hdr), 0u, 8));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_len_p1), uint(r_len), 0u, 1));
    fe_emit(st, encode_insn(OP_SELECT, uint(r_max_pos), uint(r_len), uint(r_len_p1), int(r_pl)));
    fe_emit(st, encode_insn(OP_ULE, uint(r_cmp), uint(r_pos), uint(r_max_pos), 0));
    uint exit_jmp = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));

    uchar r_out_p = fe_alloc_temp(st);
    uchar r_out_l = fe_alloc_temp(st);
    uchar r_start = fe_alloc_temp(st);
    uchar r_scan = fe_alloc_temp(st);
    uchar r_lim = fe_alloc_temp(st);
    uchar r_j = fe_alloc_temp(st);
    uchar r_idx = fe_alloc_temp(st);
    uchar r_b1 = fe_alloc_temp(st);
    uchar r_b2 = fe_alloc_temp(st);

    uint j_nonempty = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_pl), 0u, 0u, 0));

    // Empty pattern `s.split("")`: leading "", each UTF-8 char, trailing ""
    uint j_emp_nz = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_pos), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_MOV, uint(r_out_p), uint(r_ptr), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_out_l), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_pos), 0u, 0u, 1));
    uint j_emp_done0 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    fe_patch_jmp(st, j_emp_nz, st.pc);
    fe_emit(st, encode_insn(OP_ULE, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint j_emp_char = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_out_p), uint(r_ptr), uint(r_len), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_out_l), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_len), 0u, 2));
    uint j_emp_done1 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    fe_patch_jmp(st, j_emp_char, st.pc);
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_start), uint(r_pos), 0u, -1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_out_l), 0u, 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_b2), 0u, 0u, 0x80));
    fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(r_b1), uint(r_b2), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_out_l), uint(r_out_l), uint(r_cmp), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_b2), 0u, 0u, 0xE0));
    fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(r_b1), uint(r_b2), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_out_l), uint(r_out_l), uint(r_cmp), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_b2), 0u, 0u, 0xF0));
    fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(r_b1), uint(r_b2), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_out_l), uint(r_out_l), uint(r_cmp), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_out_p), uint(r_ptr), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_pos), uint(r_pos), uint(r_out_l), 0));
    uint j_emp_done2 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    // Non-empty delimiter scan
    fe_patch_jmp(st, j_nonempty, st.pc);
    fe_emit(st, encode_insn(OP_MOV, uint(r_start), uint(r_pos), 0u, 0));
    fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(r_len), uint(r_pl), 0));
    uint j_tail_short = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_lim), uint(r_len), uint(r_pl), 0));
    fe_emit(st, encode_insn(OP_MOV, uint(r_scan), uint(r_pos), 0u, 0));

    uint outer_pc = st.pc;
    fe_emit(st, encode_insn(OP_ULE, uint(r_cmp), uint(r_scan), uint(r_lim), 0));
    uint j_tail_eof = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));

    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_j), 0u, 0u, 0));
    uint inner_pc = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_j), uint(r_pl), 0));
    uint j_matched = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_idx), uint(r_scan), uint(r_j), 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_idx), 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b2), uint(r_pp), uint(r_j), 0));
    fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_b1), uint(r_b2), 0));
    uint j_mismatch = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_j), uint(r_j), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(inner_pc) - int(st.pc)));

    fe_patch_jmp(st, j_mismatch, st.pc);
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_scan), uint(r_scan), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(outer_pc) - int(st.pc)));

    fe_patch_jmp(st, j_matched, st.pc);
    fe_emit(st, encode_insn(OP_ADD, uint(r_out_p), uint(r_ptr), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_out_l), uint(r_scan), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_pos), uint(r_scan), uint(r_pl), 0));
    uint j_found_done = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    fe_patch_jmp(st, j_tail_short, st.pc);
    fe_patch_jmp(st, j_tail_eof, st.pc);
    fe_emit(st, encode_insn(OP_ADD, uint(r_out_p), uint(r_ptr), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_out_l), uint(r_len), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_len), 0u, 1));

    fe_patch_jmp(st, j_emp_done0, st.pc);
    fe_patch_jmp(st, j_emp_done1, st.pc);
    fe_patch_jmp(st, j_emp_done2, st.pc);
    fe_patch_jmp(st, j_found_done, st.pc);
    fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_out_p), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_out_l), 0u, 8));
    return exit_jmp;
}

// Iterative O(n log n) in-place Williams/Knuth heapsort for `[T; N]`, `&mut [T]`, and `Vec<T>` (integers & bool).
__attribute__((noinline))
static void fe_emit_seq_sort(
    thread FeState& st,
    uchar           r_ptr,
    uchar           r_len,
    bool            is_u8,
    bool            is_unsigned
) {
    if (st.temp_top <= uint(r_ptr)) st.temp_top = uint(r_ptr) + 1u;
    if (st.temp_top <= uint(r_len)) st.temp_top = uint(r_len) + 1u;
    uint ld_op = is_u8 ? OP_LOAD_IDX8 : OP_LOAD_IDX64;
    uint st_op = is_u8 ? OP_STORE_IDX8 : OP_STORE_IDX64;
    uint lt_op = is_unsigned ? OP_ULT : OP_LT;

    uchar r_k2 = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_start = fe_alloc_temp(st);
    uchar r_end = fe_alloc_temp(st);
    uchar r_root = fe_alloc_temp(st);
    uchar r_child = fe_alloc_temp(st);
    uchar r_right = fe_alloc_temp(st);
    uchar r_vc = fe_alloc_temp(st);
    uchar r_vr = fe_alloc_temp(st);
    uchar r_vroot = fe_alloc_temp(st);
    uchar r_z = fe_alloc_temp(st);

    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k2), 0u, 0u, 2));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_len), uint(r_k2), 0));
    uint j_done_trivial = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, 0));

    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LSHR_IMM, uint(r_start), uint(r_len), 0u, 1));
    fe_emit(st, encode_insn(OP_MOV, uint(r_end), uint(r_len), 0u, 0));

    uint outer_pc = st.pc;
    fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(r_end), uint(r_k2), 0));
    uint j_done = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));

    uint j_extract = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_start), 0u, 0u, 0));
    // Phase 1 (heapify): start -= 1; root = start;
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_start), uint(r_start), 0u, -1));
    fe_emit(st, encode_insn(OP_MOV, uint(r_root), uint(r_start), 0u, 0));
    uint j_sift_entry = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    // Phase 2 (extract max): end -= 1; swap(0, end); root = 0;
    fe_patch_jmp(st, j_extract, st.pc);
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_end), uint(r_end), 0u, -1));
    fe_emit(st, encode_insn(ld_op, uint(r_vroot), uint(r_ptr), uint(r_z), 0));
    fe_emit(st, encode_insn(ld_op, uint(r_vc), uint(r_ptr), uint(r_end), 0));
    fe_emit(st, encode_insn(st_op, uint(r_ptr), uint(r_z), uint(r_vc), 0));
    fe_emit(st, encode_insn(st_op, uint(r_ptr), uint(r_end), uint(r_vroot), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_root), 0u, 0u, 0));

    // Shared sift-down loop(root, end)
    fe_patch_jmp(st, j_sift_entry, st.pc);
    uint sift_pc = st.pc;
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_child), uint(r_root), 0u, 1));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_child), uint(r_child), 0u, 1));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_child), uint(r_end), 0));
    uint j_sift_end1 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));

    fe_emit(st, encode_insn(ld_op, uint(r_vc), uint(r_ptr), uint(r_child), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_right), uint(r_child), 0u, 1));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_right), uint(r_end), 0));
    uint j_no_right = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(ld_op, uint(r_vr), uint(r_ptr), uint(r_right), 0));
    fe_emit(st, encode_insn(lt_op, uint(r_cmp), uint(r_vc), uint(r_vr), 0));
    fe_emit(st, encode_insn(OP_SELECT, uint(r_child), uint(r_right), uint(r_child), int(r_cmp)));
    fe_emit(st, encode_insn(OP_SELECT, uint(r_vc), uint(r_vr), uint(r_vc), int(r_cmp)));
    fe_patch_jmp(st, j_no_right, st.pc);

    fe_emit(st, encode_insn(ld_op, uint(r_vroot), uint(r_ptr), uint(r_root), 0));
    fe_emit(st, encode_insn(lt_op, uint(r_cmp), uint(r_vroot), uint(r_vc), 0));
    uint j_sift_end2 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(st_op, uint(r_ptr), uint(r_root), uint(r_vc), 0));
    fe_emit(st, encode_insn(st_op, uint(r_ptr), uint(r_child), uint(r_vroot), 0));
    fe_emit(st, encode_insn(OP_MOV, uint(r_root), uint(r_child), 0u, 0));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(sift_pc) - int(st.pc)));

    fe_patch_jmp(st, j_sift_end1, st.pc);
    fe_patch_jmp(st, j_sift_end2, st.pc);
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(outer_pc) - int(st.pc)));

    fe_patch_jmp(st, j_done_trivial, st.pc);
    fe_patch_jmp(st, j_done, st.pc);
}

// Branchless lower-bound `slice/array/Vec::binary_search(&x) -> Result<usize, usize>`.
__attribute__((noinline))
static FeVal fe_emit_binary_search(
    thread FeState& st,
    uchar           call_dst,
    uchar           r_ptr,
    uchar           r_len,
    uchar           r_target,
    bool            is_u8,
    TypeDesc        elem_ty,
    uint            tok
) {
    uint cid = fe_sym_lookup(st.const_sym_hashes, st.const_sym_ids, st.params.const_sym_mask, FE_HASH_RES_USIZE_USIZE);
    if (cid == 0xFFFFFFFFu || st.consts[cid].ty_kind != FE_TY_TYPE_ALIAS) {
        fe_set_err(st, ERR_UNKNOWN_TYPE, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    uint ename_h = st.tokens[st.consts[cid].start_tok].data;
    uint eid = fe_sym_lookup(st.enum_sym_hashes, st.enum_sym_ids, st.params.enum_sym_mask, ename_h);
    if (eid == 0xFFFFFFFFu) {
        fe_set_err(st, ERR_UNKNOWN_TYPE, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    EnumDef ed = st.enums[eid];
    uint ok_idx = 0xFFFFFFFFu, err_idx = 0xFFFFFFFFu;
    for (uint vi = 0u; vi < ed.variant_count; vi++) {
        VariantDef vd = st.variants[ed.variant_start + vi];
        if (vd.name_hash == FE_HASH_OK && vd.field_count == 1u) ok_idx = ed.variant_start + vi;
        if (vd.name_hash == FE_HASH_ERR && vd.field_count == 1u) err_idx = ed.variant_start + vi;
    }
    if (ok_idx == 0xFFFFFFFFu || err_idx == 0xFFFFFFFFu) {
        fe_set_err(st, ERR_UNKNOWN_TYPE, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    VariantDef v_ok = st.variants[ok_idx];
    VariantDef v_err = st.variants[err_idx];

    if (st.temp_top <= uint(r_ptr)) st.temp_top = uint(r_ptr) + 1u;
    if (st.temp_top <= uint(r_len)) st.temp_top = uint(r_len) + 1u;
    if (st.temp_top <= uint(r_target)) st.temp_top = uint(r_target) + 1u;
    if (st.temp_top <= uint(call_dst)) st.temp_top = uint(call_dst) + 1u;

    uint ld_op = is_u8 ? OP_LOAD_IDX8 : OP_LOAD_IDX64;
    bool is_f64 = (elem_ty.kind == FE_TY_F64);
    bool is_unsigned = (elem_ty.kind == FE_TY_BOOL) ||
                       (fe_ty_is_unsigned(elem_ty) && !fe_ty_is_untyped_int(elem_ty));
    uint lt_op = is_f64 ? OP_FLT : (is_unsigned ? OP_ULT : OP_LT);
    uint eq_op = is_f64 ? OP_FEQ : OP_EQ;

    uchar r_lo = fe_alloc_temp(st);
    uchar r_hi = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_diff = fe_alloc_temp(st);
    uchar r_mid = fe_alloc_temp(st);
    uchar r_mid1 = fe_alloc_temp(st);
    uchar r_val = fe_alloc_temp(st);
    uchar r_tag = fe_alloc_temp(st);
    uchar r_ok_tag = fe_alloc_temp(st);

    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_lo), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_MOV, uint(r_hi), uint(r_len), 0u, 0));

    uint lp = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_lo), uint(r_hi), 0));
    uint j_done = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_diff), uint(r_hi), uint(r_lo), 0));
    fe_emit(st, encode_insn(OP_LSHR_IMM, uint(r_diff), uint(r_diff), 0u, 1));
    fe_emit(st, encode_insn(OP_ADD, uint(r_mid), uint(r_lo), uint(r_diff), 0));
    fe_emit(st, encode_insn(ld_op, uint(r_val), uint(r_ptr), uint(r_mid), 0));
    fe_emit(st, encode_insn(lt_op, uint(r_cmp), uint(r_val), uint(r_target), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_mid1), uint(r_mid), 0u, 1));
    fe_emit(st, encode_insn(OP_SELECT, uint(r_lo), uint(r_mid1), uint(r_lo), int(r_cmp)));
    fe_emit(st, encode_insn(OP_SELECT, uint(r_hi), uint(r_hi), uint(r_mid), int(r_cmp)));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lp) - int(st.pc)));
    fe_patch_jmp(st, j_done, st.pc);

    fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, int(ed.byte_size)));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tag), 0u, 0u, int(v_err.tag)));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_lo), uint(r_len), 0));
    uint j_miss = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(ld_op, uint(r_val), uint(r_ptr), uint(r_lo), 0));
    fe_emit(st, encode_insn(eq_op, uint(r_cmp), uint(r_val), uint(r_target), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_ok_tag), 0u, 0u, int(v_ok.tag)));
    fe_emit(st, encode_insn(OP_SELECT, uint(r_tag), uint(r_ok_tag), uint(r_tag), int(r_cmp)));
    fe_patch_jmp(st, j_miss, st.pc);

    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tag), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_lo), 0u, int(v_ok.field_offsets[0])));
    if (v_err.field_offsets[0] != v_ok.field_offsets[0]) {
        fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_lo), 0u, int(v_err.field_offsets[0])));
    }
    return fe_val_make(call_dst, fe_ty_make(FE_TY_ENUM, eid, 0u, 0u), 0xFF, 1, 0, 0);
}

// Emit reverse UTF-8 codepoint decode for `for ch in s.chars().rev()`, writing `char` (`u32`) into `r_var`.
__attribute__((noinline))
static uint fe_emit_str_chars_rev_step(
    thread FeState& st,
    uchar           r_ptr,
    uchar           r_pos,
    uchar           r_var,
    bool            spill_scalar
) {
    uint exit_jmp = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_pos), 0u, 0u, 0));

    uchar r_c0 = fe_alloc_temp(st);
    uchar r_80 = fe_alloc_temp(st);
    uchar r_b0 = fe_alloc_temp(st);
    uchar r_t  = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_k  = fe_alloc_temp(st);
    uchar r_cp = fe_alloc_temp(st);
    uchar r_b1 = fe_alloc_temp(st);
    uchar r_m3f = fe_alloc_temp(st);
    uchar r_p  = fe_alloc_temp(st);

    // Walk back past UTF-8 continuation bytes `(b & 0xC0) == 0x80` to the leading byte.
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_c0), 0u, 0u, 0xC0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_80), 0u, 0u, 0x80));
    uint back_pc = st.pc;
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, -1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b0), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_t), uint(r_b0), uint(r_c0), 0));
    fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_t), uint(r_80), 0));
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, int(back_pc) - int(st.pc)));

    // Decode 1/2/3/4-byte UTF-8 starting at `r_pos` using temp cursor `r_p` (keeps `r_pos` at char start!).
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_b0), uint(r_80), 0));
    uint j_non_ascii = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_MOV, uint(r_cp), uint(r_b0), 0u, 0));
    uint j_done1 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    fe_patch_jmp(st, j_non_ascii, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_m3f), 0u, 0u, 0x3F));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0xE0));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_b0), uint(r_k), 0));
    uint j_not2 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0x1F));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cp), uint(r_b0), uint(r_k), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_p), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_p), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    uint j_done2 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    fe_patch_jmp(st, j_not2, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0xF0));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_b0), uint(r_k), 0));
    uint j_not3 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0x0F));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cp), uint(r_b0), uint(r_k), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_p), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_p), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_p), uint(r_pos), 0u, 2));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_p), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    uint j_done3 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    fe_patch_jmp(st, j_not3, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0x07));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cp), uint(r_b0), uint(r_k), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_p), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_p), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_p), uint(r_pos), 0u, 2));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_p), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_p), uint(r_pos), 0u, 3));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_p), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));

    fe_patch_jmp(st, j_done1, st.pc);
    fe_patch_jmp(st, j_done2, st.pc);
    fe_patch_jmp(st, j_done3, st.pc);
    if (spill_scalar) {
        fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_cp), 0u, 0));
    } else {
        fe_emit(st, encode_insn(OP_MOV, uint(r_var), uint(r_cp), 0u, 0));
    }
    return exit_jmp;
}

// Single-pass `slice/array/Vec::is_sorted() -> bool` on integer, `bool`, or `f64` elements.
__attribute__((noinline))
static void fe_emit_seq_is_sorted(
    thread FeState& st,
    uchar           call_dst,
    uchar           r_ptr,
    uchar           r_len,
    bool            is_u8,
    TypeDesc        elem_ty
) {
    if (st.temp_top <= uint(r_ptr)) st.temp_top = uint(r_ptr) + 1u;
    if (st.temp_top <= uint(r_len)) st.temp_top = uint(r_len) + 1u;
    if (st.temp_top <= uint(call_dst)) st.temp_top = uint(call_dst) + 1u;

    uint ld_op = is_u8 ? OP_LOAD_IDX8 : OP_LOAD_IDX64;
    bool is_f64 = (elem_ty.kind == FE_TY_F64);
    bool is_unsigned = (elem_ty.kind == FE_TY_BOOL) ||
                       (fe_ty_is_unsigned(elem_ty) && !fe_ty_is_untyped_int(elem_ty));
    uint le_op = is_f64 ? OP_FLE : (is_unsigned ? OP_ULE : OP_LE);

    uchar r_i = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_prev = fe_alloc_temp(st);
    uchar r_cur = fe_alloc_temp(st);

    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 1));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_i), uint(r_len), 0));
    uint j_trivial = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));

    uchar r_z = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
    fe_emit(st, encode_insn(ld_op, uint(r_prev), uint(r_ptr), uint(r_z), 0));
    uint lp = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_i), uint(r_len), 0));
    uint j_ok = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(ld_op, uint(r_cur), uint(r_ptr), uint(r_i), 0));
    fe_emit(st, encode_insn(le_op, uint(r_cmp), uint(r_prev), uint(r_cur), 0));
    uint j_fail = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_MOV, uint(r_prev), uint(r_cur), 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lp) - int(st.pc)));

    fe_patch_jmp(st, j_fail, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 0));
    fe_patch_jmp(st, j_trivial, st.pc);
    fe_patch_jmp(st, j_ok, st.pc);
}

// `str/String::repeat(n: usize) -> String`.
__attribute__((noinline))
static FeVal fe_emit_str_repeat(
    thread FeState& st,
    uchar           call_dst,
    uchar           r_ptr,
    uchar           r_len,
    uchar           r_cnt,
    uint            tok
) {
    uint sid = fe_sym_lookup(st.struct_sym_hashes, st.struct_sym_ids, st.params.struct_sym_mask, FE_HASH_STRING);
    if (sid == 0xFFFFFFFFu) {
        fe_set_err(st, ERR_UNKNOWN_TYPE, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    if (st.temp_top <= uint(r_ptr)) st.temp_top = uint(r_ptr) + 1u;
    if (st.temp_top <= uint(r_len)) st.temp_top = uint(r_len) + 1u;
    if (st.temp_top <= uint(r_cnt)) st.temp_top = uint(r_cnt) + 1u;
    if (st.temp_top <= uint(call_dst)) st.temp_top = uint(call_dst) + 1u;

    uchar r_tot = fe_alloc_temp(st);
    uchar r_z = fe_alloc_temp(st);
    uchar r_buf = fe_alloc_temp(st);
    uchar r_rep = fe_alloc_temp(st);
    uchar r_off = fe_alloc_temp(st);
    uchar r_i = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_b = fe_alloc_temp(st);
    uchar r_di = fe_alloc_temp(st);

    fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, 24));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_z), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_z), 0u, 8));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_z), 0u, 16));

    fe_emit(st, encode_insn(OP_MUL, uint(r_tot), uint(r_len), uint(r_cnt), 0));
    uint j_empty = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_tot), 0u, 0u, 0));

    fe_emit(st, encode_insn(OP_EXTERN_CALL, uint(r_buf), uint(r_tot), 1u, BUILTIN_ALLOC));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_buf), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tot), 0u, 8));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tot), 0u, 16));

    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_rep), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_off), 0u, 0u, 0));
    uint olp = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_rep), uint(r_cnt), 0));
    uint j_done = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
    uint ilp = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_i), uint(r_len), 0));
    uint j_in_done = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b), uint(r_ptr), uint(r_i), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_di), uint(r_off), uint(r_i), 0));
    fe_emit(st, encode_insn(OP_STORE_IDX8, uint(r_buf), uint(r_di), uint(r_b), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(ilp) - int(st.pc)));
    fe_patch_jmp(st, j_in_done, st.pc);
    fe_emit(st, encode_insn(OP_ADD, uint(r_off), uint(r_off), uint(r_len), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_rep), uint(r_rep), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(olp) - int(st.pc)));

    fe_patch_jmp(st, j_empty, st.pc);
    fe_patch_jmp(st, j_done, st.pc);
    return fe_val_make(call_dst, fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u), 0xFF, 1, 0, 0);
}

// Polymorphic formatter appending `&str`, `String`, `bool`, or signed/unsigned int into a `String` at `r_str_ptr`.
__attribute__((noinline))
static void fe_emit_fmt_push(
    thread FeState& st,
    uchar           r_str_ptr,
    uchar           r_val,
    TypeDesc        val_ty,
    uint            tok
) {
    if (st.temp_top <= uint(r_str_ptr)) st.temp_top = uint(r_str_ptr) + 1u;
    if (st.temp_top <= uint(r_val)) st.temp_top = uint(r_val) + 1u;
    uchar r_v = r_val;
    TypeDesc dty = val_ty;
    if (dty.kind == FE_TY_REF) {
        dty = fe_ty_deref(dty);
        if (!fe_ty_is_aggregate(dty)) {
            uchar r_ld = fe_alloc_temp(st);
            fe_emit(st, encode_insn((dty.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64, uint(r_ld), uint(r_v), 0u, 0));
            r_v = r_ld;
        }
    }
    uchar r_src_ptr = fe_alloc_temp(st);
    uchar r_src_len = fe_alloc_temp(st);
    bool is_str_v = (dty.kind == FE_TY_STR || fe_is_string_struct(st, dty));
    if (is_str_v) {
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_src_ptr), uint(r_v), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_src_len), uint(r_v), 0u, 8));
    } else if (dty.kind == FE_TY_BOOL) {
        uchar r_buf = fe_alloc_temp(st);
        uchar r_wt = fe_alloc_temp(st);
        uchar r_wf = fe_alloc_temp(st);
        uchar r_w = fe_alloc_temp(st);
        uchar r_l4 = fe_alloc_temp(st);
        uchar r_l5 = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_buf), 0u, 0u, 8));
        fe_emit_const_i64(st, r_wt, 0x65757274u, 0x00000000u); // "true"
        fe_emit_const_i64(st, r_wf, 0x736c6166u, 0x00000065u); // "false"
        fe_emit(st, encode_insn(OP_SELECT, uint(r_w), uint(r_wt), uint(r_wf), int(r_v)));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_buf), uint(r_w), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_l4), 0u, 0u, 4));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_l5), 0u, 0u, 5));
        fe_emit(st, encode_insn(OP_SELECT, uint(r_src_len), uint(r_l4), uint(r_l5), int(r_v)));
        fe_emit(st, encode_insn(OP_MOV, uint(r_src_ptr), uint(r_buf), 0u, 0));
    } else if (fe_ty_is_char(dty)) {
        uchar r_hdr = fe_emit_char_to_str_hdr(st, r_v);
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_src_ptr), uint(r_hdr), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_src_len), uint(r_hdr), 0u, 8));
    } else if (dty.kind == FE_TY_F64) {
        uint fmt_fid = fe_sym_lookup(st.fn_sym_hashes, st.fn_sym_ids, st.params.fn_sym_mask, FE_HASH_ERIS_FMT_F64);
        if (fmt_fid == 0xFFFFFFFFu) {
            fe_set_err(st, ERR_UNKNOWN_FN, tok);
            return;
        }
        uchar r_sret = fe_alloc_temp(st);
        uchar r_a0 = fe_alloc_temp(st);
        uchar r_a1 = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_sret), 0u, 0u, 24));
        fe_emit(st, encode_insn(OP_MOV, uint(r_a0), uint(r_v), 0u, 0));
        fe_emit(st, encode_insn(OP_MOV, uint(r_a1), uint(r_sret), 0u, 0));
        fe_emit(st, encode_insn(OP_CALL, uint(r_sret), uint(r_a0), 2u, int(fmt_fid)));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_src_ptr), uint(r_sret), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_src_len), uint(r_sret), 0u, 8));
    } else if (fe_ty_is_int(dty)) {
        bool is_signed = !fe_ty_is_unsigned(dty) || fe_ty_is_untyped_int(dty);
        uchar r_buf = fe_alloc_temp(st);
        uchar r_mag = fe_alloc_temp(st);
        uchar r_neg = fe_alloc_temp(st);
        uchar r_p = fe_alloc_temp(st);
        uchar r_ten = fe_alloc_temp(st);
        uchar r_d = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_buf), 0u, 0u, 24));
        if (is_signed) {
            uchar r_z = fe_alloc_temp(st);
            uchar r_nv = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
            fe_emit(st, encode_insn(OP_LT, uint(r_neg), uint(r_v), uint(r_z), 0));
            fe_emit(st, encode_insn(OP_NEG, uint(r_nv), uint(r_v), 0u, 0));
            fe_emit(st, encode_insn(OP_SELECT, uint(r_mag), uint(r_nv), uint(r_v), int(r_neg)));
        } else {
            fe_emit(st, encode_insn(OP_MOV, uint(r_mag), uint(r_v), 0u, 0));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_neg), 0u, 0u, 0));
        }
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_p), 0u, 0u, 24));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_ten), 0u, 0u, 10));
        uint dlp = st.pc;
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_p), uint(r_p), 0u, -1));
        fe_emit(st, encode_insn(OP_UMOD, uint(r_d), uint(r_mag), uint(r_ten), 0));
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_d), uint(r_d), 0u, 48));
        fe_emit(st, encode_insn(OP_STORE_IDX8, uint(r_buf), uint(r_p), uint(r_d), 0));
        fe_emit(st, encode_insn(OP_UDIV, uint(r_mag), uint(r_mag), uint(r_ten), 0));
        fe_emit(st, encode_insn(OP_JNZ, uint(r_mag), 0u, 0u, int(dlp) - int(st.pc)));
        if (is_signed) {
            uint j_pos = st.pc;
            fe_emit(st, encode_insn(OP_JZ, uint(r_neg), 0u, 0u, 0));
            fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_p), uint(r_p), 0u, -1));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_d), 0u, 0u, 45)); // '-'
            fe_emit(st, encode_insn(OP_STORE_IDX8, uint(r_buf), uint(r_p), uint(r_d), 0));
            fe_patch_jmp(st, j_pos, st.pc);
        }
        uchar r_24 = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_24), 0u, 0u, 24));
        fe_emit(st, encode_insn(OP_ADD, uint(r_src_ptr), uint(r_buf), uint(r_p), 0));
        fe_emit(st, encode_insn(OP_SUB, uint(r_src_len), uint(r_24), uint(r_p), 0));
    } else {
        fe_set_err(st, ERR_TYPE_MISMATCH, tok);
        return;
    }

    // Append `(r_src_ptr, r_src_len)` bytes into `String { ptr, len, cap }` at `r_str_ptr`
    uchar r_cur_ptr = fe_alloc_temp(st);
    uchar r_cur_len = fe_alloc_temp(st);
    uchar r_cur_cap = fe_alloc_temp(st);
    uchar r_need = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_cur_ptr), uint(r_str_ptr), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_cur_len), uint(r_str_ptr), 0u, 8));
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_cur_cap), uint(r_str_ptr), 0u, 16));
    fe_emit(st, encode_insn(OP_ADD, uint(r_need), uint(r_cur_len), uint(r_src_len), 0));
    fe_emit(st, encode_insn(OP_LE, uint(r_cmp), uint(r_need), uint(r_cur_cap), 0));
    uint j_no_grow = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, 0));

    uchar r_ncap = fe_alloc_temp(st);
    uchar r_c16 = fe_alloc_temp(st);
    uchar r_c2 = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_c16), 0u, 0u, 16));
    fe_emit(st, encode_insn(OP_ADD, uint(r_c2), uint(r_cur_cap), uint(r_cur_cap), 0));
    fe_emit(st, encode_insn(OP_SELECT, uint(r_ncap), uint(r_c2), uint(r_c16), int(r_cur_cap)));
    uint glp = st.pc;
    fe_emit(st, encode_insn(OP_LT, uint(r_cmp), uint(r_ncap), uint(r_need), 0));
    uint j_cap_ok = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_ncap), uint(r_ncap), uint(r_ncap), 0));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(glp) - int(st.pc)));
    fe_patch_jmp(st, j_cap_ok, st.pc);

    // Contiguous 3-reg arg window `[r_a0, r_a1, r_a2]` for alloc/realloc
    uchar r_a0 = fe_alloc_temp(st);
    uchar r_a1 = fe_alloc_temp(st);
    uchar r_a2 = fe_alloc_temp(st);
    uchar r_nptr = fe_alloc_temp(st);
    uint j_do_realloc = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cur_ptr), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_MOV, uint(r_a0), uint(r_ncap), 0u, 0));
    fe_emit(st, encode_insn(OP_EXTERN_CALL, uint(r_nptr), uint(r_a0), 1u, BUILTIN_ALLOC));
    uint j_alloc_done = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
    fe_patch_jmp(st, j_do_realloc, st.pc);
    fe_emit(st, encode_insn(OP_MOV, uint(r_a0), uint(r_cur_ptr), 0u, 0));
    fe_emit(st, encode_insn(OP_MOV, uint(r_a1), uint(r_cur_cap), 0u, 0));
    fe_emit(st, encode_insn(OP_MOV, uint(r_a2), uint(r_ncap), 0u, 0));
    fe_emit(st, encode_insn(OP_EXTERN_CALL, uint(r_nptr), uint(r_a0), 3u, BUILTIN_REALLOC));
    fe_patch_jmp(st, j_alloc_done, st.pc);

    fe_emit(st, encode_insn(OP_MOV, uint(r_cur_ptr), uint(r_nptr), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_str_ptr), uint(r_cur_ptr), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_str_ptr), uint(r_ncap), 0u, 16));
    fe_patch_jmp(st, j_no_grow, st.pc);

    uchar r_i = fe_alloc_temp(st);
    uchar r_ch = fe_alloc_temp(st);
    uchar r_di = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
    uint clp = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_i), uint(r_src_len), 0));
    uint j_cp_done = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_ch), uint(r_src_ptr), uint(r_i), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_di), uint(r_cur_len), uint(r_i), 0));
    fe_emit(st, encode_insn(OP_STORE_IDX8, uint(r_cur_ptr), uint(r_di), uint(r_ch), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(clp) - int(st.pc)));
    fe_patch_jmp(st, j_cp_done, st.pc);
    fe_emit(st, encode_insn(OP_STORE64, uint(r_str_ptr), uint(r_need), 0u, 8));
}

// `str/String::replace(from, to) -> String` (supports `&str`, `String`, `char`, and empty `""` UTF-8 boundaries).
__attribute__((noinline))
static FeVal fe_emit_str_replace(
    thread FeState& st,
    uchar           call_dst,
    uchar           r_ptr,
    uchar           r_len,
    uchar           r_from_hdr,
    uchar           r_to_hdr,
    uint            tok
) {
    uint sid = fe_sym_lookup(st.struct_sym_hashes, st.struct_sym_ids, st.params.struct_sym_mask, FE_HASH_STRING);
    if (sid == 0xFFFFFFFFu) {
        fe_set_err(st, ERR_UNKNOWN_TYPE, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    if (st.temp_top <= uint(r_ptr)) st.temp_top = uint(r_ptr) + 1u;
    if (st.temp_top <= uint(r_len)) st.temp_top = uint(r_len) + 1u;
    if (st.temp_top <= uint(r_from_hdr)) st.temp_top = uint(r_from_hdr) + 1u;
    if (st.temp_top <= uint(r_to_hdr)) st.temp_top = uint(r_to_hdr) + 1u;
    if (st.temp_top <= uint(call_dst)) st.temp_top = uint(call_dst) + 1u;

    uchar r_z = fe_alloc_temp(st);
    uchar r_fp = fe_alloc_temp(st);
    uchar r_fl = fe_alloc_temp(st);
    uchar r_seg = fe_alloc_temp(st);
    uchar r_pos = fe_alloc_temp(st);
    uchar r_last = fe_alloc_temp(st);
    uchar r_lim = fe_alloc_temp(st);
    uchar r_j = fe_alloc_temp(st);
    uchar r_idx = fe_alloc_temp(st);
    uchar r_b1 = fe_alloc_temp(st);
    uchar r_b2 = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_sp = fe_alloc_temp(st);
    uchar r_sl = fe_alloc_temp(st);
    uint saved_top = st.temp_top;

    fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, 24));
    fe_emit(st, encode_insn(OP_ALLOCA, uint(r_seg), 0u, 0u, 16));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_z), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_z), 0u, 8));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_z), 0u, 16));
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_fp), uint(r_from_hdr), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_fl), uint(r_from_hdr), 0u, 8));

    uint j_nonempty = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_fl), 0u, 0u, 0));

    // Empty `from == ""`: emit `to`, then after each UTF-8 char emit char + `to`.
    fe_emit_fmt_push(st, call_dst, r_to_hdr, fe_ty_str(), tok);
    st.temp_top = saved_top;
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_pos), 0u, 0u, 0));
    uint elp = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint j_emp_done = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sl), 0u, 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_b2), 0u, 0u, 0x80));
    fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(r_b1), uint(r_b2), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_sl), uint(r_sl), uint(r_cmp), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_b2), 0u, 0u, 0xE0));
    fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(r_b1), uint(r_b2), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_sl), uint(r_sl), uint(r_cmp), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_b2), 0u, 0u, 0xF0));
    fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(r_b1), uint(r_b2), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_sl), uint(r_sl), uint(r_cmp), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_sp), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_seg), uint(r_sp), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_seg), uint(r_sl), 0u, 8));
    fe_emit_fmt_push(st, call_dst, r_seg, fe_ty_str(), tok);
    st.temp_top = saved_top;
    fe_emit_fmt_push(st, call_dst, r_to_hdr, fe_ty_str(), tok);
    st.temp_top = saved_top;
    fe_emit(st, encode_insn(OP_ADD, uint(r_pos), uint(r_pos), uint(r_sl), 0));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(elp) - int(st.pc)));
    fe_patch_jmp(st, j_emp_done, st.pc);
    uint j_all_done = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    // Non-empty `from`: left-to-right non-overlapping match & replace.
    fe_patch_jmp(st, j_nonempty, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_pos), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_last), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(r_len), uint(r_fl), 0));
    uint j_tail_short = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_lim), uint(r_len), uint(r_fl), 0));

    uint olp = st.pc;
    fe_emit(st, encode_insn(OP_ULE, uint(r_cmp), uint(r_pos), uint(r_lim), 0));
    uint j_tail_eof = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_j), 0u, 0u, 0));
    uint ilp = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_j), uint(r_fl), 0));
    uint j_matched = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_idx), uint(r_pos), uint(r_j), 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_idx), 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b2), uint(r_fp), uint(r_j), 0));
    fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_b1), uint(r_b2), 0));
    uint j_mismatch = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_j), uint(r_j), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(ilp) - int(st.pc)));

    fe_patch_jmp(st, j_mismatch, st.pc);
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(olp) - int(st.pc)));

    fe_patch_jmp(st, j_matched, st.pc);
    fe_emit(st, encode_insn(OP_ADD, uint(r_sp), uint(r_ptr), uint(r_last), 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_sl), uint(r_pos), uint(r_last), 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_seg), uint(r_sp), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_seg), uint(r_sl), 0u, 8));
    fe_emit_fmt_push(st, call_dst, r_seg, fe_ty_str(), tok);
    st.temp_top = saved_top;
    fe_emit_fmt_push(st, call_dst, r_to_hdr, fe_ty_str(), tok);
    st.temp_top = saved_top;
    fe_emit(st, encode_insn(OP_ADD, uint(r_pos), uint(r_pos), uint(r_fl), 0));
    fe_emit(st, encode_insn(OP_MOV, uint(r_last), uint(r_pos), 0u, 0));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(olp) - int(st.pc)));

    fe_patch_jmp(st, j_tail_short, st.pc);
    fe_patch_jmp(st, j_tail_eof, st.pc);
    fe_emit(st, encode_insn(OP_ADD, uint(r_sp), uint(r_ptr), uint(r_last), 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_sl), uint(r_len), uint(r_last), 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_seg), uint(r_sp), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_seg), uint(r_sl), 0u, 8));
    fe_emit_fmt_push(st, call_dst, r_seg, fe_ty_str(), tok);
    st.temp_top = saved_top;

    fe_patch_jmp(st, j_all_done, st.pc);
    return fe_val_make(call_dst, fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u), 0xFF, 1, 0, 0);
}

// `&str::parse::<T>()` for `i64`/`i32`/`isize`/`u64`/`u32`/`usize`/`u8` -> `Result<T, i64>`.
__attribute__((noinline))
static FeVal fe_emit_str_parse_int(
    thread FeState& st,
    uchar           call_dst,
    uchar           r_ptr,
    uchar           r_len,
    uint            alias_hash,
    bool            is_signed,
    uint            pos_lo,
    uint            pos_hi,
    uint            neg_lo,
    uint            neg_hi,
    uint            tok
) {
    uint cid = fe_sym_lookup(st.const_sym_hashes, st.const_sym_ids, st.params.const_sym_mask, alias_hash);
    if (cid == 0xFFFFFFFFu || st.consts[cid].ty_kind != FE_TY_TYPE_ALIAS) {
        fe_set_err(st, ERR_UNKNOWN_TYPE, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    uint ename_h = st.tokens[st.consts[cid].start_tok].data;
    uint eid = fe_sym_lookup(st.enum_sym_hashes, st.enum_sym_ids, st.params.enum_sym_mask, ename_h);
    if (eid == 0xFFFFFFFFu) {
        fe_set_err(st, ERR_UNKNOWN_TYPE, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    EnumDef ed = st.enums[eid];
    uint ok_idx = 0xFFFFFFFFu, err_idx = 0xFFFFFFFFu;
    for (uint vi = 0u; vi < ed.variant_count; vi++) {
        VariantDef vd = st.variants[ed.variant_start + vi];
        if (vd.name_hash == FE_HASH_OK && vd.field_count == 1u) ok_idx = ed.variant_start + vi;
        if (vd.name_hash == FE_HASH_ERR && vd.field_count == 1u) err_idx = ed.variant_start + vi;
    }
    if (ok_idx == 0xFFFFFFFFu || err_idx == 0xFFFFFFFFu) {
        fe_set_err(st, ERR_UNKNOWN_TYPE, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    VariantDef v_ok = st.variants[ok_idx];
    VariantDef v_err = st.variants[err_idx];

    if (st.temp_top <= uint(r_ptr)) st.temp_top = uint(r_ptr) + 1u;
    if (st.temp_top <= uint(r_len)) st.temp_top = uint(r_len) + 1u;
    if (st.temp_top <= uint(call_dst)) st.temp_top = uint(call_dst) + 1u;

    uchar r_tag = fe_alloc_temp(st);
    uchar r_one = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, int(ed.byte_size)));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tag), 0u, 0u, int(v_err.tag)));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_one), 0u, 0u, 1));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tag), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_one), 0u, int(v_err.field_offsets[0])));

    uint j_empty = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_len), 0u, 0u, 0));

    uchar r_pos = fe_alloc_temp(st);
    uchar r_neg = fe_alloc_temp(st);
    uchar r_b = fe_alloc_temp(st);
    uchar r_k = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_pos), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_neg), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b), uint(r_ptr), uint(r_pos), 0));

    // Optional leading '+' (all int types) or '-' (signed only)
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 43)); // '+'
    fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_b), uint(r_k), 0));
    fe_emit(st, encode_insn(OP_SELECT, uint(r_pos), uint(r_one), uint(r_pos), int(r_cmp)));
    if (is_signed) {
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 45)); // '-'
        fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_b), uint(r_k), 0));
        fe_emit(st, encode_insn(OP_SELECT, uint(r_pos), uint(r_one), uint(r_pos), int(r_cmp)));
        fe_emit(st, encode_insn(OP_MOV, uint(r_neg), uint(r_cmp), 0u, 0));
    }
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint j_no_digits = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));

    uchar r_lim = fe_alloc_temp(st);
    fe_emit_const_i64(st, r_lim, pos_lo, pos_hi);
    if (is_signed) {
        uchar r_nlim = fe_alloc_temp(st);
        fe_emit_const_i64(st, r_nlim, neg_lo, neg_hi);
        fe_emit(st, encode_insn(OP_SELECT, uint(r_lim), uint(r_nlim), uint(r_lim), int(r_neg)));
    }
    uchar r_ten = fe_alloc_temp(st);
    uchar r_div10 = fe_alloc_temp(st);
    uchar r_rem10 = fe_alloc_temp(st);
    uchar r_acc = fe_alloc_temp(st);
    uchar r_d = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_ten), 0u, 0u, 10));
    fe_emit(st, encode_insn(OP_UDIV, uint(r_div10), uint(r_lim), uint(r_ten), 0));
    fe_emit(st, encode_insn(OP_UMOD, uint(r_rem10), uint(r_lim), uint(r_ten), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_acc), 0u, 0u, 0));

    uint lp = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint j_done_loop = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_d), uint(r_b), 0u, -48));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_d), uint(r_ten), 0));
    uint j_bad_digit = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_UGT, uint(r_cmp), uint(r_acc), uint(r_div10), 0));
    uint j_ovf1 = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_acc), uint(r_div10), 0));
    uint j_not_edge = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_UGT, uint(r_cmp), uint(r_d), uint(r_rem10), 0));
    uint j_ovf2 = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, 0));
    fe_patch_jmp(st, j_not_edge, st.pc);

    fe_emit(st, encode_insn(OP_MUL, uint(r_acc), uint(r_acc), uint(r_ten), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_acc), uint(r_acc), uint(r_d), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lp) - int(st.pc)));

    fe_patch_jmp(st, j_done_loop, st.pc);
    if (is_signed) {
        uchar r_nacc = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_NEG, uint(r_nacc), uint(r_acc), 0u, 0));
        fe_emit(st, encode_insn(OP_SELECT, uint(r_acc), uint(r_nacc), uint(r_acc), int(r_neg)));
    }
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tag), 0u, 0u, int(v_ok.tag)));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tag), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_acc), 0u, int(v_ok.field_offsets[0])));

    fe_patch_jmp(st, j_empty, st.pc);
    fe_patch_jmp(st, j_no_digits, st.pc);
    fe_patch_jmp(st, j_bad_digit, st.pc);
    fe_patch_jmp(st, j_ovf1, st.pc);
    fe_patch_jmp(st, j_ovf2, st.pc);
    return fe_val_make(call_dst, fe_ty_make(FE_TY_ENUM, eid, 0u, 0u), 0xFF, 1, 0, 0);
}

// Emit bytecode for one of the runtime builtin intrinsics.
__attribute__((noinline))
static FeVal fe_finish_builtin(
    thread FeState& st,
    uchar           call_dst,
    uchar           arg_base,
    uchar           argc,
    uint            bi,
    uint            trap_code,
    TypeDesc        arg0_ty,
    uint            tok
) {
    uint expected = fe_builtin_arity(bi);
    if (uint(argc) != expected) {
        fe_set_err(st, ERR_ARITY_MISMATCH, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_MAKE_STR || bi == FE_BI_MAKE_BYTES) {
        fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, 16));
        fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(arg_base), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(arg_base) + 1u, 0u, 8));
        TypeDesc rty = (bi == FE_BI_MAKE_STR) ? fe_ty_str() : fe_ty_make_slice(fe_ty_u8(), false);
        return fe_val_make(call_dst, rty, 0xFF, 1, 0, 0);
    }
    if (bi == FE_BI_F64_FROM_BITS) {
        if (call_dst != arg_base) {
            fe_emit(st, encode_insn(OP_MOV, uint(call_dst), uint(arg_base), 0u, 0));
        }
        return fe_val_make(call_dst, fe_ty_f64(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_WRAPPING_ADD || bi == FE_BI_WRAPPING_SUB || bi == FE_BI_WRAPPING_MUL) {
        uint op = (bi == FE_BI_WRAPPING_ADD) ? OP_ADD : ((bi == FE_BI_WRAPPING_SUB) ? OP_SUB : OP_MUL);
        fe_emit(st, encode_insn(op, uint(call_dst), uint(arg_base), uint(arg_base) + 1u, 0));
        if (arg0_ty.kind == FE_TY_U32) {
            fe_emit(st, encode_insn(OP_AND_MASK, uint(call_dst), uint(call_dst), 0u, 32));
        } else if (arg0_ty.kind == FE_TY_U8) {
            fe_emit(st, encode_insn(OP_AND_MASK, uint(call_dst), uint(call_dst), 0u, 8));
        } else if (arg0_ty.kind == FE_TY_I32) {
            fe_emit(st, encode_insn(OP_SHL_IMM, uint(call_dst), uint(call_dst), 0u, 32));
            fe_emit(st, encode_insn(OP_SHR_IMM, uint(call_dst), uint(call_dst), 0u, 32));
        }
        return fe_val_make(call_dst, arg0_ty, 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_ROTL64 || bi == FE_BI_ROTR64) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uchar r_cw  = fe_alloc_temp(st);
        uchar r_sh  = fe_alloc_temp(st);
        uchar r_inv = fe_alloc_temp(st);
        uchar r_p1  = fe_alloc_temp(st);
        uchar r_p2  = fe_alloc_temp(st);
        bool is32 = (arg0_ty.kind == FE_TY_U32);
        int bits = is32 ? 32 : 64;
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_cw), 0u, 0u, bits));
        fe_emit(st, encode_insn(OP_AND_MASK, uint(r_sh), uint(arg_base) + 1u, 0u, is32 ? 5 : 6));
        fe_emit(st, encode_insn(OP_SUB, uint(r_inv), uint(r_cw), uint(r_sh), 0));
        fe_emit(st, encode_insn(OP_AND_MASK, uint(r_inv), uint(r_inv), 0u, is32 ? 5 : 6));
        if (is32) {
            fe_emit(st, encode_insn(OP_AND_MASK, uint(arg_base), uint(arg_base), 0u, 32));
        }
        if (bi == FE_BI_ROTL64) {
            fe_emit(st, encode_insn(OP_SHL,  uint(r_p1), uint(arg_base), uint(r_sh), 0));
            fe_emit(st, encode_insn(OP_LSHR, uint(r_p2), uint(arg_base), uint(r_inv), 0));
        } else {
            fe_emit(st, encode_insn(OP_LSHR, uint(r_p1), uint(arg_base), uint(r_sh), 0));
            fe_emit(st, encode_insn(OP_SHL,  uint(r_p2), uint(arg_base), uint(r_inv), 0));
        }
        fe_emit(st, encode_insn(OP_BIT_OR, uint(call_dst), uint(r_p1), uint(r_p2), 0));
        if (is32) {
            fe_emit(st, encode_insn(OP_AND_MASK, uint(call_dst), uint(call_dst), 0u, 32));
        }
        return fe_val_make(call_dst, arg0_ty, 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_MIN || bi == FE_BI_MAX) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uchar r_cmp = fe_alloc_temp(st);
        uint cmp_op = (bi == FE_BI_MIN) ? fe_typed_bin_op(OP_LT, arg0_ty) : fe_typed_bin_op(OP_GT, arg0_ty);
        fe_emit(st, encode_insn(cmp_op, uint(r_cmp), uint(arg_base), uint(arg_base) + 1u, 0));
        fe_emit(st, encode_insn(OP_SELECT, uint(call_dst), uint(arg_base), uint(arg_base) + 1u, int(r_cmp)));
        return fe_val_make(call_dst, arg0_ty, 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_STARTS_WITH || bi == FE_BI_ENDS_WITH || bi == FE_BI_CONTAINS) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uchar p1 = fe_alloc_temp(st);
        uchar l1 = fe_alloc_temp(st);
        uchar p2 = fe_alloc_temp(st);
        uchar l2 = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(p1), uint(arg_base), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(l1), uint(arg_base), 0u, 8));
        fe_emit(st, encode_insn(OP_LOAD64, uint(p2), uint(arg_base) + 1u, 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(l2), uint(arg_base) + 1u, 0u, 8));
        uint mode = (bi == FE_BI_STARTS_WITH) ? 0u : ((bi == FE_BI_ENDS_WITH) ? 1u : 2u);
        uchar r_res = fe_emit_seq_pred(st, p1, l1, p2, l2, mode, (trap_code != 0u));
        if (call_dst != r_res) {
            fe_emit(st, encode_insn(OP_MOV, uint(call_dst), uint(r_res), 0u, 0));
        }
        return fe_val_make(call_dst, fe_ty_bool(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_CLAMP) {
        if (st.temp_top < uint(arg_base) + 3u) st.temp_top = uint(arg_base) + 3u;
        uchar r_cmp = fe_alloc_temp(st);
        uchar r_mid = fe_alloc_temp(st);
        uint lt_op = fe_typed_bin_op(OP_LT, arg0_ty);
        uint gt_op = fe_typed_bin_op(OP_GT, arg0_ty);
        fe_emit(st, encode_insn(lt_op, uint(r_cmp), uint(arg_base), uint(arg_base) + 1u, 0));
        fe_emit(st, encode_insn(OP_SELECT, uint(r_mid), uint(arg_base) + 1u, uint(arg_base), int(r_cmp)));
        fe_emit(st, encode_insn(gt_op, uint(r_cmp), uint(arg_base), uint(arg_base) + 2u, 0));
        fe_emit(st, encode_insn(OP_SELECT, uint(call_dst), uint(arg_base) + 2u, uint(r_mid), int(r_cmp)));
        return fe_val_make(call_dst, arg0_ty, 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_SAT_ADD || bi == FE_BI_SAT_SUB) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        fe_emit_sat_arith(st, call_dst, arg_base, uchar(uint(arg_base) + 1u), arg0_ty, (bi == FE_BI_SAT_SUB));
        return fe_val_make(call_dst, arg0_ty, 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_SEQ_SWAP) {
        if (st.temp_top < uint(arg_base) + 3u) st.temp_top = uint(arg_base) + 3u;
        uint esz = trap_code >> 1;
        bool is_u8 = (trap_code & 1u) != 0u;
        fe_emit_seq_swap(st, arg_base, uchar(uint(arg_base) + 1u), uchar(uint(arg_base) + 2u), esz, is_u8);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 0));
        return fe_val_make(call_dst, fe_ty_unit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_SEQ_FILL) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uint esz = trap_code >> 1;
        bool is_u8 = (trap_code & 1u) != 0u;
        fe_emit_seq_fill(st, arg_base, uchar(uint(arg_base) + 1u), esz, is_u8);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 0));
        return fe_val_make(call_dst, fe_ty_unit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_SPLIT_AT) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uint esz = trap_code >> 1;
        bool is_mut = (trap_code & 1u) != 0u;
        fe_emit_split_at(st, call_dst, arg_base, uchar(uint(arg_base) + 1u), esz);
        TypeDesc part_ty = fe_ty_str();
        if (arg0_ty.kind == FE_TY_STR || fe_is_string_struct(st, arg0_ty)) {
            part_ty = fe_ty_str();
        } else if (arg0_ty.kind == FE_TY_STRUCT) {
            part_ty = fe_ty_make_slice(fe_vec_elem_ty(st, arg0_ty), is_mut);
        } else {
            part_ty = fe_ty_make_slice(fe_ty_elem(arg0_ty), is_mut);
        }
        TypeDesc tup = fe_ty_make(FE_TY_TUPLE, 0u, 2u, 0u);
        fe_tuple_set_elem(tup, 0u, part_ty);
        fe_tuple_set_elem(tup, 1u, part_ty);
        return fe_val_make(call_dst, tup, 0xFF, 1, 0, 0);
    }
    if (bi == FE_BI_HASH_KEY) {
        if (st.temp_top < uint(arg_base) + 1u) st.temp_top = uint(arg_base) + 1u;
        fe_emit_hash_key(st, call_dst, arg_base, arg0_ty);
        return fe_val_make(call_dst, fe_ty_make(FE_TY_U64, 0u, 0u, 0u), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_SLOT_STORE) {
        if (st.temp_top < uint(arg_base) + 3u) st.temp_top = uint(arg_base) + 3u;
        uchar r_sh = fe_alloc_temp(st);
        uchar r_addr = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sh), 0u, 0u, 6));
        fe_emit(st, encode_insn(OP_SHL, uint(r_addr), uint(arg_base) + 1u, uint(r_sh), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(r_addr), uint(arg_base), uint(r_addr), 0));
        uchar r_val = uchar(uint(arg_base) + 2u);
        if (fe_ty_is_aggregate(arg0_ty)) {
            uint sz = fe_type_byte_size(arg0_ty, st.structs, st.enums);
            if (sz > 64u) {
                fe_set_err(st, ERR_STACK_OVERFLOW, tok);
                return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
            }
            fe_emit_memcpy_qwords(st, r_addr, 0u, r_val, 0u, sz);
        } else {
            fe_emit(st, encode_insn(OP_STORE64, uint(r_addr), uint(r_val), 0u, 0));
        }
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 0));
        return fe_val_make(call_dst, fe_ty_unit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_SLOT_EQ) {
        if (st.temp_top < uint(arg_base) + 3u) st.temp_top = uint(arg_base) + 3u;
        uchar r_sh = fe_alloc_temp(st);
        uchar r_addr = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sh), 0u, 0u, 6));
        fe_emit(st, encode_insn(OP_SHL, uint(r_addr), uint(arg_base) + 1u, uint(r_sh), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(r_addr), uint(arg_base), uint(r_addr), 0));
        uchar r_key = uchar(uint(arg_base) + 2u);
        TypeDesc kd = (arg0_ty.kind == FE_TY_REF) ? fe_ty_deref(arg0_ty) : arg0_ty;
        bool is_str = (kd.kind == FE_TY_STR || fe_is_string_struct(st, arg0_ty));
        TypeDesc vet = (kd.kind == FE_TY_STRUCT) ? fe_vec_elem_ty(st, kd) : fe_ty_unknown();
        bool is_seq = (is_str || kd.kind == FE_TY_SLICE || kd.kind == FE_TY_ARRAY || vet.kind != FE_TY_UNKNOWN);
        if (is_seq) {
            uchar p1 = 0, l1 = 0, p2 = 0, l2 = 0;
            bool u8_1 = false, u8_2 = false;
            TypeDesc et1 = fe_ty_unknown(), et2 = fe_ty_unknown();
            fe_extract_seq_ptr_len(st, r_addr, kd, p1, l1, u8_1, et1);
            fe_extract_seq_ptr_len(st, r_key, arg0_ty, p2, l2, u8_2, et2);
            uchar r_res = fe_emit_seq_eq(st, p1, l1, p2, l2, u8_1, u8_2, (et1.kind == FE_TY_F64), false);
            fe_emit(st, encode_insn(OP_MOV, uint(call_dst), uint(r_res), 0u, 0));
        } else if (fe_ty_is_aggregate(kd)) {
            uchar r_res = fe_emit_aggregate_eq(st, r_addr, r_key, kd, false, tok);
            fe_emit(st, encode_insn(OP_MOV, uint(call_dst), uint(r_res), 0u, 0));
        } else {
            uchar r_a = fe_alloc_temp(st);
            uchar r_b = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(r_a), uint(r_addr), 0u, 0));
            if (arg0_ty.kind == FE_TY_REF) {
                uint ld_op = (kd.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64;
                fe_emit(st, encode_insn(ld_op, uint(r_b), uint(r_key), 0u, 0));
            } else {
                fe_emit(st, encode_insn(OP_MOV, uint(r_b), uint(r_key), 0u, 0));
            }
            fe_emit(st, encode_insn((kd.kind == FE_TY_F64) ? OP_FEQ : OP_EQ, uint(call_dst), uint(r_a), uint(r_b), 0));
        }
        return fe_val_make(call_dst, fe_ty_bool(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_SLOT_CMP) {
        if (st.temp_top < uint(arg_base) + 3u) st.temp_top = uint(arg_base) + 3u;
        uchar r_sh = fe_alloc_temp(st);
        uchar r_addr = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sh), 0u, 0u, 6));
        fe_emit(st, encode_insn(OP_SHL, uint(r_addr), uint(arg_base) + 1u, uint(r_sh), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(r_addr), uint(arg_base), uint(r_addr), 0));
        uchar r_key = uchar(uint(arg_base) + 2u);
        TypeDesc kd = (arg0_ty.kind == FE_TY_REF) ? fe_ty_deref(arg0_ty) : arg0_ty;
        bool is_str = (kd.kind == FE_TY_STR || fe_is_string_struct(st, arg0_ty));
        bool is_u8_seq = is_str || ((kd.kind == FE_TY_SLICE || kd.kind == FE_TY_ARRAY) && fe_ty_elem(kd).kind == FE_TY_U8);
        if (is_u8_seq) {
            uchar p1 = 0, l1 = 0, p2 = 0, l2 = 0;
            bool u8_1 = false, u8_2 = false;
            TypeDesc et1 = fe_ty_unknown(), et2 = fe_ty_unknown();
            fe_extract_seq_ptr_len(st, r_addr, kd, p1, l1, u8_1, et1);
            fe_extract_seq_ptr_len(st, r_key, arg0_ty, p2, l2, u8_2, et2);
            uchar r_min = fe_alloc_temp(st);
            uchar r_clt = fe_alloc_temp(st);
            uchar r_i = fe_alloc_temp(st);
            uchar r_b1 = fe_alloc_temp(st);
            uchar r_b2 = fe_alloc_temp(st);
            uchar r_cond = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_ULT, uint(r_clt), uint(l1), uint(l2), 0));
            fe_emit(st, encode_insn(OP_SELECT, uint(r_min), uint(l1), uint(l2), int(r_clt)));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
            uint loop_pc = st.pc;
            fe_emit(st, encode_insn(OP_ULT, uint(r_cond), uint(r_i), uint(r_min), 0));
            uint exit_jmp = st.pc;
            fe_emit(st, encode_insn(OP_JZ, uint(r_cond), 0u, 0u, 0));
            fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(p1), uint(r_i), 0));
            fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b2), uint(p2), uint(r_i), 0));
            fe_emit(st, encode_insn(OP_NE, uint(r_cond), uint(r_b1), uint(r_b2), 0));
            uint diff_jmp = st.pc;
            fe_emit(st, encode_insn(OP_JNZ, uint(r_cond), 0u, 0u, 0));
            fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
            fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(loop_pc) - int(st.pc)));
            uint eq_pc = st.pc;
            fe_patch_jmp(st, exit_jmp, eq_pc);
            fe_emit(st, encode_insn(OP_UGT, uint(r_b1), uint(l1), uint(l2), 0));
            fe_emit(st, encode_insn(OP_ULT, uint(r_b2), uint(l1), uint(l2), 0));
            fe_emit(st, encode_insn(OP_SUB, uint(call_dst), uint(r_b1), uint(r_b2), 0));
            uint done_jmp = st.pc;
            fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
            uint diff_pc = st.pc;
            fe_patch_jmp(st, diff_jmp, diff_pc);
            fe_emit(st, encode_insn(OP_UGT, uint(r_cond), uint(r_b1), uint(r_b2), 0));
            fe_emit(st, encode_insn(OP_ULT, uint(r_b2), uint(r_b1), uint(r_b2), 0));
            fe_emit(st, encode_insn(OP_SUB, uint(call_dst), uint(r_cond), uint(r_b2), 0));
            fe_patch_jmp(st, done_jmp, st.pc);
        } else {
            uchar r_a = fe_alloc_temp(st);
            uchar r_b = fe_alloc_temp(st);
            uchar r_gt = fe_alloc_temp(st);
            uchar r_lt = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(r_a), uint(r_addr), 0u, 0));
            if (arg0_ty.kind == FE_TY_REF) {
                uint ld_op = (kd.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64;
                fe_emit(st, encode_insn(ld_op, uint(r_b), uint(r_key), 0u, 0));
            } else {
                fe_emit(st, encode_insn(OP_MOV, uint(r_b), uint(r_key), 0u, 0));
            }
            bool is_f = (kd.kind == FE_TY_F64);
            bool is_u = fe_ty_is_unsigned(kd) || kd.kind == FE_TY_BOOL;
            uint gt_op = is_f ? OP_FGT : (is_u ? OP_UGT : OP_GT);
            uint lt_op = is_f ? OP_FLT : (is_u ? OP_ULT : OP_LT);
            fe_emit(st, encode_insn(gt_op, uint(r_gt), uint(r_a), uint(r_b), 0));
            fe_emit(st, encode_insn(lt_op, uint(r_lt), uint(r_a), uint(r_b), 0));
            fe_emit(st, encode_insn(OP_SUB, uint(call_dst), uint(r_gt), uint(r_lt), 0));
        }
        return fe_val_make(call_dst, fe_ty_i64(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_RAW_REF) {
        if (call_dst != arg_base) {
            fe_emit(st, encode_insn(OP_MOV, uint(call_dst), uint(arg_base), 0u, 0));
        }
        return fe_val_make(call_dst, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_OPT_SOME_FROM_SLOT) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        if (st.ret_ty.kind != FE_TY_ENUM) {
            fe_set_err(st, ERR_TYPE_MISMATCH, tok);
            return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
        }
        EnumDef ed = st.enums[st.ret_ty.id];
        uint some_idx = 0xFFFFFFFFu;
        for (uint vi = 0u; vi < ed.variant_count; vi++) {
            VariantDef vd = st.variants[ed.variant_start + vi];
            if (vd.name_hash == FE_HASH_SOME && vd.field_count == 1u) {
                some_idx = ed.variant_start + vi;
                break;
            }
        }
        if (some_idx == 0xFFFFFFFFu) {
            fe_set_err(st, ERR_TYPE_MISMATCH, tok);
            return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
        }
        VariantDef sv = st.variants[some_idx];
        TypeDesc vty = sv.field_tys[0];
        uchar r_sh = fe_alloc_temp(st);
        uchar r_addr = fe_alloc_temp(st);
        uchar r_tag = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sh), 0u, 0u, 6));
        fe_emit(st, encode_insn(OP_SHL, uint(r_addr), uint(arg_base) + 1u, uint(r_sh), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(r_addr), uint(arg_base), uint(r_addr), 0));
        fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, int(ed.byte_size)));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tag), 0u, 0u, int(sv.tag)));
        fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tag), 0u, 0));
        if (fe_ty_is_aggregate(vty)) {
            uint vsz = fe_type_byte_size(vty, st.structs, st.enums);
            fe_emit_memcpy_qwords(st, call_dst, sv.field_offsets[0], r_addr, 0u, vsz);
        } else {
            uchar r_v = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(r_v), uint(r_addr), 0u, 0));
            fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_v), 0u, int(sv.field_offsets[0])));
        }
        return fe_val_make(call_dst, st.ret_ty, 0xFF, 1, 0, 0);
    }
    if (bi == FE_BI_MEM_SWAP || bi == FE_BI_MEM_REPLACE) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        return fe_emit_mem_swap_or_replace(st, call_dst, arg_base, arg0_ty, (bi == FE_BI_MEM_REPLACE), tok);
    }
    if (bi == FE_BI_FMADD) {
        fe_emit(st, encode_insn(OP_FMADD, uint(call_dst), uint(arg_base), uint(arg_base) + 1u, int(uint(arg_base) + 2u)));
        return fe_val_make(call_dst, fe_ty_f64(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_POW) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        fe_emit_int_pow(st, call_dst, arg_base, uchar(uint(arg_base) + 1u), arg0_ty);
        return fe_val_make(call_dst, arg0_ty, 0xFF, 0, 0, 0);
    }
    if (bi >= FE_BI_STR_FIND && bi <= FE_BI_STR_STRIP_SUF) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uchar p1 = fe_alloc_temp(st);
        uchar l1 = fe_alloc_temp(st);
        uchar p2 = fe_alloc_temp(st);
        uchar l2 = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(p1), uint(arg_base), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(l1), uint(arg_base), 0u, 8));
        fe_emit(st, encode_insn(OP_LOAD64, uint(p2), uint(arg_base) + 1u, 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(l2), uint(arg_base) + 1u, 0u, 8));
        if (bi == FE_BI_STR_FIND || bi == FE_BI_STR_RFIND) {
            return fe_emit_str_find(st, call_dst, p1, l1, p2, l2, (bi == FE_BI_STR_RFIND), tok);
        }
        return fe_emit_str_strip(st, call_dst, p1, l1, p2, l2, (bi == FE_BI_STR_STRIP_SUF), tok);
    }
    if (bi == FE_BI_FMT_PUSH) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        fe_emit_fmt_push(st, arg_base, uchar(uint(arg_base) + 1u), arg0_ty, tok);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 0));
        return fe_val_make(call_dst, fe_ty_unit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_BINARY_SEARCH) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uchar r_ptr = fe_alloc_temp(st);
        uchar r_len = fe_alloc_temp(st);
        uchar r_tgt = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(arg_base), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(arg_base), 0u, 8));
        fe_emit(st, encode_insn((arg0_ty.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64, uint(r_tgt), uint(arg_base) + 1u, 0u, 0));
        return fe_emit_binary_search(st, call_dst, r_ptr, r_len, r_tgt, (trap_code & 1u) != 0u, arg0_ty, tok);
    }
    if (bi == FE_BI_STR_REPEAT) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uchar r_ptr = fe_alloc_temp(st);
        uchar r_len = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(arg_base), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(arg_base), 0u, 8));
        return fe_emit_str_repeat(st, call_dst, r_ptr, r_len, uchar(uint(arg_base) + 1u), tok);
    }
    if (bi == FE_BI_STR_REPLACE) {
        if (st.temp_top < uint(arg_base) + 3u) st.temp_top = uint(arg_base) + 3u;
        uchar r_ptr = fe_alloc_temp(st);
        uchar r_len = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(arg_base), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(arg_base), 0u, 8));
        return fe_emit_str_replace(st, call_dst, r_ptr, r_len, uchar(uint(arg_base) + 1u), uchar(uint(arg_base) + 2u), tok);
    }
    if (bi == FE_BI_STR_SPLIT_ONCE) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uint hfn = ((trap_code & 1u) != 0u) ? FE_HASH_ERIS_STR_RSPLIT_ONCE : FE_HASH_ERIS_STR_SPLIT_ONCE;
        uint pfid = fe_sym_lookup(st.fn_sym_hashes, st.fn_sym_ids, st.params.fn_sym_mask, hfn);
        if (pfid == 0xFFFFFFFFu) {
            fe_set_err(st, ERR_UNKNOWN_FN, tok);
            return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
        }
        TypeDesc rty = st.fn_headers[pfid].ret_ty;
        uint rsz = fe_type_byte_size(rty, st.structs, st.enums);
        uchar r_s0 = fe_alloc_temp(st);
        uchar r_s1 = fe_alloc_temp(st);
        uchar r_p = fe_alloc_temp(st);
        uchar r_l = fe_alloc_temp(st);
        uchar r_a0 = fe_alloc_temp(st);
        uchar r_a1 = fe_alloc_temp(st);
        uchar r_a2 = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, int(rsz)));
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_s0), 0u, 0u, 16));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_p), uint(arg_base), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_l), uint(arg_base), 0u, 8));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_s0), uint(r_p), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_s0), uint(r_l), 0u, 8));
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_s1), 0u, 0u, 16));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_p), uint(arg_base) + 1u, 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_l), uint(arg_base) + 1u, 0u, 8));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_s1), uint(r_p), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_s1), uint(r_l), 0u, 8));
        fe_emit(st, encode_insn(OP_MOV, uint(r_a0), uint(r_s0), 0u, 0));
        fe_emit(st, encode_insn(OP_MOV, uint(r_a1), uint(r_s1), 0u, 0));
        fe_emit(st, encode_insn(OP_MOV, uint(r_a2), uint(call_dst), 0u, 0));
        fe_emit(st, encode_insn(OP_CALL, uint(call_dst), uint(r_a0), 3u, int(pfid)));
        return fe_val_make(call_dst, rty, 0xFF, 1, 0, 0);
    }
    TypeDesc a0_deref = (arg0_ty.kind == FE_TY_REF) ? fe_ty_deref(arg0_ty) : arg0_ty;
    bool is_string_struct = (a0_deref.kind == FE_TY_STRUCT && a0_deref.id < st.params.num_structs &&
                             st.structs[a0_deref.id].name_hash == FE_HASH_STRING);
    if (bi == FE_BI_WRITE_I64 && (a0_deref.kind == FE_TY_STR || is_string_struct)) {
        if (uint(arg_base) + 1u >= FE_MAX_REGS) {
            fe_set_err(st, ERR_REG_OVERFLOW, tok);
            return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
        }
        if (uint(arg_base) + 2u > st.max_regs) st.max_regs = uint(arg_base) + 2u;
        fe_emit(st, encode_insn(OP_LOAD64, uint(arg_base) + 1u, uint(arg_base), 0u, 8));
        fe_emit(st, encode_insn(OP_LOAD64, uint(arg_base), uint(arg_base), 0u, 0));
        fe_emit(st, encode_insn(OP_EXTERN_CALL, uint(call_dst), uint(arg_base), 2u, BUILTIN_WRITE_STR));
        return fe_val_make(call_dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_WRITE_I64 && arg0_ty.kind == FE_TY_BOOL) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uchar r_buf = fe_alloc_temp(st);
        uchar r_wt = fe_alloc_temp(st);
        uchar r_wf = fe_alloc_temp(st);
        uchar r_w = fe_alloc_temp(st);
        uchar r_l4 = fe_alloc_temp(st);
        uchar r_l5 = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_buf), 0u, 0u, 8));
        fe_emit_const_i64(st, r_wt, 0x65757274u, 0x00000000u);
        fe_emit_const_i64(st, r_wf, 0x736c6166u, 0x00000065u);
        fe_emit(st, encode_insn(OP_SELECT, uint(r_w), uint(r_wt), uint(r_wf), int(arg_base)));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_buf), uint(r_w), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_l4), 0u, 0u, 4));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_l5), 0u, 0u, 5));
        fe_emit(st, encode_insn(OP_SELECT, uint(arg_base) + 1u, uint(r_l4), uint(r_l5), int(arg_base)));
        fe_emit(st, encode_insn(OP_MOV, uint(arg_base), uint(r_buf), 0u, 0));
        if (uint(arg_base) + 2u > st.max_regs) st.max_regs = uint(arg_base) + 2u;
        fe_emit(st, encode_insn(OP_EXTERN_CALL, uint(call_dst), uint(arg_base), 2u, BUILTIN_WRITE_STR));
        return fe_val_make(call_dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_WRITE_I64 && fe_ty_is_char(arg0_ty)) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uchar r_hdr = fe_emit_char_to_str_hdr(st, arg_base);
        fe_emit(st, encode_insn(OP_LOAD64, uint(arg_base) + 1u, uint(r_hdr), 0u, 8));
        fe_emit(st, encode_insn(OP_LOAD64, uint(arg_base), uint(r_hdr), 0u, 0));
        if (uint(arg_base) + 2u > st.max_regs) st.max_regs = uint(arg_base) + 2u;
        fe_emit(st, encode_insn(OP_EXTERN_CALL, uint(call_dst), uint(arg_base), 2u, BUILTIN_WRITE_STR));
        return fe_val_make(call_dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_WRITE_I64 && arg0_ty.kind == FE_TY_F64) {
        uint fmt_fid = fe_sym_lookup(st.fn_sym_hashes, st.fn_sym_ids, st.params.fn_sym_mask, FE_HASH_ERIS_FMT_F64);
        if (fmt_fid == 0xFFFFFFFFu) {
            fe_set_err(st, ERR_UNKNOWN_FN, tok);
            return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
        }
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uchar r_sret = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_sret), 0u, 0u, 24));
        fe_emit(st, encode_insn(OP_MOV, uint(arg_base) + 1u, uint(r_sret), 0u, 0));
        if (uint(arg_base) + 2u > st.max_regs) st.max_regs = uint(arg_base) + 2u;
        fe_emit(st, encode_insn(OP_CALL, uint(r_sret), uint(arg_base), 2u, int(fmt_fid)));
        fe_emit(st, encode_insn(OP_LOAD64, uint(arg_base) + 1u, uint(r_sret), 0u, 8));
        fe_emit(st, encode_insn(OP_LOAD64, uint(arg_base), uint(r_sret), 0u, 0));
        fe_emit(st, encode_insn(OP_EXTERN_CALL, uint(call_dst), uint(arg_base), 2u, BUILTIN_WRITE_STR));
        return fe_val_make(call_dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_WRITE_I64 && fe_ty_is_unsigned(arg0_ty) && !fe_ty_is_untyped_int(arg0_ty)) {
        fe_emit(st, encode_insn(OP_EXTERN_CALL, uint(call_dst), uint(arg_base), 1u, BUILTIN_WRITE_U64));
        return fe_val_make(call_dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
    }
    if (bi <= FE_BI_EXIT) {
        fe_emit(st, encode_insn(OP_EXTERN_CALL, uint(call_dst), uint(arg_base), uint(argc), int(bi)));
        return fe_val_make(call_dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_LOAD64) {
        fe_emit(st, encode_insn(OP_ADD, uint(call_dst), uint(arg_base), uint(arg_base) + 1u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(call_dst), uint(call_dst), 0u, 0));
        return fe_val_make(call_dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_STORE64) {
        fe_emit(st, encode_insn(OP_ADD, uint(call_dst), uint(arg_base), uint(arg_base) + 1u, 0));
        fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(arg_base) + 2u, 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 0));
        return fe_val_make(call_dst, fe_ty_unit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_LOAD8) {
        fe_emit(st, encode_insn(OP_ADD, uint(call_dst), uint(arg_base), uint(arg_base) + 1u, 0));
        fe_emit(st, encode_insn(OP_LOAD8, uint(call_dst), uint(call_dst), 0u, 0));
        return fe_val_make(call_dst, fe_ty_u8_lit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_STORE8) {
        fe_emit(st, encode_insn(OP_ADD, uint(call_dst), uint(arg_base), uint(arg_base) + 1u, 0));
        fe_emit(st, encode_insn(OP_STORE8, uint(call_dst), uint(arg_base) + 2u, 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 0));
        return fe_val_make(call_dst, fe_ty_unit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_TRAP) {
        fe_emit(st, encode_insn(OP_TRAP, 0u, 0u, 0u, int(trap_code)));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 0));
        return fe_val_make(call_dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
    }
    fe_set_err(st, ERR_UNKNOWN_FN, tok);
    return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
}

// Coerce `&[T; N]` / `&mut [T; N]` into a 16-byte slice fat pointer `[ptr, N]` when `expected` is `FE_TY_SLICE`.
__attribute__((noinline))
static FeVal fe_coerce_to_slice(
    thread FeState& st,
    TypeDesc        expected,
    FeVal           actual,
    uint            min_temp_floor
) {
    if (expected.kind == FE_TY_SLICE && actual.ty.kind == FE_TY_REF && (actual.ty.flags & 0xFFu) == FE_TY_ARRAY) {
        uint saved_top = st.temp_top;
        uint floor_r = max(saved_top, min_temp_floor);
        if (uint(actual.reg) + 1u > floor_r) floor_r = uint(actual.reg) + 1u;
        st.temp_top = floor_r;
        uchar r_fat = fe_alloc_temp(st);
        uchar r_len = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_fat), 0u, 0u, 16));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(actual.reg), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, int(actual.ty.len)));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_len), 0u, 8));
        st.temp_top = max(saved_top, uint(r_fat) + 1u);
        return fe_val_make(r_fat, expected, 0xFF, 1, 0, 0);
    }
    return actual;
}

// Emit postfix `?` try operator on an `Option` / `Result` enum value.
__attribute__((noinline))
static FeVal fe_emit_try_op(
    thread FeState& st,
    FeVal           val,
    uint            floor_r,
    uint            tok
) {
    if (val.ty.kind == FE_TY_REF) {
        val.ty = fe_ty_deref(val.ty);
    }
    if (val.ty.kind != FE_TY_ENUM) {
        fe_set_err(st, ERR_TYPE_MISMATCH, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    if (st.ret_ty.kind != FE_TY_ENUM || st.has_sret == 0u) {
        fe_set_err(st, ERR_TYPE_MISMATCH, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }

    EnumDef edef = st.enums[val.ty.id];
    uint ok_vidx = 0xFFFFFFFFu;
    uint err_vidx = 0xFFFFFFFFu;
    for (uint vi = 0u; vi < edef.variant_count; vi++) {
        uint idx = edef.variant_start + vi;
        uint vh = st.variants[idx].name_hash;
        if (vh == FE_HASH_OK || vh == FE_HASH_SOME) ok_vidx = idx;
        else if (vh == FE_HASH_ERR || vh == FE_HASH_NONE) err_vidx = idx;
    }
    if (ok_vidx == 0xFFFFFFFFu || err_vidx == 0xFFFFFFFFu) {
        fe_set_err(st, ERR_TYPE_MISMATCH, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }

    VariantDef ok_v = st.variants[ok_vidx];
    VariantDef err_v = st.variants[err_vidx];

    uint saved_top = max(st.temp_top, max(floor_r, uint(val.reg) + 1u));
    st.temp_top = saved_top;
    uchar r_tag = fe_alloc_temp(st);
    uchar r_ok_tag = fe_alloc_temp(st);
    uchar r_is_ok = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_tag), uint(val.reg), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_ok_tag), 0u, 0u, int(ok_v.tag)));
    fe_emit(st, encode_insn(OP_EQ, uint(r_is_ok), uint(r_tag), uint(r_ok_tag), 0));
    uint jnz_ok = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_is_ok), 0u, 0u, 0));

    // Failure branch: early return failure enum via `sret`
    if (st.ret_ty.id == val.ty.id) {
        fe_emit_memcpy_qwords(st, st.sret_reg, 0u, val.reg, 0u, st.ret_byte_size);
        fe_emit(st, encode_insn(OP_RET, uint(st.sret_reg), 0u, 0u, 0));
    } else {
        // Cross-enum Result<T1, E> -> Result<T2, E> or Option<T1> -> Option<T2>
        EnumDef ret_edef = st.enums[st.ret_ty.id];
        uint ret_err_idx = 0xFFFFFFFFu;
        for (uint vi = 0u; vi < ret_edef.variant_count; vi++) {
            uint idx = ret_edef.variant_start + vi;
            if (st.variants[idx].name_hash == err_v.name_hash) {
                ret_err_idx = idx;
                break;
            }
        }
        if (ret_err_idx == 0xFFFFFFFFu || st.variants[ret_err_idx].field_count != err_v.field_count) {
            fe_set_err(st, ERR_TYPE_MISMATCH, tok);
            return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
        }
        VariantDef ret_err_v = st.variants[ret_err_idx];
        uchar r_etag = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_etag), 0u, 0u, int(ret_err_v.tag)));
        fe_emit(st, encode_insn(OP_STORE64, uint(st.sret_reg), uint(r_etag), 0u, 0));
        for (uint f = 0u; f < err_v.field_count; f++) {
            TypeDesc merged = ret_err_v.field_tys[f];
            if (!fe_check_assignable(ret_err_v.field_tys[f], err_v.field_tys[f], merged)) {
                fe_set_err(st, ERR_TYPE_MISMATCH, tok);
                return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
            }
            uint fsz = fe_type_byte_size(err_v.field_tys[f], st.structs, st.enums);
            fe_emit_memcpy_qwords(st, st.sret_reg, ret_err_v.field_offsets[f], val.reg, err_v.field_offsets[f], fsz);
        }
        fe_emit(st, encode_insn(OP_RET, uint(st.sret_reg), 0u, 0u, 0));
    }

    // Success branch: unwrap payload field 0
    fe_patch_jmp(st, jnz_ok, st.pc);
    st.temp_top = floor_r;
    uchar dst = (uint(val.reg) >= floor_r) ? val.reg : fe_alloc_temp(st);
    if (ok_v.field_count == 0u) {
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, 0));
        st.temp_top = max(floor_r, uint(dst) + 1u);
        return fe_val_make(dst, fe_ty_unit(), 0xFF, 0, 0, 0);
    }
    TypeDesc pty = ok_v.field_tys[0];
    uint poff = ok_v.field_offsets[0];
    if (fe_ty_is_aggregate(pty)) {
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(dst), uint(val.reg), 0u, int(poff)));
        st.temp_top = max(floor_r, uint(dst) + 1u);
        return fe_val_make(dst, pty, 0xFF, 0, 0, 0);
    }
    fe_emit(st, encode_insn(OP_LOAD64, uint(dst), uint(val.reg), 0u, int(poff)));
    st.temp_top = max(floor_r, uint(dst) + 1u);
    return fe_val_make(dst, pty, 0xFF, 0, 0, 0);
}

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
__attribute__((noinline))
static FeVal fe_parse_expr(thread FeState& st, bool stop_at_lbrace) {
    uint saved_pin = st.pinned_temp_floor;
    if (st.temp_top > st.pinned_temp_floor) st.pinned_temp_floor = st.temp_top;
    FeOpItem     op_stack[FE_MAX_OP_STACK];
    FeVal        val_stack[FE_MAX_VAL_STACK];
    FeClRetFrame cl_stack[FE_MAX_CL_CALL_DEPTH];
    uint op_top = 0u;
    uint val_top = 0u;
    uint cl_depth = 0u;
    uint nested_depth = 0u;
    bool expect_operand = true;

    while (st.error_code == ERR_NONE) {
        bool hit_term = false;
        if (st.pos >= st.end_tok) {
            hit_term = true;
        } else if (nested_depth == 0u) {
            uint tk0 = st.tokens[st.pos].kind;
            if (tk0 == TOK_SEMI || tk0 == TOK_RBRACE || tk0 == TOK_COMMA ||
                tk0 == TOK_RPAREN || tk0 == TOK_RBRACKET ||
                tk0 == TOK_DOT_DOT || tk0 == TOK_DOT_DOT_EQ || tk0 == TOK_FAT_ARROW ||
                (stop_at_lbrace && tk0 == TOK_LBRACE)) {
                hit_term = true;
            }
        }
        if (hit_term) {
            if (cl_depth == 0u) break;
            if (nested_depth != 0u || expect_operand) {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            for (uint g = 0u; g < FE_MAX_OP_STACK && op_top > 0u && st.error_code == ERR_NONE; g++) {
                if (op_stack[op_top - 1u].kind == FE_OPK_CLOSURE_BODY) break;
                FeOpItem item = op_stack[--op_top];
                fe_apply_op(st, item, op_stack, op_top, val_stack, val_top);
            }
            if (st.error_code != ERR_NONE) break;
            if (op_top == 0u || op_stack[op_top - 1u].kind != FE_OPK_CLOSURE_BODY) {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            op_top--; // pop FE_OPK_CLOSURE_BODY
            FeClRetFrame rf = cl_stack[--cl_depth];
            st.pos = rf.saved_pos;
            st.end_tok = rf.saved_end_tok;
            st.local_count = rf.saved_local_count;
            nested_depth = rf.saved_nested_depth;
            stop_at_lbrace = (rf.saved_stop_at_lbrace != 0u);
            if (val_top >= 1u && rf.ret_ty.kind != FE_TY_UNKNOWN && rf.ret_ty.kind != FE_TY_UNIT) {
                TypeDesc merged = rf.ret_ty;
                if (!fe_check_assignable(rf.ret_ty, val_stack[val_top - 1u].ty, merged)) {
                    fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                    break;
                }
            }
            st.temp_top = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top);
            expect_operand = false;
            continue;
        }

        Token tok = st.tokens[st.pos];
        uint k = tok.kind;

        if (expect_operand) {
            if (fe_is_int_tok(k)) {
                uchar dst = fe_alloc_temp(st);
                fe_emit_const_i64(st, dst, tok.data, st.tok_hi32[st.pos]);
                if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                val_stack[val_top++] = fe_val_make(dst, fe_int_tok_ty(k), 0xFF, 0, 0, 0);
                st.pos++;
                expect_operand = false;
            } else if (k == TOK_FLOAT) {
                uchar dst = fe_alloc_temp(st);
                fe_emit_const_i64(st, dst, tok.data, st.tok_hi32[st.pos]);
                if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                val_stack[val_top++] = fe_val_make(dst, fe_ty_f64(), 0xFF, 0, 0, 0);
                st.pos++;
                expect_operand = false;
            } else if (k == TOK_CHAR) {
                uchar dst = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, int(tok.data)));
                if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                TypeDesc cty = (st.tok_hi32[st.pos] != 0u) ? fe_ty_u8() : fe_ty_make(FE_TY_U32, 0u, 0u, FE_TY_FLAG_UNTYPED_INT | FE_TY_FLAG_CHAR);
                val_stack[val_top++] = fe_val_make(dst, cty, 0xFF, 0, 0, 0);
                st.pos++;
                expect_operand = false;
            } else if (k == TOK_STRING) {
                uint ro_off = (st.params.has_rodata != 0u) ? st.tok_rodata_off[st.pos] : 0u;
                uint ro_len = (st.params.has_rodata != 0u) ? st.tok_rodata_len[st.pos] : 0u;
                uchar r_str = fe_alloc_temp(st);
                uchar r_tmp = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ALLOCA, uint(r_str), 0u, 0u, 16));
                fe_emit(st, encode_insn(OP_RODATA_ADDR, uint(r_tmp), 0u, 0u, int(ro_off)));
                fe_emit(st, encode_insn(OP_STORE64, uint(r_str), uint(r_tmp), 0u, 0));
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tmp), 0u, 0u, int(ro_len)));
                fe_emit(st, encode_insn(OP_STORE64, uint(r_str), uint(r_tmp), 0u, 8));
                st.temp_top = uint(r_str) + 1u;
                if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                TypeDesc sty = (st.tok_hi32[st.pos] != 0u) ? fe_ty_make_slice(fe_ty_u8(), false) : fe_ty_str();
                val_stack[val_top++] = fe_val_make(r_str, sty, 0xFF, 1, 0, 0);
                st.pos++;
                expect_operand = false;
            } else if (k == TOK_KW_TRUE || k == TOK_KW_FALSE) {
                uchar dst = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, (k == TOK_KW_TRUE) ? 1 : 0));
                if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                val_stack[val_top++] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
                st.pos++;
                expect_operand = false;
            } else if ((k == TOK_DOT_DOT || k == TOK_DOT_DOT_EQ) &&
                       op_top > 0u && op_stack[op_top - 1u].kind == FE_OPK_INDEX) {
                // Prefix range inside slice: `&arr[..b]` or `&arr[..=b]` or `&arr[..]`
                uchar r_start = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_start), 0u, 0u, 0));
                if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                val_stack[val_top++] = fe_val_make(r_start, fe_ty_int_lit(), 0xFF, 0, 0, 0);
                uint top_idx = op_top - 1u;
                op_stack[top_idx].kind = FE_OPK_SLICE_RANGE;
                op_stack[top_idx].aux2 = (k == TOK_DOT_DOT_EQ) ? 1u : 0u;
                st.pos++; // consume `..` or `..=`
                if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RBRACKET) {
                    uchar r_end = fe_alloc_temp(st);
                    TypeDesc bty = op_stack[top_idx].ty;
                    if (bty.kind == FE_TY_ARRAY) {
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_end), 0u, 0u, int(bty.len)));
                    } else {
                        fe_emit(st, encode_insn(OP_LOAD64, uint(r_end), uint(op_stack[top_idx].a), 0u, 8));
                    }
                    op_stack[top_idx].aux2 = 0u;
                    if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    val_stack[val_top++] = fe_val_make(r_end, fe_ty_int_lit(), 0xFF, 0, 0, 0);
                    expect_operand = false;
                } else {
                    expect_operand = true;
                }
            } else if (k == TOK_AMP) {
                // Reference expression: `&expr`, `&mut expr`, `&x`, `&mut x`, `&p.x`, `&t.0`, `&mut arr[i]`, `&arr[a..b]`
                uint amp_tok = st.pos;
                st.pos++; // consume `&`
                bool want_mut = false;
                if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_KW_MUT) {
                    want_mut = true;
                    st.pos++;
                }

                // Fast path for `&[mut] local` and `&[mut] local.field1.field2` / `&[mut] tup.0` (no indexing)
                bool handled_lval = false;
                if (st.pos < st.end_tok && (st.tokens[st.pos].kind == TOK_IDENT || fe_is_self_val(st.tokens[st.pos]))) {
                    uint next_k = (st.pos + 1u < st.end_tok) ? st.tokens[st.pos + 1u].kind : TOK_EOF;
                    bool is_call_or_path = (next_k == TOK_LPAREN || next_k == TOK_COLON_COLON || next_k == TOK_LBRACKET);
                    bool is_struct_lit = (next_k == TOK_LBRACE && (!stop_at_lbrace || nested_depth > 0u) &&
                        st.tokens[st.pos].kind == TOK_IDENT &&
                        fe_sym_lookup(st.struct_sym_hashes, st.struct_sym_ids, st.params.struct_sym_mask, st.tokens[st.pos].data) != 0xFFFFFFFFu);

                    if (!is_call_or_path && !is_struct_lit) {
                        uint lhash = fe_is_self_val(st.tokens[st.pos]) ? FE_HASH_SELF : st.tokens[st.pos].data;
                        int li = fe_find_local(st, lhash);
                        if (li >= 0) {
                            TypeDesc cur_ty = fe_uf_resolve(st, st.local_tv[li]);
                            bool cur_mut = (st.local_mut[li] != 0);
                            uchar cur_reg = st.local_reg[li];
                            bool is_mem = (st.local_in_mem[li] != 0) || fe_ty_is_aggregate(cur_ty);
                            uint scan_p = st.pos + 1u;

                            // Check if this is purely a `.field`/`.0` chain (not `.method(` and not `[idx]`)
                            bool has_fields = false;
                            bool pure_fields = true;
                            while (scan_p < st.end_tok && st.tokens[scan_p].kind == TOK_DOT) {
                                if (scan_p + 2u < st.end_tok && st.tokens[scan_p + 2u].kind == TOK_LPAREN) {
                                    pure_fields = false;
                                    break;
                                }
                                has_fields = true;
                                scan_p += 2u;
                            }
                            if (scan_p < st.end_tok && st.tokens[scan_p].kind == TOK_LBRACKET) {
                                pure_fields = false;
                            }

                            if (pure_fields && (is_mem || has_fields)) {
                                st.pos++; // consume local ident
                                if (st.local_in_mem[li] != 0 && (fe_ty_is_aggregate(cur_ty) || cur_ty.kind == FE_TY_REF)) {
                                    uchar tmp_p = fe_alloc_temp(st);
                                    fe_emit(st, encode_insn(OP_LOAD64, uint(tmp_p), uint(cur_reg), 0u, 0));
                                    cur_reg = tmp_p;
                                }
                                if (has_fields) {
                                    // Walk `.field` / `.0` chain accumulating byte offset
                                    uint total_off = 0u;
                                    while (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_DOT) {
                                        st.pos++; // consume `.`
                                        if (cur_ty.kind == FE_TY_REF) {
                                            cur_mut = fe_ty_is_mut_ref(cur_ty);
                                            cur_ty = fe_ty_deref(cur_ty);
                                        }
                                        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_INT && cur_ty.kind == FE_TY_TUPLE) {
                                            uint tidx = st.tokens[st.pos].data;
                                            if (tidx >= cur_ty.len) { fe_set_err(st, ERR_UNKNOWN_FIELD, st.pos); break; }
                                            total_off += fe_tuple_elem_offset(cur_ty, tidx, st.structs, st.enums);
                                            cur_ty = fe_tuple_elem_ty(cur_ty, tidx);
                                            st.pos++;
                                            continue;
                                        }
                                        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_INT && cur_ty.kind == FE_TY_STRUCT) {
                                            uint tidx = st.tokens[st.pos].data;
                                            StructDef sdef = st.structs[cur_ty.id];
                                            if (tidx >= sdef.field_count) { fe_set_err(st, ERR_UNKNOWN_FIELD, st.pos); break; }
                                            FieldDef fd = st.fields[sdef.field_start + tidx];
                                            total_off += fd.byte_offset;
                                            cur_ty = fd.ty;
                                            st.pos++;
                                            continue;
                                        }
                                        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_IDENT) {
                                            fe_set_err(st, ERR_SYNTAX, st.pos);
                                            break;
                                        }
                                        if (cur_ty.kind != FE_TY_STRUCT) {
                                            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                                            break;
                                        }
                                        int fi = fe_find_field(st, cur_ty.id, st.tokens[st.pos].data);
                                        if (fi < 0) {
                                            fe_set_err(st, ERR_UNKNOWN_FIELD, st.pos);
                                            break;
                                        }
                                        FieldDef fd = st.fields[st.structs[cur_ty.id].field_start + uint(fi)];
                                        total_off += fd.byte_offset;
                                        cur_ty = fd.ty;
                                        st.pos++;
                                    }
                                    if (st.error_code != ERR_NONE) break;
                                    if (want_mut && !cur_mut) {
                                        fe_set_err(st, ERR_IMMUTABLE_ASSIGN, amp_tok);
                                        break;
                                    }
                                    uchar addr_reg = fe_alloc_temp(st);
                                    fe_emit(st, encode_insn(OP_ADD_IMM, uint(addr_reg), uint(cur_reg), 0u, int(total_off)));
                                    if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, amp_tok); break; }
                                    val_stack[val_top++] = fe_val_make(addr_reg, fe_ty_make_ref(cur_ty, want_mut), 0xFF, 0, 0, 0);
                                } else {
                                    if (want_mut && !cur_mut) {
                                        fe_set_err(st, ERR_IMMUTABLE_ASSIGN, amp_tok);
                                        break;
                                    }
                                    if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, amp_tok); break; }
                                    val_stack[val_top++] = fe_val_make(cur_reg, fe_ty_make_ref(cur_ty, want_mut), 0xFF, 0, 0, 0);
                                }
                                expect_operand = false;
                                handled_lval = true;
                            }
                        }
                    }
                }
                if (!handled_lval && st.error_code == ERR_NONE) {
                    // Push FE_OPK_REF (also intercepts `&[mut] arr[idx]` and `&[mut] arr[a..b]`!)
                    if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, amp_tok); break; }
                    FeOpItem item;
                    item.kind = FE_OPK_REF;
                    item.prec = 13u;
                    item.a = want_mut ? 1 : 0;
                    item.b = 0;
                    item.c = 0;
                    item.d = uchar(st.temp_top);
                    item.aux = amp_tok;
                    item.aux2 = 0u;
                    item.ty = fe_ty_unknown();
                    op_stack[op_top++] = item;
                    expect_operand = true;
                }
            } else if (k == TOK_LBRACKET) {
                // Array literal `[e0, e1, ...]` or `[val; N]`
                uint lbrack_pos = st.pos;
                uint is_rep = 0u;
                uint arr_len = 0u;
                uint scan_err = ERR_NONE;
                fe_scan_array_lit(st, lbrack_pos, is_rep, arr_len, scan_err);
                if (scan_err != ERR_NONE) { fe_set_err(st, scan_err, lbrack_pos); break; }

                uchar r_arr = fe_alloc_temp(st);
                uint alloca_pc = st.pc;
                uint prelim_bytes = (arr_len > 0u) ? (arr_len * 8u) : 8u;
                fe_emit(st, encode_insn(OP_ALLOCA, uint(r_arr), 0u, 0u, int(prelim_bytes)));
                st.pos++; // consume `[`

                if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RBRACKET) {
                    st.pos++; // empty `[]`
                    if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    TypeDesc empty_elem = fe_ty_unknown();
                    if (nested_depth == 0u && st.hint_ty.kind == FE_TY_ARRAY) {
                        empty_elem = fe_ty_elem(st.hint_ty);
                        st.hint_ty = fe_ty_unknown();
                    }
                    val_stack[val_top++] = fe_val_make(r_arr, fe_ty_make_array(empty_elem, 0u), 0xFF, 1, 0, 0);
                    expect_operand = false;
                } else {
                    if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    FeOpItem item;
                    item.kind = FE_OPK_ARRAY_LIT;
                    item.prec = 0u;
                    item.a = r_arr;
                    item.b = uchar(is_rep);
                    item.c = 0; // cur_elem_idx
                    item.d = uchar(uint(r_arr) + 1u);
                    item.aux = arr_len;
                    item.aux2 = alloca_pc;
                    if (nested_depth == 0u && st.hint_ty.kind == FE_TY_ARRAY) {
                        item.ty = fe_ty_elem(st.hint_ty);
                        st.hint_ty = fe_ty_unknown();
                        uint tot = fe_type_byte_size(fe_ty_make_array(item.ty, arr_len), st.structs, st.enums);
                        fe_patch_imm(st, alloca_pc, int(tot));
                    } else {
                        item.ty = fe_ty_unknown(); // element type inferred from elem 0
                    }
                    op_stack[op_top++] = item;
                    nested_depth++;
                    expect_operand = true;
                }
            } else if ((k == TOK_IDENT || fe_is_self_ty(tok)) &&
                       (st.pos + 2u < st.end_tok) &&
                       (st.tokens[st.pos + 1u].kind == TOK_COLON_COLON)) {
                // Path expression: `Enum::Variant(...)`, `Enum::UnitVariant`, `Type::assoc_fn(...)`, `Self::new(...)`
                uint prefix_tok = st.pos;
                uint prefix_hash = 0u;
                if (fe_is_self_ty(tok)) {
                    if (st.self_ty.kind == FE_TY_STRUCT) prefix_hash = st.structs[st.self_ty.id].name_hash;
                    else if (st.self_ty.kind == FE_TY_ENUM) prefix_hash = st.enums[st.self_ty.id].name_hash;
                    else { fe_set_err(st, ERR_UNKNOWN_TYPE, prefix_tok); break; }
                } else {
                    prefix_hash = tok.data;
                }
                if (st.tokens[st.pos + 2u].kind != TOK_IDENT) {
                    fe_set_err(st, ERR_SYNTAX, st.pos + 2u);
                    break;
                }
                uint member_hash = st.tokens[st.pos + 2u].data;
                uint mangled = fnv1a_combine(prefix_hash, member_hash);
                bool has_lparen = (st.pos + 3u < st.end_tok) && (st.tokens[st.pos + 3u].kind == TOK_LPAREN);

                uint vidx = fe_sym_lookup(st.variant_sym_hashes, st.variant_sym_ids, st.params.variant_sym_mask, mangled);
                if (prefix_hash == FE_HASH_F64 && member_hash == FE_HASH_FROM_BITS && has_lparen) {
                    uchar call_dst = fe_alloc_temp(st);
                    uchar arg_base = uchar(st.temp_top);
                    st.pos += 4u; // consume `f64 :: from_bits (`
                    if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    FeOpItem item;
                    item.kind = FE_OPK_BUILTIN;
                    item.prec = 0u;
                    item.a = call_dst;
                    item.b = arg_base;
                    item.c = 0;
                    item.d = arg_base;
                    item.aux = FE_BI_F64_FROM_BITS;
                    item.aux2 = 0u;
                    item.ty = fe_ty_unknown();
                    op_stack[op_top++] = item;
                    nested_depth++;
                    expect_operand = true;
                } else if (vidx != 0xFFFFFFFFu) {
                    VariantDef vdef = st.variants[vidx];
                    EnumDef edef = st.enums[vdef.enum_id];
                    uchar r_enum = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_ALLOCA, uint(r_enum), 0u, 0u, int(edef.byte_size)));
                    uchar r_tag = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tag), 0u, 0u, int(vdef.tag)));
                    fe_emit(st, encode_insn(OP_STORE64, uint(r_enum), uint(r_tag), 0u, 0));
                    st.temp_top = uint(r_enum) + 1u;

                    if (!has_lparen) {
                        if (vdef.field_count != 0u) {
                            fe_set_err(st, ERR_ARITY_MISMATCH, prefix_tok);
                            break;
                        }
                        st.pos += 3u;
                        if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                        val_stack[val_top++] = fe_val_make(r_enum, fe_ty_make(FE_TY_ENUM, vdef.enum_id, 0u, 0u), 0xFF, 1, 0, 0);
                        expect_operand = false;
                    } else {
                        st.pos += 4u; // consume `Enum :: Variant (`
                        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                            if (vdef.field_count != 0u) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                            st.pos++;
                            if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                            val_stack[val_top++] = fe_val_make(r_enum, fe_ty_make(FE_TY_ENUM, vdef.enum_id, 0u, 0u), 0xFF, 1, 0, 0);
                            expect_operand = false;
                        } else {
                            if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                            FeOpItem item;
                            item.kind = FE_OPK_VARIANT;
                            item.prec = 0u;
                            item.a = r_enum;
                            item.b = 0; // cur field index
                            item.c = 0;
                            item.d = uchar(uint(r_enum) + 1u);
                            item.aux = vidx;
                            item.aux2 = 0u;
                            item.ty = fe_ty_make(FE_TY_ENUM, vdef.enum_id, 0u, 0u);
                            op_stack[op_top++] = item;
                            nested_depth++;
                            expect_operand = true;
                        }
                    }
                } else if (has_lparen) {
                    uint callee_id = fe_sym_lookup(st.fn_sym_hashes, st.fn_sym_ids, st.params.fn_sym_mask, mangled);
                    if (callee_id == 0xFFFFFFFFu) {
                        // Distinguish unknown enum variant vs unknown associated function
                        uint eid = fe_sym_lookup(st.enum_sym_hashes, st.enum_sym_ids, st.params.enum_sym_mask, prefix_hash);
                        fe_set_err(st, (eid != 0xFFFFFFFFu) ? ERR_UNKNOWN_VARIANT : ERR_UNKNOWN_FN, st.pos + 2u);
                        break;
                    }
                    FeFnHeader chdr = st.fn_headers[callee_id];
                    uchar call_dst = fe_alloc_temp(st);
                    if ((chdr.flags & FE_FN_FLAG_HAS_SRET) != 0u) {
                        fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, int(chdr.ret_byte_size)));
                    }
                    uchar arg_base = uchar(st.temp_top);
                    st.pos += 4u; // consume `Type :: fn (`
                    if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                        FeVal res = fe_finish_call(st, call_dst, arg_base, 0, callee_id, st.pos);
                        if (st.error_code != ERR_NONE) break;
                        st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(call_dst) + 1u);
                        if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                        val_stack[val_top++] = res;
                        st.pos++; // consume `)`
                        expect_operand = false;
                    } else {
                        if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                        FeOpItem item;
                        item.kind = FE_OPK_CALL;
                        item.prec = 0u;
                        item.a = call_dst;
                        item.b = arg_base;
                        item.c = 0;
                        item.d = arg_base;
                        item.aux = callee_id;
                        item.aux2 = 0u;
                        item.ty = chdr.ret_ty;
                        op_stack[op_top++] = item;
                        nested_depth++;
                        expect_operand = true;
                    }
                } else if (!has_lparen &&
                           (prefix_hash == FE_HASH_I64 || prefix_hash == FE_HASH_ISIZE ||
                            prefix_hash == FE_HASH_U64 || prefix_hash == FE_HASH_USIZE ||
                            prefix_hash == FE_HASH_I32 || prefix_hash == FE_HASH_U32 ||
                            prefix_hash == FE_HASH_U8  || prefix_hash == FE_HASH_F64) &&
                           (member_hash == FE_HASH_UPPER_MIN || member_hash == FE_HASH_UPPER_MAX ||
                            member_hash == FE_HASH_UPPER_BITS || member_hash == FE_HASH_INFINITY ||
                            member_hash == FE_HASH_NEG_INFINITY || member_hash == FE_HASH_NAN)) {
                    uint clo = 0u, chi = 0u;
                    TypeDesc cty = fe_ty_unknown();
                    if (member_hash == FE_HASH_UPPER_BITS && prefix_hash != FE_HASH_F64) {
                        clo = (prefix_hash == FE_HASH_U8) ? 8u : ((prefix_hash == FE_HASH_I32 || prefix_hash == FE_HASH_U32) ? 32u : 64u);
                        cty = fe_ty_make(FE_TY_U32, 0u, 0u, 0u);
                    } else if (prefix_hash == FE_HASH_I64 || prefix_hash == FE_HASH_ISIZE) {
                        if (member_hash == FE_HASH_UPPER_MIN) { clo = 0u; chi = 0x80000000u; cty = fe_ty_make(FE_TY_I64, 0u, 0u, 0u); }
                        else if (member_hash == FE_HASH_UPPER_MAX) { clo = 0xFFFFFFFFu; chi = 0x7FFFFFFFu; cty = fe_ty_make(FE_TY_I64, 0u, 0u, 0u); }
                    } else if (prefix_hash == FE_HASH_U64 || prefix_hash == FE_HASH_USIZE) {
                        if (member_hash == FE_HASH_UPPER_MIN) { clo = 0u; chi = 0u; cty = fe_ty_make(FE_TY_U64, 0u, 0u, 0u); }
                        else if (member_hash == FE_HASH_UPPER_MAX) { clo = 0xFFFFFFFFu; chi = 0xFFFFFFFFu; cty = fe_ty_make(FE_TY_U64, 0u, 0u, 0u); }
                    } else if (prefix_hash == FE_HASH_I32) {
                        if (member_hash == FE_HASH_UPPER_MIN) { clo = 0x80000000u; chi = 0xFFFFFFFFu; cty = fe_ty_make(FE_TY_I32, 0u, 0u, 0u); }
                        else if (member_hash == FE_HASH_UPPER_MAX) { clo = 0x7FFFFFFFu; chi = 0u; cty = fe_ty_make(FE_TY_I32, 0u, 0u, 0u); }
                    } else if (prefix_hash == FE_HASH_U32) {
                        if (member_hash == FE_HASH_UPPER_MIN) { clo = 0u; chi = 0u; cty = fe_ty_make(FE_TY_U32, 0u, 0u, 0u); }
                        else if (member_hash == FE_HASH_UPPER_MAX) { clo = 0xFFFFFFFFu; chi = 0u; cty = fe_ty_make(FE_TY_U32, 0u, 0u, 0u); }
                    } else if (prefix_hash == FE_HASH_U8) {
                        if (member_hash == FE_HASH_UPPER_MIN) { clo = 0u; chi = 0u; cty = fe_ty_u8(); }
                        else if (member_hash == FE_HASH_UPPER_MAX) { clo = 255u; chi = 0u; cty = fe_ty_u8(); }
                    } else if (prefix_hash == FE_HASH_F64) {
                        if (member_hash == FE_HASH_INFINITY) { clo = 0u; chi = 0x7FF00000u; cty = fe_ty_f64(); }
                        else if (member_hash == FE_HASH_NEG_INFINITY) { clo = 0u; chi = 0xFFF00000u; cty = fe_ty_f64(); }
                        else if (member_hash == FE_HASH_NAN) { clo = 0u; chi = 0x7FF80000u; cty = fe_ty_f64(); }
                        else if (member_hash == FE_HASH_UPPER_MAX) { clo = 0xFFFFFFFFu; chi = 0x7FEFFFFFu; cty = fe_ty_f64(); }
                        else if (member_hash == FE_HASH_UPPER_MIN) { clo = 0xFFFFFFFFu; chi = 0xFFEFFFFFu; cty = fe_ty_f64(); }
                    }
                    if (cty.kind == FE_TY_UNKNOWN) {
                        fe_set_err(st, ERR_UNKNOWN_VARIANT, st.pos + 2u);
                        break;
                    }
                    uchar dst = fe_alloc_temp(st);
                    fe_emit_const_i64(st, dst, clo, chi);
                    st.pos += 3u;
                    if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    val_stack[val_top++] = fe_val_make(dst, cty, 0xFF, 0, 0, 0);
                    expect_operand = false;
                } else {
                    fe_set_err(st, ERR_UNKNOWN_VARIANT, st.pos + 2u);
                    break;
                }
            } else if ((k == TOK_IDENT || fe_is_self_ty(tok)) &&
                       (!stop_at_lbrace || nested_depth > 0u) &&
                       !fe_in_if_cond(op_stack, op_top) &&
                       (st.pos + 1u < st.end_tok) &&
                       (st.tokens[st.pos + 1u].kind == TOK_LBRACE)) {
                // Struct literal `Point { x: 1, y: 2 }` or `Self { x, y }`
                uint sid = 0xFFFFFFFFu;
                if (fe_is_self_ty(tok)) {
                    if (st.self_ty.kind == FE_TY_STRUCT) sid = st.self_ty.id;
                } else {
                    sid = fe_sym_lookup(st.struct_sym_hashes, st.struct_sym_ids, st.params.struct_sym_mask, tok.data);
                }
                if (sid == 0xFFFFFFFFu) {
                    fe_set_err(st, ERR_UNKNOWN_TYPE, st.pos);
                    break;
                }
                StructDef sdef = st.structs[sid];
                uchar r_struct = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ALLOCA, uint(r_struct), 0u, 0u, int(sdef.byte_size)));
                st.pos += 2u; // consume `Name {`

                // Loop over any leading shorthand fields `Point { x, y, z: 3 }` or struct update `Point { ..base }`
                bool closed = false;
                uint assigned_mask = 0u;
                for (uint sh = 0u; sh < FE_MAX_STRUCT_FIELDS + 1u && st.error_code == ERR_NONE; sh++) {
                    if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RBRACE) {
                        st.pos++; // consume `}`
                        closed = true;
                        break;
                    }
                    if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_DOT_DOT) {
                        st.pos++; // consume `..`
                        if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                        FeOpItem item;
                        item.kind = FE_OPK_STRUCT_LIT;
                        item.prec = 0u;
                        item.a = r_struct;
                        item.b = 0xFE; // struct update `..base`
                        item.c = 0;
                        item.d = uchar(uint(r_struct) + 1u);
                        item.aux = sid;
                        item.aux2 = assigned_mask;
                        item.ty = fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u);
                        op_stack[op_top++] = item;
                        nested_depth++;
                        expect_operand = true;
                        break;
                    }
                    bool did_short = false;
                    int fi = fe_struct_lit_next_field(st, sid, r_struct, did_short);
                    if (st.error_code != ERR_NONE) break;
                    if (fi >= 0 && uint(fi) < 32u) assigned_mask |= (1u << uint(fi));
                    if (did_short) {
                        st.temp_top = uint(r_struct) + 1u;
                        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_COMMA) st.pos++;
                        continue;
                    }
                    // Normal `field: expr` — push FE_OPK_STRUCT_LIT onto op_stack
                    if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    FeOpItem item;
                    item.kind = FE_OPK_STRUCT_LIT;
                    item.prec = 0u;
                    item.a = r_struct;
                    item.b = uchar(fi);
                    item.c = 0;
                    item.d = uchar(uint(r_struct) + 1u);
                    item.aux = sid;
                    item.aux2 = assigned_mask;
                    item.ty = fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u);
                    op_stack[op_top++] = item;
                    nested_depth++;
                    expect_operand = true;
                    break;
                }
                if (closed && st.error_code == ERR_NONE) {
                    if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    val_stack[val_top++] = fe_val_make(r_struct, fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u), 0xFF, 1, 0, 0);
                    expect_operand = false;
                }
            } else if (fe_is_self_ty(tok) && (st.pos + 1u < st.end_tok) &&
                       (st.tokens[st.pos + 1u].kind == TOK_LPAREN)) {
                // Tuple struct constructor via `Self(a, b, ...)` inside `impl TupleStruct`
                if (st.self_ty.kind != FE_TY_STRUCT) {
                    fe_set_err(st, ERR_UNKNOWN_TYPE, st.pos);
                    break;
                }
                uint sid = st.self_ty.id;
                StructDef sdef = st.structs[sid];
                uchar r_struct = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ALLOCA, uint(r_struct), 0u, 0u, int(sdef.byte_size)));
                st.pos += 2u; // consume `Self (`
                if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                    if (sdef.field_count != 0u) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                    st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(r_struct) + 1u);
                    if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    val_stack[val_top++] = fe_val_make(r_struct, fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u), 0xFF, 1, 0, 0);
                    st.pos++; // consume `)`
                    expect_operand = false;
                } else {
                    if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    FeOpItem item;
                    item.kind = FE_OPK_TUPLE_STRUCT;
                    item.prec = 0u;
                    item.a = r_struct;
                    item.b = 0; // field index
                    item.c = 0;
                    item.d = uchar(uint(r_struct) + 1u);
                    item.aux = sid;
                    item.aux2 = 0u;
                    item.ty = fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u);
                    op_stack[op_top++] = item;
                    nested_depth++;
                    expect_operand = true;
                }
            } else if (fe_is_self_ty(tok)) {
                // Unit struct literal `Self` inside `impl UnitStruct`
                if (st.self_ty.kind != FE_TY_STRUCT || st.structs[st.self_ty.id].field_count != 0u) {
                    fe_set_err(st, ERR_UNKNOWN_TYPE, st.pos);
                    break;
                }
                uint sid = st.self_ty.id;
                uchar r_unit = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ALLOCA, uint(r_unit), 0u, 0u, int(st.structs[sid].byte_size)));
                if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                val_stack[val_top++] = fe_val_make(r_unit, fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u), 0xFF, 1, 0, 0);
                st.pos++;
                expect_operand = false;
            } else if (fe_is_self_val(tok)) {
                int idx = fe_find_local(st, FE_HASH_SELF);
                if (idx < 0) { fe_set_err(st, ERR_UNKNOWN_VAR, st.pos); break; }
                TypeDesc lty = fe_uf_resolve(st, st.local_tv[idx]);
                uchar reg = st.local_reg[idx];
                if (st.local_in_mem[idx] != 0) {
                    uchar tmp = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(reg), 0u, 0));
                    reg = tmp;
                }
                if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                val_stack[val_top++] = fe_val_make(reg, lty, st.local_tv[idx], 0, st.local_mut[idx], 1);
                st.pos++;
                expect_operand = false;
            } else if (k == TOK_IDENT) {
                bool is_call = (st.pos + 1u < st.end_tok) && (st.tokens[st.pos + 1u].kind == TOK_LPAREN);
                if (is_call) {
                    // 1. Check local closures first (shadowing global fns of the same name)
                    int cl_idx = fe_find_closure(st, tok.data);
                    if (cl_idx >= 0) {
                        FeClosureDef cl = st.closures[cl_idx];
                        if (cl.is_block != 0u) {
                            fe_set_err(st, ERR_SYNTAX, st.pos);
                            break;
                        }
                        uchar arg_base = uchar(st.temp_top);
                        st.pos += 2u; // consume `cl (`
                        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                            if (cl.param_count != 0u) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                            if (cl_depth >= FE_MAX_CL_CALL_DEPTH || op_top >= FE_MAX_OP_STACK) {
                                fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
                                break;
                            }
                            FeClRetFrame rf;
                            rf.saved_pos = st.pos + 1u;
                            rf.saved_end_tok = st.end_tok;
                            rf.saved_local_count = st.local_count;
                            rf.saved_nested_depth = nested_depth;
                            rf.saved_stop_at_lbrace = stop_at_lbrace ? 1u : 0u;
                            rf.ret_ty = cl.ret_ty;
                            cl_stack[cl_depth++] = rf;

                            FeOpItem body_op;
                            body_op.kind = FE_OPK_CLOSURE_BODY;
                            body_op.prec = 0u;
                            body_op.a = 0; body_op.b = 0; body_op.c = 0;
                            body_op.d = arg_base;
                            body_op.aux = 0u; body_op.aux2 = 0u;
                            body_op.ty = fe_ty_unknown();
                            op_stack[op_top++] = body_op;

                            st.pos = cl.body_start;
                            st.end_tok = cl.body_end;
                            nested_depth = 0u;
                            stop_at_lbrace = false;
                            expect_operand = true;
                            continue;
                        } else {
                            if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                            FeOpItem item;
                            item.kind = FE_OPK_CLOSURE_CALL;
                            item.prec = 0u;
                            item.a = 0;
                            item.b = arg_base;
                            item.c = 0;
                            item.d = arg_base;
                            item.aux = uint(cl_idx);
                            item.aux2 = 0u; // packed 4x8-bit UF tv ids for args
                            item.ty = cl.ret_ty;
                            op_stack[op_top++] = item;
                            nested_depth++;
                            expect_operand = true;
                            continue;
                        }
                    }

                    // 2. Check runtime builtin intrinsics (`__eris_*`)
                    uint bi = fe_lookup_builtin(tok.data);
                    if (bi != 0xFFFFFFFFu) {
                        uchar call_dst = fe_alloc_temp(st);
                        uchar arg_base = uchar(st.temp_top);
                        uint trap_imm = uint(TRAP_UNREACHABLE);
                        if (bi == FE_BI_TRAP && st.pos + 2u < st.end_tok && st.tokens[st.pos + 2u].kind == TOK_INT) {
                            trap_imm = st.tokens[st.pos + 2u].data;
                        }
                        st.pos += 2u; // consume `__eris_* (`
                        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                            FeVal res = fe_finish_builtin(st, call_dst, arg_base, 0, bi, trap_imm, fe_ty_unknown(), st.pos);
                            if (st.error_code != ERR_NONE) break;
                            st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(call_dst) + 1u);
                            if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                            val_stack[val_top++] = res;
                            st.pos++; // consume `)`
                            expect_operand = false;
                        } else {
                            if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                            FeOpItem item;
                            item.kind = FE_OPK_BUILTIN;
                            item.prec = 0u;
                            item.a = call_dst;
                            item.b = arg_base;
                            item.c = 0;
                            item.d = arg_base;
                            item.aux = bi;
                            item.aux2 = trap_imm;
                            item.ty = fe_ty_unknown();
                            op_stack[op_top++] = item;
                            nested_depth++;
                            expect_operand = true;
                        }
                        continue;
                    }

                    // 3. Regular user function lookup in `fn_sym`, else tuple-struct constructor `Color(r, g, b)`
                    uint callee_id = fe_sym_lookup(st.fn_sym_hashes, st.fn_sym_ids, st.params.fn_sym_mask, tok.data);
                    if (callee_id == 0xFFFFFFFFu) {
                        uint sid = fe_sym_lookup(st.struct_sym_hashes, st.struct_sym_ids, st.params.struct_sym_mask, tok.data);
                        if (sid != 0xFFFFFFFFu) {
                            StructDef sdef = st.structs[sid];
                            uchar r_struct = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_ALLOCA, uint(r_struct), 0u, 0u, int(sdef.byte_size)));
                            st.pos += 2u; // consume `Name (`
                            if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                                if (sdef.field_count != 0u) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                                st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(r_struct) + 1u);
                                if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                                val_stack[val_top++] = fe_val_make(r_struct, fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u), 0xFF, 1, 0, 0);
                                st.pos++; // consume `)`
                                expect_operand = false;
                            } else {
                                if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                                FeOpItem item;
                                item.kind = FE_OPK_TUPLE_STRUCT;
                                item.prec = 0u;
                                item.a = r_struct;
                                item.b = 0; // field index
                                item.c = 0;
                                item.d = uchar(uint(r_struct) + 1u);
                                item.aux = sid;
                                item.aux2 = 0u;
                                item.ty = fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u);
                                op_stack[op_top++] = item;
                                nested_depth++;
                                expect_operand = true;
                            }
                            continue;
                        }
                        fe_set_err(st, ERR_UNKNOWN_FN, st.pos);
                        break;
                    }
                    FeFnHeader chdr = st.fn_headers[callee_id];
                    uchar call_dst = fe_alloc_temp(st);
                    if ((chdr.flags & FE_FN_FLAG_HAS_SRET) != 0u) {
                        fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, int(chdr.ret_byte_size)));
                    }
                    uchar arg_base = uchar(st.temp_top);
                    st.pos += 2u; // consume `ident (`
                    if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                        FeVal res = fe_finish_call(st, call_dst, arg_base, 0, callee_id, st.pos);
                        if (st.error_code != ERR_NONE) break;
                        st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(call_dst) + 1u);
                        if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                        val_stack[val_top++] = res;
                        st.pos++;
                        expect_operand = false;
                    } else {
                        if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                        FeOpItem item;
                        item.kind = FE_OPK_CALL;
                        item.prec = 0u;
                        item.a = call_dst;
                        item.b = arg_base;
                        item.c = 0;
                        item.d = arg_base;
                        item.aux = callee_id;
                        item.aux2 = 0u;
                        item.ty = chdr.ret_ty;
                        op_stack[op_top++] = item;
                        nested_depth++;
                        expect_operand = true;
                    }
                } else {
                    int idx = fe_find_local(st, tok.data);
                    if (idx >= 0) {
                        TypeDesc lty = fe_uf_resolve(st, st.local_tv[idx]);
                        uchar reg = st.local_reg[idx];
                        if (st.local_in_mem[idx] != 0) {
                            uchar tmp = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(reg), 0u, 0));
                            reg = tmp;
                        }
                        if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                        val_stack[val_top++] = fe_val_make(reg, lty, st.local_tv[idx], 0, st.local_mut[idx], 1);
                        st.pos++;
                        expect_operand = false;
                    } else {
                        // Look up top-level `const`/`static`, else unit struct literal `struct Unit;`
                        uint cid = fe_sym_lookup(st.const_sym_hashes, st.const_sym_ids, st.params.const_sym_mask, tok.data);
                        if (cid != 0xFFFFFFFFu && st.consts[cid].ty_kind != FE_TY_TYPE_ALIAS) {
                            ConstDef cdef = st.consts[cid];
                            if (cdef.ty_kind == FE_TY_ARRAY) {
                                uchar dst = fe_alloc_temp(st);
                                uint ro_off = (st.params.has_rodata != 0u) ? st.tok_rodata_off[cdef.name_tok] : 0u;
                                fe_emit(st, encode_insn(OP_RODATA_ADDR, uint(dst), 0u, 0u, int(ro_off)));
                                TypeDesc cty = fe_ty_make_array(fe_ty_make(cdef.val_lo, 0u, 0u, 0u), cdef.val_hi);
                                if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                                val_stack[val_top++] = fe_val_make(dst, cty, 0xFF, 0, 0, 1);
                            } else if (cdef.ty_kind == FE_TY_STR || cdef.ty_kind == FE_TY_SLICE) {
                                uchar r_fat = fe_alloc_temp(st);
                                fe_emit(st, encode_insn(OP_ALLOCA, uint(r_fat), 0u, 0u, 16));
                                uchar r_tmp = fe_alloc_temp(st);
                                uint ro_off = (st.params.has_rodata != 0u) ? st.tok_rodata_off[cdef.val_lo] : 0u;
                                uint ro_len = (st.params.has_rodata != 0u) ? st.tok_rodata_len[cdef.val_lo] : 0u;
                                fe_emit(st, encode_insn(OP_RODATA_ADDR, uint(r_tmp), 0u, 0u, int(ro_off)));
                                fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_tmp), 0u, 0));
                                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tmp), 0u, 0u, int(ro_len)));
                                fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_tmp), 0u, 8));
                                st.temp_top = uint(r_fat) + 1u;
                                TypeDesc sty = (cdef.ty_kind == FE_TY_SLICE) ? fe_ty_make_slice(fe_ty_u8(), false) : fe_ty_str();
                                if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                                val_stack[val_top++] = fe_val_make(r_fat, sty, 0xFF, 1, 0, 0);
                            } else {
                                uchar dst = fe_alloc_temp(st);
                                fe_emit_const_i64(st, dst, cdef.val_lo, cdef.val_hi);
                                TypeDesc cty = fe_ty_make(cdef.ty_kind, 0u, 0u, (cdef.ty_kind == FE_TY_I64) ? FE_TY_FLAG_UNTYPED_INT : 0u);
                                if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                                val_stack[val_top++] = fe_val_make(dst, cty, 0xFF, 0, 0, 0);
                            }
                            st.pos++;
                            expect_operand = false;
                        } else {
                            uint sid = fe_sym_lookup(st.struct_sym_hashes, st.struct_sym_ids, st.params.struct_sym_mask, tok.data);
                            if (sid != 0xFFFFFFFFu && st.structs[sid].field_count == 0u) {
                                uchar r_unit = fe_alloc_temp(st);
                                fe_emit(st, encode_insn(OP_ALLOCA, uint(r_unit), 0u, 0u, int(st.structs[sid].byte_size)));
                                if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                                val_stack[val_top++] = fe_val_make(r_unit, fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u), 0xFF, 1, 0, 0);
                                st.pos++;
                                expect_operand = false;
                            } else if (tok.data == FE_HASH_NONE) {
                                // Polymorphic bare `None` for `opt == None` / `opt != None` on any `Option<T>`
                                uchar r_none = fe_alloc_temp(st);
                                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_none), 0u, 0u, 0));
                                if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                                val_stack[val_top++] = fe_val_make(r_none, fe_ty_make(FE_TY_ENUM, 0xFFFFFFFFu, 0u, 0u), 0xFF, 0, 0, 0);
                                st.pos++;
                                expect_operand = false;
                            } else {
                                fe_set_err(st, ERR_UNKNOWN_VAR, st.pos);
                                break;
                            }
                        }
                    }
                }
            } else if (k == TOK_LPAREN) {
                if (st.pos + 1u < st.end_tok && st.tokens[st.pos + 1u].kind == TOK_RPAREN) {
                    // Unit literal `()`
                    uchar dst = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, 0));
                    if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    val_stack[val_top++] = fe_val_make(dst, fe_ty_unit(), 0xFF, 0, 0, 0);
                    st.pos += 2u;
                    expect_operand = false;
                } else {
                    if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    FeOpItem item;
                    item.kind = FE_OPK_LPAREN;
                    item.prec = 0u;
                    item.a = 0; item.b = 0; item.c = 0;
                    item.d = uchar(st.temp_top);
                    item.aux = 0u; item.aux2 = 0u;
                    item.ty = fe_ty_unknown();
                    op_stack[op_top++] = item;
                    nested_depth++;
                    st.pos++;
                    expect_operand = true;
                }
            } else if (k == TOK_MINUS || k == TOK_BANG || k == TOK_TILDE) {
                if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                uchar uop = (k == TOK_MINUS) ? uchar(OP_NEG) : ((k == TOK_TILDE) ? uchar(OP_BIT_NOT) : uchar(OP_NOT));
                FeOpItem item;
                item.kind = FE_OPK_UNARY;
                item.prec = 13u;
                item.a = uop; item.b = 0; item.c = 0;
                item.d = uchar(st.temp_top);
                item.aux = 0u; item.aux2 = 0u;
                item.ty = fe_ty_unknown();
                op_stack[op_top++] = item;
                st.pos++;
                expect_operand = true;
            } else if (k == TOK_STAR) {
                if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                FeOpItem item;
                item.kind = FE_OPK_DEREF;
                item.prec = 13u;
                item.a = 0; item.b = 0; item.c = 0;
                item.d = uchar(st.temp_top);
                item.aux = 0u; item.aux2 = 0u;
                item.ty = fe_ty_unknown();
                op_stack[op_top++] = item;
                st.pos++;
                expect_operand = true;
            } else if (k == TOK_PLUS) {
                st.pos++;
                expect_operand = true;
            } else if (k == TOK_KW_IF) {
                // Inline expression `if cond { a } else [if c2 { b } else] { c }`
                if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                uchar r_dst = fe_alloc_temp(st);
                FeOpItem item;
                item.kind = FE_OPK_IF_COND;
                item.prec = 0u;
                item.a = r_dst;
                item.b = 0; // has_ty
                item.c = 0;
                item.d = uchar(uint(r_dst) + 1u);
                item.aux = 0u;  // linked-list head of end-jump PCs (+1; 0 = empty)
                item.aux2 = 0u; // jz_pc for current branch
                item.ty = fe_ty_unknown();
                op_stack[op_top++] = item;
                nested_depth++;
                st.pos++; // consume `if`
                expect_operand = true;
            } else if (k == TOK_LBRACE) {
                // Inline block expression `{ stmt; ...; tail_expr }`
                if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top);
                FeOpItem item;
                item.kind = FE_OPK_BLOCK;
                item.prec = 0u;
                item.a = uchar(st.pinned_temp_floor);
                item.b = uchar(st.local_count);
                item.c = 0; // standalone block expression
                item.d = uchar(floor_r);
                item.aux = 0u; item.aux2 = 0u;
                item.ty = fe_ty_unknown();
                if (floor_r > st.pinned_temp_floor) st.pinned_temp_floor = floor_r;
                if (st.temp_top < st.pinned_temp_floor) st.temp_top = st.pinned_temp_floor;
                op_stack[op_top++] = item;
                nested_depth++;
                st.pos++; // consume `{`
                expect_operand = true;
            } else if (k == TOK_KW_LET && op_top > 0u && op_stack[op_top - 1u].kind == FE_OPK_BLOCK) {
                // Local binding `let [mut] x [: T] = expr;` inside inline block / inline if-branch
                st.pos++; // consume `let`
                uchar is_mut = 0;
                if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_KW_MUT) { is_mut = 1; st.pos++; }
                uchar is_discard = 0;
                uint vhash = 0u;
                if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_UNDERSCORE) {
                    is_discard = 1;
                    st.pos++;
                } else if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_IDENT) {
                    vhash = st.tokens[st.pos].data;
                    st.pos++;
                } else {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                TypeDesc annot_ty = fe_ty_unknown();
                if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_COLON) {
                    st.pos++;
                    uint cerr = ERR_NONE;
                    annot_ty = fe_parse_type(
                        st.tokens, st.pos, st.end_tok,
                        st.struct_sym_hashes, st.struct_sym_ids, st.params.struct_sym_mask,
                        st.enum_sym_hashes, st.enum_sym_ids, st.params.enum_sym_mask,
                        st.consts, st.const_sym_hashes, st.const_sym_ids, st.params.const_sym_mask,
                        st.self_ty, cerr
                    );
                    if (cerr != ERR_NONE) { fe_set_err(st, cerr, st.pos); break; }
                }
                if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_EQ) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                st.pos++; // consume `=`
                if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top);
                FeOpItem item;
                item.kind = FE_OPK_LET_INIT;
                item.prec = 0u;
                item.a = is_mut;
                item.b = is_discard;
                item.c = 0;
                item.d = uchar(floor_r);
                item.aux = vhash;
                item.aux2 = st.pos;
                item.ty = annot_ty;
                op_stack[op_top++] = item;
                nested_depth++;
                expect_operand = true;
            } else if (k == TOK_RBRACE && op_top > 0u && op_stack[op_top - 1u].kind == FE_OPK_BLOCK) {
                // Empty `{}` or `{ stmt; }` block yields unit `()`
                FeOpItem bop = op_stack[--op_top];
                nested_depth--;
                st.local_count = uint(bop.b);
                st.pinned_temp_floor = uint(bop.a);
                uchar r_u = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_u), 0u, 0u, 0));
                if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                val_stack[val_top++] = fe_val_make(r_u, fe_ty_unit(), 0xFF, 0, 0, 0);
                if (bop.c == 0) {
                    st.pos++; // consume `}`
                    st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(r_u) + 1u);
                }
                expect_operand = false;
            } else {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
        } else {
            // `expect_operand == false`: handle postfix `.field`, `.0`, `.method(`, `[idx]`, `?`, `as Type`,
            // range `..`/`..=`, delimiters `,`, `)`, `]`, `}`, `;` (repeat array), or infix binary operators!
            if (k == TOK_DOT) {
                st.pos++; // consume `.`
                if (st.pos >= st.end_tok || val_top < 1u) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                FeVal obj = val_stack[val_top - 1u];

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
                            break;
                        }
                        ety = fe_tuple_elem_ty(tty, tidx);
                        eoff = fe_tuple_elem_offset(tty, tidx, st.structs, st.enums);
                    } else if (tty.kind == FE_TY_STRUCT) {
                        StructDef sdef = st.structs[tty.id];
                        if (tidx >= sdef.field_count) {
                            fe_set_err(st, ERR_UNKNOWN_FIELD, tidx_tok);
                            break;
                        }
                        FieldDef fd = st.fields[sdef.field_start + tidx];
                        ety = fd.ty;
                        eoff = fd.byte_offset;
                    } else {
                        fe_set_err(st, ERR_TYPE_MISMATCH, tidx_tok);
                        break;
                    }
                    uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
                    uchar dst = (uint(obj.reg) >= floor_r) ? obj.reg : fe_alloc_temp(st);
                    if (fe_ty_is_aggregate(ety)) {
                        fe_emit(st, encode_insn(OP_ADD_IMM, uint(dst), uint(obj.reg), 0u, int(eoff)));
                    } else {
                        fe_emit(st, encode_insn(OP_LOAD64, uint(dst), uint(obj.reg), 0u, int(eoff)));
                    }
                    val_stack[val_top - 1u] = fe_val_make(dst, ety, 0xFF, 0, field_mut, 1);
                    st.temp_top = max(floor_r, uint(dst) + 1u);
                    st.pos++; // consume integer index
                    expect_operand = false;
                    continue;
                }

                if (st.tokens[st.pos].kind != TOK_IDENT) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                uint member_tok = st.pos;
                uint member_hash = st.tokens[st.pos].data;
                bool is_method_call = (st.pos + 1u < st.end_tok) && (st.tokens[st.pos + 1u].kind == TOK_LPAREN);

                if (is_method_call) {
                    TypeDesc deref_obj = fe_ty_deref(obj.ty);

                    // Built-in methods for fixed-size arrays `[T; N]` and `&[T; N]`
                    if (deref_obj.kind == FE_TY_ARRAY && (member_hash == FE_HASH_LEN || member_hash == FE_HASH_IS_EMPTY)) {
                        st.pos += 2u; // consume `method (`
                        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
                            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                            break;
                        }
                        st.pos++; // consume `)`
                        uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
                        uchar dst = (uint(obj.reg) >= floor_r) ? obj.reg : fe_alloc_temp(st);
                        if (member_hash == FE_HASH_LEN) {
                            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, int(deref_obj.len)));
                            val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
                        } else {
                            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, (deref_obj.len == 0u) ? 1 : 0));
                            val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
                        }
                        st.temp_top = max(floor_r, uint(dst) + 1u);
                        expect_operand = false;
                        continue;
                    }

                    // Built-in methods for `&str` and slices `&[T]` / `&mut [T]`
                    if ((deref_obj.kind == FE_TY_STR || deref_obj.kind == FE_TY_SLICE) &&
                        (member_hash == FE_HASH_LEN || member_hash == FE_HASH_AS_PTR ||
                         member_hash == FE_HASH_IS_EMPTY ||
                         (deref_obj.kind == FE_TY_STR && (member_hash == FE_HASH_AS_BYTES || member_hash == FE_HASH_AS_STR)))) {
                        st.pos += 2u; // consume `method (`
                        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
                            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                            break;
                        }
                        st.pos++; // consume `)`
                        uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
                        if (member_hash == FE_HASH_AS_BYTES) {
                            val_stack[val_top - 1u] = fe_val_make(obj.reg, fe_ty_make_slice(fe_ty_u8(), false), 0xFF, obj.is_fresh, 0, 0);
                        } else if (member_hash == FE_HASH_AS_STR) {
                            val_stack[val_top - 1u] = fe_val_make(obj.reg, fe_ty_str(), 0xFF, obj.is_fresh, 0, 0);
                        } else if (member_hash == FE_HASH_LEN) {
                            uchar dst = (uint(obj.reg) >= floor_r) ? obj.reg : fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_LOAD64, uint(dst), uint(obj.reg), 0u, 8));
                            val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
                            st.temp_top = max(floor_r, uint(dst) + 1u);
                        } else if (member_hash == FE_HASH_AS_PTR) {
                            uchar dst = (uint(obj.reg) >= floor_r) ? obj.reg : fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_LOAD64, uint(dst), uint(obj.reg), 0u, 0));
                            val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
                            st.temp_top = max(floor_r, uint(dst) + 1u);
                        } else {
                            // is_empty()
                            uchar dst = (uint(obj.reg) >= floor_r) ? obj.reg : fe_alloc_temp(st);
                            uchar r_z = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_LOAD64, uint(dst), uint(obj.reg), 0u, 8));
                            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
                            fe_emit(st, encode_insn(OP_EQ, uint(dst), uint(dst), uint(r_z), 0));
                            val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
                            st.temp_top = max(floor_r, uint(dst) + 1u);
                        }
                        expect_operand = false;
                        continue;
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
                            break;
                        }
                        st.pos++; // consume `)`
                        uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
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
                            val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_make(FE_TY_U64, 0u, 0u, 0u), 0xFF, 0, 0, 0);
                        } else {
                            uint fop = OP_FSQRT;
                            if (member_hash == FE_HASH_ABS)        fop = OP_FABS;
                            else if (member_hash == FE_HASH_FLOOR) fop = OP_FFLOOR;
                            else if (member_hash == FE_HASH_CEIL)  fop = OP_FCEIL;
                            else if (member_hash == FE_HASH_ROUND) fop = OP_FROUND;
                            else if (member_hash == FE_HASH_TRUNC) fop = OP_FTRUNC;
                            fe_emit(st, encode_insn(fop, uint(dst), uint(src_r), 0u, 0));
                            val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_f64(), 0xFF, 0, 0, 0);
                        }
                        st.temp_top = max(floor_r, uint(dst) + 1u);
                        expect_operand = false;
                        continue;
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
                            break;
                        }
                        st.pos++; // consume `)`
                        uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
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
                            val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
                        } else if (member_hash == FE_HASH_IS_ASCII_DIGIT) {
                            fe_emit(st, encode_insn(OP_ADD_IMM, uint(t1), uint(src_r), 0u, -48));
                            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(t2), 0u, 0u, 9));
                            fe_emit(st, encode_insn(OP_ULE, uint(dst), uint(t1), uint(t2), 0));
                            val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
                        } else if (member_hash == FE_HASH_IS_ASCII_LOWERCASE || member_hash == FE_HASH_IS_ASCII_UPPERCASE) {
                            int base_c = (member_hash == FE_HASH_IS_ASCII_LOWERCASE) ? -97 : -65;
                            fe_emit(st, encode_insn(OP_ADD_IMM, uint(t1), uint(src_r), 0u, base_c));
                            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(t2), 0u, 0u, 25));
                            fe_emit(st, encode_insn(OP_ULE, uint(dst), uint(t1), uint(t2), 0));
                            val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
                        } else if (member_hash == FE_HASH_IS_ASCII_ALPHABETIC) {
                            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(t2), 0u, 0u, 32));
                            fe_emit(st, encode_insn(OP_BIT_OR, uint(t1), uint(src_r), uint(t2), 0));
                            fe_emit(st, encode_insn(OP_ADD_IMM, uint(t1), uint(t1), 0u, -97));
                            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(t2), 0u, 0u, 25));
                            fe_emit(st, encode_insn(OP_ULE, uint(dst), uint(t1), uint(t2), 0));
                            val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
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
                            val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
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
                            val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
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
                            val_stack[val_top - 1u] = fe_val_make(dst, deref_obj, 0xFF, 0, 0, 0);
                        }
                        st.temp_top = max(floor_r, uint(dst) + 1u);
                        expect_operand = false;
                        continue;
                    }

                    // Built-in `Option<&T>` / `Option<&mut T>` `.copied()` / `.cloned()` -> `Option<T>`
                    if (deref_obj.kind == FE_TY_ENUM &&
                        (member_hash == FE_HASH_COPIED || member_hash == FE_HASH_CLONED)) {
                        st.pos += 2u; // consume `copied (`
                        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
                            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                            break;
                        }
                        st.pos++; // consume `)`
                        uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
                        st.temp_top = max(st.temp_top, max(floor_r, uint(obj.reg) + 1u));
                        FeVal res = fe_emit_option_copied(st, obj.reg, deref_obj.id, member_tok);
                        if (st.error_code != ERR_NONE) break;
                        val_stack[val_top - 1u] = res;
                        st.temp_top = max(floor_r, uint(res.reg) + 1u);
                        expect_operand = false;
                        continue;
                    }

                    // Built-in `&str` / `String` zero-alloc trimming: `trim()`, `trim_start()`, `trim_end()`
                    if ((deref_obj.kind == FE_TY_STR || fe_is_string_struct(st, obj.ty)) &&
                        (member_hash == FE_HASH_TRIM || member_hash == FE_HASH_TRIM_START ||
                         member_hash == FE_HASH_TRIM_END)) {
                        st.pos += 2u; // consume `method (`
                        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
                            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                            break;
                        }
                        st.pos++; // consume `)`
                        uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
                        st.temp_top = max(st.temp_top, max(floor_r, uint(obj.reg) + 1u));
                        uint mode = (member_hash == FE_HASH_TRIM) ? 0u :
                                    ((member_hash == FE_HASH_TRIM_START) ? 1u : 2u);
                        uchar r_fat = fe_emit_str_trim(st, obj.reg, mode);
                        val_stack[val_top - 1u] = fe_val_make(r_fat, fe_ty_str(), 0xFF, 1, 0, 0);
                        st.temp_top = max(floor_r, uint(r_fat) + 1u);
                        expect_operand = false;
                        continue;
                    }

                    // Built-in `to_string()` on `&str`, `String`, `bool`, `f64`, and integers
                    if (member_hash == FE_HASH_TO_STRING &&
                        (deref_obj.kind == FE_TY_STR || fe_is_string_struct(st, obj.ty) ||
                         deref_obj.kind == FE_TY_BOOL || deref_obj.kind == FE_TY_F64 || fe_ty_is_int(deref_obj))) {
                        st.pos += 2u; // consume `to_string (`
                        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
                            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                            break;
                        }
                        st.pos++; // consume `)`
                        uint str_sid = fe_sym_lookup(st.struct_sym_hashes, st.struct_sym_ids, st.params.struct_sym_mask, FE_HASH_STRING);
                        if (str_sid == 0xFFFFFFFFu) {
                            fe_set_err(st, ERR_UNKNOWN_TYPE, member_tok);
                            break;
                        }
                        uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
                        st.temp_top = max(st.temp_top, max(floor_r, uint(obj.reg) + 1u));
                        uchar r_out = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_out), 0u, 0u, 24));
                        fe_emit_fmt_push(st, r_out, obj.reg, obj.ty, member_tok);
                        val_stack[val_top - 1u] = fe_val_make(r_out, fe_ty_make(FE_TY_STRUCT, str_sid, 0u, 0u), 0xFF, 1, 0, 0);
                        st.temp_top = max(floor_r, uint(r_out) + 1u);
                        expect_operand = false;
                        continue;
                    }

                    // Built-in `str::parse::<f64>()` (rewritten to `__eris_parse_f64()`)
                    if ((deref_obj.kind == FE_TY_STR || fe_is_string_struct(st, obj.ty)) &&
                        member_hash == FE_HASH_PARSE_F64) {
                        st.pos += 2u; // consume `__eris_parse_f64 (`
                        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
                            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                            break;
                        }
                        st.pos++; // consume `)`
                        uint pfid = fe_sym_lookup(st.fn_sym_hashes, st.fn_sym_ids, st.params.fn_sym_mask, FE_HASH_ERIS_PARSE_F64_STR);
                        if (pfid == 0xFFFFFFFFu) {
                            fe_set_err(st, ERR_UNKNOWN_FN, member_tok);
                            break;
                        }
                        uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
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
                        val_stack[val_top - 1u] = fe_val_make(r_res, rty, 0xFF, 1, 0, 0);
                        st.temp_top = max(floor_r, uint(r_res) + 1u);
                        expect_operand = false;
                        continue;
                    }

                    // Built-in `&str`/`String` `to_lowercase()` / `to_uppercase()` / `to_ascii_lowercase()` / `to_ascii_uppercase()` -> `String`
                    if ((deref_obj.kind == FE_TY_STR || fe_is_string_struct(st, obj.ty)) &&
                        (member_hash == FE_HASH_TO_LOWERCASE || member_hash == FE_HASH_TO_UPPERCASE ||
                         member_hash == FE_HASH_TO_ASCII_LOWERCASE || member_hash == FE_HASH_TO_ASCII_UPPERCASE)) {
                        st.pos += 2u; // consume `to_lowercase (`
                        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
                            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                            break;
                        }
                        st.pos++; // consume `)`
                        uint hfn = (member_hash == FE_HASH_TO_LOWERCASE || member_hash == FE_HASH_TO_ASCII_LOWERCASE)
                            ? FE_HASH_ERIS_STR_TO_LOWER
                            : FE_HASH_ERIS_STR_TO_UPPER;
                        uint pfid = fe_sym_lookup(st.fn_sym_hashes, st.fn_sym_ids, st.params.fn_sym_mask, hfn);
                        if (pfid == 0xFFFFFFFFu) {
                            fe_set_err(st, ERR_UNKNOWN_FN, member_tok);
                            break;
                        }
                        uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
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
                        val_stack[val_top - 1u] = fe_val_make(r_res, rty, 0xFF, 1, 0, 0);
                        st.temp_top = max(floor_r, uint(r_res) + 1u);
                        expect_operand = false;
                        continue;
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
                            break;
                        }
                        st.pos++; // consume `)`
                        uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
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
                        if (st.error_code != ERR_NONE) break;
                        val_stack[val_top - 1u] = rv;
                        st.temp_top = max(floor_r, uint(rv.reg) + 1u);
                        expect_operand = false;
                        continue;
                    }

                    // Built-in `is_ascii()` on `&str`, `String`, `&[u8]`, `[u8; N]`
                    if ((deref_obj.kind == FE_TY_STR || fe_is_string_struct(st, obj.ty) ||
                         ((deref_obj.kind == FE_TY_SLICE || deref_obj.kind == FE_TY_ARRAY) &&
                          fe_ty_elem(deref_obj).kind == FE_TY_U8)) &&
                        member_hash == FE_HASH_IS_ASCII) {
                        st.pos += 2u; // consume `is_ascii (`
                        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
                            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                            break;
                        }
                        st.pos++; // consume `)`
                        uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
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
                        val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
                        st.temp_top = max(floor_r, uint(dst) + 1u);
                        expect_operand = false;
                        continue;
                    }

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
                            break;
                        }
                        st.pos += 2u; // consume `method (`
                        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
                            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                            break;
                        }
                        st.pos++; // consume `)`
                        uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
                        st.temp_top = max(st.temp_top, max(floor_r, uint(obj.reg) + 1u));
                        if (deref_obj.kind == FE_TY_SLICE) {
                            TypeDesc ety = fe_ty_elem(deref_obj);
                            val_stack[val_top - 1u] = fe_val_make(obj.reg, fe_ty_make_slice(ety, want_mut), 0xFF, obj.is_fresh, 0, 0);
                        } else if (deref_obj.kind == FE_TY_ARRAY) {
                            TypeDesc ety = fe_ty_elem(deref_obj);
                            uchar r_fat = fe_alloc_temp(st);
                            uchar r_len = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_ALLOCA, uint(r_fat), 0u, 0u, 16));
                            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, int(deref_obj.len)));
                            fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(obj.reg), 0u, 0));
                            fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_len), 0u, 8));
                            val_stack[val_top - 1u] = fe_val_make(r_fat, fe_ty_make_slice(ety, want_mut), 0xFF, 1, 0, 0);
                            st.temp_top = max(floor_r, uint(r_fat) + 1u);
                        } else {
                            TypeDesc ety = fe_vec_elem_ty(st, deref_obj);
                            if (ety.kind == FE_TY_U8) {
                                fe_set_err(st, ERR_TYPE_MISMATCH, member_tok);
                                break;
                            }
                            uchar r_fat = fe_alloc_temp(st);
                            uchar r_ptr = fe_alloc_temp(st);
                            uchar r_len = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(obj.reg), 0u, 0));
                            fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(obj.reg), 0u, 8));
                            fe_emit(st, encode_insn(OP_ALLOCA, uint(r_fat), 0u, 0u, 16));
                            fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_ptr), 0u, 0));
                            fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_len), 0u, 8));
                            val_stack[val_top - 1u] = fe_val_make(r_fat, fe_ty_make_slice(ety, want_mut), 0xFF, 1, 0, 0);
                            st.temp_top = max(floor_r, uint(r_fat) + 1u);
                        }
                        expect_operand = false;
                        continue;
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
                                break;
                            }
                        }
                        uint esz = 1u;
                        if (is_vec_split) {
                            TypeDesc vet = fe_vec_elem_ty(st, deref_obj);
                            if (fe_ty_is_aggregate(vet) || vet.kind == FE_TY_U8) {
                                fe_set_err(st, ERR_TYPE_MISMATCH, member_tok);
                                break;
                            }
                            esz = 8u;
                        } else if (deref_obj.kind != FE_TY_STR && !fe_is_string_struct(st, obj.ty)) {
                            TypeDesc ety = fe_ty_elem(deref_obj);
                            if (fe_ty_is_aggregate(ety)) {
                                fe_set_err(st, ERR_TYPE_MISMATCH, member_tok);
                                break;
                            }
                            esz = fe_elem_stride(ety, st.structs, st.enums);
                        }
                        val_top--;
                        uchar call_dst = fe_alloc_temp(st);
                        uchar arg_base = uchar(st.temp_top);
                        if (uint(arg_base) >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, member_tok); break; }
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
                        if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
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
                        op_stack[op_top++] = item;
                        nested_depth++;
                        expect_operand = true;
                        continue;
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
                          member_hash == FE_HASH_SPLIT_ONCE || member_hash == FE_HASH_RSPLIT_ONCE))) {
                        bool is_u8 = (deref_obj.kind == FE_TY_STR || fe_is_string_struct(st, obj.ty) ||
                                      ((deref_obj.kind == FE_TY_SLICE || deref_obj.kind == FE_TY_ARRAY) &&
                                       fe_ty_elem(deref_obj).kind == FE_TY_U8));
                        uint bi = FE_BI_STARTS_WITH;
                        if (member_hash == FE_HASH_ENDS_WITH)         bi = FE_BI_ENDS_WITH;
                        else if (member_hash == FE_HASH_CONTAINS)     bi = FE_BI_CONTAINS;
                        else if (member_hash == FE_HASH_FIND)         bi = FE_BI_STR_FIND;
                        else if (member_hash == FE_HASH_RFIND)        bi = FE_BI_STR_RFIND;
                        else if (member_hash == FE_HASH_STRIP_PREFIX) bi = FE_BI_STR_STRIP_PRE;
                        else if (member_hash == FE_HASH_STRIP_SUFFIX) bi = FE_BI_STR_STRIP_SUF;
                        else if (member_hash == FE_HASH_REPEAT)       bi = FE_BI_STR_REPEAT;
                        else if (member_hash == FE_HASH_REPLACE)      bi = FE_BI_STR_REPLACE;
                        else if (member_hash == FE_HASH_SPLIT_ONCE || member_hash == FE_HASH_RSPLIT_ONCE) bi = FE_BI_STR_SPLIT_ONCE;
                        val_top--;
                        uchar call_dst = fe_alloc_temp(st);
                        uchar arg_base = uchar(st.temp_top);
                        if (uint(arg_base) >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, member_tok); break; }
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
                        if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                        FeOpItem item;
                        item.kind = FE_OPK_BUILTIN;
                        item.prec = 0u;
                        item.a = call_dst;
                        item.b = arg_base;
                        item.c = 1; // arg 0 (receiver) already placed!
                        item.d = uchar(uint(arg_base) + 1u);
                        item.aux = bi;
                        item.aux2 = (bi == FE_BI_STR_SPLIT_ONCE)
                            ? ((member_hash == FE_HASH_RSPLIT_ONCE) ? 1u : 0u)
                            : (is_u8 ? 1u : 0u);
                        item.ty = deref_obj;
                        op_stack[op_top++] = item;
                        nested_depth++;
                        expect_operand = true;
                        continue;
                    }

                    // Built-in `sort()`, `is_sorted()`, & `binary_search(&x) -> Result<usize, usize>`
                    // on `[T; N]`, `&[T; N]`, `&mut [T; N]`, `&[T]`, `&mut [T]`, `Vec<T>`, `&Vec<T>`, `&mut Vec<T>`
                    if ((member_hash == FE_HASH_SORT || member_hash == FE_HASH_IS_SORTED || member_hash == FE_HASH_BINARY_SEARCH) &&
                        (deref_obj.kind == FE_TY_SLICE || deref_obj.kind == FE_TY_ARRAY ||
                         (deref_obj.kind == FE_TY_STRUCT && fe_vec_elem_ty(st, deref_obj).kind != FE_TY_UNKNOWN))) {
                        bool is_vec_seq = (deref_obj.kind == FE_TY_STRUCT);
                        TypeDesc elem_ty = is_vec_seq ? fe_vec_elem_ty(st, deref_obj) : fe_ty_elem(deref_obj);
                        bool is_u8 = (!is_vec_seq && elem_ty.kind == FE_TY_U8);
                        if (member_hash == FE_HASH_IS_SORTED) {
                            if (!fe_ty_is_int(elem_ty) && elem_ty.kind != FE_TY_BOOL && elem_ty.kind != FE_TY_F64) {
                                fe_set_err(st, ERR_TYPE_MISMATCH, member_tok);
                                break;
                            }
                            st.pos += 2u; // consume `is_sorted (`
                            if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
                                fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                                break;
                            }
                            st.pos++; // consume `)`
                            uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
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
                            val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
                            st.temp_top = max(floor_r, uint(dst) + 1u);
                            expect_operand = false;
                            continue;
                        }
                        if (member_hash == FE_HASH_SORT) {
                            bool can_mut = (deref_obj.kind == FE_TY_SLICE)
                                ? fe_ty_is_mut_slice(deref_obj)
                                : ((obj.ty.kind == FE_TY_REF) ? fe_ty_is_mut_ref(obj.ty) : (obj.is_mut != 0));
                            if (!can_mut) {
                                fe_set_err(st, ERR_IMMUTABLE_ASSIGN, member_tok);
                                break;
                            }
                            if (!fe_ty_is_int(elem_ty) && elem_ty.kind != FE_TY_BOOL) {
                                fe_set_err(st, ERR_TYPE_MISMATCH, member_tok);
                                break;
                            }
                            st.pos += 2u; // consume `sort (`
                            if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
                                fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                                break;
                            }
                            st.pos++; // consume `)`
                            uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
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
                            val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_unit(), 0xFF, 0, 0, 0);
                            st.temp_top = max(floor_r, uint(dst) + 1u);
                            expect_operand = false;
                            continue;
                        }
                        if (!fe_ty_is_int(elem_ty) && elem_ty.kind != FE_TY_BOOL && elem_ty.kind != FE_TY_F64) {
                            fe_set_err(st, ERR_TYPE_MISMATCH, member_tok);
                            break;
                        }
                        val_top--;
                        uchar call_dst = fe_alloc_temp(st);
                        uchar arg_base = uchar(st.temp_top);
                        if (uint(arg_base) >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, member_tok); break; }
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
                        if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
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
                        op_stack[op_top++] = item;
                        nested_depth++;
                        expect_operand = true;
                        continue;
                    }

                    // Built-in mutable slice/array in-place methods: `swap(a, b)`, `reverse()`, `fill(val)`
                    if ((deref_obj.kind == FE_TY_SLICE || deref_obj.kind == FE_TY_ARRAY) &&
                        (member_hash == FE_HASH_SWAP || member_hash == FE_HASH_REVERSE ||
                         member_hash == FE_HASH_FILL)) {
                        bool can_mut = (deref_obj.kind == FE_TY_SLICE)
                            ? fe_ty_is_mut_slice(deref_obj)
                            : ((obj.ty.kind == FE_TY_REF) ? fe_ty_is_mut_ref(obj.ty) : (obj.is_mut != 0));
                        if (!can_mut) {
                            fe_set_err(st, ERR_IMMUTABLE_ASSIGN, member_tok);
                            break;
                        }
                        TypeDesc elem_ty = fe_ty_elem(deref_obj);
                        uint esz = fe_elem_stride(elem_ty, st.structs, st.enums);
                        bool is_u8 = (elem_ty.kind == FE_TY_U8);
                        if (member_hash == FE_HASH_REVERSE) {
                            st.pos += 2u; // consume `reverse (`
                            if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
                                fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                                break;
                            }
                            st.pos++; // consume `)`
                            uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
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
                            val_stack[val_top - 1u] = fe_val_make(dst, fe_ty_unit(), 0xFF, 0, 0, 0);
                            st.temp_top = max(floor_r, uint(dst) + 1u);
                            expect_operand = false;
                            continue;
                        }
                        uint bi = (member_hash == FE_HASH_SWAP) ? FE_BI_SEQ_SWAP : FE_BI_SEQ_FILL;
                        val_top--;
                        uchar call_dst = fe_alloc_temp(st);
                        uchar arg_base = uchar(st.temp_top);
                        if (uint(arg_base) >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, member_tok); break; }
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
                        if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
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
                        op_stack[op_top++] = item;
                        nested_depth++;
                        expect_operand = true;
                        continue;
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
                            break;
                        }
                        st.pos++; // consume `)`
                        uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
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
                            val_stack[val_top - 1u] = fe_val_make(dst, deref_obj, 0xFF, 0, 0, 0);
                        } else {
                            uint op_k = (member_hash == FE_HASH_COUNT_ONES) ? 0u :
                                        ((member_hash == FE_HASH_LEADING_ZEROS) ? 1u :
                                        ((member_hash == FE_HASH_TRAILING_ZEROS) ? 2u : 3u));
                            fe_emit_bit_intrinsic(st, dst, src_r, deref_obj, op_k);
                            TypeDesc rty = (op_k == 3u) ? deref_obj : fe_ty_make(FE_TY_U32, 0u, 0u, 0u);
                            val_stack[val_top - 1u] = fe_val_make(dst, rty, 0xFF, 0, 0, 0);
                        }
                        st.temp_top = max(floor_r, uint(dst) + 1u);
                        expect_operand = false;
                        continue;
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
                        val_top--;
                        uchar call_dst = fe_alloc_temp(st);
                        uchar arg_base = uchar(st.temp_top);
                        if (uint(arg_base) >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, member_tok); break; }
                        if (obj.ty.kind == FE_TY_REF) {
                            fe_emit(st, encode_insn((deref_obj.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64, uint(arg_base), uint(obj.reg), 0u, 0));
                        } else if (obj.reg != arg_base) {
                            fe_emit(st, encode_insn(OP_MOV, uint(arg_base), uint(obj.reg), 0u, 0));
                        }
                        st.temp_top = uint(arg_base) + 1u;
                        if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;
                        st.pos += 2u; // consume `method (`
                        if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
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
                        op_stack[op_top++] = item;
                        nested_depth++;
                        expect_operand = true;
                        continue;
                    }

                    // Resolve `impl` / `impl Trait for Type` method via `fnv1a_combine(type_hash, method_hash)`
                    uint type_hash = 0u;
                    if (deref_obj.kind == FE_TY_STRUCT) type_hash = st.structs[deref_obj.id].name_hash;
                    else if (deref_obj.kind == FE_TY_ENUM) type_hash = st.enums[deref_obj.id].name_hash;
                    else if (deref_obj.kind == FE_TY_I64) type_hash = FE_HASH_I64;
                    else if (deref_obj.kind == FE_TY_U64) type_hash = FE_HASH_U64;
                    else if (deref_obj.kind == FE_TY_I32) type_hash = FE_HASH_I32;
                    else if (deref_obj.kind == FE_TY_U32) type_hash = FE_HASH_U32;
                    else if (deref_obj.kind == FE_TY_U8)  type_hash = FE_HASH_U8;
                    else if (deref_obj.kind == FE_TY_F64) type_hash = FE_HASH_F64;
                    else if (deref_obj.kind == FE_TY_BOOL) type_hash = FE_HASH_BOOL;
                    else {
                        fe_set_err(st, ERR_TYPE_MISMATCH, member_tok);
                        break;
                    }

                    uint mangled = fnv1a_combine(type_hash, member_hash);
                    uint callee_id = fe_sym_lookup(st.fn_sym_hashes, st.fn_sym_ids, st.params.fn_sym_mask, mangled);
                    if (callee_id == 0xFFFFFFFFu) {
                        fe_set_err(st, ERR_UNKNOWN_FN, member_tok);
                        break;
                    }
                    FeFnHeader chdr = st.fn_headers[callee_id];
                    if ((chdr.flags & FE_FN_FLAG_HAS_SELF) == 0u || chdr.param_count == 0u) {
                        fe_set_err(st, ERR_SYNTAX, member_tok);
                        break;
                    }
                    // Check `&mut self` receiver mutability!
                    TypeDesc self_param_ty = st.fn_param_tys[callee_id * FE_MAX_FN_PARAMS + 0u];
                    if (fe_ty_is_mut_ref(self_param_ty)) {
                        bool can_mut = (obj.ty.kind == FE_TY_REF) ? fe_ty_is_mut_ref(obj.ty) : (obj.is_mut != 0 || obj.is_lval == 0);
                        if (!can_mut) {
                            fe_set_err(st, ERR_IMMUTABLE_ASSIGN, member_tok);
                            break;
                        }
                    }

                    // Pop receiver and emit call frame with receiver in `arg_base + 0`
                    val_top--;
                    uchar call_dst = fe_alloc_temp(st);
                    if ((chdr.flags & FE_FN_FLAG_HAS_SRET) != 0u) {
                        fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, int(chdr.ret_byte_size)));
                    }
                    uchar arg_base = uchar(st.temp_top);
                    if (uint(arg_base) >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, member_tok); break; }
                    if (self_param_ty.kind == FE_TY_REF && obj.ty.kind != FE_TY_REF && !fe_ty_is_aggregate(deref_obj)) {
                        // Primitive receiver passed to `&self`: spill to 8B stack slot!
                        fe_emit(st, encode_insn(OP_ALLOCA, uint(arg_base), 0u, 0u, 8));
                        fe_emit(st, encode_insn(OP_STORE64, uint(arg_base), uint(obj.reg), 0u, 0));
                    } else if (obj.reg != arg_base) {
                        fe_emit(st, encode_insn(OP_MOV, uint(arg_base), uint(obj.reg), 0u, 0));
                    }
                    st.temp_top = uint(arg_base) + 1u;
                    if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;

                    st.pos += 2u; // consume `method (`
                    if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                        FeVal res = fe_finish_call(st, call_dst, arg_base, 1, callee_id, st.pos);
                        if (st.error_code != ERR_NONE) break;
                        st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(call_dst) + 1u);
                        if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                        val_stack[val_top++] = res;
                        st.pos++; // consume `)`
                        expect_operand = false;
                    } else {
                        if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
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
                        op_stack[op_top++] = item;
                        nested_depth++;
                        expect_operand = true;
                    }
                } else {
                    // Struct field access `.field` (auto-deref `&Struct` / `&mut Struct`!)
                    uchar field_mut = (obj.ty.kind == FE_TY_REF) ? (fe_ty_is_mut_ref(obj.ty) ? 1 : 0) : obj.is_mut;
                    TypeDesc sty = fe_ty_deref(obj.ty);
                    if (sty.kind != FE_TY_STRUCT) {
                        fe_set_err(st, ERR_TYPE_MISMATCH, member_tok);
                        break;
                    }
                    int fi = fe_find_field(st, sty.id, member_hash);
                    if (fi < 0) {
                        fe_set_err(st, ERR_UNKNOWN_FIELD, member_tok);
                        break;
                    }
                    FieldDef fd = st.fields[st.structs[sty.id].field_start + uint(fi)];
                    uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
                    uchar dst = (uint(obj.reg) >= floor_r) ? obj.reg : fe_alloc_temp(st);
                    if (fe_ty_is_aggregate(fd.ty)) {
                        fe_emit(st, encode_insn(OP_ADD_IMM, uint(dst), uint(obj.reg), 0u, int(fd.byte_offset)));
                    } else {
                        fe_emit(st, encode_insn(OP_LOAD64, uint(dst), uint(obj.reg), 0u, int(fd.byte_offset)));
                    }
                    val_stack[val_top - 1u] = fe_val_make(dst, fd.ty, 0xFF, 0, field_mut, 1);
                    st.temp_top = max(floor_r, uint(dst) + 1u);
                    st.pos++; // consume field name
                    expect_operand = false;
                }
            } else if (k == TOK_LBRACKET) {
                // Postfix indexing / sub-slicing: `arr[idx]`, `s[idx]`, `str[idx]`, `&arr[a..b]`, `&s[a..b]`
                if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                FeVal base = val_stack[--val_top];
                TypeDesc aty = fe_ty_deref(base.ty);
                uchar base_mut = 0;
                if (aty.kind == FE_TY_ARRAY) {
                    base_mut = (base.ty.kind == FE_TY_REF) ? (fe_ty_is_mut_ref(base.ty) ? 1 : 0) : base.is_mut;
                } else if (aty.kind == FE_TY_SLICE) {
                    base_mut = fe_ty_is_mut_slice(aty) ? 1 : 0;
                } else if (aty.kind == FE_TY_STR || fe_is_string_struct(st, aty)) {
                    base_mut = 0;
                } else if (aty.kind == FE_TY_STRUCT && fe_vec_elem_ty(st, aty).kind != FE_TY_UNKNOWN) {
                    base_mut = (base.ty.kind == FE_TY_REF) ? (fe_ty_is_mut_ref(base.ty) ? 1 : 0) : base.is_mut;
                } else {
                    fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                    break;
                }
                if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                FeOpItem item;
                item.kind = FE_OPK_INDEX;
                item.prec = 0u;
                item.a = base.reg;
                item.b = base.is_lval;
                item.c = base_mut;
                item.d = uchar(max(st.temp_top, (uint(base.reg) >= st.local_count) ? (uint(base.reg) + 1u) : st.local_count));
                item.aux = st.pos;
                item.aux2 = 0u;
                item.ty = aty;
                op_stack[op_top++] = item;
                nested_depth++;
                st.pos++; // consume `[`
                expect_operand = true;
            } else if (k == TOK_QUESTION) {
                // Postfix `?` try operator on `Option` / `Result` enum
                if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                FeVal ev = val_stack[val_top - 1u];
                uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
                FeVal unwrapped = fe_emit_try_op(st, ev, floor_r, st.pos);
                if (st.error_code != ERR_NONE) break;
                val_stack[val_top - 1u] = unwrapped;
                st.pos++; // consume `?`
                expect_operand = false;
            } else if (k == TOK_KW_AS) {
                // Cast `expr as Type` (prec 12: flush unary ops >= 12 first)
                for (uint g = 0u; g < FE_MAX_OP_STACK && op_top > 0u; g++) {
                    if (op_stack[op_top - 1u].prec < 12u) break;
                    FeOpItem item = op_stack[--op_top];
                    fe_apply_op(st, item, op_stack, op_top, val_stack, val_top);
                }
                if (st.error_code != ERR_NONE || val_top < 1u) break;
                st.pos++; // consume `as`
                uint cerr = ERR_NONE;
                TypeDesc target_ty = fe_parse_type(
                    st.tokens, st.pos, st.end_tok,
                    st.struct_sym_hashes, st.struct_sym_ids, st.params.struct_sym_mask,
                    st.enum_sym_hashes, st.enum_sym_ids, st.params.enum_sym_mask,
                    st.consts, st.const_sym_hashes, st.const_sym_ids, st.params.const_sym_mask,
                    st.self_ty, cerr
                );
                if (cerr != ERR_NONE) { fe_set_err(st, cerr, st.pos); break; }
                FeVal v = val_stack[val_top - 1u];
                uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
                uchar dst = (uint(v.reg) >= floor_r) ? v.reg : fe_alloc_temp(st);
                uchar src_r = v.reg;
                if (v.ty.kind == FE_TY_ENUM) {
                    // C-like enum -> integer cast extracts the discriminant tag at offset 0.
                    fe_emit(st, encode_insn(OP_LOAD64, uint(dst), uint(v.reg), 0u, 0));
                    src_r = dst;
                }
                if (v.ty.kind == FE_TY_F64) {
                    if (target_ty.kind == FE_TY_F64) {
                        if (dst != src_r) {
                            fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(src_r), 0u, 0));
                        }
                    } else if (fe_ty_is_unsigned(target_ty)) {
                        fe_emit(st, encode_insn(OP_F64_TO_U64, uint(dst), uint(src_r), 0u, 0));
                        if (target_ty.kind == FE_TY_U8) {
                            uchar r_mask = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_mask), 0u, 0u, 0xFF));
                            fe_emit(st, encode_insn(OP_BIT_AND, uint(dst), uint(dst), uint(r_mask), 0));
                        } else if (target_ty.kind == FE_TY_U32) {
                            uchar r_mask = fe_alloc_temp(st);
                            fe_emit_const_i64(st, r_mask, 0xFFFFFFFFu, 0u);
                            fe_emit(st, encode_insn(OP_BIT_AND, uint(dst), uint(dst), uint(r_mask), 0));
                        }
                    } else {
                        fe_emit(st, encode_insn(OP_F64_TO_I64, uint(dst), uint(src_r), 0u, 0));
                        if (target_ty.kind == FE_TY_I32) {
                            uchar r_sh = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sh), 0u, 0u, 32));
                            fe_emit(st, encode_insn(OP_SHL, uint(dst), uint(dst), uint(r_sh), 0));
                            fe_emit(st, encode_insn(OP_SHR, uint(dst), uint(dst), uint(r_sh), 0));
                        }
                    }
                } else if (target_ty.kind == FE_TY_F64) {
                    uint cvt = (fe_ty_is_unsigned(v.ty) && !fe_ty_is_untyped_int(v.ty)) ? OP_U64_TO_F64 : OP_I64_TO_F64;
                    fe_emit(st, encode_insn(cvt, uint(dst), uint(src_r), 0u, 0));
                } else if (target_ty.kind == FE_TY_BOOL) {
                    fe_emit(st, encode_insn(OP_BOOL_NORM, uint(dst), uint(src_r), 0u, 0));
                } else if (target_ty.kind == FE_TY_U8) {
                    uchar r_mask = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_mask), 0u, 0u, 0xFF));
                    fe_emit(st, encode_insn(OP_BIT_AND, uint(dst), uint(src_r), uint(r_mask), 0));
                } else if (target_ty.kind == FE_TY_U32) {
                    uchar r_mask = fe_alloc_temp(st);
                    fe_emit_const_i64(st, r_mask, 0xFFFFFFFFu, 0u);
                    fe_emit(st, encode_insn(OP_BIT_AND, uint(dst), uint(src_r), uint(r_mask), 0));
                } else if (target_ty.kind == FE_TY_I32) {
                    uchar r_sh = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sh), 0u, 0u, 32));
                    fe_emit(st, encode_insn(OP_SHL, uint(dst), uint(src_r), uint(r_sh), 0));
                    fe_emit(st, encode_insn(OP_SHR, uint(dst), uint(dst), uint(r_sh), 0));
                } else {
                    if (dst != src_r) {
                        fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(src_r), 0u, 0));
                    }
                }
                val_stack[val_top - 1u] = fe_val_make(dst, target_ty, 0xFF, 0, 0, 0);
                st.temp_top = max(floor_r, uint(dst) + 1u);
                expect_operand = false;
            } else if (k == TOK_DOT_DOT || k == TOK_DOT_DOT_EQ) {
                // Infix range inside sub-slice `&arr[a..b]` / `&arr[a..=b]` / `&arr[a..]`
                if (nested_depth == 0u) break;
                for (uint g = 0u; g < FE_MAX_OP_STACK && op_top > 0u; g++) {
                    if (op_stack[op_top - 1u].prec == 0u) break;
                    FeOpItem item = op_stack[--op_top];
                    fe_apply_op(st, item, op_stack, op_top, val_stack, val_top);
                }
                if (st.error_code != ERR_NONE || op_top == 0u || op_stack[op_top - 1u].kind != FE_OPK_INDEX) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                uint top_idx = op_top - 1u;
                op_stack[top_idx].kind = FE_OPK_SLICE_RANGE;
                op_stack[top_idx].aux2 = (k == TOK_DOT_DOT_EQ) ? 1u : 0u;
                st.pos++; // consume `..` or `..=`
                if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RBRACKET) {
                    uchar r_end = fe_alloc_temp(st);
                    TypeDesc bty = op_stack[top_idx].ty;
                    if (bty.kind == FE_TY_ARRAY) {
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_end), 0u, 0u, int(bty.len)));
                    } else {
                        fe_emit(st, encode_insn(OP_LOAD64, uint(r_end), uint(op_stack[top_idx].a), 0u, 8));
                    }
                    op_stack[top_idx].aux2 = 0u;
                    if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    val_stack[val_top++] = fe_val_make(r_end, fe_ty_int_lit(), 0xFF, 0, 0, 0);
                    expect_operand = false;
                } else {
                    expect_operand = true;
                }
            } else if (k == TOK_SEMI) {
                // Valid inside `[val; N]` array repeat literal, `FE_OPK_LET_INIT`, or `FE_OPK_BLOCK`!
                if (nested_depth == 0u) break;
                for (uint g = 0u; g < FE_MAX_OP_STACK && op_top > 0u; g++) {
                    if (op_stack[op_top - 1u].prec == 0u) break;
                    FeOpItem item = op_stack[--op_top];
                    fe_apply_op(st, item, op_stack, op_top, val_stack, val_top);
                }
                if (st.error_code != ERR_NONE || op_top == 0u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                uint semi_k = op_stack[op_top - 1u].kind;
                if (semi_k == FE_OPK_LET_INIT) {
                    FeOpItem lop = op_stack[--op_top];
                    nested_depth--;
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal rhs = val_stack[--val_top];
                    TypeDesc final_ty = rhs.ty;
                    if (lop.ty.kind != FE_TY_UNKNOWN) {
                        if (!fe_check_assignable(lop.ty, rhs.ty, final_ty)) {
                            fe_set_err(st, fe_is_mut_mismatch(lop.ty, rhs.ty) ? ERR_IMMUTABLE_ASSIGN : ERR_TYPE_MISMATCH, lop.aux2);
                            break;
                        }
                        rhs = fe_coerce_to_slice(st, lop.ty, rhs, st.temp_top);
                        final_ty = lop.ty;
                    }
                    if (lop.b == 0) {
                        if (st.local_count >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                        uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top);
                        uint li = st.local_count++;
                        uchar lreg = uchar(floor_r);
                        uchar ltv = fe_uf_new(st, final_ty);
                        if (rhs.tv != 0xFF && lop.ty.kind == FE_TY_UNKNOWN) {
                            fe_uf_union(st, ltv, rhs.tv, lop.aux2);
                        }
                        st.local_hash[li] = lop.aux;
                        st.local_mut[li] = lop.a;
                        st.local_in_mem[li] = 0;
                        st.local_tv[li] = ltv;
                        if (fe_ty_is_aggregate(final_ty)) {
                            if (rhs.is_fresh == 0) {
                                uint sz = fe_type_byte_size(final_ty, st.structs, st.enums);
                                uint safe_r = max(floor_r, uint(rhs.reg) + 1u);
                                if (safe_r >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, st.pos); break; }
                                lreg = uchar(safe_r);
                                if (safe_r + 1u > st.temp_top) st.temp_top = safe_r + 1u;
                                if (safe_r + 1u > st.max_regs) st.max_regs = safe_r + 1u;
                                fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, int(sz)));
                                fe_emit_memcpy_qwords(st, lreg, 0u, rhs.reg, 0u, sz);
                            } else if (uint(rhs.reg) >= floor_r) {
                                lreg = rhs.reg;
                            } else {
                                if (floor_r >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, st.pos); break; }
                                lreg = uchar(floor_r);
                                fe_emit(st, encode_insn(OP_MOV, uint(lreg), uint(rhs.reg), 0u, 0));
                            }
                        } else if (fe_is_addr_taken(st, lop.aux)) {
                            uint safe_r = max(floor_r, uint(rhs.reg) + 1u);
                            if (safe_r >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, st.pos); break; }
                            lreg = uchar(safe_r);
                            fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
                            fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(rhs.reg), 0u, 0));
                            st.local_in_mem[li] = 1;
                        } else if (uint(rhs.reg) >= floor_r) {
                            lreg = rhs.reg;
                        } else {
                            if (floor_r >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, st.pos); break; }
                            lreg = uchar(floor_r);
                            fe_emit(st, encode_insn(OP_MOV, uint(lreg), uint(rhs.reg), 0u, 0));
                        }
                        st.local_reg[li] = lreg;
                        if (uint(lreg) + 1u > st.pinned_temp_floor) st.pinned_temp_floor = uint(lreg) + 1u;
                        if (uint(lreg) + 1u > st.max_regs) st.max_regs = uint(lreg) + 1u;
                    }
                    st.temp_top = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top);
                    st.pos++; // consume `;`
                    expect_operand = true;
                    continue;
                }
                if (semi_k == FE_OPK_BLOCK) {
                    if (val_top > 0u) val_top--;
                    st.temp_top = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top);
                    st.pos++; // consume `;`
                    expect_operand = true;
                    continue;
                }
                if (semi_k != FE_OPK_ARRAY_LIT || op_stack[op_top - 1u].b == 0) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                FeOpItem arr = op_stack[--op_top];
                nested_depth--;
                if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                FeVal init_v = val_stack[--val_top];
                TypeDesc elem_ty = init_v.ty;
                if (arr.ty.kind != FE_TY_UNKNOWN) {
                    TypeDesc merged = arr.ty;
                    if (!fe_check_assignable(arr.ty, init_v.ty, merged)) {
                        fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                        break;
                    }
                    elem_ty = arr.ty;
                } else if (fe_ty_is_untyped_int(elem_ty) && elem_ty.kind != FE_TY_U8) {
                    elem_ty = fe_ty_i64();
                } else if (elem_ty.kind == FE_TY_U8) {
                    elem_ty = fe_ty_u8();
                }
                uint arr_len = arr.aux;
                uint esz = fe_elem_stride(elem_ty, st.structs, st.enums);
                uint total_bytes = fe_type_byte_size(fe_ty_make_array(elem_ty, arr_len), st.structs, st.enums);
                fe_patch_imm(st, arr.aux2, int(total_bytes));

                if (elem_ty.kind == FE_TY_U8) {
                    // Broadcast byte `b` to 8 bytes `b * 0x0101_0101_0101_0101` and fill 8 bytes/iter!
                    uint qwords = (arr_len + 7u) >> 3;
                    uchar r_w = fe_alloc_temp(st);
                    uchar r_mul = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_AND_MASK, uint(r_w), uint(init_v.reg), 0u, 8));
                    fe_emit_const_i64(st, r_mul, 0x01010101u, 0x01010101u);
                    fe_emit(st, encode_insn(OP_MUL, uint(r_w), uint(r_w), uint(r_mul), 0));
                    if (qwords <= 8u) {
                        for (uint qi = 0u; qi < qwords; qi++) {
                            fe_emit(st, encode_insn(OP_STORE64, uint(arr.a), uint(r_w), 0u, int(qi * 8u)));
                        }
                    } else {
                        uchar r_i = fe_alloc_temp(st);
                        uchar r_n = fe_alloc_temp(st);
                        uchar r_c = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_n), 0u, 0u, int(qwords)));
                        uint lpc = st.pc;
                        fe_emit(st, encode_insn(OP_LT, uint(r_c), uint(r_i), uint(r_n), 0));
                        uint exit_pc = st.pc;
                        fe_emit(st, encode_insn(OP_JZ, uint(r_c), 0u, 0u, 0));
                        fe_emit(st, encode_insn(OP_STORE_IDX64, uint(arr.a), uint(r_i), uint(r_w), 0));
                        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
                        fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lpc) - int(st.pc)));
                        fe_patch_jmp(st, exit_pc, st.pc);
                    }
                } else if (!fe_ty_is_aggregate(elem_ty) && arr_len <= 8u) {
                    for (uint i = 0u; i < arr_len; i++) {
                        fe_emit(st, encode_insn(OP_STORE64, uint(arr.a), uint(init_v.reg), 0u, int(i * 8u)));
                    }
                } else if (!fe_ty_is_aggregate(elem_ty)) {
                    // Runtime init loop for large `[val; N]` (6 instructions!)
                    uchar r_i = fe_alloc_temp(st);
                    uchar r_n = fe_alloc_temp(st);
                    uchar r_c = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_n), 0u, 0u, int(arr_len)));
                    uint lpc = st.pc;
                    fe_emit(st, encode_insn(OP_LT, uint(r_c), uint(r_i), uint(r_n), 0));
                    uint exit_pc = st.pc;
                    fe_emit(st, encode_insn(OP_JZ, uint(r_c), 0u, 0u, 0));
                    fe_emit(st, encode_insn(OP_STORE_IDX64, uint(arr.a), uint(r_i), uint(init_v.reg), 0));
                    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
                    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lpc) - int(st.pc)));
                    fe_patch_jmp(st, exit_pc, st.pc);
                } else {
                    for (uint i = 0u; i < arr_len; i++) {
                        fe_emit_memcpy_qwords(st, arr.a, i * esz, init_v.reg, 0u, esz);
                    }
                }

                // Skip `; len ]`
                st.pos++; // consume `;`
                if (st.pos < st.end_tok && (st.tokens[st.pos].kind == TOK_INT || st.tokens[st.pos].kind == TOK_IDENT)) {
                    st.pos++;
                }
                if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RBRACKET) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                st.pos++; // consume `]`
                uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top);
                st.temp_top = max(floor_r, uint(arr.a) + 1u);
                if (val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                val_stack[val_top++] = fe_val_make(arr.a, fe_ty_make_array(elem_ty, arr_len), 0xFF, 1, 0, 0);
                expect_operand = false;
            } else if (k == TOK_COMMA) {
                if (nested_depth == 0u) break;
                for (uint g = 0u; g < FE_MAX_OP_STACK && op_top > 0u; g++) {
                    if (op_stack[op_top - 1u].prec == 0u) break;
                    FeOpItem item = op_stack[--op_top];
                    fe_apply_op(st, item, op_stack, op_top, val_stack, val_top);
                }
                if (st.error_code != ERR_NONE || op_top == 0u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                uint top_idx = op_top - 1u;
                uint tk = op_stack[top_idx].kind;

                if (tk == FE_OPK_CALL) {
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal arg = val_stack[--val_top];
                    fe_place_call_arg(st, op_stack[top_idx].aux, op_stack[top_idx].b, op_stack[top_idx].c, arg, st.pos);
                    if (st.error_code != ERR_NONE) break;
                    op_stack[top_idx].c++;
                    op_stack[top_idx].d = op_stack[top_idx].b + op_stack[top_idx].c;
                    st.temp_top = uint(op_stack[top_idx].d);
                    st.pos++; // consume `,`
                    if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                        FeOpItem call = op_stack[--op_top];
                        nested_depth--;
                        FeVal res = fe_finish_call(st, call.a, call.b, call.c, call.aux, st.pos);
                        if (st.error_code != ERR_NONE) break;
                        st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(call.a) + 1u);
                        val_stack[val_top++] = res;
                        st.pos++;
                        expect_operand = false;
                    } else {
                        expect_operand = true;
                    }
                } else if (tk == FE_OPK_BUILTIN) {
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal arg = val_stack[--val_top];
                    uint bi = op_stack[top_idx].aux;
                    bool bi_is_str_struct = fe_is_string_struct(st, arg.ty);
                    bool bi_is_seq_pred = (bi >= FE_BI_STARTS_WITH && bi <= FE_BI_CONTAINS) ||
                                          (bi >= FE_BI_STR_FIND && bi <= FE_BI_STR_STRIP_SUF) ||
                                          bi == FE_BI_STR_REPLACE || bi == FE_BI_STR_SPLIT_ONCE;
                    TypeDesc bi_arg_d = (arg.ty.kind == FE_TY_REF) ? fe_ty_deref(arg.ty) : arg.ty;
                    bool bi_seq_ok = bi_is_seq_pred && (bi_arg_d.kind == FE_TY_STR || bi_is_str_struct ||
                                                        bi_arg_d.kind == FE_TY_SLICE || bi_arg_d.kind == FE_TY_ARRAY);
                    bool bi_char_pat = bi_is_seq_pred && !(bi == FE_BI_STR_REPLACE && op_stack[top_idx].c == 2) &&
                                       (op_stack[top_idx].ty.kind == FE_TY_STR || fe_is_string_struct(st, op_stack[top_idx].ty)) &&
                                       fe_ty_is_int(arg.ty);
                    bool bi_elem_contains = (bi == FE_BI_CONTAINS) &&
                                            op_stack[top_idx].ty.kind != FE_TY_STR &&
                                            !fe_is_string_struct(st, op_stack[top_idx].ty) &&
                                            arg.ty.kind == FE_TY_REF &&
                                            bi_arg_d.kind != FE_TY_SLICE && bi_arg_d.kind != FE_TY_ARRAY;
                    bool bi_any_agg = (bi == FE_BI_HASH_KEY || bi == FE_BI_SLOT_STORE ||
                                       bi == FE_BI_SLOT_EQ || bi == FE_BI_SLOT_CMP ||
                                       bi == FE_BI_MEM_REPLACE || bi == FE_BI_FMT_PUSH);
                    if (fe_ty_is_aggregate(arg.ty) &&
                        !(bi == FE_BI_WRITE_I64 && (arg.ty.kind == FE_TY_STR || bi_is_str_struct)) &&
                        !bi_seq_ok && bi != FE_BI_SEQ_FILL && !bi_any_agg) {
                        fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break;
                    }
                    if (bi_char_pat) {
                        arg.reg = fe_emit_char_to_str_hdr(st, arg.reg);
                    }
                    if (bi == FE_BI_STR_REPEAT && !fe_ty_is_int(arg.ty)) {
                        fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break;
                    }
                    if (bi == FE_BI_STR_REPLACE && !bi_char_pat && !(bi_arg_d.kind == FE_TY_STR || bi_is_str_struct)) {
                        fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break;
                    }
                    if (bi_elem_contains) {
                        TypeDesc rty = op_stack[top_idx].ty;
                        bool is_vec_c = (rty.kind == FE_TY_STRUCT);
                        TypeDesc want_el = is_vec_c ? fe_vec_elem_ty(st, rty) : fe_ty_elem(rty);
                        TypeDesc merged = want_el;
                        if (!fe_check_assignable(want_el, bi_arg_d, merged)) {
                            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break;
                        }
                        uchar r_eptr = arg.reg;
                        if (is_vec_c && want_el.kind == FE_TY_U8) {
                            uchar r_slot = fe_alloc_temp(st);
                            uchar r_b = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_ALLOCA, uint(r_slot), 0u, 0u, 8));
                            fe_emit(st, encode_insn(OP_LOAD8, uint(r_b), uint(arg.reg), 0u, 0));
                            fe_emit(st, encode_insn(OP_STORE64, uint(r_slot), uint(r_b), 0u, 0));
                            r_eptr = r_slot;
                        }
                        uchar r_hdr = fe_alloc_temp(st);
                        uchar r_one = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_hdr), 0u, 0u, 16));
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_one), 0u, 0u, 1));
                        fe_emit(st, encode_insn(OP_STORE64, uint(r_hdr), uint(r_eptr), 0u, 0));
                        fe_emit(st, encode_insn(OP_STORE64, uint(r_hdr), uint(r_one), 0u, 8));
                        arg.reg = r_hdr;
                    }
                    if (bi == FE_BI_SEQ_FILL) {
                        TypeDesc want_el = fe_ty_elem(op_stack[top_idx].ty);
                        TypeDesc merged = want_el;
                        if (!fe_check_assignable(want_el, arg.ty, merged)) {
                            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break;
                        }
                    }
                    if (bi == FE_BI_BINARY_SEARCH) {
                        TypeDesc want_el = op_stack[top_idx].ty;
                        TypeDesc merged = want_el;
                        if (arg.ty.kind != FE_TY_REF || !fe_check_assignable(want_el, fe_ty_deref(arg.ty), merged)) {
                            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break;
                        }
                    }
                    if ((bi == FE_BI_MIN || bi == FE_BI_MAX) && op_stack[top_idx].c == 1) {
                        if (fe_ty_is_untyped_int(op_stack[top_idx].ty) && !fe_ty_is_untyped_int(arg.ty) && fe_ty_is_int(arg.ty)) {
                            op_stack[top_idx].ty = arg.ty;
                        }
                    }
                    if (bi == FE_BI_MEM_SWAP && op_stack[top_idx].c == 1) {
                        TypeDesc merged = op_stack[top_idx].ty;
                        if (!fe_check_assignable(op_stack[top_idx].ty, arg.ty, merged)) {
                            fe_set_err(st, fe_is_mut_mismatch(op_stack[top_idx].ty, arg.ty) ? ERR_IMMUTABLE_ASSIGN : ERR_TYPE_MISMATCH, st.pos);
                            break;
                        }
                    }
                    if (bi == FE_BI_MEM_REPLACE && op_stack[top_idx].c == 1) {
                        TypeDesc want_t = fe_ty_deref(op_stack[top_idx].ty);
                        TypeDesc merged = want_t;
                        if (!fe_check_assignable(want_t, arg.ty, merged)) {
                            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break;
                        }
                    }
                    if (bi_seq_ok && bi_arg_d.kind == FE_TY_ARRAY) {
                        uchar r_hdr = fe_alloc_temp(st);
                        uchar r_len = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_hdr), 0u, 0u, 16));
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, int(bi_arg_d.len)));
                        fe_emit(st, encode_insn(OP_STORE64, uint(r_hdr), uint(arg.reg), 0u, 0));
                        fe_emit(st, encode_insn(OP_STORE64, uint(r_hdr), uint(r_len), 0u, 8));
                        arg.reg = r_hdr;
                    }
                    if (uint(op_stack[top_idx].c) >= fe_builtin_arity(bi)) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                    if (op_stack[top_idx].c == 0) op_stack[top_idx].ty = arg.ty;
                    if ((bi == FE_BI_SLOT_STORE || bi == FE_BI_SLOT_EQ || bi == FE_BI_SLOT_CMP) && op_stack[top_idx].c == 2) op_stack[top_idx].ty = arg.ty;
                    if (bi == FE_BI_FMT_PUSH && op_stack[top_idx].c == 1) op_stack[top_idx].ty = arg.ty;
                    uint slot_reg = uint(op_stack[top_idx].b) + uint(op_stack[top_idx].c);
                    if (slot_reg >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, st.pos); break; }
                    if (uint(arg.reg) != slot_reg) {
                        fe_emit(st, encode_insn(OP_MOV, slot_reg, uint(arg.reg), 0u, 0));
                    }
                    if (slot_reg + 1u > st.max_regs) st.max_regs = slot_reg + 1u;
                    op_stack[top_idx].c++;
                    op_stack[top_idx].d = op_stack[top_idx].b + op_stack[top_idx].c;
                    st.temp_top = uint(op_stack[top_idx].d);
                    st.pos++; // consume `,`
                    if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                        FeOpItem bop_it = op_stack[--op_top];
                        nested_depth--;
                        FeVal res = fe_finish_builtin(st, bop_it.a, bop_it.b, bop_it.c, bop_it.aux, bop_it.aux2, bop_it.ty, st.pos);
                        if (st.error_code != ERR_NONE) break;
                        st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(bop_it.a) + 1u);
                        val_stack[val_top++] = res;
                        st.pos++;
                        expect_operand = false;
                    } else {
                        expect_operand = true;
                    }
                } else if (tk == FE_OPK_CLOSURE_CALL) {
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal arg = val_stack[--val_top];
                    FeClosureDef cl = st.closures[op_stack[top_idx].aux];
                    uint aidx = uint(op_stack[top_idx].c);
                    if (aidx >= cl.param_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                    TypeDesc expected = cl.param_tys[aidx];
                    TypeDesc merged = arg.ty;
                    if (expected.kind != FE_TY_UNKNOWN) {
                        if (!fe_check_assignable(expected, arg.ty, merged)) {
                            fe_set_err(st, fe_is_mut_mismatch(expected, arg.ty) ? ERR_IMMUTABLE_ASSIGN : ERR_TYPE_MISMATCH, st.pos);
                            break;
                        }
                        merged = expected;
                    }
                    uint slot_reg = uint(op_stack[top_idx].b) + aidx;
                    arg = fe_coerce_to_slice(st, expected, arg, slot_reg + 1u);
                    if (slot_reg >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, st.pos); break; }
                    if (uint(arg.reg) != slot_reg) {
                        fe_emit(st, encode_insn(OP_MOV, slot_reg, uint(arg.reg), 0u, 0));
                    }
                    if (slot_reg + 1u > st.max_regs) st.max_regs = slot_reg + 1u;
                    uchar atv = fe_uf_new(st, merged);
                    op_stack[top_idx].aux2 |= (uint(atv) << (aidx * 8u));
                    op_stack[top_idx].c++;
                    op_stack[top_idx].d = op_stack[top_idx].b + op_stack[top_idx].c;
                    st.temp_top = uint(op_stack[top_idx].d);
                    st.pos++; // consume `,`
                    expect_operand = true;
                } else if (tk == FE_OPK_LPAREN || tk == FE_OPK_TUPLE) {
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal ev = val_stack[--val_top];
                    if (tk == FE_OPK_LPAREN) {
                        // Promote `(e0, ...)` from parenthesized expression to tuple!
                        uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top);
                        st.temp_top = max(floor_r, uint(ev.reg) + 1u);
                        uchar r_tup = fe_alloc_temp(st);
                        uint alloca_pc = st.pc;
                        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_tup), 0u, 0u, 32));
                        uint esz = fe_simple_type_byte_size(ev.ty, st.structs, st.enums);
                        if (fe_ty_is_aggregate(ev.ty)) {
                            fe_emit_memcpy_qwords(st, r_tup, 0u, ev.reg, 0u, esz);
                        } else {
                            fe_emit(st, encode_insn(OP_STORE64, uint(r_tup), uint(ev.reg), 0u, 0));
                        }
                        TypeDesc tty = fe_ty_make(FE_TY_TUPLE, 0u, 1u, 0u);
                        fe_tuple_set_elem(tty, 0u, ev.ty);
                        op_stack[top_idx].kind = FE_OPK_TUPLE;
                        op_stack[top_idx].a = r_tup;
                        op_stack[top_idx].c = 1;
                        op_stack[top_idx].d = uchar(uint(r_tup) + 1u);
                        op_stack[top_idx].aux = esz;
                        op_stack[top_idx].aux2 = alloca_pc;
                        op_stack[top_idx].ty = tty;
                        st.temp_top = uint(r_tup) + 1u;
                    } else {
                        uint idx = uint(op_stack[top_idx].c);
                        if (idx >= FE_MAX_TUPLE_ELEMS) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                        uint byte_off = op_stack[top_idx].aux;
                        uint esz = fe_simple_type_byte_size(ev.ty, st.structs, st.enums);
                        if (fe_ty_is_aggregate(ev.ty)) {
                            fe_emit_memcpy_qwords(st, op_stack[top_idx].a, byte_off, ev.reg, 0u, esz);
                        } else {
                            fe_emit(st, encode_insn(OP_STORE64, uint(op_stack[top_idx].a), uint(ev.reg), 0u, int(byte_off)));
                        }
                        fe_tuple_set_elem(op_stack[top_idx].ty, idx, ev.ty);
                        op_stack[top_idx].c++;
                        op_stack[top_idx].aux = byte_off + esz;
                        op_stack[top_idx].ty.len = uint(op_stack[top_idx].c);
                        st.temp_top = uint(op_stack[top_idx].d);
                    }
                    st.pos++; // consume `,`
                    if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                        FeOpItem top_t = op_stack[--op_top];
                        nested_depth--;
                        uint tot = (top_t.aux >= 8u) ? top_t.aux : 8u;
                        fe_patch_imm(st, top_t.aux2, int(tot));
                        top_t.ty.len = uint(top_t.c);
                        st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(top_t.a) + 1u);
                        val_stack[val_top++] = fe_val_make(top_t.a, top_t.ty, 0xFF, 1, 0, 0);
                        st.pos++; // consume `)`
                        expect_operand = false;
                    } else {
                        expect_operand = true;
                    }
                } else if (tk == FE_OPK_VARIANT) {
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal arg = val_stack[--val_top];
                    VariantDef vdef = st.variants[op_stack[top_idx].aux];
                    uint fi = uint(op_stack[top_idx].b);
                    if (fi >= vdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                    fe_store_typed(st, op_stack[top_idx].a, vdef.field_offsets[fi], vdef.field_tys[fi], arg, st.pos);
                    if (st.error_code != ERR_NONE) break;
                    op_stack[top_idx].b++;
                    st.temp_top = uint(op_stack[top_idx].d);
                    st.pos++; // consume `,`
                    if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                        FeOpItem vop = op_stack[--op_top];
                        nested_depth--;
                        if (uint(vop.b) != vdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                        st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(vop.a) + 1u);
                        val_stack[val_top++] = fe_val_make(vop.a, vop.ty, 0xFF, 1, 0, 0);
                        st.pos++;
                        expect_operand = false;
                    } else {
                        expect_operand = true;
                    }
                } else if (tk == FE_OPK_TUPLE_STRUCT) {
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal arg = val_stack[--val_top];
                    StructDef sdef = st.structs[op_stack[top_idx].aux];
                    uint fi = uint(op_stack[top_idx].b);
                    if (fi >= sdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                    FieldDef fd = st.fields[sdef.field_start + fi];
                    fe_store_typed(st, op_stack[top_idx].a, fd.byte_offset, fd.ty, arg, st.pos);
                    if (st.error_code != ERR_NONE) break;
                    op_stack[top_idx].b++;
                    st.temp_top = uint(op_stack[top_idx].d);
                    st.pos++; // consume `,`
                    if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                        FeOpItem sop = op_stack[--op_top];
                        nested_depth--;
                        if (uint(sop.b) != sdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                        st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(sop.a) + 1u);
                        val_stack[val_top++] = fe_val_make(sop.a, sop.ty, 0xFF, 1, 0, 0);
                        st.pos++;
                        expect_operand = false;
                    } else {
                        expect_operand = true;
                    }
                } else if (tk == FE_OPK_STRUCT_LIT) {
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal fv = val_stack[--val_top];
                    uint sid = op_stack[top_idx].aux;
                    uchar r_struct = op_stack[top_idx].a;
                    if (op_stack[top_idx].b == 0xFE) {
                        fe_set_err(st, ERR_SYNTAX, st.pos); break;
                    }
                    FieldDef fd = st.fields[st.structs[sid].field_start + uint(op_stack[top_idx].b)];
                    fe_store_typed(st, r_struct, fd.byte_offset, fd.ty, fv, st.pos);
                    if (st.error_code != ERR_NONE) break;
                    if (uint(op_stack[top_idx].b) < 32u) {
                        op_stack[top_idx].aux2 |= (1u << uint(op_stack[top_idx].b));
                    }
                    st.temp_top = uint(op_stack[top_idx].d);
                    st.pos++; // consume `,`

                    // Handle trailing comma, subsequent shorthand fields, or `..base` struct update
                    bool closed = false;
                    for (uint sh = 0u; sh < FE_MAX_STRUCT_FIELDS + 1u && st.error_code == ERR_NONE; sh++) {
                        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RBRACE) {
                            FeOpItem sop = op_stack[--op_top];
                            nested_depth--;
                            st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(sop.a) + 1u);
                            val_stack[val_top++] = fe_val_make(sop.a, sop.ty, 0xFF, 1, 0, 0);
                            st.pos++; // consume `}`
                            closed = true;
                            break;
                        }
                        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_DOT_DOT) {
                            st.pos++; // consume `..`
                            op_stack[top_idx].b = 0xFE;
                            expect_operand = true;
                            break;
                        }
                        bool did_short = false;
                        int next_fi = fe_struct_lit_next_field(st, sid, r_struct, did_short);
                        if (st.error_code != ERR_NONE) break;
                        if (next_fi >= 0 && uint(next_fi) < 32u) {
                            op_stack[top_idx].aux2 |= (1u << uint(next_fi));
                        }
                        if (did_short) {
                            st.temp_top = uint(op_stack[top_idx].d);
                            if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_COMMA) st.pos++;
                            continue;
                        }
                        op_stack[top_idx].b = uchar(next_fi);
                        expect_operand = true;
                        break;
                    }
                    if (closed) expect_operand = false;
                } else if (tk == FE_OPK_ARRAY_LIT) {
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal ev = val_stack[--val_top];
                    uint idx = uint(op_stack[top_idx].c);
                    if (idx == 0u && op_stack[top_idx].ty.kind == FE_TY_UNKNOWN) {
                        TypeDesc ety = (ev.ty.kind == FE_TY_U8) ? fe_ty_u8() : (fe_ty_is_untyped_int(ev.ty) ? fe_ty_i64() : ev.ty);
                        op_stack[top_idx].ty = ety;
                        uint tot = fe_type_byte_size(fe_ty_make_array(ety, op_stack[top_idx].aux), st.structs, st.enums);
                        fe_patch_imm(st, op_stack[top_idx].aux2, int(tot));
                    }
                    TypeDesc ety = op_stack[top_idx].ty;
                    if (ety.kind == FE_TY_U8) {
                        TypeDesc merged = ety;
                        if (!fe_check_assignable(ety, ev.ty, merged)) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break; }
                        fe_emit(st, encode_insn(OP_STORE8, uint(op_stack[top_idx].a), uint(ev.reg), 0u, int(idx)));
                    } else {
                        uint esz = fe_type_byte_size(ety, st.structs, st.enums);
                        fe_store_typed(st, op_stack[top_idx].a, idx * esz, ety, ev, st.pos);
                    }
                    if (st.error_code != ERR_NONE) break;
                    op_stack[top_idx].c++;
                    st.temp_top = uint(op_stack[top_idx].d);
                    st.pos++; // consume `,`
                    if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RBRACKET) {
                        FeOpItem aop = op_stack[--op_top];
                        nested_depth--;
                        st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(aop.a) + 1u);
                        val_stack[val_top++] = fe_val_make(aop.a, fe_ty_make_array(aop.ty, aop.aux), 0xFF, 1, 0, 0);
                        st.pos++;
                        expect_operand = false;
                    } else {
                        expect_operand = true;
                    }
                } else {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
            } else if (k == TOK_RPAREN) {
                if (nested_depth == 0u) break;
                for (uint g = 0u; g < FE_MAX_OP_STACK && op_top > 0u; g++) {
                    if (op_stack[op_top - 1u].prec == 0u) break;
                    FeOpItem item = op_stack[--op_top];
                    fe_apply_op(st, item, op_stack, op_top, val_stack, val_top);
                }
                if (st.error_code != ERR_NONE || op_top == 0u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                FeOpItem top = op_stack[--op_top];
                nested_depth--;
                if (top.kind == FE_OPK_CALL) {
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal arg = val_stack[--val_top];
                    fe_place_call_arg(st, top.aux, top.b, top.c, arg, st.pos);
                    if (st.error_code != ERR_NONE) break;
                    top.c++;
                    FeVal res = fe_finish_call(st, top.a, top.b, top.c, top.aux, st.pos);
                    if (st.error_code != ERR_NONE) break;
                    st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(top.a) + 1u);
                    val_stack[val_top++] = res;
                } else if (top.kind == FE_OPK_BUILTIN) {
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal arg = val_stack[--val_top];
                    uint bi = top.aux;
                    bool bi_is_str_struct = fe_is_string_struct(st, arg.ty);
                    bool bi_is_seq_pred = (bi >= FE_BI_STARTS_WITH && bi <= FE_BI_CONTAINS) ||
                                          (bi >= FE_BI_STR_FIND && bi <= FE_BI_STR_STRIP_SUF) ||
                                          bi == FE_BI_STR_REPLACE || bi == FE_BI_STR_SPLIT_ONCE;
                    TypeDesc bi_arg_d = (arg.ty.kind == FE_TY_REF) ? fe_ty_deref(arg.ty) : arg.ty;
                    bool bi_seq_ok = bi_is_seq_pred && (bi_arg_d.kind == FE_TY_STR || bi_is_str_struct ||
                                                        bi_arg_d.kind == FE_TY_SLICE || bi_arg_d.kind == FE_TY_ARRAY);
                    bool bi_char_pat = bi_is_seq_pred && !(bi == FE_BI_STR_REPLACE && top.c == 2) &&
                                       (top.ty.kind == FE_TY_STR || fe_is_string_struct(st, top.ty)) &&
                                       fe_ty_is_int(arg.ty);
                    bool bi_elem_contains = (bi == FE_BI_CONTAINS) &&
                                            top.ty.kind != FE_TY_STR &&
                                            !fe_is_string_struct(st, top.ty) &&
                                            arg.ty.kind == FE_TY_REF &&
                                            bi_arg_d.kind != FE_TY_SLICE && bi_arg_d.kind != FE_TY_ARRAY;
                    bool bi_any_agg = (bi == FE_BI_HASH_KEY || bi == FE_BI_SLOT_STORE ||
                                       bi == FE_BI_SLOT_EQ || bi == FE_BI_SLOT_CMP ||
                                       bi == FE_BI_MEM_REPLACE || bi == FE_BI_FMT_PUSH);
                    if (fe_ty_is_aggregate(arg.ty) &&
                        !(bi == FE_BI_WRITE_I64 && (arg.ty.kind == FE_TY_STR || bi_is_str_struct)) &&
                        !bi_seq_ok && bi != FE_BI_SEQ_FILL && !bi_any_agg) {
                        fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break;
                    }
                    if (bi_char_pat) {
                        arg.reg = fe_emit_char_to_str_hdr(st, arg.reg);
                    }
                    if (bi == FE_BI_STR_REPEAT && !fe_ty_is_int(arg.ty)) {
                        fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break;
                    }
                    if (bi == FE_BI_STR_REPLACE && !bi_char_pat && !(bi_arg_d.kind == FE_TY_STR || bi_is_str_struct)) {
                        fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break;
                    }
                    if (bi_elem_contains) {
                        TypeDesc rty = top.ty;
                        bool is_vec_c = (rty.kind == FE_TY_STRUCT);
                        TypeDesc want_el = is_vec_c ? fe_vec_elem_ty(st, rty) : fe_ty_elem(rty);
                        TypeDesc merged = want_el;
                        if (!fe_check_assignable(want_el, bi_arg_d, merged)) {
                            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break;
                        }
                        uchar r_eptr = arg.reg;
                        if (is_vec_c && want_el.kind == FE_TY_U8) {
                            uchar r_slot = fe_alloc_temp(st);
                            uchar r_b = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_ALLOCA, uint(r_slot), 0u, 0u, 8));
                            fe_emit(st, encode_insn(OP_LOAD8, uint(r_b), uint(arg.reg), 0u, 0));
                            fe_emit(st, encode_insn(OP_STORE64, uint(r_slot), uint(r_b), 0u, 0));
                            r_eptr = r_slot;
                        }
                        uchar r_hdr = fe_alloc_temp(st);
                        uchar r_one = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_hdr), 0u, 0u, 16));
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_one), 0u, 0u, 1));
                        fe_emit(st, encode_insn(OP_STORE64, uint(r_hdr), uint(r_eptr), 0u, 0));
                        fe_emit(st, encode_insn(OP_STORE64, uint(r_hdr), uint(r_one), 0u, 8));
                        arg.reg = r_hdr;
                    }
                    if (bi == FE_BI_SEQ_FILL) {
                        TypeDesc want_el = fe_ty_elem(top.ty);
                        TypeDesc merged = want_el;
                        if (!fe_check_assignable(want_el, arg.ty, merged)) {
                            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break;
                        }
                    }
                    if (bi == FE_BI_BINARY_SEARCH) {
                        TypeDesc want_el = top.ty;
                        TypeDesc merged = want_el;
                        if (arg.ty.kind != FE_TY_REF || !fe_check_assignable(want_el, fe_ty_deref(arg.ty), merged)) {
                            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break;
                        }
                    }
                    if ((bi == FE_BI_MIN || bi == FE_BI_MAX) && top.c == 1) {
                        if (fe_ty_is_untyped_int(top.ty) && !fe_ty_is_untyped_int(arg.ty) && fe_ty_is_int(arg.ty)) {
                            top.ty = arg.ty;
                        }
                    }
                    if (bi == FE_BI_MEM_SWAP && top.c == 1) {
                        TypeDesc merged = top.ty;
                        if (!fe_check_assignable(top.ty, arg.ty, merged)) {
                            fe_set_err(st, fe_is_mut_mismatch(top.ty, arg.ty) ? ERR_IMMUTABLE_ASSIGN : ERR_TYPE_MISMATCH, st.pos);
                            break;
                        }
                    }
                    if (bi == FE_BI_MEM_REPLACE && top.c == 1) {
                        TypeDesc want_t = fe_ty_deref(top.ty);
                        TypeDesc merged = want_t;
                        if (!fe_check_assignable(want_t, arg.ty, merged)) {
                            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break;
                        }
                    }
                    if (bi_seq_ok && bi_arg_d.kind == FE_TY_ARRAY) {
                        uchar r_hdr = fe_alloc_temp(st);
                        uchar r_len = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_hdr), 0u, 0u, 16));
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, int(bi_arg_d.len)));
                        fe_emit(st, encode_insn(OP_STORE64, uint(r_hdr), uint(arg.reg), 0u, 0));
                        fe_emit(st, encode_insn(OP_STORE64, uint(r_hdr), uint(r_len), 0u, 8));
                        arg.reg = r_hdr;
                    }
                    if (uint(top.c) >= fe_builtin_arity(bi)) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                    if (top.c == 0) top.ty = arg.ty;
                    if ((bi == FE_BI_SLOT_STORE || bi == FE_BI_SLOT_EQ || bi == FE_BI_SLOT_CMP) && top.c == 2) top.ty = arg.ty;
                    if (bi == FE_BI_FMT_PUSH && top.c == 1) top.ty = arg.ty;
                    uint slot_reg = uint(top.b) + uint(top.c);
                    if (slot_reg >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, st.pos); break; }
                    if (uint(arg.reg) != slot_reg) {
                        fe_emit(st, encode_insn(OP_MOV, slot_reg, uint(arg.reg), 0u, 0));
                    }
                    if (slot_reg + 1u > st.max_regs) st.max_regs = slot_reg + 1u;
                    top.c++;
                    FeVal res = fe_finish_builtin(st, top.a, top.b, top.c, bi, top.aux2, top.ty, st.pos);
                    if (st.error_code != ERR_NONE) break;
                    st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(top.a) + 1u);
                    val_stack[val_top++] = res;
                } else if (top.kind == FE_OPK_CLOSURE_CALL) {
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal arg = val_stack[--val_top];
                    FeClosureDef cl = st.closures[top.aux];
                    uint aidx = uint(top.c);
                    if (aidx >= cl.param_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                    TypeDesc expected = cl.param_tys[aidx];
                    TypeDesc merged = arg.ty;
                    if (expected.kind != FE_TY_UNKNOWN) {
                        if (!fe_check_assignable(expected, arg.ty, merged)) {
                            fe_set_err(st, fe_is_mut_mismatch(expected, arg.ty) ? ERR_IMMUTABLE_ASSIGN : ERR_TYPE_MISMATCH, st.pos);
                            break;
                        }
                        merged = expected;
                    }
                    uint slot_reg = uint(top.b) + aidx;
                    arg = fe_coerce_to_slice(st, expected, arg, slot_reg + 1u);
                    if (slot_reg >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, st.pos); break; }
                    if (uint(arg.reg) != slot_reg) {
                        fe_emit(st, encode_insn(OP_MOV, slot_reg, uint(arg.reg), 0u, 0));
                    }
                    if (slot_reg + 1u > st.max_regs) st.max_regs = slot_reg + 1u;
                    uchar atv = fe_uf_new(st, merged);
                    top.aux2 |= (uint(atv) << (aidx * 8u));
                    top.c++;
                    if (uint(top.c) != cl.param_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                    if (cl_depth >= FE_MAX_CL_CALL_DEPTH || op_top >= FE_MAX_OP_STACK ||
                        st.local_count + cl.param_count > FE_MAX_LOCALS) {
                        fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
                        break;
                    }
                    FeClRetFrame rf;
                    rf.saved_pos = st.pos + 1u;
                    rf.saved_end_tok = st.end_tok;
                    rf.saved_local_count = st.local_count;
                    rf.saved_nested_depth = nested_depth;
                    rf.saved_stop_at_lbrace = stop_at_lbrace ? 1u : 0u;
                    rf.ret_ty = cl.ret_ty;
                    cl_stack[cl_depth++] = rf;

                    uint body_floor = max(st.temp_top, uint(top.b) + uint(top.c));
                    st.temp_top = body_floor;
                    for (uint pi = 0u; pi < cl.param_count; pi++) {
                        uint li = st.local_count++;
                        uchar ptv = uchar((top.aux2 >> (pi * 8u)) & 0xFFu);
                        TypeDesc pty = fe_uf_resolve(st, ptv);
                        uchar preg = top.b + uchar(pi);
                        st.local_hash[li] = cl.param_hashes[pi];
                        st.local_mut[li] = cl.param_mut[pi];
                        st.local_tv[li] = ptv;
                        if (!fe_ty_is_aggregate(pty) && cl.param_hashes[pi] != 0u && fe_is_addr_taken(st, cl.param_hashes[pi])) {
                            uchar slot = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_ALLOCA, uint(slot), 0u, 0u, 8));
                            fe_emit(st, encode_insn(OP_STORE64, uint(slot), uint(preg), 0u, 0));
                            st.local_reg[li] = slot;
                            st.local_in_mem[li] = 1;
                        } else {
                            st.local_reg[li] = preg;
                            st.local_in_mem[li] = 0;
                        }
                    }
                    if (st.temp_top < st.local_count) st.temp_top = st.local_count;
                    if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;

                    FeOpItem body_op;
                    body_op.kind = FE_OPK_CLOSURE_BODY;
                    body_op.prec = 0u;
                    body_op.a = 0; body_op.b = 0; body_op.c = 0;
                    body_op.d = uchar(st.temp_top);
                    body_op.aux = 0u; body_op.aux2 = 0u;
                    body_op.ty = fe_ty_unknown();
                    op_stack[op_top++] = body_op;

                    st.pos = cl.body_start;
                    st.end_tok = cl.body_end;
                    nested_depth = 0u;
                    stop_at_lbrace = false;
                    expect_operand = true;
                    continue;
                } else if (top.kind == FE_OPK_TUPLE) {
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal ev = val_stack[--val_top];
                    uint idx = uint(top.c);
                    if (idx >= FE_MAX_TUPLE_ELEMS) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    uint byte_off = top.aux;
                    uint esz = fe_simple_type_byte_size(ev.ty, st.structs, st.enums);
                    if (fe_ty_is_aggregate(ev.ty)) {
                        fe_emit_memcpy_qwords(st, top.a, byte_off, ev.reg, 0u, esz);
                    } else {
                        fe_emit(st, encode_insn(OP_STORE64, uint(top.a), uint(ev.reg), 0u, int(byte_off)));
                    }
                    fe_tuple_set_elem(top.ty, idx, ev.ty);
                    top.c++;
                    uint tot = byte_off + esz;
                    if (tot < 8u) tot = 8u;
                    fe_patch_imm(st, top.aux2, int(tot));
                    top.ty.len = uint(top.c);
                    st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(top.a) + 1u);
                    val_stack[val_top++] = fe_val_make(top.a, top.ty, 0xFF, 1, 0, 0);
                } else if (top.kind == FE_OPK_VARIANT) {
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal arg = val_stack[--val_top];
                    VariantDef vdef = st.variants[top.aux];
                    uint fi = uint(top.b);
                    if (fi >= vdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                    fe_store_typed(st, top.a, vdef.field_offsets[fi], vdef.field_tys[fi], arg, st.pos);
                    if (st.error_code != ERR_NONE) break;
                    if (fi + 1u != vdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                    st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(top.a) + 1u);
                    val_stack[val_top++] = fe_val_make(top.a, top.ty, 0xFF, 1, 0, 0);
                } else if (top.kind == FE_OPK_TUPLE_STRUCT) {
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal arg = val_stack[--val_top];
                    StructDef sdef = st.structs[top.aux];
                    uint fi = uint(top.b);
                    if (fi >= sdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                    FieldDef fd = st.fields[sdef.field_start + fi];
                    fe_store_typed(st, top.a, fd.byte_offset, fd.ty, arg, st.pos);
                    if (st.error_code != ERR_NONE) break;
                    if (fi + 1u != sdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                    st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(top.a) + 1u);
                    val_stack[val_top++] = fe_val_make(top.a, top.ty, 0xFF, 1, 0, 0);
                } else if (top.kind != FE_OPK_LPAREN) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                st.pos++; // consume `)`
                expect_operand = false;
            } else if (k == TOK_RBRACKET) {
                if (nested_depth == 0u) break;
                for (uint g = 0u; g < FE_MAX_OP_STACK && op_top > 0u; g++) {
                    if (op_stack[op_top - 1u].prec == 0u) break;
                    FeOpItem item = op_stack[--op_top];
                    fe_apply_op(st, item, op_stack, op_top, val_stack, val_top);
                }
                if (st.error_code != ERR_NONE || op_top == 0u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                FeOpItem top = op_stack[--op_top];
                nested_depth--;

                if (top.kind == FE_OPK_ARRAY_LIT) {
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal ev = val_stack[--val_top];
                    uint idx = uint(top.c);
                    if (idx == 0u && top.ty.kind == FE_TY_UNKNOWN) {
                        TypeDesc ety = (ev.ty.kind == FE_TY_U8) ? fe_ty_u8() : (fe_ty_is_untyped_int(ev.ty) ? fe_ty_i64() : ev.ty);
                        top.ty = ety;
                        uint tot = fe_type_byte_size(fe_ty_make_array(ety, top.aux), st.structs, st.enums);
                        fe_patch_imm(st, top.aux2, int(tot));
                    }
                    TypeDesc ety = top.ty;
                    if (ety.kind == FE_TY_U8) {
                        TypeDesc merged = ety;
                        if (!fe_check_assignable(ety, ev.ty, merged)) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break; }
                        fe_emit(st, encode_insn(OP_STORE8, uint(top.a), uint(ev.reg), 0u, int(idx)));
                    } else {
                        uint esz = fe_type_byte_size(ety, st.structs, st.enums);
                        fe_store_typed(st, top.a, idx * esz, ety, ev, st.pos);
                    }
                    if (st.error_code != ERR_NONE) break;
                    st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(top.a) + 1u);
                    val_stack[val_top++] = fe_val_make(top.a, fe_ty_make_array(ety, top.aux), 0xFF, 1, 0, 0);
                } else if (top.kind == FE_OPK_SLICE_RANGE) {
                    // Sub-slice `&arr[a..b]`, `&s[a..b]`, `&str[a..b]`
                    if (val_top < 2u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal end_v = val_stack[--val_top];
                    FeVal start_v = val_stack[--val_top];
                    if ((!fe_ty_is_int(start_v.ty) && start_v.ty.kind != FE_TY_UNKNOWN) ||
                        (!fe_ty_is_int(end_v.ty) && end_v.ty.kind != FE_TY_UNKNOWN)) {
                        fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                        break;
                    }
                    bool want_mut = false;
                    if (op_top > 0u && op_stack[op_top - 1u].kind == FE_OPK_REF) {
                        FeOpItem rop = op_stack[--op_top];
                        want_mut = (rop.a != 0);
                        if (want_mut && top.c == 0) {
                            fe_set_err(st, ERR_IMMUTABLE_ASSIGN, rop.aux);
                            break;
                        }
                    }
                    uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top);
                    uint safe_top = max(floor_r, max(uint(top.a) + 1u, max(uint(start_v.reg) + 1u, uint(end_v.reg) + 1u)));
                    st.temp_top = safe_top;

                    uchar r_end = end_v.reg;
                    if (top.aux2 != 0u) {
                        r_end = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_end), uint(end_v.reg), 0u, 1));
                    }

                    uchar r_base_ptr = top.a;
                    uchar r_base_len = fe_alloc_temp(st);
                    if (top.ty.kind == FE_TY_ARRAY) {
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_base_len), 0u, 0u, int(top.ty.len)));
                    } else {
                        r_base_ptr = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_LOAD64, uint(r_base_ptr), uint(top.a), 0u, 0));
                        fe_emit(st, encode_insn(OP_LOAD64, uint(r_base_len), uint(top.a), 0u, 8));
                    }

                    fe_emit_slice_range_check(st, start_v.reg, r_end, r_base_len);

                    TypeDesc res_ty = fe_ty_str();
                    uint esz = 1u;
                    if (top.ty.kind == FE_TY_STR || fe_is_string_struct(st, top.ty)) {
                        res_ty = fe_ty_str();
                        esz = 1u;
                    } else if (top.ty.kind == FE_TY_STRUCT) {
                        TypeDesc elem_ty = fe_vec_elem_ty(st, top.ty);
                        if (elem_ty.kind == FE_TY_UNKNOWN || elem_ty.kind == FE_TY_U8) {
                            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                            break;
                        }
                        esz = 8u;
                        res_ty = fe_ty_make_slice(elem_ty, want_mut);
                    } else {
                        TypeDesc elem_ty = fe_ty_elem(top.ty);
                        esz = fe_elem_stride(elem_ty, st.structs, st.enums);
                        res_ty = fe_ty_make_slice(elem_ty, want_mut);
                    }

                    uchar r_new_len = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_SUB, uint(r_new_len), uint(r_end), uint(start_v.reg), 0));
                    uchar r_new_ptr = fe_alloc_temp(st);
                    if (esz == 1u) {
                        fe_emit(st, encode_insn(OP_ADD, uint(r_new_ptr), uint(r_base_ptr), uint(start_v.reg), 0));
                    } else {
                        uchar r_sz = fe_alloc_temp(st);
                        uchar r_off = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
                        fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(start_v.reg), uint(r_sz), 0));
                        fe_emit(st, encode_insn(OP_ADD, uint(r_new_ptr), uint(r_base_ptr), uint(r_off), 0));
                    }

                    uchar r_fat = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_ALLOCA, uint(r_fat), 0u, 0u, 16));
                    fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_new_ptr), 0u, 0));
                    fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_new_len), 0u, 8));
                    val_stack[val_top++] = fe_val_make(r_fat, res_ty, 0xFF, 1, 0, 0);
                    st.temp_top = max(floor_r, uint(r_fat) + 1u);
                } else if (top.kind == FE_OPK_INDEX) {
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal idx_v = val_stack[--val_top];
                    if (!fe_ty_is_int(idx_v.ty) && idx_v.ty.kind != FE_TY_UNKNOWN) {
                        fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                        break;
                    }

                    uint next_after = (st.pos + 1u < st.end_tok) ? st.tokens[st.pos + 1u].kind : TOK_EOF;
                    bool take_ref = (op_top > 0u && op_stack[op_top - 1u].kind == FE_OPK_REF &&
                                     next_after != TOK_DOT && next_after != TOK_LBRACKET);
                    uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top);

                    if (top.ty.kind == FE_TY_STR || fe_is_string_struct(st, top.ty)) {
                        // Byte indexing `s[i]` on `&str` / `String` (bounds-checked against `[s + 8]`, loads via `OP_LOAD8`)
                        st.temp_top = max(floor_r, max(uint(top.a) + 1u, uint(idx_v.reg) + 1u));
                        uchar r_ptr = fe_alloc_temp(st);
                        uchar r_len = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(top.a), 0u, 0));
                        fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(top.a), 0u, 8));
                        fe_emit_bounds_check_reg(st, idx_v.reg, r_len);
                        uchar dst = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_ADD, uint(dst), uint(r_ptr), uint(idx_v.reg), 0));
                        fe_emit(st, encode_insn(OP_LOAD8, uint(dst), uint(dst), 0u, 0));
                        val_stack[val_top++] = fe_val_make(dst, fe_ty_u8_lit(), 0xFF, 0, 0, 0);
                        st.temp_top = max(floor_r, uint(dst) + 1u);
                    } else if (top.ty.kind == FE_TY_SLICE || top.ty.kind == FE_TY_STRUCT) {
                        // Runtime bounds-checked slice or Vec<T> indexing `s[i]` / `v[i]`
                        bool is_vec_idx = (top.ty.kind == FE_TY_STRUCT);
                        TypeDesc elem_ty = is_vec_idx ? fe_vec_elem_ty(st, top.ty) : fe_ty_elem(top.ty);
                        uint esz = is_vec_idx ? 8u : fe_elem_stride(elem_ty, st.structs, st.enums);
                        st.temp_top = max(floor_r, max(uint(top.a) + 1u, uint(idx_v.reg) + 1u));
                        uchar r_ptr = fe_alloc_temp(st);
                        uchar r_len = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(top.a), 0u, 0));
                        fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(top.a), 0u, 8));
                        fe_emit_bounds_check_reg(st, idx_v.reg, r_len);

                        if (take_ref) {
                            FeOpItem rop = op_stack[--op_top];
                            bool want_mut = (rop.a != 0);
                            if (want_mut && top.c == 0) {
                                fe_set_err(st, ERR_IMMUTABLE_ASSIGN, rop.aux);
                                break;
                            }
                            uchar r_addr = fe_alloc_temp(st);
                            if (esz == 1u) {
                                fe_emit(st, encode_insn(OP_ADD, uint(r_addr), uint(r_ptr), uint(idx_v.reg), 0));
                            } else {
                                uchar r_sz = fe_alloc_temp(st);
                                uchar r_off = fe_alloc_temp(st);
                                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
                                fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(idx_v.reg), uint(r_sz), 0));
                                fe_emit(st, encode_insn(OP_ADD, uint(r_addr), uint(r_ptr), uint(r_off), 0));
                            }
                            val_stack[val_top++] = fe_val_make(r_addr, fe_ty_make_ref(elem_ty, want_mut), 0xFF, 0, 0, 0);
                            st.temp_top = max(floor_r, uint(r_addr) + 1u);
                        } else if (!is_vec_idx && elem_ty.kind == FE_TY_U8) {
                            uchar dst = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_ADD, uint(dst), uint(r_ptr), uint(idx_v.reg), 0));
                            fe_emit(st, encode_insn(OP_LOAD8, uint(dst), uint(dst), 0u, 0));
                            val_stack[val_top++] = fe_val_make(dst, fe_ty_u8_lit(), 0xFF, 0, top.c, 1);
                            st.temp_top = max(floor_r, uint(dst) + 1u);
                        } else if (!is_vec_idx && fe_ty_is_aggregate(elem_ty)) {
                            uchar r_sz = fe_alloc_temp(st);
                            uchar r_off = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
                            fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(idx_v.reg), uint(r_sz), 0));
                            fe_emit(st, encode_insn(OP_ADD, uint(r_sz), uint(r_ptr), uint(r_off), 0));
                            val_stack[val_top++] = fe_val_make(r_sz, elem_ty, 0xFF, 0, top.c, 1);
                            st.temp_top = max(floor_r, uint(r_sz) + 1u);
                        } else {
                            uchar dst = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(dst), uint(r_ptr), uint(idx_v.reg), 0));
                            val_stack[val_top++] = fe_val_make(dst, elem_ty, 0xFF, 0, top.c, 1);
                            st.temp_top = max(floor_r, uint(dst) + 1u);
                        }
                    } else {
                        // Fixed array indexing `arr[i]`
                        TypeDesc elem_ty = fe_ty_elem(top.ty);
                        uint esz = fe_elem_stride(elem_ty, st.structs, st.enums);
                        st.temp_top = max(floor_r, max(uint(top.a) + 1u, uint(idx_v.reg) + 1u));
                        fe_emit_bounds_check(st, idx_v.reg, top.ty.len);

                        if (take_ref) {
                            FeOpItem rop = op_stack[--op_top];
                            bool want_mut = (rop.a != 0);
                            if (want_mut && top.c == 0) {
                                fe_set_err(st, ERR_IMMUTABLE_ASSIGN, rop.aux);
                                break;
                            }
                            uchar r_sz = fe_alloc_temp(st);
                            if (esz == 1u) {
                                fe_emit(st, encode_insn(OP_ADD, uint(r_sz), uint(top.a), uint(idx_v.reg), 0));
                            } else {
                                uchar r_off = fe_alloc_temp(st);
                                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
                                fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(idx_v.reg), uint(r_sz), 0));
                                fe_emit(st, encode_insn(OP_ADD, uint(r_sz), uint(top.a), uint(r_off), 0));
                            }
                            val_stack[val_top++] = fe_val_make(r_sz, fe_ty_make_ref(elem_ty, want_mut), 0xFF, 0, 0, 0);
                            st.temp_top = max(floor_r, uint(r_sz) + 1u);
                        } else if (elem_ty.kind == FE_TY_U8) {
                            uchar dst = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_ADD, uint(dst), uint(top.a), uint(idx_v.reg), 0));
                            fe_emit(st, encode_insn(OP_LOAD8, uint(dst), uint(dst), 0u, 0));
                            val_stack[val_top++] = fe_val_make(dst, fe_ty_u8_lit(), 0xFF, 0, top.c, 1);
                            st.temp_top = max(floor_r, uint(dst) + 1u);
                        } else if (fe_ty_is_aggregate(elem_ty)) {
                            uchar r_sz = fe_alloc_temp(st);
                            uchar r_off = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
                            fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(idx_v.reg), uint(r_sz), 0));
                            fe_emit(st, encode_insn(OP_ADD, uint(r_sz), uint(top.a), uint(r_off), 0));
                            val_stack[val_top++] = fe_val_make(r_sz, elem_ty, 0xFF, 0, top.c, 1);
                            st.temp_top = max(floor_r, uint(r_sz) + 1u);
                        } else {
                            uchar dst = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(dst), uint(top.a), uint(idx_v.reg), 0));
                            val_stack[val_top++] = fe_val_make(dst, elem_ty, 0xFF, 0, top.c, 1);
                            st.temp_top = max(floor_r, uint(dst) + 1u);
                        }
                    }
                } else {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                st.pos++; // consume `]`
                expect_operand = false;
            } else if (k == TOK_LBRACE) {
                if (nested_depth == 0u) break;
                for (uint g = 0u; g < FE_MAX_OP_STACK && op_top > 0u; g++) {
                    if (op_stack[op_top - 1u].prec == 0u) break;
                    FeOpItem item = op_stack[--op_top];
                    fe_apply_op(st, item, op_stack, op_top, val_stack, val_top);
                }
                if (st.error_code != ERR_NONE || op_top == 0u || op_stack[op_top - 1u].kind != FE_OPK_IF_COND) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                FeVal cond = val_stack[--val_top];
                uint jz_pc = st.pc;
                fe_emit(st, encode_insn(OP_JZ, uint(cond.reg), 0u, 0u, 0));
                op_stack[op_top - 1u].kind = FE_OPK_IF_THEN;
                op_stack[op_top - 1u].aux2 = jz_pc;
                uint blk_floor = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top);
                if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                FeOpItem bitem;
                bitem.kind = FE_OPK_BLOCK;
                bitem.prec = 0u;
                bitem.a = uchar(st.pinned_temp_floor);
                bitem.b = uchar(st.local_count);
                bitem.c = 1; // owned by enclosing FE_OPK_IF_THEN
                bitem.d = uchar(blk_floor);
                bitem.aux = 0u; bitem.aux2 = 0u;
                bitem.ty = fe_ty_unknown();
                if (blk_floor > st.pinned_temp_floor) st.pinned_temp_floor = blk_floor;
                st.temp_top = max(blk_floor, st.pinned_temp_floor);
                op_stack[op_top++] = bitem;
                nested_depth++;
                st.pos++; // consume `{`
                expect_operand = true;
            } else if (k == TOK_RBRACE) {
                if (nested_depth == 0u) break;
                for (uint g = 0u; g < FE_MAX_OP_STACK && op_top > 0u; g++) {
                    if (op_stack[op_top - 1u].prec == 0u) break;
                    FeOpItem item = op_stack[--op_top];
                    fe_apply_op(st, item, op_stack, op_top, val_stack, val_top);
                }
                if (st.error_code != ERR_NONE || op_top == 0u) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                uint top_k = op_stack[op_top - 1u].kind;
                if (top_k == FE_OPK_BLOCK) {
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeOpItem bop = op_stack[--op_top];
                    nested_depth--;
                    st.local_count = uint(bop.b);
                    st.pinned_temp_floor = uint(bop.a);
                    if (bop.c == 0) {
                        st.pos++; // consume `}`
                        st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(val_stack[val_top - 1u].reg) + 1u);
                    }
                    expect_operand = false;
                } else if (top_k == FE_OPK_IF_THEN) {
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal tv = val_stack[--val_top];
                    FeOpItem iop = op_stack[op_top - 1u];
                    if (iop.b == 0) {
                        iop.ty = tv.ty;
                        iop.b = 1;
                    } else {
                        TypeDesc merged = iop.ty;
                        if (!fe_check_assignable(iop.ty, tv.ty, merged)) {
                            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                            break;
                        }
                        iop.ty = merged;
                    }
                    if (tv.reg != iop.a) {
                        fe_emit(st, encode_insn(OP_MOV, uint(iop.a), uint(tv.reg), 0u, 0));
                    }
                    uint end_jmp_pc = st.pc;
                    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, as_type<int>(iop.aux)));
                    fe_patch_jmp(st, iop.aux2, st.pc);
                    iop.aux = end_jmp_pc + 1u;
                    st.pos++; // consume `}`
                    if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_KW_ELSE) {
                        st.pos++; // consume `else`
                        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_KW_IF) {
                            iop.kind = FE_OPK_IF_COND;
                            op_stack[op_top - 1u] = iop;
                            st.pos++; // consume `if`
                            st.temp_top = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top);
                            expect_operand = true;
                        } else if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_LBRACE) {
                            iop.kind = FE_OPK_IF_ELSE;
                            op_stack[op_top - 1u] = iop;
                            uint eblk_floor = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top);
                            if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                            FeOpItem eb;
                            eb.kind = FE_OPK_BLOCK;
                            eb.prec = 0u;
                            eb.a = uchar(st.pinned_temp_floor);
                            eb.b = uchar(st.local_count);
                            eb.c = 1; // owned by enclosing FE_OPK_IF_ELSE
                            eb.d = uchar(eblk_floor);
                            eb.aux = 0u; eb.aux2 = 0u;
                            eb.ty = fe_ty_unknown();
                            if (eblk_floor > st.pinned_temp_floor) st.pinned_temp_floor = eblk_floor;
                            st.temp_top = max(eblk_floor, st.pinned_temp_floor);
                            op_stack[op_top++] = eb;
                            nested_depth++;
                            st.pos++; // consume `{`
                            expect_operand = true;
                        } else {
                            fe_set_err(st, ERR_SYNTAX, st.pos);
                            break;
                        }
                    } else {
                        fe_set_err(st, ERR_SYNTAX, st.pos);
                        break;
                    }
                } else if (top_k == FE_OPK_IF_ELSE) {
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal ev = val_stack[--val_top];
                    FeOpItem iop = op_stack[--op_top];
                    nested_depth--;
                    TypeDesc merged = iop.ty;
                    if (!fe_check_assignable(iop.ty, ev.ty, merged)) {
                        fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                        break;
                    }
                    if (ev.reg != iop.a) {
                        fe_emit(st, encode_insn(OP_MOV, uint(iop.a), uint(ev.reg), 0u, 0));
                    }
                    uint cur = iop.aux;
                    for (uint jl = 0u; jl < 64u && cur != 0u; jl++) {
                        uint jpc = cur - 1u;
                        uint next_cur = uint(st.out_code[st.code_base + jpc] >> 32);
                        fe_patch_jmp(st, jpc, st.pc);
                        cur = next_cur;
                    }
                    st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(iop.a) + 1u);
                    val_stack[val_top++] = fe_val_make(iop.a, merged, 0xFF, fe_ty_is_aggregate(merged) ? 1 : 0, 0, 0);
                    st.pos++; // consume `}`
                    expect_operand = false;
                } else if (top_k == FE_OPK_STRUCT_LIT) {
                    FeOpItem sop = op_stack[--op_top];
                    nested_depth--;
                    if (val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    FeVal fv = val_stack[--val_top];
                    if (sop.b == 0xFE) {
                        // Struct update syntax `..base`: copy every unassigned field from `fv`
                        if (fv.ty.kind != FE_TY_STRUCT || fv.ty.id != sop.aux) {
                            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break;
                        }
                        StructDef sdef = st.structs[sop.aux];
                        st.temp_top = max(st.temp_top, max(uint(sop.a) + 1u, uint(fv.reg) + 1u));
                        for (uint fi = 0u; fi < sdef.field_count; fi++) {
                            if (fi < 32u && (sop.aux2 & (1u << fi)) != 0u) continue;
                            FieldDef fd = st.fields[sdef.field_start + fi];
                            if (fe_ty_is_aggregate(fd.ty)) {
                                uint fsz = fe_type_byte_size(fd.ty, st.structs, st.enums);
                                fe_emit_memcpy_qwords(st, sop.a, fd.byte_offset, fv.reg, fd.byte_offset, fsz);
                            } else {
                                uchar tmp = fe_alloc_temp(st);
                                fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(fv.reg), 0u, int(fd.byte_offset)));
                                fe_emit(st, encode_insn(OP_STORE64, uint(sop.a), uint(tmp), 0u, int(fd.byte_offset)));
                                st.temp_top = uint(tmp);
                            }
                        }
                    } else {
                        FieldDef fd = st.fields[st.structs[sop.aux].field_start + uint(sop.b)];
                        fe_store_typed(st, sop.a, fd.byte_offset, fd.ty, fv, st.pos);
                    }
                    if (st.error_code != ERR_NONE) break;
                    st.temp_top = max(fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top), uint(sop.a) + 1u);
                    val_stack[val_top++] = fe_val_make(sop.a, sop.ty, 0xFF, 1, 0, 0);
                    st.pos++; // consume `}`
                    expect_operand = false;
                } else {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
            } else if (k == TOK_AMP_AMP || k == TOK_PIPE_PIPE) {
                uint prec = (k == TOK_AMP_AMP) ? 4u : 3u;
                for (uint g = 0u; g < FE_MAX_OP_STACK && op_top > 0u; g++) {
                    if (op_stack[op_top - 1u].prec < prec) break;
                    FeOpItem item = op_stack[--op_top];
                    fe_apply_op(st, item, op_stack, op_top, val_stack, val_top);
                }
                if (st.error_code != ERR_NONE || val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                FeVal lhs = val_stack[val_top - 1u];
                uint floor_r = fe_safe_temp_floor(st, op_stack, op_top, val_stack, val_top - 1u);
                uchar r_res = (uint(lhs.reg) >= floor_r) ? lhs.reg : fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_BOOL_NORM, uint(r_res), uint(lhs.reg), 0u, 0));
                val_stack[val_top - 1u] = fe_val_make(r_res, fe_ty_bool(), 0xFF, 0, 0, 0);
                uint jmp_pc = st.pc;
                uint jmp_op = (k == TOK_AMP_AMP) ? OP_JZ : OP_JNZ;
                fe_emit(st, encode_insn(jmp_op, uint(r_res), 0u, 0u, 0));
                if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                FeOpItem item;
                item.kind = (k == TOK_AMP_AMP) ? FE_OPK_AND : FE_OPK_OR;
                item.prec = prec;
                item.a = r_res; item.b = 0; item.c = 0;
                item.d = uchar(max(floor_r, uint(r_res) + 1u));
                item.aux = jmp_pc;
                item.aux2 = 0u;
                item.ty = fe_ty_bool();
                op_stack[op_top++] = item;
                st.temp_top = uint(item.d);
                st.pos++;
                expect_operand = true;
            } else {
                uchar bop = 0;
                uint bprec = 0u;
                if (fe_map_binary_op(k, bop, bprec)) {
                    for (uint g = 0u; g < FE_MAX_OP_STACK && op_top > 0u; g++) {
                        if (op_stack[op_top - 1u].prec < bprec) break;
                        FeOpItem item = op_stack[--op_top];
                        fe_apply_op(st, item, op_stack, op_top, val_stack, val_top);
                    }
                    if (st.error_code != ERR_NONE) break;
                    if (op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    FeOpItem item;
                    item.kind = FE_OPK_BIN;
                    item.prec = bprec;
                    item.a = bop; item.b = 0; item.c = 0;
                    item.d = uchar(st.temp_top);
                    item.aux = 0u; item.aux2 = 0u;
                    item.ty = fe_ty_unknown();
                    op_stack[op_top++] = item;
                    st.pos++;
                    expect_operand = true;
                } else {
                    break;
                }
            }
        }
    }

    if (st.error_code != ERR_NONE) { st.pinned_temp_floor = saved_pin; return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0); }
    if (nested_depth != 0u || expect_operand) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        st.pinned_temp_floor = saved_pin;
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }

    for (uint g = 0u; g < FE_MAX_OP_STACK && op_top > 0u && st.error_code == ERR_NONE; g++) {
        FeOpItem item = op_stack[--op_top];
        fe_apply_op(st, item, op_stack, op_top, val_stack, val_top);
    }

    st.pinned_temp_floor = saved_pin;
    if (st.error_code != ERR_NONE) return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    if (val_top != 1u) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    return val_stack[0];
}

// Look ahead at statement start to find a depth-0 assignment operator (`=`, `+=`, etc.).
// Returns token index of the assignment op, or `0xFFFFFFFFu` if this is not an assignment statement.
inline uint fe_find_stmt_assign(thread const FeState& st, thread uint& out_alu_op) {
    uint p = st.pos;
    uint depth = 0u;
    while (p < st.end_tok) {
        uint k = st.tokens[p].kind;
        if (k == TOK_LPAREN || k == TOK_LBRACKET) {
            depth++;
        } else if (k == TOK_RPAREN || k == TOK_RBRACKET) {
            if (depth == 0u) return 0xFFFFFFFFu;
            depth--;
        } else if (depth == 0u) {
            if (k == TOK_SEMI || k == TOK_LBRACE || k == TOK_RBRACE || k == TOK_FAT_ARROW) {
                return 0xFFFFFFFFu;
            }
            if (fe_is_assign_op(k, out_alu_op)) {
                return p;
            }
        }
        p++;
    }
    return 0xFFFFFFFFu;
}

// Bind a single enum variant payload field (supporting both `x` and `&x` / `&mut x` patterns).
inline void fe_bind_variant_field(
    thread FeState& st,
    uchar           r_scrut,
    uint            field_off,
    TypeDesc        fty,
    uint            bhash,
    uchar           bmut,
    bool            deref_pat,
    uint            temp_reset,
    uint            tok
) {
    if (st.local_count >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, tok); return; }
    if (deref_pat) {
        if (fty.kind != FE_TY_REF) { fe_set_err(st, ERR_TYPE_MISMATCH, tok); return; }
        TypeDesc inner = fe_ty_deref(fty);
        uint li = st.local_count++;
        uchar lreg = uchar(li);
        st.local_hash[li] = bhash;
        st.local_reg[li] = lreg;
        st.local_mut[li] = bmut;
        st.local_in_mem[li] = 0;
        st.local_tv[li] = fe_uf_new(st, inner);
        if (st.local_count > st.max_regs) st.max_regs = st.local_count;
        uint safe_top = max(st.local_count, temp_reset);
        st.temp_top = safe_top;
        uchar r_ptr = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(r_scrut), 0u, int(field_off)));
        if (fe_ty_is_aggregate(inner)) {
            uint sz = fe_type_byte_size(inner, st.structs, st.enums);
            fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, int(sz)));
            fe_emit_memcpy_qwords(st, lreg, 0u, r_ptr, 0u, sz);
        } else if (fe_is_addr_taken(st, bhash)) {
            uchar tmp = fe_alloc_temp(st);
            uint ld_op = (inner.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64;
            fe_emit(st, encode_insn(ld_op, uint(tmp), uint(r_ptr), 0u, 0));
            fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
            fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(tmp), 0u, 0));
            st.local_in_mem[li] = 1;
        } else {
            uint ld_op = (inner.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64;
            fe_emit(st, encode_insn(ld_op, uint(lreg), uint(r_ptr), 0u, 0));
        }
        st.temp_top = safe_top;
        return;
    }
    uint li = st.local_count++;
    uchar lreg = uchar(li);
    st.local_hash[li] = bhash;
    st.local_reg[li] = lreg;
    st.local_mut[li] = bmut;
    st.local_in_mem[li] = 0;
    st.local_tv[li] = fe_uf_new(st, fty);
    if (st.local_count > st.max_regs) st.max_regs = st.local_count;
    uint safe_top = max(st.local_count, temp_reset);
    st.temp_top = safe_top;
    if (fe_ty_is_aggregate(fty)) {
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(lreg), uint(r_scrut), 0u, int(field_off)));
    } else if (fe_is_addr_taken(st, bhash)) {
        uchar tmp = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(r_scrut), 0u, int(field_off)));
        fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
        fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(tmp), 0u, 0));
        st.local_in_mem[li] = 1;
    } else {
        fe_emit(st, encode_insn(OP_LOAD64, uint(lreg), uint(r_scrut), 0u, int(field_off)));
    }
    st.temp_top = safe_top;
}

// Parse `cond {` OR `let Enum::Variant(a, b) = expr {` for `if`, `else if`, `let = if`, `return if`, and `while`.
// Caller MUST save `saved_locals = uchar(st.local_count)` BEFORE calling this helper!
// Consumes the opening `{` and returns `false_jmp_pc` (OP_JZ to jump past the body on mismatch/false).
__attribute__((noinline))
static uint fe_parse_cond_or_let(thread FeState& st, uint kw_tok) {
    if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_KW_LET) {
        st.pos++; // consume `let`
        uint pat_start = st.pos;
        uint p = pat_start;
        uint pdepth = 0u;
        uint eq_pos = 0xFFFFFFFFu;
        while (p < st.end_tok) {
            uint pk = st.tokens[p].kind;
            if (pk == TOK_LPAREN || pk == TOK_LBRACKET) pdepth++;
            else if (pk == TOK_RPAREN || pk == TOK_RBRACKET) {
                if (pdepth == 0u) break;
                pdepth--;
            } else if (pdepth == 0u) {
                if (pk == TOK_EQ) { eq_pos = p; break; }
                if (pk == TOK_LBRACE || pk == TOK_SEMI) break;
            }
            p++;
        }
        if (eq_pos == 0xFFFFFFFFu) {
            fe_set_err(st, ERR_SYNTAX, pat_start);
            return 0u;
        }

        // Evaluate scrutinee expression first (stops at `{`)
        st.pos = eq_pos + 1u;
        FeVal scrut = fe_parse_expr(st, true);
        if (st.error_code != ERR_NONE) return 0u;
        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_LBRACE) {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            return 0u;
        }
        uint body_start = st.pos + 1u;

        TypeDesc scrut_ty = scrut.ty;
        uchar scrut_val_reg = scrut.reg;
        if (scrut_ty.kind == FE_TY_REF) {
            TypeDesc inner = fe_ty_deref(scrut_ty);
            if (!fe_ty_is_aggregate(inner)) {
                uchar tmp = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(scrut_val_reg), 0u, 0));
                scrut_val_reg = tmp;
            }
            scrut_ty = inner;
        }
        if (scrut_ty.kind != FE_TY_ENUM) {
            fe_set_err(st, ERR_TYPE_MISMATCH, pat_start);
            return 0u;
        }

        // Resolve pattern variant (`Enum::Variant` or unqualified `Variant` in `scrut_ty`)
        uint pp = pat_start;
        uint vidx = 0xFFFFFFFFu;
        if (pp + 2u < eq_pos && st.tokens[pp].kind == TOK_IDENT &&
            st.tokens[pp + 1u].kind == TOK_COLON_COLON && st.tokens[pp + 2u].kind == TOK_IDENT) {
            uint mangled = fnv1a_combine(st.tokens[pp].data, st.tokens[pp + 2u].data);
            vidx = fe_sym_lookup(st.variant_sym_hashes, st.variant_sym_ids, st.params.variant_sym_mask, mangled);
            pp += 3u;
        } else if (pp < eq_pos && st.tokens[pp].kind == TOK_IDENT) {
            EnumDef edef = st.enums[scrut_ty.id];
            uint vh = st.tokens[pp].data;
            for (uint vi = 0u; vi < edef.variant_count; vi++) {
                if (st.variants[edef.variant_start + vi].name_hash == vh) {
                    vidx = edef.variant_start + vi;
                    break;
                }
            }
            pp++;
        } else {
            fe_set_err(st, ERR_SYNTAX, pat_start);
            return 0u;
        }

        if (vidx == 0xFFFFFFFFu) {
            fe_set_err(st, ERR_UNKNOWN_VARIANT, pat_start);
            return 0u;
        }
        VariantDef vdef = st.variants[vidx];
        if (vdef.enum_id != scrut_ty.id) {
            fe_set_err(st, ERR_TYPE_MISMATCH, pat_start);
            return 0u;
        }

        // Preserve scrutinee pointer above all newly bound pattern locals (including nested tuples)!
        uint safe_scrut_slot = max(st.temp_top, st.local_count + max(vdef.field_count, 8u));
        if (safe_scrut_slot >= FE_MAX_REGS) {
            fe_set_err(st, ERR_REG_OVERFLOW, pat_start);
            return 0u;
        }
        uchar r_scrut = uchar(safe_scrut_slot);
        if (scrut_val_reg != r_scrut) {
            fe_emit(st, encode_insn(OP_MOV, uint(r_scrut), uint(scrut_val_reg), 0u, 0));
        }
        st.temp_top = safe_scrut_slot + 1u;
        if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;

        uchar r_tag = fe_alloc_temp(st);
        uchar r_exp = fe_alloc_temp(st);
        uchar r_cmp = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_tag), uint(r_scrut), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_exp), 0u, 0u, int(vdef.tag)));
        fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_tag), uint(r_exp), 0));
        uint false_jmp = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        st.temp_top = safe_scrut_slot + 1u;

        // Bind destructured payload fields in `then` / `while` body scope
        if (pp < eq_pos && st.tokens[pp].kind == TOK_LPAREN) {
            pp++; // consume `(`
            uint bidx = 0u;
            while (pp < eq_pos && st.tokens[pp].kind != TOK_RPAREN && st.error_code == ERR_NONE) {
                if (bidx >= vdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, pp); return 0u; }
                bool deref_pat = false;
                if (st.tokens[pp].kind == TOK_AMP) {
                    deref_pat = true;
                    pp++;
                    if (pp < eq_pos && st.tokens[pp].kind == TOK_KW_MUT) pp++;
                }
                uchar bmut = 0;
                if (pp < eq_pos && st.tokens[pp].kind == TOK_KW_MUT) { bmut = 1; pp++; }
                if (pp < eq_pos && fe_is_underscore(st.tokens[pp])) {
                    pp++;
                } else if (pp < eq_pos && st.tokens[pp].kind == TOK_IDENT) {
                    fe_bind_variant_field(st, r_scrut, vdef.field_offsets[bidx], vdef.field_tys[bidx],
                                          st.tokens[pp].data, bmut, deref_pat, safe_scrut_slot + 1u, pp);
                    if (st.error_code != ERR_NONE) return 0u;
                    pp++;
                } else if (pp < eq_pos && st.tokens[pp].kind == TOK_LPAREN) {
                    // Nested tuple pattern inside enum variant: e.g. `while let Some((r, c)) = ...`
                    TypeDesc ft = vdef.field_tys[bidx];
                    uint base_off = vdef.field_offsets[bidx];
                    uchar tup_base_reg = r_scrut;
                    uint tup_temp_floor = safe_scrut_slot + 1u;
                    if (ft.kind == FE_TY_REF && fe_ty_deref(ft).kind == FE_TY_TUPLE) {
                        uchar r_tref = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_LOAD64, uint(r_tref), uint(r_scrut), 0u, int(base_off)));
                        tup_base_reg = r_tref;
                        base_off = 0u;
                        ft = fe_ty_deref(ft);
                        tup_temp_floor = uint(r_tref) + 1u;
                    }
                    if (ft.kind != FE_TY_TUPLE) { fe_set_err(st, ERR_TYPE_MISMATCH, pp); return 0u; }
                    pp++; // consume `(`
                    uint tidx = 0u;
                    while (pp < eq_pos && st.tokens[pp].kind != TOK_RPAREN && st.error_code == ERR_NONE) {
                        if (tidx >= ft.len) { fe_set_err(st, ERR_ARITY_MISMATCH, pp); return 0u; }
                        bool t_deref = false;
                        if (st.tokens[pp].kind == TOK_AMP) {
                            t_deref = true;
                            pp++;
                            if (pp < eq_pos && st.tokens[pp].kind == TOK_KW_MUT) pp++;
                        }
                        uchar tmut = 0;
                        if (pp < eq_pos && st.tokens[pp].kind == TOK_KW_MUT) { tmut = 1; pp++; }
                        if (pp < eq_pos && fe_is_underscore(st.tokens[pp])) {
                            pp++;
                        } else if (pp < eq_pos && st.tokens[pp].kind == TOK_IDENT) {
                            TypeDesc ety = fe_tuple_elem_ty(ft, tidx);
                            uint eoff = base_off + fe_tuple_elem_offset(ft, tidx, st.structs, st.enums);
                            fe_bind_variant_field(st, tup_base_reg, eoff, ety, st.tokens[pp].data, tmut, t_deref, tup_temp_floor, pp);
                            if (st.error_code != ERR_NONE) return 0u;
                            pp++;
                        } else {
                            fe_set_err(st, ERR_SYNTAX, pp);
                            return 0u;
                        }
                        tidx++;
                        if (pp < eq_pos && st.tokens[pp].kind == TOK_COMMA) pp++;
                    }
                    if (st.error_code != ERR_NONE) return 0u;
                    if (tidx != ft.len || pp >= eq_pos || st.tokens[pp].kind != TOK_RPAREN) {
                        fe_set_err(st, ERR_SYNTAX, pp);
                        return 0u;
                    }
                    pp++; // consume `)`
                } else {
                    fe_set_err(st, ERR_SYNTAX, pp);
                    return 0u;
                }
                bidx++;
                if (pp < eq_pos && st.tokens[pp].kind == TOK_COMMA) pp++;
            }
            if (st.error_code != ERR_NONE) return 0u;
            if (bidx != vdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, pp); return 0u; }
            if (pp >= eq_pos || st.tokens[pp].kind != TOK_RPAREN) { fe_set_err(st, ERR_SYNTAX, pp); return 0u; }
        } else if (vdef.field_count != 0u) {
            fe_set_err(st, ERR_ARITY_MISMATCH, pat_start);
            return 0u;
        }

        st.temp_top = st.local_count;
        st.pos = body_start;
        return false_jmp;
    }

    // Regular boolean condition `cond {`
    FeVal cond = fe_parse_expr(st, true);
    if (st.error_code != ERR_NONE) return 0u;
    if (fe_ty_is_aggregate(cond.ty)) {
        fe_set_err(st, ERR_TYPE_MISMATCH, kw_tok);
        return 0u;
    }
    uint false_jmp = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(cond.reg), 0u, 0u, 0));
    if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_LBRACE) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return 0u;
    }
    st.pos++; // consume `{`
    return false_jmp;
}

// Check if `st.pos` is a standalone call `cl(args...)` to a block-body closure (`is_block != 0`)
// followed by `;` or `}`; if so, evaluate args, bind params, push `FE_CTRL_CLOSURE_INLINE`, and return true!
__attribute__((noinline))
static bool fe_try_enter_block_closure(
    thread FeState&     st,
    thread FeCtrlFrame* ctrl_stack,
    thread uint&        ctrl_top,
    uchar               target_reg,
    uchar               target_tv,
    uchar               is_tail,
    uchar               expect_semi,
    uchar               slot_reg,
    uchar               flags
) {
    if (st.pos + 1u >= st.end_tok || st.tokens[st.pos].kind != TOK_IDENT ||
        st.tokens[st.pos + 1u].kind != TOK_LPAREN) {
        return false;
    }
    int cl_idx = fe_find_closure(st, st.tokens[st.pos].data);
    if (cl_idx < 0) return false;
    FeClosureDef cl = st.closures[cl_idx];
    if (cl.is_block == 0u) return false;

    // Scan matching `)` to confirm this is a complete call statement/RHS (followed by `;` or `}`)
    uint p = st.pos + 2u;
    uint depth = 1u;
    while (p < st.end_tok && depth > 0u) {
        uint pk = st.tokens[p].kind;
        if (pk == TOK_LPAREN || pk == TOK_LBRACKET || pk == TOK_LBRACE) depth++;
        else if (pk == TOK_RPAREN || pk == TOK_RBRACKET || pk == TOK_RBRACE) depth--;
        p++;
    }
    if (depth != 0u) return false;
    uint after_call = p;
    if (after_call < st.end_tok && st.tokens[after_call].kind != TOK_SEMI && st.tokens[after_call].kind != TOK_RBRACE) {
        return false;
    }

    if (ctrl_top >= FE_MAX_CTRL_STACK || st.local_count + cl.param_count > FE_MAX_LOCALS) {
        fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
        return true;
    }

    // Evaluate arguments starting above `st.local_count + cl.param_count` so no arg register overlaps param slots!
    uchar saved_locals = uchar(st.local_count);
    uint arg_floor = st.local_count + cl.param_count;
    st.temp_top = arg_floor;
    if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;

    FeVal cargs[FE_MAX_CLOSURE_PARAMS];
    uint argc = 0u;
    st.pos += 2u; // consume `cl (`
    if (st.pos < st.end_tok && st.tokens[st.pos].kind != TOK_RPAREN) {
        while (st.pos < st.end_tok && st.error_code == ERR_NONE) {
            if (argc >= cl.param_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); return true; }
            FeVal av = fe_parse_expr(st, false);
            if (st.error_code != ERR_NONE) return true;
            TypeDesc expected = cl.param_tys[argc];
            if (expected.kind != FE_TY_UNKNOWN) {
                TypeDesc merged = expected;
                if (!fe_check_assignable(expected, av.ty, merged)) {
                    fe_set_err(st, fe_is_mut_mismatch(expected, av.ty) ? ERR_IMMUTABLE_ASSIGN : ERR_TYPE_MISMATCH, st.pos);
                    return true;
                }
                av = fe_coerce_to_slice(st, expected, av, max(st.temp_top, arg_floor));
                av.ty = expected;
            }
            if (uint(av.reg) < arg_floor) {
                uchar copy_r = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_MOV, uint(copy_r), uint(av.reg), 0u, 0));
                av.reg = copy_r;
            }
            cargs[argc++] = av;
            arg_floor = max(arg_floor, uint(av.reg) + 1u);
            st.temp_top = arg_floor;
            if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_COMMA) {
                st.pos++;
                if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) break;
            } else {
                break;
            }
        }
    }
    if (st.error_code != ERR_NONE) return true;
    if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return true;
    }
    st.pos++; // consume `)`
    if (argc != cl.param_count) {
        fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
        return true;
    }

    // Bind closure params into fresh local slots `saved_locals..saved_locals + argc`
    for (uint pi = 0u; pi < argc; pi++) {
        uint li = st.local_count++;
        uchar lreg = uchar(li);
        FeVal av = cargs[pi];
        st.local_hash[li] = cl.param_hashes[pi];
        st.local_reg[li] = lreg;
        st.local_mut[li] = cl.param_mut[pi];
        st.local_in_mem[li] = 0;
        st.local_tv[li] = fe_uf_new(st, av.ty);
        if (fe_ty_is_aggregate(av.ty) && cl.param_mut[pi] != 0) {
            uint sz = fe_type_byte_size(av.ty, st.structs, st.enums);
            fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, int(sz)));
            fe_emit_memcpy_qwords(st, lreg, 0u, av.reg, 0u, sz);
        } else if (!fe_ty_is_aggregate(av.ty) && cl.param_hashes[pi] != 0u && fe_is_addr_taken(st, cl.param_hashes[pi])) {
            fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
            fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(av.reg), 0u, 0));
            st.local_in_mem[li] = 1;
        } else {
            fe_emit(st, encode_insn(OP_MOV, uint(lreg), uint(av.reg), 0u, 0));
        }
    }
    if (st.local_count > st.max_regs) st.max_regs = st.local_count;
    st.temp_top = st.local_count;

    FeCtrlFrame cf;
    cf.kind = FE_CTRL_CLOSURE_INLINE;
    cf.saved_locals = saved_locals;
    cf.is_tail = is_tail;
    cf.target_reg = target_reg;
    cf.target_tv = target_tv;
    cf.expect_semi = expect_semi;
    cf.aux_reg = 0;
    cf.aux_reg2 = 0xFF;
    cf.slot_reg = slot_reg;
    cf.flags = flags;
    cf.loop_start_pc = 0u;
    cf.false_jmp_pc = 0xFFFFFFFFu;
    cf.aux_u32 = after_call;
    cf.aux_u32_2 = st.end_tok;
    cf.covered_mask = 0u;
    ctrl_stack[ctrl_top++] = cf;

    st.pos = cl.body_start;
    st.end_tok = cl.body_end;
    return true;
}

// Parse & emit equality/range test (or record local binding) for one scalar/aggregate field
// sub-pattern inside a `match` tuple, named-struct, or tuple-struct pattern.
__attribute__((noinline))
static void fe_match_subpat(
    thread FeState&  st,
    uchar            r_scrut,
    uint             field_off,
    TypeDesc         fty,
    thread bool&     has_test,
    thread uchar&    r_cmp,
    thread bool&     all_irrefutable,
    thread uint*     bind_hashes,
    thread uchar*    bind_mut,
    thread uint*     bind_offs,
    thread TypeDesc* bind_tys,
    thread uint&     bind_count
) {
    if (st.pos >= st.end_tok) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
    Token t = st.tokens[st.pos];
    // Optional `@` subpattern binding: `[mut] ident @ <subpat>`
    if (t.kind == TOK_KW_MUT && st.pos + 2u < st.end_tok &&
        st.tokens[st.pos + 1u].kind == TOK_IDENT && st.tokens[st.pos + 2u].kind == TOK_AT) {
        if (bind_count < 16u) {
            bind_hashes[bind_count] = st.tokens[st.pos + 1u].data;
            bind_mut[bind_count] = 1;
            bind_offs[bind_count] = field_off;
            bind_tys[bind_count] = fty;
            bind_count++;
        }
        st.pos += 3u;
        if (st.pos >= st.end_tok) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
        t = st.tokens[st.pos];
    } else if (t.kind == TOK_IDENT && st.pos + 1u < st.end_tok && st.tokens[st.pos + 1u].kind == TOK_AT) {
        if (bind_count < 16u) {
            bind_hashes[bind_count] = t.data;
            bind_mut[bind_count] = 0;
            bind_offs[bind_count] = field_off;
            bind_tys[bind_count] = fty;
            bind_count++;
        }
        st.pos += 2u;
        if (st.pos >= st.end_tok) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
        t = st.tokens[st.pos];
    }
    if (fe_is_underscore(t)) {
        st.pos++;
        return;
    }

    // Literal / range / negative int / char / bool sub-pattern
    if (fe_is_int_tok(t.kind) || t.kind == TOK_MINUS || t.kind == TOK_CHAR ||
        t.kind == TOK_KW_TRUE || t.kind == TOK_KW_FALSE) {
        all_irrefutable = false;
        uchar r_val = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_val), uint(r_scrut), 0u, int(field_off)));
        uchar r_lo = fe_alloc_temp(st);
        bool is_bool_lit = false;
        if (t.kind == TOK_MINUS) {
            st.pos++;
            if (st.pos >= st.end_tok || !fe_is_int_tok(st.tokens[st.pos].kind)) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
            fe_emit_const_i64(st, r_lo, st.tokens[st.pos].data, st.tok_hi32[st.pos]);
            fe_emit(st, encode_insn(OP_NEG, uint(r_lo), uint(r_lo), 0u, 0));
            st.pos++;
        } else if (fe_is_int_tok(t.kind)) {
            fe_emit_const_i64(st, r_lo, t.data, st.tok_hi32[st.pos]);
            st.pos++;
        } else if (t.kind == TOK_CHAR) {
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_lo), 0u, 0u, int(t.data)));
            st.pos++;
        } else {
            is_bool_lit = true;
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_lo), 0u, 0u, (t.kind == TOK_KW_TRUE) ? 1 : 0));
            st.pos++;
        }
        uchar r_sub = fe_alloc_temp(st);
        if (!is_bool_lit && st.pos < st.end_tok &&
            (st.tokens[st.pos].kind == TOK_DOT_DOT_EQ || st.tokens[st.pos].kind == TOK_DOT_DOT)) {
            bool is_incl = (st.tokens[st.pos].kind == TOK_DOT_DOT_EQ);
            st.pos++;
            if (st.pos >= st.end_tok) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
            Token ht = st.tokens[st.pos];
            uchar r_hi = fe_alloc_temp(st);
            if (ht.kind == TOK_MINUS) {
                st.pos++;
                if (st.pos >= st.end_tok || !fe_is_int_tok(st.tokens[st.pos].kind)) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
                fe_emit_const_i64(st, r_hi, st.tokens[st.pos].data, st.tok_hi32[st.pos]);
                fe_emit(st, encode_insn(OP_NEG, uint(r_hi), uint(r_hi), 0u, 0));
                st.pos++;
            } else if (fe_is_int_tok(ht.kind)) {
                fe_emit_const_i64(st, r_hi, ht.data, st.tok_hi32[st.pos]);
                st.pos++;
            } else if (ht.kind == TOK_CHAR) {
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_hi), 0u, 0u, int(ht.data)));
                st.pos++;
            } else if (ht.kind == TOK_IDENT) {
                uint hcid = fe_sym_lookup(st.const_sym_hashes, st.const_sym_ids, st.params.const_sym_mask, ht.data);
                if (hcid == 0xFFFFFFFFu || st.consts[hcid].ty_kind == FE_TY_TYPE_ALIAS ||
                    st.consts[hcid].ty_kind == FE_TY_ARRAY || st.consts[hcid].ty_kind == FE_TY_STR ||
                    st.consts[hcid].ty_kind == FE_TY_SLICE) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    return;
                }
                fe_emit_const_i64(st, r_hi, st.consts[hcid].val_lo, st.consts[hcid].val_hi);
                st.pos++;
            } else {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                return;
            }
            bool is_u = (fty.kind == FE_TY_U64 || fty.kind == FE_TY_U32 || fty.kind == FE_TY_U8);
            uint op_ge = is_u ? OP_UGE : OP_GE;
            uint op_hi = is_incl ? (is_u ? OP_ULE : OP_LE) : (is_u ? OP_ULT : OP_LT);
            uchar r_c1 = fe_alloc_temp(st);
            uchar r_c2 = fe_alloc_temp(st);
            fe_emit(st, encode_insn(op_ge, uint(r_c1), uint(r_val), uint(r_lo), 0));
            fe_emit(st, encode_insn(op_hi, uint(r_c2), uint(r_val), uint(r_hi), 0));
            fe_emit(st, encode_insn(OP_BIT_AND, uint(r_sub), uint(r_c1), uint(r_c2), 0));
        } else {
            fe_emit(st, encode_insn(OP_EQ, uint(r_sub), uint(r_val), uint(r_lo), 0));
        }
        if (!has_test) {
            r_cmp = r_sub;
            has_test = true;
        } else {
            fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cmp), uint(r_cmp), uint(r_sub), 0));
        }
        return;
    }

    // Unit enum variant `Enum::Variant` sub-pattern inside struct/tuple
    if (fty.kind == FE_TY_ENUM && (t.kind == TOK_IDENT || t.kind == TOK_KW_SELF_TY) &&
        st.pos + 2u < st.end_tok && st.tokens[st.pos + 1u].kind == TOK_COLON_COLON &&
        st.tokens[st.pos + 2u].kind == TOK_IDENT) {
        uint eid = (t.kind == TOK_KW_SELF_TY)
            ? ((st.self_ty.kind == FE_TY_ENUM) ? st.self_ty.id : 0xFFFFFFFFu)
            : fe_sym_lookup(st.enum_sym_hashes, st.enum_sym_ids, st.params.enum_sym_mask, t.data);
        if (eid != fty.id) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return; }
        uint vhash = st.tokens[st.pos + 2u].data;
        uint vkey = fnv1a_combine(st.enums[eid].name_hash, vhash);
        uint vidx = fe_sym_lookup(st.variant_sym_hashes, st.variant_sym_ids, st.params.variant_sym_mask, vkey);
        if (vidx == 0xFFFFFFFFu) { fe_set_err(st, ERR_UNKNOWN_VARIANT, st.pos + 2u); return; }
        VariantDef vd = st.variants[vidx];
        if (vd.field_count != 0u) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos + 2u); return; }
        all_irrefutable = false;
        uchar r_val = fe_alloc_temp(st);
        uchar r_exp = fe_alloc_temp(st);
        uchar r_sub = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_val), uint(r_scrut), 0u, int(field_off)));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_exp), 0u, 0u, int(vd.tag)));
        fe_emit(st, encode_insn(OP_EQ, uint(r_sub), uint(r_val), uint(r_exp), 0));
        if (!has_test) { r_cmp = r_sub; has_test = true; }
        else { fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cmp), uint(r_cmp), uint(r_sub), 0)); }
        st.pos += 3u;
        return;
    }

    // Scalar `const` (or `CONST..=HI`) sub-pattern vs `[mut] ident` variable binding
    uchar bmut = 0;
    if (t.kind == TOK_KW_MUT) {
        bmut = 1;
        st.pos++;
        if (st.pos >= st.end_tok) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
        t = st.tokens[st.pos];
    }
    if (t.kind == TOK_IDENT) {
        if (bmut == 0) {
            uint cid = fe_sym_lookup(st.const_sym_hashes, st.const_sym_ids, st.params.const_sym_mask, t.data);
            if (cid != 0xFFFFFFFFu && st.consts[cid].ty_kind != FE_TY_TYPE_ALIAS &&
                st.consts[cid].ty_kind != FE_TY_ARRAY && st.consts[cid].ty_kind != FE_TY_STR &&
                st.consts[cid].ty_kind != FE_TY_SLICE) {
                all_irrefutable = false;
                ConstDef cd = st.consts[cid];
                uchar r_val = fe_alloc_temp(st);
                uchar r_lo = fe_alloc_temp(st);
                uchar r_sub = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD64, uint(r_val), uint(r_scrut), 0u, int(field_off)));
                fe_emit_const_i64(st, r_lo, cd.val_lo, cd.val_hi);
                fe_emit(st, encode_insn(OP_EQ, uint(r_sub), uint(r_val), uint(r_lo), 0));
                if (!has_test) { r_cmp = r_sub; has_test = true; }
                else { fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cmp), uint(r_cmp), uint(r_sub), 0)); }
                st.pos++;
                return;
            }
        }
        if (bind_count >= 16u) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return; }
        bind_hashes[bind_count] = t.data;
        bind_mut[bind_count] = bmut;
        bind_offs[bind_count] = field_off;
        bind_tys[bind_count] = fty;
        bind_count++;
        st.pos++;
        return;
    }
    fe_set_err(st, ERR_SYNTAX, st.pos);
}

// Emit local variable bindings recorded by a `match` tuple/struct pattern.
__attribute__((noinline))
static void fe_emit_pat_binds(
    thread FeState&       st,
    uchar                 r_scrut,
    thread const uint*    bind_hashes,
    thread const uchar*   bind_mut,
    thread const uint*    bind_offs,
    thread const TypeDesc* bind_tys,
    uint                  bind_count,
    uint                  err_tok
) {
    for (uint bi = 0u; bi < bind_count && st.error_code == ERR_NONE; bi++) {
        if (st.local_count >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, err_tok); return; }
        uint li = st.local_count++;
        uchar lreg = uchar(li);
        TypeDesc fty = bind_tys[bi];
        st.local_hash[li] = bind_hashes[bi];
        st.local_reg[li] = lreg;
        st.local_mut[li] = bind_mut[bi];
        st.local_in_mem[li] = 0;
        st.local_tv[li] = fe_uf_new(st, fty);
        if (st.local_count > st.max_regs) st.max_regs = st.local_count;
        st.temp_top = st.local_count;
        if (fe_ty_is_aggregate(fty)) {
            fe_emit(st, encode_insn(OP_ADD_IMM, uint(lreg), uint(r_scrut), 0u, int(bind_offs[bi])));
        } else if (fe_is_addr_taken(st, bind_hashes[bi])) {
            uchar tmp = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(r_scrut), 0u, int(bind_offs[bi])));
            fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
            fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(tmp), 0u, 0));
            st.local_in_mem[li] = 1;
            st.temp_top = st.local_count;
        } else {
            fe_emit(st, encode_insn(OP_LOAD64, uint(lreg), uint(r_scrut), 0u, int(bind_offs[bi])));
        }
    }
}

// Stage B: Compile ALL functions & methods in parallel (1 GPU thread per function).
kernel void fe_compile_functions(
    device const Token*      tokens             [[buffer(0)]],
    device const uint*       tok_hi32           [[buffer(1)]],
    device const FeFnHeader* fn_headers         [[buffer(2)]],
    device const TypeDesc*   fn_param_tys       [[buffer(3)]],
    device const uint*       scratch_offsets    [[buffer(4)]],
    device const uint*       fn_sym_hashes      [[buffer(5)]],
    device const uint*       fn_sym_ids         [[buffer(6)]],
    device const StructDef*  structs            [[buffer(7)]],
    device const FieldDef*   fields             [[buffer(8)]],
    device const uint*       struct_sym_hashes  [[buffer(9)]],
    device const uint*       struct_sym_ids     [[buffer(10)]],
    device const EnumDef*    enums              [[buffer(11)]],
    device const VariantDef* variants           [[buffer(12)]],
    device const uint*       enum_sym_hashes    [[buffer(13)]],
    device const uint*       enum_sym_ids       [[buffer(14)]],
    device const uint*       variant_sym_hashes [[buffer(15)]],
    device const uint*       variant_sym_ids    [[buffer(16)]],
    device const ConstDef*   consts             [[buffer(17)]],
    device const uint*       const_sym_hashes   [[buffer(18)]],
    device const uint*       const_sym_ids      [[buffer(19)]],
    device const ImplHeader* impls              [[buffer(20)]],
    device ulong*            scratch_code       [[buffer(21)]],
    device FnCompileResult*  results            [[buffer(22)]],
    device const uint*       tok_rodata_off     [[buffer(23)]],
    device const uint*       tok_rodata_len     [[buffer(24)]],
    constant FeParams&       params             [[buffer(25)]],
    uint fid [[thread_position_in_grid]]
) {
    if (fid >= params.num_fns) return;

    FeFnHeader hdr = fn_headers[fid];

    FeState st;
    st.tokens = tokens;
    st.tok_hi32 = tok_hi32;
    st.fn_headers = fn_headers;
    st.fn_param_tys = fn_param_tys;
    st.fn_sym_hashes = fn_sym_hashes;
    st.fn_sym_ids = fn_sym_ids;
    st.structs = structs;
    st.fields = fields;
    st.struct_sym_hashes = struct_sym_hashes;
    st.struct_sym_ids = struct_sym_ids;
    st.enums = enums;
    st.variants = variants;
    st.enum_sym_hashes = enum_sym_hashes;
    st.enum_sym_ids = enum_sym_ids;
    st.variant_sym_hashes = variant_sym_hashes;
    st.variant_sym_ids = variant_sym_ids;
    st.consts = consts;
    st.const_sym_hashes = const_sym_hashes;
    st.const_sym_ids = const_sym_ids;
    st.impls = impls;
    st.tok_rodata_off = tok_rodata_off;
    st.tok_rodata_len = tok_rodata_len;
    st.out_code = scratch_code;
    st.params = params;

    st.self_ty = fe_ty_unknown();
    if (hdr.impl_id != 0xFFFFFFFFu) {
        ImplHeader ih = impls[hdr.impl_id];
        if (ih.target_kind != FE_TY_UNKNOWN) {
            uint tid_id = (ih.target_kind == FE_TY_STRUCT || ih.target_kind == FE_TY_ENUM) ? ih.target_id : 0u;
            st.self_ty = fe_ty_make(ih.target_kind, tid_id, 0u, 0u);
        }
    }
    st.ret_ty = hdr.ret_ty;
    st.hint_ty = fe_ty_unknown();
    st.has_sret = ((hdr.flags & FE_FN_FLAG_HAS_SRET) != 0u) ? 1u : 0u;
    st.ret_byte_size = hdr.ret_byte_size;
    st.sret_reg = uchar(hdr.param_count);

    st.end_tok = hdr.end_tok;
    st.code_base = scratch_offsets[fid];
    st.code_cap = hdr.scratch_cap;
    st.pc = 0u;
    st.pos = hdr.start_tok;
    st.error_code = ERR_NONE;
    st.error_tok = 0u;
    st.local_count = 0u;
    st.temp_top = 0u;
    st.pinned_temp_floor = 0u;
    st.max_regs = 0u;
    st.uf_count = 0u;
    st.addr_taken_count = 0u;
    st.closure_count = 0u;

    uint sig_err = (hdr.flags >> 24) & 0xFFu;
    if (sig_err != ERR_NONE) {
        fe_set_err(st, sig_err, hdr.name_tok);
    }
    if (hdr.body_tok >= hdr.end_tok) {
        fe_set_err(st, ERR_SYNTAX, hdr.start_tok);
    }

    // Mini forward pre-scan of function body to discover address-taken scalar locals (`&x` / `&mut x`),
    // skipping binary bitwise-AND (`expr & y`) where the previous token ends an expression.
    if (st.error_code == ERR_NONE) {
        for (uint q = hdr.body_tok + 1u; q + 1u < hdr.end_tok; q++) {
            if (tokens[q].kind == TOK_AMP) {
                uint pk = tokens[q - 1u].kind;
                bool after_expr = (pk == TOK_IDENT || pk == TOK_INT || pk == TOK_INT_U64 ||
                                   pk == TOK_INT_U32 || pk == TOK_INT_U8 || pk == TOK_INT_I32 ||
                                   pk == TOK_FLOAT || pk == TOK_CHAR || pk == TOK_STRING ||
                                   pk == TOK_KW_TRUE || pk == TOK_KW_FALSE || pk == TOK_KW_SELF_VAL ||
                                   pk == TOK_RPAREN || pk == TOK_RBRACKET);
                if (after_expr) continue;
                uint r = q + 1u;
                if (r < hdr.end_tok && tokens[r].kind == TOK_KW_MUT) r++;
                if (r < hdr.end_tok && (tokens[r].kind == TOK_IDENT || fe_is_self_val(tokens[r]))) {
                    uint h = fe_is_self_val(tokens[r]) ? FE_HASH_SELF : tokens[r].data;
                    if (!fe_is_addr_taken(st, h) && st.addr_taken_count < FE_MAX_ADDR_TAKEN) {
                        st.addr_taken_hashes[st.addr_taken_count++] = h;
                    }
                }
            }
        }
    }

    // Bind function parameters into registers r0..r(param_count-1) (+ hidden sret slot if HAS_SRET).
    if (st.error_code == ERR_NONE) {
        uint p = hdr.name_tok + 1u;
        uint pbase = fid * FE_MAX_FN_PARAMS;
        uint pi = 0u;
        if (p < hdr.body_tok && tokens[p].kind == TOK_LPAREN) {
            p++;
            while (p < hdr.body_tok && tokens[p].kind != TOK_RPAREN) {
                if (st.local_count >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, p); break; }

                // Receiver forms: `&self`, `&mut self`, `self`, `mut self`
                bool bound = false;
                if (tokens[p].kind == TOK_AMP && p + 1u < hdr.body_tok) {
                    uint q = p + 1u;
                    bool rmut = false;
                    if (tokens[q].kind == TOK_APOSTROPHE) {
                        q++;
                        if (q < hdr.body_tok && tokens[q].kind == TOK_IDENT) q++;
                    }
                    if (q < hdr.body_tok && tokens[q].kind == TOK_KW_MUT) { rmut = true; q++; }
                    if (q < hdr.body_tok && fe_is_self_val(tokens[q])) {
                        uint li = st.local_count++;
                        st.local_hash[li] = FE_HASH_SELF;
                        st.local_reg[li] = uchar(li);
                        st.local_mut[li] = rmut ? 1 : 0;
                        st.local_in_mem[li] = 0;
                        st.local_tv[li] = fe_uf_new(st, fn_param_tys[pbase + pi]);
                        pi++;
                        p = q + 1u;
                        bound = true;
                    }
                }
                if (!bound && (fe_is_self_val(tokens[p]) ||
                    (tokens[p].kind == TOK_KW_MUT && p + 1u < hdr.body_tok && fe_is_self_val(tokens[p + 1u])))) {
                    uchar is_mut = 0;
                    if (tokens[p].kind == TOK_KW_MUT) { is_mut = 1; p++; }
                    uint li = st.local_count++;
                    st.local_hash[li] = FE_HASH_SELF;
                    st.local_reg[li] = uchar(li);
                    st.local_mut[li] = is_mut;
                    st.local_in_mem[li] = 0;
                    st.local_tv[li] = fe_uf_new(st, fn_param_tys[pbase + pi]);
                    pi++;
                    p++;
                    bound = true;
                }
                if (!bound) {
                    uchar is_mut = 0;
                    if (tokens[p].kind == TOK_KW_MUT) { is_mut = 1; p++; }
                    if (p < hdr.body_tok && (tokens[p].kind == TOK_IDENT || fe_is_underscore(tokens[p]))) {
                        uint li = st.local_count++;
                        st.local_hash[li] = fe_is_underscore(tokens[p]) ? 0u : tokens[p].data;
                        st.local_reg[li] = uchar(li);
                        st.local_mut[li] = is_mut;
                        st.local_in_mem[li] = 0;
                        st.local_tv[li] = fe_uf_new(st, fn_param_tys[pbase + pi]);
                        pi++;
                        p++;
                    }
                    uint pdepth = 0u;
                    while (p < hdr.body_tok) {
                        uint pk = tokens[p].kind;
                        if (pk == TOK_LPAREN || pk == TOK_LBRACKET) pdepth++;
                        else if (pk == TOK_RPAREN || pk == TOK_RBRACKET) {
                            if (pdepth == 0u) break;
                            pdepth--;
                        } else if (pk == TOK_COMMA && pdepth == 0u) {
                            break;
                        }
                        p++;
                    }
                }
                if (p < hdr.body_tok && tokens[p].kind == TOK_COMMA) p++;
                else if (p < hdr.body_tok && tokens[p].kind != TOK_RPAREN) p++;
            }
        }

        // Reserve hidden `sret` parameter slot as an unnamed local so temps never clobber it!
        if (st.has_sret != 0u) {
            if (st.local_count >= FE_MAX_LOCALS) {
                fe_set_err(st, ERR_STACK_OVERFLOW, hdr.start_tok);
            } else {
                uint si = st.local_count++;
                st.sret_reg = uchar(si);
                st.local_hash[si] = 0u;
                st.local_reg[si] = uchar(si);
                st.local_mut[si] = 0;
                st.local_in_mem[si] = 0;
                st.local_tv[si] = 0xFF;
            }
        }

        st.temp_top = st.local_count;
        st.max_regs = st.local_count;

        // Spill address-taken scalar params & copy `mut` by-value aggregate params in prologue!
        uint n_vis_params = hdr.param_count;
        for (uint li = 0u; li < n_vis_params && st.error_code == ERR_NONE; li++) {
            TypeDesc pty = fe_uf_resolve(st, st.local_tv[li]);
            if (!fe_ty_is_aggregate(pty) && st.local_hash[li] != 0u && fe_is_addr_taken(st, st.local_hash[li])) {
                uchar slot = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ALLOCA, uint(slot), 0u, 0u, 8));
                fe_emit(st, encode_insn(OP_STORE64, uint(slot), uint(st.local_reg[li]), 0u, 0));
                fe_emit(st, encode_insn(OP_MOV, uint(st.local_reg[li]), uint(slot), 0u, 0));
                st.local_in_mem[li] = 1;
                st.temp_top = st.local_count;
            } else if (fe_ty_is_aggregate(pty) && st.local_mut[li] != 0) {
                uint sz = fe_type_byte_size(pty, structs, enums);
                uchar copy_buf = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ALLOCA, uint(copy_buf), 0u, 0u, int(sz)));
                fe_emit_memcpy_qwords(st, copy_buf, 0u, st.local_reg[li], 0u, sz);
                fe_emit(st, encode_insn(OP_MOV, uint(st.local_reg[li]), uint(copy_buf), 0u, 0));
                st.temp_top = st.local_count;
            }
        }

        st.pos = hdr.body_tok + 1u;
    }

    FeCtrlFrame ctrl_stack[FE_MAX_CTRL_STACK];
    FePatchItem break_patches[FE_MAX_PATCHES];
    FePatchItem cont_patches[FE_MAX_PATCHES];
    FePatchItem if_end_patches[FE_MAX_PATCHES];
    uint ctrl_top = 0u;
    uint break_top = 0u;
    uint cont_top = 0u;
    uint if_end_top = 0u;

    if (st.error_code == ERR_NONE) {
        FeCtrlFrame fn_frame;
        fn_frame.kind = FE_CTRL_FN;
        fn_frame.saved_locals = uchar(st.local_count);
        fn_frame.is_tail = 1;
        fn_frame.target_reg = 0xFF;
        fn_frame.target_tv = 0xFF;
        fn_frame.expect_semi = 0;
        fn_frame.aux_reg = 0;
        fn_frame.aux_reg2 = 0xFF;
        fn_frame.slot_reg = 0xFF;
        fn_frame.flags = 0;
        fn_frame.loop_start_pc = 0u;
        fn_frame.false_jmp_pc = 0u;
        fn_frame.aux_u32 = 0u;
        fn_frame.aux_u32_2 = 0u;
        fn_frame.covered_mask = 0u;
        ctrl_stack[ctrl_top++] = fn_frame;
    }

    // Main iterative statement / control-flow loop
    while (ctrl_top > 0u && st.pos < st.end_tok && st.error_code == ERR_NONE) {
        st.temp_top = st.local_count;
        uint top_ctrl_idx = ctrl_top - 1u;

        // --- Special state: positioned inside a `match { ... }` arm dispatcher ---
        if (ctrl_stack[top_ctrl_idx].kind == FE_CTRL_MATCH) {
            Token mtok = tokens[st.pos];
            if (mtok.kind == TOK_RBRACE) {
                st.pos++; // consume `}`
                FeCtrlFrame mf = ctrl_stack[top_ctrl_idx];
                bool has_wild = (mf.flags & 1) != 0;

                // Exhaustiveness check
                if (!has_wild) {
                    if (mf.aux_u32 == FE_TY_ENUM) {
                        uint vc = enums[mf.aux_u32_2].variant_count;
                        uint full_mask = (vc >= 32u) ? 0xFFFFFFFFu : ((1u << vc) - 1u);
                        if ((mf.covered_mask & full_mask) != full_mask) {
                            fe_set_err(st, ERR_NON_EXHAUSTIVE, st.pos - 1u);
                            break;
                        }
                    } else if (mf.aux_u32 == FE_TY_BOOL) {
                        if ((mf.covered_mask & 3u) != 3u) {
                            fe_set_err(st, ERR_NON_EXHAUSTIVE, st.pos - 1u);
                            break;
                        }
                    } else {
                        fe_set_err(st, ERR_NON_EXHAUSTIVE, st.pos - 1u);
                        break;
                    }
                }

                // Safety trap for unreachable fallthrough before arm-end merge
                fe_emit(st, encode_insn(OP_TRAP, 0u, 0u, 0u, TRAP_UNREACHABLE));

                // Patch all arm-end jumps targeting `top_ctrl_idx`
                uint wi = 0u;
                for (uint ei = 0u; ei < if_end_top; ei++) {
                    if (if_end_patches[ei].ctrl_idx == top_ctrl_idx) {
                        fe_patch_jmp(st, if_end_patches[ei].jmp_pc, st.pc);
                    } else {
                        if_end_patches[wi++] = if_end_patches[ei];
                    }
                }
                if_end_top = wi;

                // If `let x = match ...` and `x` is address-taken scalar, store result to its stack slot
                if ((mf.flags & 2) != 0 && mf.target_reg != 0xFF && mf.slot_reg != 0xFF) {
                    fe_emit(st, encode_insn(OP_STORE64, uint(mf.slot_reg), uint(mf.target_reg), 0u, 0));
                }

                st.local_count = uint(mf.saved_locals);
                st.temp_top = st.local_count;
                fe_reclaim_uf(st, ctrl_stack, ctrl_top);
                ctrl_top--;
                if (mf.expect_semi != 0 && st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) {
                    st.pos++;
                }
                continue;
            }

            // Parse one match arm: `[|] pat [| pat ...] [if guard] => ( { block } | expr ) [,]`
            uchar arm_saved_locals = uchar(st.local_count);
            uchar r_scrut = ctrl_stack[top_ctrl_idx].aux_reg;
            uchar r_tag   = ctrl_stack[top_ctrl_idx].aux_reg2;
            uint  scrut_k = ctrl_stack[top_ctrl_idx].aux_u32;
            uint  scrut_eid = ctrl_stack[top_ctrl_idx].aux_u32_2;
            TypeDesc scrut_full_ty = (st.local_tv[uint(r_scrut)] != 0xFF)
                ? fe_uf_resolve(st, st.local_tv[uint(r_scrut)])
                : fe_ty_make(scrut_k, scrut_eid, 0u, 0u);
            uint  saved_cov = ctrl_stack[top_ctrl_idx].covered_mask;
            uchar saved_flags = ctrl_stack[top_ctrl_idx].flags;
            uint  arm_miss_jmp = 0xFFFFFFFFu;
            uint  guard_miss_jmp = 0xFFFFFFFFu;
            uint  arm_hit_head = 0u; // linked list of OP_JNZ PCs (+1) from earlier `|` sub-patterns
            uint  arm_at_hash = 0u;
            uchar arm_at_mut  = 0;

            if (tokens[st.pos].kind == TOK_PIPE) st.pos++; // optional leading `|`

            for (uint or_iter = 0u; or_iter < 64u && st.error_code == ERR_NONE; or_iter++) {
                if (st.pos >= st.end_tok) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                Token ptok = tokens[st.pos];
                if (ptok.kind == TOK_KW_MUT && st.pos + 2u < st.end_tok &&
                    tokens[st.pos + 1u].kind == TOK_IDENT && tokens[st.pos + 2u].kind == TOK_AT) {
                    arm_at_hash = tokens[st.pos + 1u].data;
                    arm_at_mut = 1;
                    st.pos += 3u;
                    if (st.pos >= st.end_tok) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    ptok = tokens[st.pos];
                } else if (ptok.kind == TOK_IDENT && st.pos + 1u < st.end_tok && tokens[st.pos + 1u].kind == TOK_AT) {
                    arm_at_hash = ptok.data;
                    arm_at_mut = 0;
                    st.pos += 2u;
                    if (st.pos >= st.end_tok) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    ptok = tokens[st.pos];
                }
                bool has_test = false;
                uchar r_cmp = 0;
                bool emitted_miss_early = false;

                if (fe_is_underscore(ptok)) {
                    ctrl_stack[top_ctrl_idx].flags |= 1; // has_wildcard
                    st.pos++;
                } else if (ptok.kind == TOK_KW_MUT && st.pos + 1u < st.end_tok && tokens[st.pos + 1u].kind == TOK_IDENT) {
                    // Catch-all mutable variable binding `mut x => ...`
                    st.pos++;
                    uint bhash = tokens[st.pos].data;
                    ctrl_stack[top_ctrl_idx].flags |= 1;
                    if (st.local_count >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    uint li = st.local_count++;
                    uchar lreg = uchar(li);
                    st.local_hash[li] = bhash;
                    st.local_reg[li] = lreg;
                    st.local_mut[li] = 1;
                    st.local_in_mem[li] = 0;
                    TypeDesc sty = scrut_full_ty;
                    st.local_tv[li] = fe_uf_new(st, sty);
                    if (st.local_count > st.max_regs) st.max_regs = st.local_count;
                    st.temp_top = st.local_count;
                    if (!fe_ty_is_aggregate(sty) && fe_is_addr_taken(st, bhash)) {
                        fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
                        fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(r_scrut), 0u, 0));
                        st.local_in_mem[li] = 1;
                    } else {
                        fe_emit(st, encode_insn(OP_MOV, uint(lreg), uint(r_scrut), 0u, 0));
                    }
                    st.pos++;
                } else if (ptok.kind == TOK_LPAREN) {
                    // Tuple destructuring pattern: `(p0, p1, ...)`
                    if (scrut_full_ty.kind != FE_TY_TUPLE) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break; }
                    uint pat_tok = st.pos;
                    st.pos++; // consume `(`
                    uint bind_hashes[16];
                    uchar bind_mut[16];
                    uint bind_offs[16];
                    TypeDesc bind_tys[16];
                    uint bind_count = 0u;
                    bool all_irrefutable = true;
                    uint elem_idx = 0u;
                    while (st.pos < st.end_tok && tokens[st.pos].kind != TOK_RPAREN && st.error_code == ERR_NONE) {
                        if (elem_idx >= scrut_full_ty.len) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                        TypeDesc ety = fe_tuple_elem_ty(scrut_full_ty, elem_idx);
                        uint eoff = fe_tuple_elem_offset(scrut_full_ty, elem_idx, structs, enums);
                        fe_match_subpat(st, r_scrut, eoff, ety, has_test, r_cmp, all_irrefutable,
                                        bind_hashes, bind_mut, bind_offs, bind_tys, bind_count);
                        elem_idx++;
                        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                    }
                    if (st.error_code != ERR_NONE) break;
                    if (elem_idx != scrut_full_ty.len) { fe_set_err(st, ERR_ARITY_MISMATCH, pat_tok); break; }
                    if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_RPAREN) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    st.pos++; // consume `)`
                    if (all_irrefutable) ctrl_stack[top_ctrl_idx].flags |= 1;
                    if (bind_count > 0u) {
                        if (has_test) {
                            arm_miss_jmp = st.pc;
                            fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
                            st.temp_top = st.local_count;
                            has_test = false;
                            emitted_miss_early = true;
                        }
                        fe_emit_pat_binds(st, r_scrut, bind_hashes, bind_mut, bind_offs, bind_tys, bind_count, pat_tok);
                    }
                } else if (scrut_k == FE_TY_STRUCT && (ptok.kind == TOK_IDENT || ptok.kind == TOK_KW_SELF_TY) &&
                           st.pos + 1u < st.end_tok &&
                           (tokens[st.pos + 1u].kind == TOK_LBRACE || tokens[st.pos + 1u].kind == TOK_LPAREN)) {
                    // Named struct pattern `Point { x: 0, y, .. }` OR tuple-struct pattern `Color(255, g, b)`
                    uint pat_tok = st.pos;
                    uint psid = (ptok.kind == TOK_KW_SELF_TY)
                        ? ((st.self_ty.kind == FE_TY_STRUCT) ? st.self_ty.id : 0xFFFFFFFFu)
                        : fe_sym_lookup(struct_sym_hashes, struct_sym_ids, params.struct_sym_mask, ptok.data);
                    if (psid != scrut_eid) { fe_set_err(st, ERR_TYPE_MISMATCH, pat_tok); break; }
                    StructDef sdef = structs[psid];
                    uint delim = tokens[st.pos + 1u].kind;
                    st.pos += 2u; // consume `Name` + `{` or `(`
                    uint bind_hashes[16];
                    uchar bind_mut[16];
                    uint bind_offs[16];
                    TypeDesc bind_tys[16];
                    uint bind_count = 0u;
                    bool all_irrefutable = true;
                    if (delim == TOK_LBRACE) {
                        while (st.pos < st.end_tok && tokens[st.pos].kind != TOK_RBRACE && st.error_code == ERR_NONE) {
                            if (tokens[st.pos].kind == TOK_DOT_DOT) {
                                st.pos++;
                                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                                break;
                            }
                            uchar sh_mut = 0;
                            if (tokens[st.pos].kind == TOK_KW_MUT) { sh_mut = 1; st.pos++; }
                            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_IDENT) {
                                fe_set_err(st, ERR_SYNTAX, st.pos);
                                break;
                            }
                            uint fhash = tokens[st.pos].data;
                            uint fidx = 0xFFFFFFFFu;
                            for (uint fi = 0u; fi < sdef.field_count; fi++) {
                                if (fields[sdef.field_start + fi].name_hash == fhash) {
                                    fidx = sdef.field_start + fi;
                                    break;
                                }
                            }
                            if (fidx == 0xFFFFFFFFu) { fe_set_err(st, ERR_UNKNOWN_FIELD, st.pos); break; }
                            FieldDef fdef = fields[fidx];
                            st.pos++; // consume field name
                            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COLON) {
                                st.pos++; // consume `:`
                                fe_match_subpat(st, r_scrut, fdef.byte_offset, fdef.ty, has_test, r_cmp, all_irrefutable,
                                                bind_hashes, bind_mut, bind_offs, bind_tys, bind_count);
                            } else {
                                if (bind_count >= 16u) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                                bind_hashes[bind_count] = fhash;
                                bind_mut[bind_count] = sh_mut;
                                bind_offs[bind_count] = fdef.byte_offset;
                                bind_tys[bind_count] = fdef.ty;
                                bind_count++;
                            }
                            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                        }
                        if (st.error_code != ERR_NONE) break;
                        if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_RBRACE) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                        st.pos++; // consume `}`
                    } else {
                        uint fpos = 0u;
                        bool saw_rest = false;
                        while (st.pos < st.end_tok && tokens[st.pos].kind != TOK_RPAREN && st.error_code == ERR_NONE) {
                            if (tokens[st.pos].kind == TOK_DOT_DOT) {
                                saw_rest = true;
                                st.pos++;
                                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                                break;
                            }
                            if (fpos >= sdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                            FieldDef fdef = fields[sdef.field_start + fpos];
                            fe_match_subpat(st, r_scrut, fdef.byte_offset, fdef.ty, has_test, r_cmp, all_irrefutable,
                                            bind_hashes, bind_mut, bind_offs, bind_tys, bind_count);
                            fpos++;
                            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                        }
                        if (st.error_code != ERR_NONE) break;
                        if (!saw_rest && fpos != sdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, pat_tok); break; }
                        if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_RPAREN) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                        st.pos++; // consume `)`
                    }
                    if (all_irrefutable) ctrl_stack[top_ctrl_idx].flags |= 1;
                    if (bind_count > 0u) {
                        if (has_test) {
                            arm_miss_jmp = st.pc;
                            fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
                            st.temp_top = st.local_count;
                            has_test = false;
                            emitted_miss_early = true;
                        }
                        fe_emit_pat_binds(st, r_scrut, bind_hashes, bind_mut, bind_offs, bind_tys, bind_count, pat_tok);
                    }
                } else if (ptok.kind == TOK_IDENT && st.pos + 2u < st.end_tok &&
                           tokens[st.pos + 1u].kind == TOK_COLON_COLON) {
                    // Qualified enum variant pattern: `Enum::Variant` or `Enum::Variant(a, b)`
                    if (scrut_k != FE_TY_ENUM) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break; }
                    if (tokens[st.pos + 2u].kind != TOK_IDENT) { fe_set_err(st, ERR_SYNTAX, st.pos + 2u); break; }
                    uint mangled = fnv1a_combine(ptok.data, tokens[st.pos + 2u].data);
                    uint vidx = fe_sym_lookup(variant_sym_hashes, variant_sym_ids, params.variant_sym_mask, mangled);
                    if (vidx == 0xFFFFFFFFu) { fe_set_err(st, ERR_UNKNOWN_VARIANT, st.pos + 2u); break; }
                    VariantDef vdef = variants[vidx];
                    if (vdef.enum_id != scrut_eid) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break; }
                    uint v_local = vidx - enums[scrut_eid].variant_start;
                    if (v_local < 32u) {
                        ctrl_stack[top_ctrl_idx].covered_mask |= (1u << v_local);
                    }
                    uchar r_exp = fe_alloc_temp(st);
                    r_cmp = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_exp), 0u, 0u, int(vdef.tag)));
                    fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_tag), uint(r_exp), 0));
                    has_test = true;
                    st.pos += 3u; // consume `Enum :: Variant`

                    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_LPAREN) {
                        // Peek whether any binding inside `(...)` (including nested tuples) is a named identifier (not `_`).
                        bool has_named_bind = false;
                        uint qd = 1u;
                        for (uint qp = st.pos + 1u; qp < st.end_tok && qd > 0u; qp++) {
                            uint qk = tokens[qp].kind;
                            if (qk == TOK_LPAREN) qd++;
                            else if (qk == TOK_RPAREN) qd--;
                            else if (qk == TOK_IDENT && !fe_is_underscore(tokens[qp])) {
                                has_named_bind = true;
                                break;
                            }
                        }
                        if (has_named_bind) {
                            arm_miss_jmp = st.pc;
                            fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
                            st.temp_top = st.local_count;
                            has_test = false;
                            emitted_miss_early = true;
                        }
                        st.pos++; // consume `(`
                        uint bidx = 0u;
                        while (st.pos < st.end_tok && tokens[st.pos].kind != TOK_RPAREN && st.error_code == ERR_NONE) {
                            if (bidx >= vdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                            bool deref_pat = false;
                            if (tokens[st.pos].kind == TOK_AMP) {
                                deref_pat = true;
                                st.pos++;
                                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) st.pos++;
                            }
                            uchar bmut = 0;
                            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) { bmut = 1; st.pos++; }
                            if (st.pos < st.end_tok && fe_is_underscore(tokens[st.pos])) {
                                st.pos++;
                            } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_IDENT) {
                                fe_bind_variant_field(st, r_scrut, vdef.field_offsets[bidx], vdef.field_tys[bidx],
                                                      tokens[st.pos].data, bmut, deref_pat, st.local_count, st.pos);
                                if (st.error_code != ERR_NONE) break;
                                st.pos++;
                            } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_LPAREN) {
                                TypeDesc ft = vdef.field_tys[bidx];
                                uint base_off = vdef.field_offsets[bidx];
                                uchar tup_base_reg = r_scrut;
                                uint tup_temp_floor = st.local_count;
                                if (ft.kind == FE_TY_REF && fe_ty_deref(ft).kind == FE_TY_TUPLE) {
                                    ft = fe_ty_deref(ft);
                                    uint safe_r = max(st.temp_top, st.local_count + ft.len);
                                    if (safe_r >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, st.pos); break; }
                                    uchar r_tref = uchar(safe_r);
                                    fe_emit(st, encode_insn(OP_LOAD64, uint(r_tref), uint(r_scrut), 0u, int(base_off)));
                                    tup_base_reg = r_tref;
                                    base_off = 0u;
                                    tup_temp_floor = safe_r + 1u;
                                    st.temp_top = tup_temp_floor;
                                    if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;
                                }
                                if (ft.kind != FE_TY_TUPLE) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break; }
                                st.pos++; // consume `(`
                                uint tidx = 0u;
                                while (st.pos < st.end_tok && tokens[st.pos].kind != TOK_RPAREN && st.error_code == ERR_NONE) {
                                    if (tidx >= ft.len) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                                    bool t_deref = false;
                                    if (tokens[st.pos].kind == TOK_AMP) {
                                        t_deref = true;
                                        st.pos++;
                                        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) st.pos++;
                                    }
                                    uchar tmut = 0;
                                    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) { tmut = 1; st.pos++; }
                                    if (st.pos < st.end_tok && fe_is_underscore(tokens[st.pos])) {
                                        st.pos++;
                                    } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_IDENT) {
                                        TypeDesc ety = fe_tuple_elem_ty(ft, tidx);
                                        uint eoff = base_off + fe_tuple_elem_offset(ft, tidx, structs, enums);
                                        fe_bind_variant_field(st, tup_base_reg, eoff, ety, tokens[st.pos].data, tmut, t_deref, max(tup_temp_floor, st.local_count), st.pos);
                                        if (st.error_code != ERR_NONE) break;
                                        st.pos++;
                                    } else {
                                        fe_set_err(st, ERR_SYNTAX, st.pos);
                                        break;
                                    }
                                    tidx++;
                                    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                                }
                                if (st.error_code != ERR_NONE) break;
                                if (tidx != ft.len || st.pos >= st.end_tok || tokens[st.pos].kind != TOK_RPAREN) {
                                    fe_set_err(st, ERR_SYNTAX, st.pos);
                                    break;
                                }
                                st.pos++; // consume `)`
                                st.temp_top = st.local_count;
                            } else {
                                fe_set_err(st, ERR_SYNTAX, st.pos);
                                break;
                            }
                            bidx++;
                            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                        }
                        if (st.error_code != ERR_NONE) break;
                        if (bidx != vdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                        if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_RPAREN) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                        st.pos++; // consume `)`
                    } else if (vdef.field_count != 0u) {
                        fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                        break;
                    }
                } else if (fe_is_int_tok(ptok.kind) || ptok.kind == TOK_MINUS || ptok.kind == TOK_CHAR ||
                           ptok.kind == TOK_KW_TRUE || ptok.kind == TOK_KW_FALSE) {
                    if (scrut_k == FE_TY_ENUM) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break; }
                    uchar r_lo = fe_alloc_temp(st);
                    bool is_bool_lit = false;
                    if (ptok.kind == TOK_MINUS) {
                        st.pos++;
                        if (st.pos >= st.end_tok || !fe_is_int_tok(tokens[st.pos].kind)) {
                            fe_set_err(st, ERR_SYNTAX, st.pos);
                            break;
                        }
                        fe_emit_const_i64(st, r_lo, tokens[st.pos].data, tok_hi32[st.pos]);
                        fe_emit(st, encode_insn(OP_NEG, uint(r_lo), uint(r_lo), 0u, 0));
                        st.pos++;
                    } else if (fe_is_int_tok(ptok.kind)) {
                        fe_emit_const_i64(st, r_lo, ptok.data, tok_hi32[st.pos]);
                        st.pos++;
                    } else if (ptok.kind == TOK_CHAR) {
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_lo), 0u, 0u, int(ptok.data)));
                        st.pos++;
                    } else {
                        is_bool_lit = true;
                        int bval = (ptok.kind == TOK_KW_TRUE) ? 1 : 0;
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_lo), 0u, 0u, bval));
                        ctrl_stack[top_ctrl_idx].covered_mask |= (bval != 0) ? 2u : 1u;
                        st.pos++;
                    }
                    if (!is_bool_lit && st.pos < st.end_tok &&
                        (tokens[st.pos].kind == TOK_DOT_DOT_EQ || tokens[st.pos].kind == TOK_DOT_DOT)) {
                        bool is_incl = (tokens[st.pos].kind == TOK_DOT_DOT_EQ);
                        st.pos++; // consume `..=` or `..`
                        if (st.pos >= st.end_tok) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                        Token htok = tokens[st.pos];
                        uchar r_hi = fe_alloc_temp(st);
                        if (htok.kind == TOK_MINUS) {
                            st.pos++;
                            if (st.pos >= st.end_tok || !fe_is_int_tok(tokens[st.pos].kind)) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                            fe_emit_const_i64(st, r_hi, tokens[st.pos].data, tok_hi32[st.pos]);
                            fe_emit(st, encode_insn(OP_NEG, uint(r_hi), uint(r_hi), 0u, 0));
                            st.pos++;
                        } else if (fe_is_int_tok(htok.kind)) {
                            fe_emit_const_i64(st, r_hi, htok.data, tok_hi32[st.pos]);
                            st.pos++;
                        } else if (htok.kind == TOK_CHAR) {
                            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_hi), 0u, 0u, int(htok.data)));
                            st.pos++;
                        } else if (htok.kind == TOK_IDENT) {
                            uint hcid = fe_sym_lookup(const_sym_hashes, const_sym_ids, params.const_sym_mask, htok.data);
                            if (hcid == 0xFFFFFFFFu || consts[hcid].ty_kind == FE_TY_TYPE_ALIAS) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                            fe_emit_const_i64(st, r_hi, consts[hcid].val_lo, consts[hcid].val_hi);
                            st.pos++;
                        } else {
                            fe_set_err(st, ERR_SYNTAX, st.pos);
                            break;
                        }
                        bool is_u = (scrut_k == FE_TY_U64 || scrut_k == FE_TY_U32 || scrut_k == FE_TY_U8);
                        uint op_ge = is_u ? OP_UGE : OP_GE;
                        uint op_hi = is_incl ? (is_u ? OP_ULE : OP_LE) : (is_u ? OP_ULT : OP_LT);
                        uchar r_c1 = fe_alloc_temp(st);
                        uchar r_c2 = fe_alloc_temp(st);
                        r_cmp = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(op_ge, uint(r_c1), uint(r_scrut), uint(r_lo), 0));
                        fe_emit(st, encode_insn(op_hi, uint(r_c2), uint(r_scrut), uint(r_hi), 0));
                        fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cmp), uint(r_c1), uint(r_c2), 0));
                    } else {
                        r_cmp = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_scrut), uint(r_lo), 0));
                    }
                    has_test = true;
                } else if (ptok.kind == TOK_STRING) {
                    bool pat_is_bytes = (tok_hi32[st.pos] != 0u);
                    TypeDesc sd = (scrut_full_ty.kind == FE_TY_REF) ? fe_ty_deref(scrut_full_ty) : scrut_full_ty;
                    bool scrut_ok = pat_is_bytes
                        ? ((sd.kind == FE_TY_SLICE || sd.kind == FE_TY_ARRAY) && fe_ty_elem(sd).kind == FE_TY_U8)
                        : (sd.kind == FE_TY_STR || fe_is_string_struct(st, scrut_full_ty));
                    if (!scrut_ok) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break; }
                    uchar p1 = 0, l1 = 0;
                    bool u8_1 = true;
                    TypeDesc et1 = fe_ty_u8();
                    fe_extract_seq_ptr_len(st, r_scrut, scrut_full_ty, p1, l1, u8_1, et1);
                    uint ro_off = (params.has_rodata != 0u) ? tok_rodata_off[st.pos] : 0u;
                    uint ro_len = (params.has_rodata != 0u) ? tok_rodata_len[st.pos] : 0u;
                    uchar p2 = fe_alloc_temp(st);
                    uchar l2 = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_RODATA_ADDR, uint(p2), 0u, 0u, int(ro_off)));
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(l2), 0u, 0u, int(ro_len)));
                    r_cmp = fe_emit_seq_eq(st, p1, l1, p2, l2, u8_1, true, false, false);
                    has_test = true;
                    st.pos++;
                } else if (ptok.kind == TOK_IDENT) {
                    // 1. Check unqualified enum variant pattern (`Some(x)`, `None`, `Ok(v)`, `Err(e)`)
                    uint unq_vidx = 0xFFFFFFFFu;
                    if (scrut_k == FE_TY_ENUM) {
                        EnumDef edef = enums[scrut_eid];
                        for (uint vi = 0u; vi < edef.variant_count; vi++) {
                            if (variants[edef.variant_start + vi].name_hash == ptok.data) {
                                unq_vidx = edef.variant_start + vi;
                                break;
                            }
                        }
                    }
                    if (unq_vidx != 0xFFFFFFFFu) {
                        VariantDef vdef = variants[unq_vidx];
                        uint v_local = unq_vidx - enums[scrut_eid].variant_start;
                        if (v_local < 32u) {
                            ctrl_stack[top_ctrl_idx].covered_mask |= (1u << v_local);
                        }
                        uchar r_exp = fe_alloc_temp(st);
                        r_cmp = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_exp), 0u, 0u, int(vdef.tag)));
                        fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_tag), uint(r_exp), 0));
                        has_test = true;
                        st.pos++; // consume `Variant`
                        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_LPAREN) {
                            bool has_named_bind = false;
                            uint qd = 1u;
                            for (uint qp = st.pos + 1u; qp < st.end_tok && qd > 0u; qp++) {
                                uint qk = tokens[qp].kind;
                                if (qk == TOK_LPAREN) qd++;
                                else if (qk == TOK_RPAREN) qd--;
                                else if (qk == TOK_IDENT && !fe_is_underscore(tokens[qp])) {
                                    has_named_bind = true;
                                    break;
                                }
                            }
                            if (has_named_bind) {
                                arm_miss_jmp = st.pc;
                                fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
                                st.temp_top = st.local_count;
                                has_test = false;
                                emitted_miss_early = true;
                            }
                            st.pos++; // consume `(`
                            uint bidx = 0u;
                            while (st.pos < st.end_tok && tokens[st.pos].kind != TOK_RPAREN && st.error_code == ERR_NONE) {
                                if (bidx >= vdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                                bool deref_pat = false;
                                if (tokens[st.pos].kind == TOK_AMP) {
                                    deref_pat = true;
                                    st.pos++;
                                    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) st.pos++;
                                }
                                uchar bmut = 0;
                                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) { bmut = 1; st.pos++; }
                                if (st.pos < st.end_tok && fe_is_underscore(tokens[st.pos])) {
                                    st.pos++;
                                } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_IDENT) {
                                    fe_bind_variant_field(st, r_scrut, vdef.field_offsets[bidx], vdef.field_tys[bidx],
                                                          tokens[st.pos].data, bmut, deref_pat, st.local_count, st.pos);
                                    if (st.error_code != ERR_NONE) break;
                                    st.pos++;
                                } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_LPAREN) {
                                    TypeDesc ft = vdef.field_tys[bidx];
                                    uint base_off = vdef.field_offsets[bidx];
                                    uchar tup_base_reg = r_scrut;
                                    uint tup_temp_floor = st.local_count;
                                    if (ft.kind == FE_TY_REF && fe_ty_deref(ft).kind == FE_TY_TUPLE) {
                                        ft = fe_ty_deref(ft);
                                        uint safe_r = max(st.temp_top, st.local_count + ft.len);
                                        if (safe_r >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, st.pos); break; }
                                        uchar r_tref = uchar(safe_r);
                                        fe_emit(st, encode_insn(OP_LOAD64, uint(r_tref), uint(r_scrut), 0u, int(base_off)));
                                        tup_base_reg = r_tref;
                                        base_off = 0u;
                                        tup_temp_floor = safe_r + 1u;
                                        st.temp_top = tup_temp_floor;
                                        if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;
                                    }
                                    if (ft.kind != FE_TY_TUPLE) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break; }
                                    st.pos++; // consume `(`
                                    uint tidx = 0u;
                                    while (st.pos < st.end_tok && tokens[st.pos].kind != TOK_RPAREN && st.error_code == ERR_NONE) {
                                        if (tidx >= ft.len) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                                        bool t_deref = false;
                                        if (tokens[st.pos].kind == TOK_AMP) {
                                            t_deref = true;
                                            st.pos++;
                                            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) st.pos++;
                                        }
                                        uchar tmut = 0;
                                        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) { tmut = 1; st.pos++; }
                                        if (st.pos < st.end_tok && fe_is_underscore(tokens[st.pos])) {
                                            st.pos++;
                                        } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_IDENT) {
                                            TypeDesc ety = fe_tuple_elem_ty(ft, tidx);
                                            uint eoff = base_off + fe_tuple_elem_offset(ft, tidx, structs, enums);
                                            fe_bind_variant_field(st, tup_base_reg, eoff, ety, tokens[st.pos].data, tmut, t_deref, max(tup_temp_floor, st.local_count), st.pos);
                                            if (st.error_code != ERR_NONE) break;
                                            st.pos++;
                                        } else {
                                            fe_set_err(st, ERR_SYNTAX, st.pos);
                                            break;
                                        }
                                        tidx++;
                                        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                                    }
                                    if (st.error_code != ERR_NONE) break;
                                    if (tidx != ft.len || st.pos >= st.end_tok || tokens[st.pos].kind != TOK_RPAREN) {
                                        fe_set_err(st, ERR_SYNTAX, st.pos);
                                        break;
                                    }
                                    st.pos++; // consume `)`
                                    st.temp_top = st.local_count;
                                } else {
                                    fe_set_err(st, ERR_SYNTAX, st.pos);
                                    break;
                                }
                                bidx++;
                                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                            }
                            if (st.error_code != ERR_NONE) break;
                            if (bidx != vdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_RPAREN) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                            st.pos++; // consume `)`
                        } else if (vdef.field_count != 0u) {
                            fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                            break;
                        }
                    } else {
                        // 2. Check `const` pattern (including `CONST_A..=CONST_B` and `&str`/`&[u8]` consts); otherwise catch-all variable binding!
                        uint cid = fe_sym_lookup(const_sym_hashes, const_sym_ids, params.const_sym_mask, ptok.data);
                        if (cid != 0xFFFFFFFFu && consts[cid].ty_kind != FE_TY_TYPE_ALIAS &&
                            consts[cid].ty_kind != FE_TY_ARRAY) {
                            ConstDef cdef = consts[cid];
                            if (cdef.ty_kind == FE_TY_STR || cdef.ty_kind == FE_TY_SLICE) {
                                TypeDesc sd = (scrut_full_ty.kind == FE_TY_REF) ? fe_ty_deref(scrut_full_ty) : scrut_full_ty;
                                bool scrut_ok = (cdef.ty_kind == FE_TY_SLICE)
                                    ? ((sd.kind == FE_TY_SLICE || sd.kind == FE_TY_ARRAY) && fe_ty_elem(sd).kind == FE_TY_U8)
                                    : (sd.kind == FE_TY_STR || fe_is_string_struct(st, scrut_full_ty));
                                if (!scrut_ok) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break; }
                                uchar p1 = 0, l1 = 0;
                                bool u8_1 = true;
                                TypeDesc et1 = fe_ty_u8();
                                fe_extract_seq_ptr_len(st, r_scrut, scrut_full_ty, p1, l1, u8_1, et1);
                                uint ro_off = (params.has_rodata != 0u) ? tok_rodata_off[cdef.val_lo] : 0u;
                                uint ro_len = (params.has_rodata != 0u) ? tok_rodata_len[cdef.val_lo] : 0u;
                                uchar p2 = fe_alloc_temp(st);
                                uchar l2 = fe_alloc_temp(st);
                                fe_emit(st, encode_insn(OP_RODATA_ADDR, uint(p2), 0u, 0u, int(ro_off)));
                                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(l2), 0u, 0u, int(ro_len)));
                                r_cmp = fe_emit_seq_eq(st, p1, l1, p2, l2, u8_1, true, false, false);
                                has_test = true;
                                st.pos++;
                            } else {
                            uchar r_lo = fe_alloc_temp(st);
                            fe_emit_const_i64(st, r_lo, cdef.val_lo, cdef.val_hi);
                            st.pos++;
                            if (st.pos < st.end_tok &&
                                (tokens[st.pos].kind == TOK_DOT_DOT_EQ || tokens[st.pos].kind == TOK_DOT_DOT)) {
                                bool is_incl = (tokens[st.pos].kind == TOK_DOT_DOT_EQ);
                                st.pos++;
                                if (st.pos >= st.end_tok) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                                Token htok = tokens[st.pos];
                                uchar r_hi = fe_alloc_temp(st);
                                if (htok.kind == TOK_MINUS) {
                                    st.pos++;
                                    if (st.pos >= st.end_tok || !fe_is_int_tok(tokens[st.pos].kind)) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                                    fe_emit_const_i64(st, r_hi, tokens[st.pos].data, tok_hi32[st.pos]);
                                    fe_emit(st, encode_insn(OP_NEG, uint(r_hi), uint(r_hi), 0u, 0));
                                    st.pos++;
                                } else if (fe_is_int_tok(htok.kind)) {
                                    fe_emit_const_i64(st, r_hi, htok.data, tok_hi32[st.pos]);
                                    st.pos++;
                                } else if (htok.kind == TOK_CHAR) {
                                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_hi), 0u, 0u, int(htok.data)));
                                    st.pos++;
                                } else if (htok.kind == TOK_IDENT) {
                                    uint hcid = fe_sym_lookup(const_sym_hashes, const_sym_ids, params.const_sym_mask, htok.data);
                                    if (hcid == 0xFFFFFFFFu || consts[hcid].ty_kind == FE_TY_TYPE_ALIAS) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                                    fe_emit_const_i64(st, r_hi, consts[hcid].val_lo, consts[hcid].val_hi);
                                    st.pos++;
                                } else {
                                    fe_set_err(st, ERR_SYNTAX, st.pos);
                                    break;
                                }
                                bool is_u = (scrut_k == FE_TY_U64 || scrut_k == FE_TY_U32 || scrut_k == FE_TY_U8);
                                uint op_ge = is_u ? OP_UGE : OP_GE;
                                uint op_hi = is_incl ? (is_u ? OP_ULE : OP_LE) : (is_u ? OP_ULT : OP_LT);
                                uchar r_c1 = fe_alloc_temp(st);
                                uchar r_c2 = fe_alloc_temp(st);
                                r_cmp = fe_alloc_temp(st);
                                fe_emit(st, encode_insn(op_ge, uint(r_c1), uint(r_scrut), uint(r_lo), 0));
                                fe_emit(st, encode_insn(op_hi, uint(r_c2), uint(r_scrut), uint(r_hi), 0));
                                fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cmp), uint(r_c1), uint(r_c2), 0));
                            } else {
                                r_cmp = fe_alloc_temp(st);
                                fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_scrut), uint(r_lo), 0));
                            }
                            has_test = true;
                            }
                        } else {
                            // Catch-all variable binding `other => ...`
                            ctrl_stack[top_ctrl_idx].flags |= 1; // has_wildcard
                            if (st.local_count >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                            uint li = st.local_count++;
                            uchar lreg = uchar(li);
                            st.local_hash[li] = ptok.data;
                            st.local_reg[li] = lreg;
                            st.local_mut[li] = 0;
                            st.local_in_mem[li] = 0;
                            TypeDesc sty = scrut_full_ty;
                            st.local_tv[li] = fe_uf_new(st, sty);
                            if (st.local_count > st.max_regs) st.max_regs = st.local_count;
                            st.temp_top = st.local_count;
                            fe_emit(st, encode_insn(OP_MOV, uint(lreg), uint(r_scrut), 0u, 0));
                            st.pos++;
                        }
                    }
                } else {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }

                if (st.error_code != ERR_NONE) break;

                if (!emitted_miss_early && st.pos < st.end_tok && tokens[st.pos].kind == TOK_PIPE) {
                    if (has_test) {
                        uint hpc = st.pc;
                        fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, int(arm_hit_head)));
                        arm_hit_head = hpc + 1u;
                    }
                    st.temp_top = st.local_count;
                    st.pos++; // consume `|`
                    continue;
                }

                if (has_test) {
                    arm_miss_jmp = st.pc;
                    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
                }
                st.temp_top = st.local_count;
                for (uint hp = 0u; hp < 64u && arm_hit_head != 0u; hp++) {
                    uint jpc = arm_hit_head - 1u;
                    uint prev_enc = uint(scratch_code[st.code_base + jpc] >> 32);
                    fe_patch_jmp(st, jpc, st.pc);
                    arm_hit_head = prev_enc;
                }
                break;
            }

            if (st.error_code != ERR_NONE) break;

            // Bind outer `@` pattern variable (`n @ pat => ...`) before evaluating guard / arm body
            if (arm_at_hash != 0u) {
                if (st.local_count >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                uint li = st.local_count++;
                uchar lreg = uchar(li);
                st.local_hash[li] = arm_at_hash;
                st.local_reg[li] = lreg;
                st.local_mut[li] = arm_at_mut;
                st.local_in_mem[li] = 0;
                st.local_tv[li] = fe_uf_new(st, scrut_full_ty);
                if (st.local_count > st.max_regs) st.max_regs = st.local_count;
                st.temp_top = st.local_count;
                if (!fe_ty_is_aggregate(scrut_full_ty) && fe_is_addr_taken(st, arm_at_hash)) {
                    fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
                    fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(r_scrut), 0u, 0));
                    st.local_in_mem[li] = 1;
                } else {
                    fe_emit(st, encode_insn(OP_MOV, uint(lreg), uint(r_scrut), 0u, 0));
                }
            }

            // Optional match guard: `if guard_expr` (cannot contribute to exhaustiveness!)
            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_IF) {
                ctrl_stack[top_ctrl_idx].covered_mask = saved_cov;
                ctrl_stack[top_ctrl_idx].flags = saved_flags;
                st.pos++; // consume `if`
                FeVal gv = fe_parse_expr(st, false);
                if (st.error_code != ERR_NONE) break;
                if (gv.ty.kind != FE_TY_BOOL && gv.ty.kind != FE_TY_UNKNOWN) {
                    fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                    break;
                }
                guard_miss_jmp = st.pc;
                fe_emit(st, encode_insn(OP_JZ, uint(gv.reg), 0u, 0u, 0));
                st.temp_top = st.local_count;
            }

            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_FAT_ARROW) {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            st.pos++; // consume `=>`

            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_LBRACE) {
                st.pos++; // consume `{`
                if (ctrl_top >= FE_MAX_CTRL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                FeCtrlFrame mf = ctrl_stack[top_ctrl_idx];
                FeCtrlFrame arm_f;
                arm_f.kind = FE_CTRL_MATCH_ARM;
                arm_f.saved_locals = arm_saved_locals;
                arm_f.is_tail = mf.is_tail;
                arm_f.target_reg = mf.target_reg;
                arm_f.target_tv = mf.target_tv;
                arm_f.expect_semi = 0;
                arm_f.aux_reg = 0;
                arm_f.aux_reg2 = 0xFF;
                arm_f.slot_reg = 0xFF;
                arm_f.flags = 0;
                arm_f.loop_start_pc = 0u;
                arm_f.false_jmp_pc = arm_miss_jmp;
                arm_f.aux_u32 = top_ctrl_idx; // parent match ctrl index
                arm_f.aux_u32_2 = guard_miss_jmp;
                arm_f.covered_mask = 0u;
                ctrl_stack[ctrl_top++] = arm_f;
                continue;
            } else {
                // Single-expression arm body (`pat => expr,`)
                FeCtrlFrame mf = ctrl_stack[top_ctrl_idx];
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_RETURN) {
                    st.pos++;
                    if (st.pos < st.end_tok && (tokens[st.pos].kind == TOK_COMMA || tokens[st.pos].kind == TOK_RBRACE)) {
                        fe_emit(st, encode_insn(OP_RET_VOID, 0u, 0u, 0u, 0));
                    } else {
                        FeVal rv = fe_parse_expr(st, false);
                        if (st.error_code != ERR_NONE) break;
                        fe_emit_return(st, rv, st.pos);
                    }
                } else if (st.pos < st.end_tok && (tokens[st.pos].kind == TOK_KW_BREAK || tokens[st.pos].kind == TOK_KW_CONTINUE)) {
                    uint bk = tokens[st.pos].kind;
                    uint btok = st.pos;
                    st.pos++; // consume `break` / `continue`
                    uint want_lbl = 0u;
                    if (st.pos + 1u < st.end_tok && tokens[st.pos].kind == TOK_APOSTROPHE && tokens[st.pos + 1u].kind == TOK_IDENT) {
                        want_lbl = tokens[st.pos + 1u].data;
                        st.pos += 2u;
                    }
                    int loop_idx = -1;
                    for (uint ci = 0u; ci < ctrl_top; ci++) {
                        uint ck = ctrl_stack[ci].kind;
                        if (ck == FE_CTRL_WHILE || ck == FE_CTRL_LOOP || ck == FE_CTRL_FOR) {
                            if (want_lbl == 0u || ctrl_stack[ci].covered_mask == want_lbl) {
                                loop_idx = int(ci);
                            }
                        }
                    }
                    if (loop_idx < 0) {
                        fe_set_err(st, ERR_BREAK_OUTSIDE_LOOP, btok);
                        break;
                    }
                    if (bk == TOK_KW_BREAK) {
                        bool emitted_ret = false;
                        if (st.pos < st.end_tok && tokens[st.pos].kind != TOK_COMMA &&
                            tokens[st.pos].kind != TOK_RBRACE && tokens[st.pos].kind != TOK_SEMI) {
                            FeVal bv = fe_parse_expr(st, false);
                            if (st.error_code != ERR_NONE) break;
                            FeCtrlFrame lf = ctrl_stack[loop_idx];
                            if (lf.target_reg != 0xFF) {
                                if (lf.target_tv != 0xFF) {
                                    fe_uf_unify_desc(st, lf.target_tv, bv.ty, btok);
                                    if (st.error_code != ERR_NONE) break;
                                    bv = fe_coerce_to_slice(st, fe_uf_resolve(st, lf.target_tv), bv, st.temp_top);
                                }
                                if (fe_ty_is_aggregate(bv.ty) && bv.is_fresh == 0) {
                                    uint sz = fe_type_byte_size(bv.ty, structs, enums);
                                    uchar tmp = fe_alloc_temp(st);
                                    fe_emit(st, encode_insn(OP_ALLOCA, uint(tmp), 0u, 0u, int(sz)));
                                    fe_emit_memcpy_qwords(st, tmp, 0u, bv.reg, 0u, sz);
                                    fe_emit(st, encode_insn(OP_MOV, uint(lf.target_reg), uint(tmp), 0u, 0));
                                } else if (bv.reg != lf.target_reg) {
                                    fe_emit(st, encode_insn(OP_MOV, uint(lf.target_reg), uint(bv.reg), 0u, 0));
                                }
                            } else if (lf.is_tail != 0) {
                                fe_emit_return(st, bv, btok);
                                emitted_ret = true;
                            }
                        }
                        if (!emitted_ret) {
                            if (break_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, btok); break; }
                            FePatchItem bp;
                            bp.ctrl_idx = uint(loop_idx);
                            bp.jmp_pc = st.pc;
                            break_patches[break_top++] = bp;
                            fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
                        }
                    } else if (ctrl_stack[loop_idx].kind == FE_CTRL_FOR) {
                        if (cont_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, btok); break; }
                        FePatchItem cp;
                        cp.ctrl_idx = uint(loop_idx);
                        cp.jmp_pc = st.pc;
                        cont_patches[cont_top++] = cp;
                        fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
                    } else {
                        int rel = int(ctrl_stack[loop_idx].loop_start_pc) - int(st.pc);
                        fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, rel));
                    }
                } else if (st.pos + 1u < st.end_tok && tokens[st.pos].kind == TOK_IDENT &&
                           (tokens[st.pos + 1u].kind >= TOK_EQ && tokens[st.pos + 1u].kind <= TOK_SHR_EQ)) {
                    uint arm_alu = 0u;
                    fe_is_assign_op(tokens[st.pos + 1u].kind, arm_alu);
                    uint lhs_t = st.pos;
                    int li = fe_find_local(st, tokens[st.pos].data);
                    if (li < 0) { fe_set_err(st, ERR_UNKNOWN_VAR, lhs_t); break; }
                    if (st.local_mut[li] == 0) { fe_set_err(st, ERR_IMMUTABLE_ASSIGN, lhs_t); break; }
                    uchar lreg = st.local_reg[li];
                    st.pos += 2u;
                    FeVal rhs = fe_parse_expr(st, false);
                    if (st.error_code != ERR_NONE) break;
                    fe_uf_unify_desc(st, st.local_tv[li], rhs.ty, lhs_t);
                    if (st.error_code != ERR_NONE) break;
                    if (st.local_in_mem[li] != 0) {
                        if (arm_alu == 0u) {
                            fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(rhs.reg), 0u, 0));
                        } else {
                            uchar old_v = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_LOAD64, uint(old_v), uint(lreg), 0u, 0));
                            fe_emit(st, encode_insn(arm_alu, uint(old_v), uint(old_v), uint(rhs.reg), 0));
                            fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(old_v), 0u, 0));
                        }
                    } else if (arm_alu == 0u) {
                        if (rhs.reg != lreg) fe_emit(st, encode_insn(OP_MOV, uint(lreg), uint(rhs.reg), 0u, 0));
                    } else {
                        fe_emit(st, encode_insn(arm_alu, uint(lreg), uint(lreg), uint(rhs.reg), 0));
                    }
                } else {
                    FeVal av = fe_parse_expr(st, false);
                    if (st.error_code != ERR_NONE) break;
                    if (mf.target_reg != 0xFF) {
                        if (mf.target_tv != 0xFF) {
                            fe_uf_unify_desc(st, mf.target_tv, av.ty, st.pos);
                        }
                        if (fe_ty_is_aggregate(av.ty) && av.is_fresh == 0) {
                            uint sz = fe_type_byte_size(av.ty, structs, enums);
                            uchar tmp = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_ALLOCA, uint(tmp), 0u, 0u, int(sz)));
                            fe_emit_memcpy_qwords(st, tmp, 0u, av.reg, 0u, sz);
                            fe_emit(st, encode_insn(OP_MOV, uint(mf.target_reg), uint(tmp), 0u, 0));
                        } else if (av.reg != mf.target_reg) {
                            fe_emit(st, encode_insn(OP_MOV, uint(mf.target_reg), uint(av.reg), 0u, 0));
                        }
                    } else if (mf.is_tail != 0) {
                        fe_emit_return(st, av, st.pos);
                    }
                }
                if (st.error_code != ERR_NONE) break;

                if (if_end_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                FePatchItem ep;
                ep.ctrl_idx = top_ctrl_idx;
                ep.jmp_pc = st.pc;
                if_end_patches[if_end_top++] = ep;
                fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

                if (arm_miss_jmp != 0xFFFFFFFFu) {
                    fe_patch_jmp(st, arm_miss_jmp, st.pc);
                }
                if (guard_miss_jmp != 0xFFFFFFFFu) {
                    fe_patch_jmp(st, guard_miss_jmp, st.pc);
                }
                st.local_count = uint(arm_saved_locals);
                st.temp_top = st.local_count;
                fe_reclaim_uf(st, ctrl_stack, ctrl_top);
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                continue;
            }
        }

        Token tok = tokens[st.pos];
        uint k = tok.kind;

        if (k == TOK_SEMI) {
            st.pos++;
            continue;
        }

        // --- Closing brace `}`: finish top control-flow frame ---
        if (k == TOK_RBRACE) {
            st.pos++;
            uint cur_idx = ctrl_top - 1u;
            FeCtrlFrame frame = ctrl_stack[cur_idx];
            st.local_count = uint(frame.saved_locals);
            st.temp_top = st.local_count;
            fe_reclaim_uf(st, ctrl_stack, ctrl_top);

            if (frame.kind == FE_CTRL_FN) {
                ctrl_top--;
                bool ends_with_ret = (st.pc > 0u) && (
                    ((scratch_code[st.code_base + st.pc - 1u] & 0xFFUL) == OP_RET) ||
                    ((scratch_code[st.code_base + st.pc - 1u] & 0xFFUL) == OP_RET_VOID)
                );
                if (!ends_with_ret) {
                    fe_emit(st, encode_insn(OP_RET_VOID, 0u, 0u, 0u, 0));
                }
            } else if (frame.kind == FE_CTRL_BLOCK) {
                if ((frame.flags & 2) != 0 && frame.target_reg != 0xFF && frame.slot_reg != 0xFF) {
                    fe_emit(st, encode_insn(OP_STORE64, uint(frame.slot_reg), uint(frame.target_reg), 0u, 0));
                }
                ctrl_top--;
                if (frame.expect_semi != 0 && st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) {
                    st.pos++;
                }
            } else if (frame.kind == FE_CTRL_CLOSURE_INLINE) {
                uint wi = 0u;
                for (uint ei = 0u; ei < if_end_top; ei++) {
                    if (if_end_patches[ei].ctrl_idx == cur_idx) {
                        fe_patch_jmp(st, if_end_patches[ei].jmp_pc, st.pc);
                    } else {
                        if_end_patches[wi++] = if_end_patches[ei];
                    }
                }
                if_end_top = wi;
                if ((frame.flags & 2) != 0 && frame.target_reg != 0xFF && frame.slot_reg != 0xFF) {
                    fe_emit(st, encode_insn(OP_STORE64, uint(frame.slot_reg), uint(frame.target_reg), 0u, 0));
                }
                st.pos = frame.aux_u32;
                st.end_tok = frame.aux_u32_2;
                ctrl_top--;
                if (frame.expect_semi != 0 && st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) {
                    st.pos++;
                }
            } else if (frame.kind == FE_CTRL_MATCH_ARM) {
                uint parent_match = frame.aux_u32;
                if (if_end_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                FePatchItem ep;
                ep.ctrl_idx = parent_match;
                ep.jmp_pc = st.pc;
                if_end_patches[if_end_top++] = ep;
                fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
                if (frame.false_jmp_pc != 0xFFFFFFFFu) {
                    fe_patch_jmp(st, frame.false_jmp_pc, st.pc);
                }
                if (frame.aux_u32_2 != 0xFFFFFFFFu) {
                    fe_patch_jmp(st, frame.aux_u32_2, st.pc);
                }
                ctrl_top--;
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
            } else if (frame.kind == FE_CTRL_WHILE || frame.kind == FE_CTRL_LOOP || frame.kind == FE_CTRL_FOR) {
                if (frame.kind == FE_CTRL_FOR) {
                    // Patch all `continue` jumps to step_pc (increment `i += 1`)!
                    uint step_pc = st.pc;
                    uint cwi = 0u;
                    for (uint ci = 0u; ci < cont_top; ci++) {
                        if (cont_patches[ci].ctrl_idx == cur_idx) {
                            fe_patch_jmp(st, cont_patches[ci].jmp_pc, step_pc);
                        } else {
                            cont_patches[cwi++] = cont_patches[ci];
                        }
                    }
                    cont_top = cwi;
                    if (frame.aux_reg != 0xFF) {
                        if ((frame.flags & 8) != 0) {
                            fe_emit(st, encode_insn(OP_ADD, uint(frame.aux_reg), uint(frame.aux_reg), uint(frame.aux_reg2), 0));
                        } else if ((frame.flags & 32) != 0) {
                            fe_emit(st, encode_insn(OP_ADD_IMM, uint(frame.aux_reg), uint(frame.aux_reg), 0u, -1));
                        } else {
                            fe_emit(st, encode_insn(OP_ADD_IMM, uint(frame.aux_reg), uint(frame.aux_reg), 0u, 1));
                        }
                    }
                    if ((frame.flags & 16) != 0 && frame.slot_reg != 0xFF) {
                        fe_emit(st, encode_insn(OP_ADD_IMM, uint(frame.slot_reg), uint(frame.slot_reg), 0u, 1));
                    }
                }

                int back_rel = int(frame.loop_start_pc) - int(st.pc);
                fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, back_rel));
                if (frame.kind == FE_CTRL_WHILE || frame.kind == FE_CTRL_FOR) {
                    fe_patch_jmp(st, frame.false_jmp_pc, st.pc);
                }

                uint wi = 0u;
                for (uint bi = 0u; bi < break_top; bi++) {
                    if (break_patches[bi].ctrl_idx == cur_idx) {
                        fe_patch_jmp(st, break_patches[bi].jmp_pc, st.pc);
                    } else {
                        break_patches[wi++] = break_patches[bi];
                    }
                }
                break_top = wi;
                if ((frame.flags & 2) != 0 && frame.target_reg != 0xFF && frame.slot_reg != 0xFF) {
                    fe_emit(st, encode_insn(OP_STORE64, uint(frame.slot_reg), uint(frame.target_reg), 0u, 0));
                }
                ctrl_top--;
                if (frame.expect_semi != 0 && st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) {
                    st.pos++;
                }
            } else if (frame.kind == FE_CTRL_IF) {
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_ELSE) {
                    if (if_end_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    FePatchItem ep;
                    ep.ctrl_idx = cur_idx;
                    ep.jmp_pc = st.pc;
                    if_end_patches[if_end_top++] = ep;
                    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
                    fe_patch_jmp(st, frame.false_jmp_pc, st.pc);
                    st.pos++; // consume `else`

                    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_IF) {
                        uint eif_tok = st.pos;
                        st.pos++; // consume `if`
                        uchar pre_if_locals = uchar(st.local_count);
                        uint new_false = fe_parse_cond_or_let(st, eif_tok);
                        if (st.error_code != ERR_NONE) break;
                        ctrl_stack[cur_idx].false_jmp_pc = new_false;
                        ctrl_stack[cur_idx].saved_locals = pre_if_locals;
                    } else {
                        if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                            fe_set_err(st, ERR_SYNTAX, st.pos);
                            break;
                        }
                        st.pos++; // consume `{`
                        ctrl_stack[cur_idx].kind = FE_CTRL_ELSE;
                        ctrl_stack[cur_idx].saved_locals = uchar(st.local_count);
                    }
                } else {
                    fe_patch_jmp(st, frame.false_jmp_pc, st.pc);
                    uint wi = 0u;
                    for (uint ei = 0u; ei < if_end_top; ei++) {
                        if (if_end_patches[ei].ctrl_idx == cur_idx) {
                            fe_patch_jmp(st, if_end_patches[ei].jmp_pc, st.pc);
                        } else {
                            if_end_patches[wi++] = if_end_patches[ei];
                        }
                    }
                    if_end_top = wi;
                    if ((frame.flags & 2) != 0 && frame.target_reg != 0xFF && frame.slot_reg != 0xFF) {
                        fe_emit(st, encode_insn(OP_STORE64, uint(frame.slot_reg), uint(frame.target_reg), 0u, 0));
                    }
                    ctrl_top--;
                    if (frame.expect_semi != 0 && st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) {
                        st.pos++;
                    }
                }
            } else if (frame.kind == FE_CTRL_ELSE) {
                uint wi = 0u;
                for (uint ei = 0u; ei < if_end_top; ei++) {
                    if (if_end_patches[ei].ctrl_idx == cur_idx) {
                        fe_patch_jmp(st, if_end_patches[ei].jmp_pc, st.pc);
                    } else {
                        if_end_patches[wi++] = if_end_patches[ei];
                    }
                }
                if_end_top = wi;
                if ((frame.flags & 2) != 0 && frame.target_reg != 0xFF && frame.slot_reg != 0xFF) {
                    fe_emit(st, encode_insn(OP_STORE64, uint(frame.slot_reg), uint(frame.target_reg), 0u, 0));
                }
                ctrl_top--;
                if (frame.expect_semi != 0 && st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) {
                    st.pos++;
                }
            }
            continue;
        }

        // --- `let [mut] (name | _ | (a, b, ...)) [: Type] = expr;` ---
        if (k == TOK_KW_LET) {
            uint let_tok = st.pos;
            st.pos++;

            // Tuple destructuring: `let (x, y) = expr;` / `let (mut x, mut y, _) [: Type] = expr;`
            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_LPAREN) {
                st.pos++; // consume `(`
                uint  b_hash[FE_MAX_TUPLE_ELEMS];
                uchar b_mut[FE_MAX_TUPLE_ELEMS];
                uchar b_disc[FE_MAX_TUPLE_ELEMS];
                uint  b_count = 0u;
                while (st.pos < st.end_tok && tokens[st.pos].kind != TOK_RPAREN && st.error_code == ERR_NONE) {
                    if (b_count >= FE_MAX_TUPLE_ELEMS) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    uchar bm = 0;
                    if (tokens[st.pos].kind == TOK_KW_MUT) { bm = 1; st.pos++; }
                    if (st.pos < st.end_tok && fe_is_underscore(tokens[st.pos])) {
                        b_hash[b_count] = 0u;
                        b_mut[b_count] = 0;
                        b_disc[b_count] = 1;
                        b_count++;
                        st.pos++;
                    } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_IDENT) {
                        b_hash[b_count] = tokens[st.pos].data;
                        b_mut[b_count] = bm;
                        b_disc[b_count] = 0;
                        b_count++;
                        st.pos++;
                    } else {
                        fe_set_err(st, ERR_SYNTAX, st.pos);
                        break;
                    }
                    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                }
                if (st.error_code != ERR_NONE) break;
                if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_RPAREN) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                st.pos++; // consume `)`

                TypeDesc annot_ty = fe_ty_unknown();
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COLON) {
                    st.pos++;
                    uint terr = ERR_NONE;
                    annot_ty = fe_parse_type(
                        tokens, st.pos, st.end_tok,
                        struct_sym_hashes, struct_sym_ids, params.struct_sym_mask,
                        enum_sym_hashes, enum_sym_ids, params.enum_sym_mask,
                        consts, const_sym_hashes, const_sym_ids, params.const_sym_mask,
                        st.self_ty, terr
                    );
                    if (terr != ERR_NONE) { fe_set_err(st, terr, st.pos); break; }
                }
                if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_EQ) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                st.pos++; // consume `=`

                FeVal rhs = fe_parse_expr(st, false);
                if (st.error_code != ERR_NONE) break;
                TypeDesc final_ty = rhs.ty;
                if (annot_ty.kind != FE_TY_UNKNOWN) {
                    if (!fe_check_assignable(annot_ty, rhs.ty, final_ty)) {
                        fe_set_err(st, ERR_TYPE_MISMATCH, let_tok);
                        break;
                    }
                    final_ty = annot_ty;
                }
                if (final_ty.kind != FE_TY_TUPLE || final_ty.len != b_count) {
                    fe_set_err(st, (final_ty.kind == FE_TY_TUPLE) ? ERR_ARITY_MISMATCH : ERR_TYPE_MISMATCH, let_tok);
                    break;
                }

                // Keep tuple pointer safely above all newly bound locals!
                uint safe_tup_slot = max(st.temp_top, st.local_count + b_count);
                if (safe_tup_slot >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, let_tok); break; }
                uchar r_tup = uchar(safe_tup_slot);
                if (rhs.reg != r_tup) {
                    fe_emit(st, encode_insn(OP_MOV, uint(r_tup), uint(rhs.reg), 0u, 0));
                }
                st.temp_top = safe_tup_slot + 1u;
                if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;

                for (uint bi = 0u; bi < b_count && st.error_code == ERR_NONE; bi++) {
                    if (b_disc[bi] != 0) continue;
                    if (st.local_count >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, let_tok); break; }
                    uint li = st.local_count++;
                    uchar lreg = uchar(li);
                    TypeDesc ety = fe_tuple_elem_ty(final_ty, bi);
                    uint eoff = fe_tuple_elem_offset(final_ty, bi, structs, enums);
                    st.local_hash[li] = b_hash[bi];
                    st.local_reg[li] = lreg;
                    st.local_mut[li] = b_mut[bi];
                    st.local_in_mem[li] = 0;
                    st.local_tv[li] = fe_uf_new(st, ety);
                    if (st.local_count > st.max_regs) st.max_regs = st.local_count;

                    if (fe_ty_is_aggregate(ety)) {
                        uint esz = fe_type_byte_size(ety, structs, enums);
                        fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, int(esz)));
                        fe_emit_memcpy_qwords(st, lreg, 0u, r_tup, eoff, esz);
                    } else if (fe_is_addr_taken(st, b_hash[bi])) {
                        uchar tmp = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(r_tup), 0u, int(eoff)));
                        fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
                        fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(tmp), 0u, 0));
                        st.local_in_mem[li] = 1;
                        st.temp_top = safe_tup_slot + 1u;
                    } else {
                        fe_emit(st, encode_insn(OP_LOAD64, uint(lreg), uint(r_tup), 0u, int(eoff)));
                    }
                }
                st.temp_top = st.local_count;
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) st.pos++;
                continue;
            }

            // Struct & tuple-struct destructuring: `let Point { x, y: mut py, .. } = expr;` / `let Color(r, g, b) = expr;`
            if (st.pos + 1u < st.end_tok &&
                (tokens[st.pos].kind == TOK_IDENT || tokens[st.pos].kind == TOK_KW_SELF_TY) &&
                (tokens[st.pos + 1u].kind == TOK_LBRACE || tokens[st.pos + 1u].kind == TOK_LPAREN)) {
                uint pat_tok = st.pos;
                uint psid = (tokens[st.pos].kind == TOK_KW_SELF_TY)
                    ? ((st.self_ty.kind == FE_TY_STRUCT) ? st.self_ty.id : 0xFFFFFFFFu)
                    : fe_sym_lookup(struct_sym_hashes, struct_sym_ids, params.struct_sym_mask, tokens[st.pos].data);
                if (psid == 0xFFFFFFFFu) { fe_set_err(st, ERR_UNKNOWN_TYPE, pat_tok); break; }
                StructDef sdef = structs[psid];
                uint delim = tokens[st.pos + 1u].kind;
                st.pos += 2u; // consume `Name` + `{` or `(`

                uint  b_hash[16];
                uchar b_mut[16];
                uint  b_off[16];
                TypeDesc b_ty[16];
                uint  b_count = 0u;

                if (delim == TOK_LBRACE) {
                    while (st.pos < st.end_tok && tokens[st.pos].kind != TOK_RBRACE && st.error_code == ERR_NONE) {
                        if (tokens[st.pos].kind == TOK_DOT_DOT) {
                            st.pos++;
                            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                            break;
                        }
                        uchar sh_mut = 0;
                        if (tokens[st.pos].kind == TOK_KW_MUT) { sh_mut = 1; st.pos++; }
                        if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_IDENT) {
                            fe_set_err(st, ERR_SYNTAX, st.pos);
                            break;
                        }
                        uint fhash = tokens[st.pos].data;
                        uint fidx = 0xFFFFFFFFu;
                        for (uint fi = 0u; fi < sdef.field_count; fi++) {
                            if (fields[sdef.field_start + fi].name_hash == fhash) {
                                fidx = sdef.field_start + fi;
                                break;
                            }
                        }
                        if (fidx == 0xFFFFFFFFu) { fe_set_err(st, ERR_UNKNOWN_FIELD, st.pos); break; }
                        FieldDef fdef = fields[fidx];
                        st.pos++;
                        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COLON) {
                            st.pos++; // consume `:`
                            uchar bm = 0;
                            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) { bm = 1; st.pos++; }
                            if (st.pos < st.end_tok && fe_is_underscore(tokens[st.pos])) {
                                st.pos++;
                            } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_IDENT) {
                                if (b_count >= 16u) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                                b_hash[b_count] = tokens[st.pos].data;
                                b_mut[b_count] = bm;
                                b_off[b_count] = fdef.byte_offset;
                                b_ty[b_count] = fdef.ty;
                                b_count++;
                                st.pos++;
                            } else {
                                fe_set_err(st, ERR_SYNTAX, st.pos);
                                break;
                            }
                        } else {
                            if (b_count >= 16u) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                            b_hash[b_count] = fhash;
                            b_mut[b_count] = sh_mut;
                            b_off[b_count] = fdef.byte_offset;
                            b_ty[b_count] = fdef.ty;
                            b_count++;
                        }
                        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                    }
                    if (st.error_code != ERR_NONE) break;
                    if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_RBRACE) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    st.pos++; // consume `}`
                } else {
                    uint fpos = 0u;
                    bool saw_rest = false;
                    while (st.pos < st.end_tok && tokens[st.pos].kind != TOK_RPAREN && st.error_code == ERR_NONE) {
                        if (tokens[st.pos].kind == TOK_DOT_DOT) {
                            saw_rest = true;
                            st.pos++;
                            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                            break;
                        }
                        if (fpos >= sdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                        FieldDef fdef = fields[sdef.field_start + fpos];
                        uchar bm = 0;
                        if (tokens[st.pos].kind == TOK_KW_MUT) { bm = 1; st.pos++; }
                        if (st.pos < st.end_tok && fe_is_underscore(tokens[st.pos])) {
                            st.pos++;
                        } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_IDENT) {
                            if (b_count >= 16u) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                            b_hash[b_count] = tokens[st.pos].data;
                            b_mut[b_count] = bm;
                            b_off[b_count] = fdef.byte_offset;
                            b_ty[b_count] = fdef.ty;
                            b_count++;
                            st.pos++;
                        } else {
                            fe_set_err(st, ERR_SYNTAX, st.pos);
                            break;
                        }
                        fpos++;
                        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                    }
                    if (st.error_code != ERR_NONE) break;
                    if (!saw_rest && fpos != sdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, pat_tok); break; }
                    if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_RPAREN) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                    st.pos++; // consume `)`
                }

                TypeDesc annot_ty = fe_ty_unknown();
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COLON) {
                    st.pos++;
                    uint terr = ERR_NONE;
                    annot_ty = fe_parse_type(
                        tokens, st.pos, st.end_tok,
                        struct_sym_hashes, struct_sym_ids, params.struct_sym_mask,
                        enum_sym_hashes, enum_sym_ids, params.enum_sym_mask,
                        consts, const_sym_hashes, const_sym_ids, params.const_sym_mask,
                        st.self_ty, terr
                    );
                    if (terr != ERR_NONE) { fe_set_err(st, terr, st.pos); break; }
                }
                if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_EQ) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                st.pos++; // consume `=`

                FeVal rhs = fe_parse_expr(st, false);
                if (st.error_code != ERR_NONE) break;
                TypeDesc final_ty = rhs.ty;
                if (final_ty.kind == FE_TY_REF) final_ty = fe_ty_deref(final_ty);
                if (annot_ty.kind != FE_TY_UNKNOWN) {
                    TypeDesc at = (annot_ty.kind == FE_TY_REF) ? fe_ty_deref(annot_ty) : annot_ty;
                    if (at.kind != FE_TY_STRUCT || at.id != psid) { fe_set_err(st, ERR_TYPE_MISMATCH, let_tok); break; }
                }
                if (final_ty.kind != FE_TY_STRUCT || final_ty.id != psid) {
                    fe_set_err(st, ERR_TYPE_MISMATCH, let_tok);
                    break;
                }

                uint safe_src_slot = max(st.temp_top, st.local_count + b_count);
                if (safe_src_slot >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, let_tok); break; }
                uchar r_src = uchar(safe_src_slot);
                if (rhs.reg != r_src) {
                    fe_emit(st, encode_insn(OP_MOV, uint(r_src), uint(rhs.reg), 0u, 0));
                }
                st.temp_top = safe_src_slot + 1u;
                if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;

                for (uint bi = 0u; bi < b_count && st.error_code == ERR_NONE; bi++) {
                    if (st.local_count >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, let_tok); break; }
                    uint li = st.local_count++;
                    uchar lreg = uchar(li);
                    TypeDesc fty = b_ty[bi];
                    st.local_hash[li] = b_hash[bi];
                    st.local_reg[li] = lreg;
                    st.local_mut[li] = b_mut[bi];
                    st.local_in_mem[li] = 0;
                    st.local_tv[li] = fe_uf_new(st, fty);
                    if (st.local_count > st.max_regs) st.max_regs = st.local_count;

                    if (fe_ty_is_aggregate(fty)) {
                        uint fsz = fe_type_byte_size(fty, structs, enums);
                        fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, int(fsz)));
                        fe_emit_memcpy_qwords(st, lreg, 0u, r_src, b_off[bi], fsz);
                    } else if (fe_is_addr_taken(st, b_hash[bi])) {
                        uchar tmp = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(r_src), 0u, int(b_off[bi])));
                        fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
                        fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(tmp), 0u, 0));
                        st.local_in_mem[li] = 1;
                        st.temp_top = safe_src_slot + 1u;
                    } else {
                        fe_emit(st, encode_insn(OP_LOAD64, uint(lreg), uint(r_src), 0u, int(b_off[bi])));
                    }
                }
                st.temp_top = st.local_count;
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) st.pos++;
                continue;
            }

            uchar is_mut = 0;
            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) {
                is_mut = 1;
                st.pos++;
            }
            bool is_discard = false;
            uint var_hash = 0u;
            if (st.pos < st.end_tok && fe_is_underscore(tokens[st.pos])) {
                is_discard = true;
                st.pos++;
            } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_IDENT) {
                var_hash = tokens[st.pos].data;
                st.pos++;
            } else {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                break;
            }

            TypeDesc annot_ty = fe_ty_unknown();
            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COLON) {
                st.pos++;
                uint terr = ERR_NONE;
                annot_ty = fe_parse_type(
                    tokens, st.pos, st.end_tok,
                    struct_sym_hashes, struct_sym_ids, params.struct_sym_mask,
                    enum_sym_hashes, enum_sym_ids, params.enum_sym_mask,
                    consts, const_sym_hashes, const_sym_ids, params.const_sym_mask,
                    st.self_ty, terr
                );
                if (terr != ERR_NONE) { fe_set_err(st, terr, st.pos); break; }
            }

            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_EQ) {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            st.pos++; // consume `=`

            // Closure definition: `let f = |x: i64| expr;` / `let f = |a: i64, b: i64| { ... };` / `let f = || expr;`
            if (st.pos < st.end_tok && (tokens[st.pos].kind == TOK_PIPE || tokens[st.pos].kind == TOK_PIPE_PIPE)) {
                if (st.closure_count >= FE_MAX_CLOSURES) {
                    fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
                    break;
                }
                FeClosureDef cl;
                cl.name_hash = is_discard ? 0u : var_hash;
                cl.param_count = 0u;
                for (uint pi = 0u; pi < FE_MAX_CLOSURE_PARAMS; pi++) {
                    cl.param_hashes[pi] = 0u;
                    cl.param_mut[pi] = 0;
                    cl.param_tys[pi] = fe_ty_unknown();
                }
                cl.ret_ty = fe_ty_unknown();

                if (tokens[st.pos].kind == TOK_PIPE_PIPE) {
                    st.pos++; // consume `||`
                } else {
                    st.pos++; // consume `|`
                    while (st.pos < st.end_tok && tokens[st.pos].kind != TOK_PIPE && st.error_code == ERR_NONE) {
                        if (cl.param_count >= FE_MAX_CLOSURE_PARAMS) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                        uchar pmut = 0;
                        if (tokens[st.pos].kind == TOK_KW_MUT) { pmut = 1; st.pos++; }
                        uint phash = 0u;
                        if (st.pos < st.end_tok && fe_is_underscore(tokens[st.pos])) {
                            phash = 0u;
                            st.pos++;
                        } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_IDENT) {
                            phash = tokens[st.pos].data;
                            st.pos++;
                        } else {
                            fe_set_err(st, ERR_SYNTAX, st.pos);
                            break;
                        }
                        TypeDesc pty = fe_ty_unknown();
                        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COLON) {
                            st.pos++;
                            uint perr = ERR_NONE;
                            pty = fe_parse_type(
                                tokens, st.pos, st.end_tok,
                                struct_sym_hashes, struct_sym_ids, params.struct_sym_mask,
                                enum_sym_hashes, enum_sym_ids, params.enum_sym_mask,
                                consts, const_sym_hashes, const_sym_ids, params.const_sym_mask,
                                st.self_ty, perr
                            );
                            if (perr != ERR_NONE) { fe_set_err(st, perr, st.pos); break; }
                        }
                        uint ci = cl.param_count++;
                        cl.param_hashes[ci] = phash;
                        cl.param_mut[ci] = pmut;
                        cl.param_tys[ci] = pty;
                        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                    }
                    if (st.error_code != ERR_NONE) break;
                    if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_PIPE) {
                        fe_set_err(st, ERR_SYNTAX, st.pos);
                        break;
                    }
                    st.pos++; // consume `|`
                }

                // Optional explicit closure return type `-> Type`
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_ARROW) {
                    st.pos++;
                    uint rerr = ERR_NONE;
                    cl.ret_ty = fe_parse_type(
                        tokens, st.pos, st.end_tok,
                        struct_sym_hashes, struct_sym_ids, params.struct_sym_mask,
                        enum_sym_hashes, enum_sym_ids, params.enum_sym_mask,
                        consts, const_sym_hashes, const_sym_ids, params.const_sym_mask,
                        st.self_ty, rerr
                    );
                    if (rerr != ERR_NONE) { fe_set_err(st, rerr, st.pos); break; }
                }

                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_LBRACE) {
                    uint lb = st.pos;
                    uint q = lb + 1u;
                    uint bdepth = 1u;
                    bool has_stmt = false;
                    while (q < st.end_tok && bdepth > 0u) {
                        uint qk = tokens[q].kind;
                        if (qk == TOK_LBRACE) { bdepth++; has_stmt = true; }
                        else if (qk == TOK_RBRACE) { bdepth--; if (bdepth == 0u) break; }
                        else if (bdepth == 1u &&
                                 (qk == TOK_SEMI || qk == TOK_KW_LET || qk == TOK_KW_IF || qk == TOK_KW_WHILE ||
                                  qk == TOK_KW_LOOP || qk == TOK_KW_FOR || qk == TOK_KW_MATCH || qk == TOK_KW_RETURN ||
                                  (qk >= TOK_EQ && qk <= TOK_SHR_EQ))) {
                            has_stmt = true;
                        }
                        q++;
                    }
                    if (bdepth != 0u || q >= st.end_tok) {
                        fe_set_err(st, ERR_SYNTAX, lb);
                        break;
                    }
                    if (!has_stmt && (q > lb + 1u)) {
                        // Single-expression block `|x| { x * 2 }`: treat as inline expression closure!
                        cl.is_block = 0u;
                        cl.body_start = lb + 1u;
                        cl.body_end = q;
                    } else {
                        cl.is_block = 1u;
                        cl.body_start = lb + 1u;
                        cl.body_end = q + 1u; // include closing `}`
                    }
                    st.pos = q + 1u;
                } else {
                    // Single-expression closure body `|x| expr`
                    cl.is_block = 0u;
                    cl.body_start = st.pos;
                    uint q = st.pos;
                    uint pdepth = 0u;
                    while (q < st.end_tok) {
                        uint qk = tokens[q].kind;
                        if (qk == TOK_LPAREN || qk == TOK_LBRACKET || qk == TOK_LBRACE) pdepth++;
                        else if (qk == TOK_RPAREN || qk == TOK_RBRACKET || qk == TOK_RBRACE) {
                            if (pdepth == 0u) break;
                            pdepth--;
                        } else if (pdepth == 0u && qk == TOK_SEMI) {
                            break;
                        }
                        q++;
                    }
                    cl.body_end = q;
                    st.pos = q;
                }
                if (!is_discard) {
                    st.closures[st.closure_count++] = cl;
                }
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) st.pos++;
                continue;
            }

            // `let x = if [let] ... { ... } else { ... };`
            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_IF) {
                if (st.local_count >= FE_MAX_LOCALS || ctrl_top >= FE_MAX_CTRL_STACK) {
                    fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
                    break;
                }
                uint li = st.local_count++;
                uchar lreg = uchar(li);
                uchar ltv = fe_uf_new(st, annot_ty);
                st.local_hash[li] = is_discard ? 0u : var_hash;
                st.local_reg[li] = lreg;
                st.local_mut[li] = is_mut;
                st.local_in_mem[li] = 0;
                st.local_tv[li] = ltv;

                uchar target_r = lreg;
                uchar slot_r = 0xFF;
                uchar cflags = 0;
                if (!is_discard && fe_is_addr_taken(st, var_hash) && !fe_ty_is_aggregate(annot_ty)) {
                    fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
                    st.local_in_mem[li] = 1;
                    if (st.local_count < FE_MAX_LOCALS) {
                        uint ti = st.local_count++;
                        st.local_hash[ti] = 0u;
                        st.local_reg[ti] = uchar(ti);
                        st.local_mut[ti] = 0;
                        st.local_in_mem[ti] = 0;
                        st.local_tv[ti] = 0xFF;
                        target_r = uchar(ti);
                        slot_r = lreg;
                        cflags = 2;
                    }
                }
                uchar pre_if_locals = uchar(st.local_count);
                st.temp_top = st.local_count;
                if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;

                uint if_tok = st.pos;
                st.pos++; // consume `if`
                uint false_jmp = fe_parse_cond_or_let(st, if_tok);
                if (st.error_code != ERR_NONE) break;

                FeCtrlFrame cf;
                cf.kind = FE_CTRL_IF;
                cf.saved_locals = pre_if_locals;
                cf.is_tail = 0;
                cf.target_reg = target_r;
                cf.target_tv = ltv;
                cf.expect_semi = 1;
                cf.aux_reg = 0;
                cf.aux_reg2 = 0xFF;
                cf.slot_reg = slot_r;
                cf.flags = cflags;
                cf.loop_start_pc = 0u;
                cf.false_jmp_pc = false_jmp;
                cf.aux_u32 = 0u;
                cf.aux_u32_2 = 0u;
                cf.covered_mask = 0u;
                ctrl_stack[ctrl_top++] = cf;
                continue;
            }

            // `let x = match scrut { ... };`
            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MATCH) {
                if (st.local_count + 3u >= FE_MAX_LOCALS || ctrl_top >= FE_MAX_CTRL_STACK) {
                    fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
                    break;
                }
                uint li = st.local_count++;
                uchar lreg = uchar(li);
                uchar ltv = fe_uf_new(st, annot_ty);
                st.local_hash[li] = is_discard ? 0u : var_hash;
                st.local_reg[li] = lreg;
                st.local_mut[li] = is_mut;
                st.local_in_mem[li] = 0;
                st.local_tv[li] = ltv;

                uchar target_r = lreg;
                uchar slot_r = 0xFF;
                uchar cflags = 0;
                if (!is_discard && fe_is_addr_taken(st, var_hash) && !fe_ty_is_aggregate(annot_ty)) {
                    fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
                    st.local_in_mem[li] = 1;
                    uint ti = st.local_count++;
                    st.local_hash[ti] = 0u;
                    st.local_reg[ti] = uchar(ti);
                    st.local_mut[ti] = 0;
                    st.local_in_mem[ti] = 0;
                    st.local_tv[ti] = 0xFF;
                    target_r = uchar(ti);
                    slot_r = lreg;
                    cflags = 2;
                }
                uchar saved_after_let = uchar(st.local_count);
                st.temp_top = st.local_count;
                if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;

                st.pos++; // consume `match`
                FeVal scrut = fe_parse_expr(st, true);
                if (st.error_code != ERR_NONE) break;
                if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                st.pos++; // consume `{`

                // Auto-deref reference scrutinee (`match self` inside `impl Enum`!)
                TypeDesc scrut_ty = scrut.ty;
                uchar scrut_val_reg = scrut.reg;
                if (scrut_ty.kind == FE_TY_REF) {
                    TypeDesc inner = fe_ty_deref(scrut_ty);
                    if (!fe_ty_is_aggregate(inner)) {
                        uchar tmp = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(scrut_val_reg), 0u, 0));
                        scrut_val_reg = tmp;
                    }
                    scrut_ty = inner;
                }

                // Store scrutinee (+ tag if enum) in hidden local slots
                uint si = st.local_count++;
                uchar r_scrut = uchar(si);
                st.local_hash[si] = 0u;
                st.local_reg[si] = r_scrut;
                st.local_mut[si] = 0;
                st.local_in_mem[si] = 0;
                st.local_tv[si] = fe_uf_new(st, scrut_ty);
                if (scrut_val_reg != r_scrut) {
                    fe_emit(st, encode_insn(OP_MOV, uint(r_scrut), uint(scrut_val_reg), 0u, 0));
                }

                uchar r_tag = r_scrut;
                if (scrut_ty.kind == FE_TY_ENUM) {
                    uint ti = st.local_count++;
                    r_tag = uchar(ti);
                    st.local_hash[ti] = 0u;
                    st.local_reg[ti] = r_tag;
                    st.local_mut[ti] = 0;
                    st.local_in_mem[ti] = 0;
                    st.local_tv[ti] = 0xFF;
                    fe_emit(st, encode_insn(OP_LOAD64, uint(r_tag), uint(r_scrut), 0u, 0));
                }
                if (st.local_count > st.max_regs) st.max_regs = st.local_count;
                st.temp_top = st.local_count;

                FeCtrlFrame mf;
                mf.kind = FE_CTRL_MATCH;
                mf.saved_locals = saved_after_let;
                mf.is_tail = 0;
                mf.target_reg = target_r;
                mf.target_tv = ltv;
                mf.expect_semi = 1;
                mf.aux_reg = r_scrut;
                mf.aux_reg2 = r_tag;
                mf.slot_reg = slot_r;
                mf.flags = cflags;
                mf.loop_start_pc = 0u;
                mf.false_jmp_pc = 0xFFFFFFFFu;
                mf.aux_u32 = scrut_ty.kind;
                mf.aux_u32_2 = scrut_ty.id;
                mf.covered_mask = 0u;
                ctrl_stack[ctrl_top++] = mf;
                continue;
            }

            // `let x = block_closure(args...);`
            if (st.pos + 1u < st.end_tok && tokens[st.pos].kind == TOK_IDENT &&
                tokens[st.pos + 1u].kind == TOK_LPAREN &&
                fe_find_closure(st, tokens[st.pos].data) >= 0 &&
                st.closures[fe_find_closure(st, tokens[st.pos].data)].is_block != 0u) {
                if (st.local_count + 2u >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                uint saved_lc = st.local_count;
                uint li = st.local_count++;
                uchar lreg = uchar(li);
                uchar ltv = fe_uf_new(st, annot_ty);
                st.local_hash[li] = is_discard ? 0u : var_hash;
                st.local_reg[li] = lreg;
                st.local_mut[li] = is_mut;
                st.local_in_mem[li] = 0;
                st.local_tv[li] = ltv;
                uchar target_r = lreg;
                uchar slot_r = 0xFF;
                uchar cflags = 0;
                if (!is_discard && fe_is_addr_taken(st, var_hash) && !fe_ty_is_aggregate(annot_ty)) {
                    fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
                    st.local_in_mem[li] = 1;
                    uint ti = st.local_count++;
                    st.local_hash[ti] = 0u; st.local_reg[ti] = uchar(ti);
                    st.local_mut[ti] = 0; st.local_in_mem[ti] = 0; st.local_tv[ti] = 0xFF;
                    target_r = uchar(ti); slot_r = lreg; cflags = 2;
                }
                if (fe_try_enter_block_closure(st, ctrl_stack, ctrl_top, target_r, ltv, 0, 1, slot_r, cflags)) {
                    continue;
                }
                st.local_count = saved_lc;
            }

            // `let [mut] x [: T] = { ...; tail_expr };` (block expression, e.g. `vec![...]`, `dbg!(...)`)
            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_LBRACE) {
                if (st.local_count + 2u >= FE_MAX_LOCALS || ctrl_top >= FE_MAX_CTRL_STACK) {
                    fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
                    break;
                }
                uint li = st.local_count++;
                uchar lreg = uchar(li);
                uchar ltv = fe_uf_new(st, annot_ty);
                st.local_hash[li] = is_discard ? 0u : var_hash;
                st.local_reg[li] = lreg;
                st.local_mut[li] = is_mut;
                st.local_in_mem[li] = 0;
                st.local_tv[li] = ltv;
                uchar target_r = lreg;
                uchar slot_r = 0xFF;
                uchar cflags = 0;
                if (!is_discard && fe_is_addr_taken(st, var_hash) && !fe_ty_is_aggregate(annot_ty)) {
                    fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
                    st.local_in_mem[li] = 1;
                    uint ti = st.local_count++;
                    st.local_hash[ti] = 0u; st.local_reg[ti] = uchar(ti);
                    st.local_mut[ti] = 0; st.local_in_mem[ti] = 0; st.local_tv[ti] = 0xFF;
                    target_r = uchar(ti); slot_r = lreg; cflags = 2;
                }
                if (st.local_count > st.max_regs) st.max_regs = st.local_count;
                st.temp_top = st.local_count;
                st.pos++; // consume `{`
                FeCtrlFrame bf;
                bf.kind = FE_CTRL_BLOCK;
                bf.saved_locals = uchar(st.local_count);
                bf.is_tail = 0;
                bf.target_reg = target_r;
                bf.target_tv = ltv;
                bf.expect_semi = 1;
                bf.aux_reg = 0; bf.aux_reg2 = 0xFF; bf.slot_reg = slot_r; bf.flags = cflags;
                bf.loop_start_pc = 0u; bf.false_jmp_pc = 0u;
                bf.aux_u32 = 0u; bf.aux_u32_2 = 0u; bf.covered_mask = 0u;
                ctrl_stack[ctrl_top++] = bf;
                continue;
            }

            // `let [mut] x [: T] = ['lbl:] loop { ... break val; };`
            bool is_labeled_let_loop = (st.pos + 3u < st.end_tok &&
                tokens[st.pos].kind == TOK_APOSTROPHE &&
                tokens[st.pos + 1u].kind == TOK_IDENT &&
                tokens[st.pos + 2u].kind == TOK_COLON &&
                tokens[st.pos + 3u].kind == TOK_KW_LOOP);
            if (is_labeled_let_loop || (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_LOOP)) {
                uint let_loop_lbl = 0u;
                if (is_labeled_let_loop) {
                    let_loop_lbl = tokens[st.pos + 1u].data;
                    st.pos += 3u;
                }
                if (st.local_count + 2u >= FE_MAX_LOCALS || ctrl_top >= FE_MAX_CTRL_STACK) {
                    fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
                    break;
                }
                uint li = st.local_count++;
                uchar lreg = uchar(li);
                uchar ltv = fe_uf_new(st, annot_ty);
                st.local_hash[li] = is_discard ? 0u : var_hash;
                st.local_reg[li] = lreg;
                st.local_mut[li] = is_mut;
                st.local_in_mem[li] = 0;
                st.local_tv[li] = ltv;
                uchar target_r = lreg;
                uchar slot_r = 0xFF;
                uchar cflags = 0;
                if (!is_discard && fe_is_addr_taken(st, var_hash) && !fe_ty_is_aggregate(annot_ty)) {
                    fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
                    st.local_in_mem[li] = 1;
                    uint ti = st.local_count++;
                    st.local_hash[ti] = 0u; st.local_reg[ti] = uchar(ti);
                    st.local_mut[ti] = 0; st.local_in_mem[ti] = 0; st.local_tv[ti] = 0xFF;
                    target_r = uchar(ti); slot_r = lreg; cflags = 2;
                }
                if (st.local_count > st.max_regs) st.max_regs = st.local_count;
                st.temp_top = st.local_count;
                st.pos++; // consume `loop`
                if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                st.pos++; // consume `{`
                FeCtrlFrame lf;
                lf.kind = FE_CTRL_LOOP;
                lf.saved_locals = uchar(st.local_count);
                lf.is_tail = 0;
                lf.target_reg = target_r;
                lf.target_tv = ltv;
                lf.expect_semi = 1;
                lf.aux_reg = 0; lf.aux_reg2 = 0xFF; lf.slot_reg = slot_r; lf.flags = cflags;
                lf.loop_start_pc = st.pc; lf.false_jmp_pc = 0u;
                lf.aux_u32 = 0u; lf.aux_u32_2 = 0u; lf.covered_mask = let_loop_lbl;
                ctrl_stack[ctrl_top++] = lf;
                continue;
            }

            // Standard `let [mut] x [: T] = expr;`
            st.hint_ty = annot_ty;
            FeVal rhs = fe_parse_expr(st, false);
            st.hint_ty = fe_ty_unknown();
            if (st.error_code != ERR_NONE) break;

            TypeDesc final_ty = rhs.ty;
            if (annot_ty.kind != FE_TY_UNKNOWN) {
                if (!fe_check_assignable(annot_ty, rhs.ty, final_ty)) {
                    if (fe_is_mut_mismatch(annot_ty, rhs.ty)) {
                        fe_set_err(st, ERR_IMMUTABLE_ASSIGN, let_tok);
                    } else {
                        fe_set_err(st, ERR_TYPE_MISMATCH, let_tok);
                    }
                    break;
                }
                rhs = fe_coerce_to_slice(st, annot_ty, rhs, st.temp_top);
                final_ty = annot_ty;
            }

            if (!is_discard) {
                if (st.local_count >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                uint li = st.local_count++;
                uchar lreg = uchar(li);
                uchar ltv = fe_uf_new(st, final_ty);
                if (rhs.tv != 0xFF && annot_ty.kind == FE_TY_UNKNOWN) {
                    fe_uf_union(st, ltv, rhs.tv, let_tok);
                }
                st.local_hash[li] = var_hash;
                st.local_reg[li] = lreg;
                st.local_mut[li] = is_mut;
                st.local_in_mem[li] = 0;
                st.local_tv[li] = ltv;
                if (st.local_count > st.max_regs) st.max_regs = st.local_count;
                if (st.temp_top < st.local_count) st.temp_top = st.local_count;

                if (fe_ty_is_aggregate(final_ty)) {
                    if (rhs.is_fresh == 0) {
                        uint sz = fe_type_byte_size(final_ty, structs, enums);
                        uchar src_r = rhs.reg;
                        if (src_r == lreg) {
                            src_r = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_MOV, uint(src_r), uint(lreg), 0u, 0));
                        }
                        fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, int(sz)));
                        fe_emit_memcpy_qwords(st, lreg, 0u, src_r, 0u, sz);
                    } else if (rhs.reg != lreg) {
                        fe_emit(st, encode_insn(OP_MOV, uint(lreg), uint(rhs.reg), 0u, 0));
                    }
                } else if (fe_is_addr_taken(st, var_hash)) {
                    // Spill scalar local to stack slot so `&x` / `&mut x` returns a real pointer!
                    uchar val_copy = rhs.reg;
                    if (val_copy == lreg) {
                        val_copy = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_MOV, uint(val_copy), uint(lreg), 0u, 0));
                    }
                    fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
                    fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(val_copy), 0u, 0));
                    st.local_in_mem[li] = 1;
                } else {
                    if (rhs.reg != lreg) {
                        fe_emit(st, encode_insn(OP_MOV, uint(lreg), uint(rhs.reg), 0u, 0));
                    }
                }
            }

            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) st.pos++;
            continue;
        }

        // --- `return [expr];` ---
        if (k == TOK_KW_RETURN) {
            uint ret_tok = st.pos;
            st.pos++;

            // Check if returning from inside an inline block-body closure!
            int cl_ctrl_idx = -1;
            for (uint ci = 0u; ci < ctrl_top; ci++) {
                if (ctrl_stack[ci].kind == FE_CTRL_CLOSURE_INLINE) cl_ctrl_idx = int(ci);
            }

            if (st.pos < st.end_tok && (tokens[st.pos].kind == TOK_SEMI || tokens[st.pos].kind == TOK_RBRACE)) {
                if (cl_ctrl_idx >= 0) {
                    if (if_end_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, ret_tok); break; }
                    FePatchItem ep;
                    ep.ctrl_idx = uint(cl_ctrl_idx);
                    ep.jmp_pc = st.pc;
                    if_end_patches[if_end_top++] = ep;
                    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
                } else {
                    fe_emit(st, encode_insn(OP_RET_VOID, 0u, 0u, 0u, 0));
                }
                if (tokens[st.pos].kind == TOK_SEMI) st.pos++;
            } else if (cl_ctrl_idx < 0 && st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_IF) {
                uint if_tok = st.pos;
                st.pos++; // consume `if`
                uchar pre_if_locals = uchar(st.local_count);
                uint false_jmp = fe_parse_cond_or_let(st, if_tok);
                if (st.error_code != ERR_NONE) break;
                if (ctrl_top >= FE_MAX_CTRL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                FeCtrlFrame cf;
                cf.kind = FE_CTRL_IF;
                cf.saved_locals = pre_if_locals;
                cf.is_tail = 1;
                cf.target_reg = 0xFF;
                cf.target_tv = 0xFF;
                cf.expect_semi = 1;
                cf.aux_reg = 0; cf.aux_reg2 = 0xFF; cf.slot_reg = 0xFF; cf.flags = 0;
                cf.loop_start_pc = 0u; cf.false_jmp_pc = false_jmp;
                cf.aux_u32 = 0u; cf.aux_u32_2 = 0u; cf.covered_mask = 0u;
                ctrl_stack[ctrl_top++] = cf;
            } else if (cl_ctrl_idx < 0 && st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MATCH) {
                st.pos++; // consume `match`
                FeVal scrut = fe_parse_expr(st, true);
                if (st.error_code != ERR_NONE) break;
                if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                st.pos++; // consume `{`
                if (st.local_count + 2u >= FE_MAX_LOCALS || ctrl_top >= FE_MAX_CTRL_STACK) {
                    fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
                    break;
                }
                uchar saved_locals = uchar(st.local_count);
                TypeDesc scrut_ty = scrut.ty;
                uchar scrut_val_reg = scrut.reg;
                if (scrut_ty.kind == FE_TY_REF) {
                    TypeDesc inner = fe_ty_deref(scrut_ty);
                    if (!fe_ty_is_aggregate(inner)) {
                        uchar tmp = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(scrut_val_reg), 0u, 0));
                        scrut_val_reg = tmp;
                    }
                    scrut_ty = inner;
                }
                uint si = st.local_count++;
                uchar r_scrut = uchar(si);
                st.local_hash[si] = 0u; st.local_reg[si] = r_scrut;
                st.local_mut[si] = 0; st.local_in_mem[si] = 0; st.local_tv[si] = fe_uf_new(st, scrut_ty);
                if (scrut_val_reg != r_scrut) {
                    fe_emit(st, encode_insn(OP_MOV, uint(r_scrut), uint(scrut_val_reg), 0u, 0));
                }
                uchar r_tag = r_scrut;
                if (scrut_ty.kind == FE_TY_ENUM) {
                    uint ti = st.local_count++;
                    r_tag = uchar(ti);
                    st.local_hash[ti] = 0u; st.local_reg[ti] = r_tag;
                    st.local_mut[ti] = 0; st.local_in_mem[ti] = 0; st.local_tv[ti] = 0xFF;
                    fe_emit(st, encode_insn(OP_LOAD64, uint(r_tag), uint(r_scrut), 0u, 0));
                }
                if (st.local_count > st.max_regs) st.max_regs = st.local_count;
                st.temp_top = st.local_count;
                FeCtrlFrame mf;
                mf.kind = FE_CTRL_MATCH;
                mf.saved_locals = saved_locals;
                mf.is_tail = 1;
                mf.target_reg = 0xFF;
                mf.target_tv = 0xFF;
                mf.expect_semi = 1;
                mf.aux_reg = r_scrut;
                mf.aux_reg2 = r_tag;
                mf.slot_reg = 0xFF;
                mf.flags = 0;
                mf.loop_start_pc = 0u;
                mf.false_jmp_pc = 0xFFFFFFFFu;
                mf.aux_u32 = scrut_ty.kind;
                mf.aux_u32_2 = scrut_ty.id;
                mf.covered_mask = 0u;
                ctrl_stack[ctrl_top++] = mf;
            } else if (cl_ctrl_idx < 0 &&
                       ((st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_LOOP) ||
                        (st.pos + 3u < st.end_tok && tokens[st.pos].kind == TOK_APOSTROPHE &&
                         tokens[st.pos + 1u].kind == TOK_IDENT && tokens[st.pos + 2u].kind == TOK_COLON &&
                         tokens[st.pos + 3u].kind == TOK_KW_LOOP))) {
                if (ctrl_top >= FE_MAX_CTRL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                uint ret_loop_lbl = 0u;
                if (tokens[st.pos].kind == TOK_APOSTROPHE) {
                    ret_loop_lbl = tokens[st.pos + 1u].data;
                    st.pos += 3u;
                }
                st.pos++; // consume `loop`
                if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                st.pos++; // consume `{`
                FeCtrlFrame lf;
                lf.kind = FE_CTRL_LOOP;
                lf.saved_locals = uchar(st.local_count);
                lf.is_tail = 1;
                lf.target_reg = 0xFF;
                lf.target_tv = 0xFF;
                lf.expect_semi = 1;
                lf.aux_reg = 0; lf.aux_reg2 = 0xFF; lf.slot_reg = 0xFF; lf.flags = 0;
                lf.loop_start_pc = st.pc; lf.false_jmp_pc = 0u;
                lf.aux_u32 = 0u; lf.aux_u32_2 = 0u; lf.covered_mask = ret_loop_lbl;
                ctrl_stack[ctrl_top++] = lf;
                continue;
            } else if (cl_ctrl_idx < 0 && st.pos < st.end_tok && tokens[st.pos].kind == TOK_LBRACE) {
                if (ctrl_top >= FE_MAX_CTRL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                st.pos++; // consume `{`
                FeCtrlFrame bf;
                bf.kind = FE_CTRL_BLOCK;
                bf.saved_locals = uchar(st.local_count);
                bf.is_tail = 1;
                bf.target_reg = 0xFF;
                bf.target_tv = 0xFF;
                bf.expect_semi = 1;
                bf.aux_reg = 0; bf.aux_reg2 = 0xFF; bf.slot_reg = 0xFF; bf.flags = 0;
                bf.loop_start_pc = 0u; bf.false_jmp_pc = 0u;
                bf.aux_u32 = 0u; bf.aux_u32_2 = 0u; bf.covered_mask = 0u;
                ctrl_stack[ctrl_top++] = bf;
                continue;
            } else if (cl_ctrl_idx < 0 &&
                       fe_try_enter_block_closure(st, ctrl_stack, ctrl_top, 0xFF, 0xFF, 1, 1, 0xFF, 0)) {
                continue;
            } else {
                FeVal rv = fe_parse_expr(st, false);
                if (st.error_code != ERR_NONE) break;
                if (cl_ctrl_idx >= 0) {
                    FeCtrlFrame clf = ctrl_stack[cl_ctrl_idx];
                    if (clf.target_reg != 0xFF) {
                        if (clf.target_tv != 0xFF) {
                            fe_uf_unify_desc(st, clf.target_tv, rv.ty, ret_tok);
                            if (st.error_code != ERR_NONE) break;
                            rv = fe_coerce_to_slice(st, fe_uf_resolve(st, clf.target_tv), rv, st.temp_top);
                        }
                        if (fe_ty_is_aggregate(rv.ty) && rv.is_fresh == 0) {
                            uint sz = fe_type_byte_size(rv.ty, structs, enums);
                            uchar tmp = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_ALLOCA, uint(tmp), 0u, 0u, int(sz)));
                            fe_emit_memcpy_qwords(st, tmp, 0u, rv.reg, 0u, sz);
                            fe_emit(st, encode_insn(OP_MOV, uint(clf.target_reg), uint(tmp), 0u, 0));
                        } else if (rv.reg != clf.target_reg) {
                            fe_emit(st, encode_insn(OP_MOV, uint(clf.target_reg), uint(rv.reg), 0u, 0));
                        }
                    } else if (clf.is_tail != 0) {
                        fe_emit_return(st, rv, ret_tok);
                    }
                    if (if_end_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, ret_tok); break; }
                    FePatchItem ep;
                    ep.ctrl_idx = uint(cl_ctrl_idx);
                    ep.jmp_pc = st.pc;
                    if_end_patches[if_end_top++] = ep;
                    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
                } else {
                    fe_emit_return(st, rv, ret_tok);
                }
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) st.pos++;
            }
            continue;
        }

        // --- `if [let] ... { ... }` ---
        if (k == TOK_KW_IF) {
            uint if_tok = st.pos;
            st.pos++;
            uchar pre_if_locals = uchar(st.local_count);
            uint false_jmp = fe_parse_cond_or_let(st, if_tok);
            if (st.error_code != ERR_NONE) break;
            if (ctrl_top >= FE_MAX_CTRL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
            FeCtrlFrame parent = ctrl_stack[ctrl_top - 1u];
            FeCtrlFrame cf;
            cf.kind = FE_CTRL_IF;
            cf.saved_locals = pre_if_locals;
            cf.is_tail = parent.is_tail;
            cf.target_reg = parent.target_reg;
            cf.target_tv = parent.target_tv;
            cf.expect_semi = 0;
            cf.aux_reg = 0;
            cf.aux_reg2 = 0xFF;
            cf.slot_reg = 0xFF;
            cf.flags = 0;
            cf.loop_start_pc = 0u;
            cf.false_jmp_pc = false_jmp;
            cf.aux_u32 = 0u;
            cf.aux_u32_2 = 0u;
            cf.covered_mask = 0u;
            ctrl_stack[ctrl_top++] = cf;
            continue;
        }

        // --- `match scrut { ... }` (statement or tail expression) ---
        if (k == TOK_KW_MATCH) {
            st.pos++;
            FeVal scrut = fe_parse_expr(st, true);
            if (st.error_code != ERR_NONE) break;
            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            st.pos++; // consume `{`

            if (st.local_count + 2u >= FE_MAX_LOCALS || ctrl_top >= FE_MAX_CTRL_STACK) {
                fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
                break;
            }
            uchar saved_locals = uchar(st.local_count);

            TypeDesc scrut_ty = scrut.ty;
            uchar scrut_val_reg = scrut.reg;
            if (scrut_ty.kind == FE_TY_REF) {
                TypeDesc inner = fe_ty_deref(scrut_ty);
                if (!fe_ty_is_aggregate(inner)) {
                    uchar tmp = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(scrut_val_reg), 0u, 0));
                    scrut_val_reg = tmp;
                }
                scrut_ty = inner;
            }

            uint si = st.local_count++;
            uchar r_scrut = uchar(si);
            st.local_hash[si] = 0u;
            st.local_reg[si] = r_scrut;
            st.local_mut[si] = 0;
            st.local_in_mem[si] = 0;
            st.local_tv[si] = fe_uf_new(st, scrut_ty);
            if (scrut_val_reg != r_scrut) {
                fe_emit(st, encode_insn(OP_MOV, uint(r_scrut), uint(scrut_val_reg), 0u, 0));
            }

            uchar r_tag = r_scrut;
            if (scrut_ty.kind == FE_TY_ENUM) {
                uint ti = st.local_count++;
                r_tag = uchar(ti);
                st.local_hash[ti] = 0u;
                st.local_reg[ti] = r_tag;
                st.local_mut[ti] = 0;
                st.local_in_mem[ti] = 0;
                st.local_tv[ti] = 0xFF;
                fe_emit(st, encode_insn(OP_LOAD64, uint(r_tag), uint(r_scrut), 0u, 0));
            }
            if (st.local_count > st.max_regs) st.max_regs = st.local_count;
            st.temp_top = st.local_count;

            FeCtrlFrame parent = ctrl_stack[ctrl_top - 1u];
            FeCtrlFrame mf;
            mf.kind = FE_CTRL_MATCH;
            mf.saved_locals = saved_locals;
            mf.is_tail = parent.is_tail;
            mf.target_reg = parent.target_reg;
            mf.target_tv = parent.target_tv;
            mf.expect_semi = 0;
            mf.aux_reg = r_scrut;
            mf.aux_reg2 = r_tag;
            mf.slot_reg = 0xFF;
            mf.flags = 0;
            mf.loop_start_pc = 0u;
            mf.false_jmp_pc = 0xFFFFFFFFu;
            mf.aux_u32 = scrut_ty.kind;
            mf.aux_u32_2 = scrut_ty.id;
            mf.covered_mask = 0u;
            ctrl_stack[ctrl_top++] = mf;
            continue;
        }

        // --- Optional loop label `'lbl: (while | loop | for)` ---
        uint pending_loop_lbl = 0u;
        if (k == TOK_APOSTROPHE && st.pos + 3u < st.end_tok &&
            tokens[st.pos + 1u].kind == TOK_IDENT && tokens[st.pos + 2u].kind == TOK_COLON &&
            (tokens[st.pos + 3u].kind == TOK_KW_WHILE || tokens[st.pos + 3u].kind == TOK_KW_LOOP || tokens[st.pos + 3u].kind == TOK_KW_FOR)) {
            pending_loop_lbl = tokens[st.pos + 1u].data;
            st.pos += 3u;
            k = tokens[st.pos].kind;
        }

        // --- `while [let] ... { ... }` ---
        if (k == TOK_KW_WHILE) {
            uint while_tok = st.pos;
            st.pos++;
            uint loop_start = st.pc;
            uchar pre_while_locals = uchar(st.local_count);
            uint exit_jmp = fe_parse_cond_or_let(st, while_tok);
            if (st.error_code != ERR_NONE) break;
            if (ctrl_top >= FE_MAX_CTRL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
            FeCtrlFrame wf;
            wf.kind = FE_CTRL_WHILE;
            wf.saved_locals = pre_while_locals;
            wf.is_tail = 0;
            wf.target_reg = 0xFF;
            wf.target_tv = 0xFF;
            wf.expect_semi = 0;
            wf.aux_reg = 0; wf.aux_reg2 = 0xFF; wf.slot_reg = 0xFF; wf.flags = 0;
            wf.loop_start_pc = loop_start;
            wf.false_jmp_pc = exit_jmp;
            wf.aux_u32 = 0u; wf.aux_u32_2 = 0u; wf.covered_mask = pending_loop_lbl;
            ctrl_stack[ctrl_top++] = wf;
            continue;
        }

        // --- `loop { ... }` (statement or tail expression) ---
        if (k == TOK_KW_LOOP) {
            st.pos++;
            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            // Check whether this `loop { ... }` is the tail expression of its enclosing frame.
            uint lq = st.pos + 1u;
            uint ld = 1u;
            while (lq < st.end_tok && ld > 0u) {
                uint lqk = tokens[lq].kind;
                if (lqk == TOK_LBRACE) ld++;
                else if (lqk == TOK_RBRACE) ld--;
                lq++;
            }
            bool is_tail_loop = (ld == 0u && lq < st.end_tok && tokens[lq].kind == TOK_RBRACE);
            FeCtrlFrame parent_f = ctrl_stack[ctrl_top - 1u];
            st.pos++; // consume `{`
            if (ctrl_top >= FE_MAX_CTRL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
            FeCtrlFrame lf;
            lf.kind = FE_CTRL_LOOP;
            lf.saved_locals = uchar(st.local_count);
            lf.is_tail = is_tail_loop ? parent_f.is_tail : 0;
            lf.target_reg = is_tail_loop ? parent_f.target_reg : 0xFF;
            lf.target_tv = is_tail_loop ? parent_f.target_tv : 0xFF;
            lf.expect_semi = 0;
            lf.aux_reg = 0; lf.aux_reg2 = 0xFF; lf.slot_reg = 0xFF; lf.flags = 0;
            lf.loop_start_pc = st.pc;
            lf.false_jmp_pc = 0u;
            lf.aux_u32 = 0u; lf.aux_u32_2 = 0u; lf.covered_mask = pending_loop_lbl;
            ctrl_stack[ctrl_top++] = lf;
            continue;
        }

        // --- `for (pat) in (range | col | col.iter() | col.iter_mut() | s.bytes()) [.enumerate()] { ... }` ---
        if (k == TOK_KW_FOR) {
            uint for_tok = st.pos;
            st.pos++;
            bool has_tuple_pat = false;
            uint idx_hash = 0u;
            uchar idx_mut = 0;
            bool ref_pat = false;
            uchar vmut = 0;
            uint vhash = 0u;

            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_LPAREN) {
                has_tuple_pat = true;
                st.pos++; // consume `(`
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) { idx_mut = 1; st.pos++; }
                if (st.pos < st.end_tok && fe_is_underscore(tokens[st.pos])) {
                    idx_hash = 0u;
                    st.pos++;
                } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_IDENT) {
                    idx_hash = tokens[st.pos].data;
                    st.pos++;
                } else {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_COMMA) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                st.pos++; // consume `,`
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_AMP) {
                    ref_pat = true;
                    st.pos++;
                    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) st.pos++;
                }
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) { vmut = 1; st.pos++; }
                if (st.pos < st.end_tok && fe_is_underscore(tokens[st.pos])) {
                    vhash = 0u;
                    st.pos++;
                } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_IDENT) {
                    vhash = tokens[st.pos].data;
                    st.pos++;
                } else {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_RPAREN) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                st.pos++; // consume `)`
            } else {
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_AMP) {
                    ref_pat = true;
                    st.pos++;
                    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) st.pos++;
                }
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) { vmut = 1; st.pos++; }
                if (st.pos < st.end_tok && fe_is_underscore(tokens[st.pos])) {
                    vhash = 0u;
                    st.pos++;
                } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_IDENT) {
                    vhash = tokens[st.pos].data;
                    st.pos++;
                } else {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
            }
            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_KW_IN) {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            st.pos++; // consume `in`

            // Scan forward to find the loop body's opening `{` at nesting depth 0, and peel
            // optional `.iter()`, `.iter_mut()`, `.bytes()`, and `.enumerate()` adapters.
            uint iter_start = st.pos;
            uint iter_lbrace = iter_start;
            uint scan_d = 0u;
            while (iter_lbrace < st.end_tok) {
                uint tk = tokens[iter_lbrace].kind;
                if (tk == TOK_LPAREN || tk == TOK_LBRACKET) {
                    scan_d++;
                } else if (tk == TOK_RPAREN || tk == TOK_RBRACKET) {
                    if (scan_d > 0u) scan_d--;
                } else if (tk == TOK_LBRACE && scan_d == 0u) {
                    break;
                }
                iter_lbrace++;
            }
            uint iter_end = iter_lbrace;
            bool has_enumerate = false;
            bool is_rev = false;
            // 0 = direct, 1 = .iter(), 2 = .iter_mut(), 3 = .bytes(), 4 = .lines(),
            // 5 = .split_whitespace(), 6 = .windows(k), 7 = .chunks(k), 8 = .chunks_mut(k),
            // 9 = .chars(), 10 = .split(pat)
            uint iter_mode = 0u;
            uint iter_arg_start = 0u;
            uint iter_arg_end = 0u;
            if (iter_end >= iter_start + 4u &&
                tokens[iter_end - 4u].kind == TOK_DOT &&
                tokens[iter_end - 3u].kind == TOK_IDENT &&
                tokens[iter_end - 3u].data == FE_HASH_ENUMERATE &&
                tokens[iter_end - 2u].kind == TOK_LPAREN &&
                tokens[iter_end - 1u].kind == TOK_RPAREN) {
                has_enumerate = true;
                iter_end -= 4u;
            }
            if (iter_end >= iter_start + 4u &&
                tokens[iter_end - 4u].kind == TOK_DOT &&
                tokens[iter_end - 3u].kind == TOK_IDENT &&
                tokens[iter_end - 3u].data == FE_HASH_REV &&
                tokens[iter_end - 2u].kind == TOK_LPAREN &&
                tokens[iter_end - 1u].kind == TOK_RPAREN) {
                is_rev = true;
                iter_end -= 4u;
            }
            if (iter_end >= iter_start + 4u &&
                tokens[iter_end - 4u].kind == TOK_DOT &&
                tokens[iter_end - 3u].kind == TOK_IDENT &&
                tokens[iter_end - 2u].kind == TOK_LPAREN &&
                tokens[iter_end - 1u].kind == TOK_RPAREN) {
                uint mh = tokens[iter_end - 3u].data;
                if (mh == FE_HASH_ITER) {
                    iter_mode = 1u;
                    iter_end -= 4u;
                } else if (mh == FE_HASH_ITER_MUT) {
                    iter_mode = 2u;
                    iter_end -= 4u;
                } else if (mh == FE_HASH_BYTES) {
                    iter_mode = 3u;
                    iter_end -= 4u;
                } else if (mh == FE_HASH_LINES) {
                    iter_mode = 4u;
                    iter_end -= 4u;
                } else if (mh == FE_HASH_SPLIT_WHITESPACE) {
                    iter_mode = 5u;
                    iter_end -= 4u;
                } else if (mh == FE_HASH_CHARS) {
                    iter_mode = 9u;
                    iter_end -= 4u;
                }
            }
            if (iter_mode == 0u && iter_end >= iter_start + 5u && tokens[iter_end - 1u].kind == TOK_RPAREN) {
                uint ad_dot = 0xFFFFFFFFu;
                uint ad_d = 0u;
                for (uint q = iter_start; q < iter_end; q++) {
                    uint qk = tokens[q].kind;
                    if (qk == TOK_LPAREN || qk == TOK_LBRACKET) {
                        ad_d++;
                    } else if (qk == TOK_RPAREN || qk == TOK_RBRACKET) {
                        if (ad_d > 0u) ad_d--;
                    } else if (ad_d == 0u && qk == TOK_DOT && q + 2u < iter_end &&
                               tokens[q + 1u].kind == TOK_IDENT && tokens[q + 2u].kind == TOK_LPAREN) {
                        uint mh = tokens[q + 1u].data;
                        if (mh == FE_HASH_WINDOWS || mh == FE_HASH_CHUNKS || mh == FE_HASH_CHUNKS_MUT || mh == FE_HASH_SPLIT) {
                            ad_dot = q;
                        }
                    }
                }
                if (ad_dot != 0xFFFFFFFFu) {
                    uint cd = 1u;
                    bool closes_at_end = true;
                    for (uint q = ad_dot + 3u; q + 1u < iter_end; q++) {
                        uint qk = tokens[q].kind;
                        if (qk == TOK_LPAREN || qk == TOK_LBRACKET) cd++;
                        else if (qk == TOK_RPAREN || qk == TOK_RBRACKET) {
                            if (cd > 0u) cd--;
                            if (cd == 0u) { closes_at_end = false; break; }
                        }
                    }
                    if (closes_at_end && cd == 1u) {
                        uint mh = tokens[ad_dot + 1u].data;
                        iter_mode = (mh == FE_HASH_WINDOWS) ? 6u : ((mh == FE_HASH_CHUNKS) ? 7u : ((mh == FE_HASH_CHUNKS_MUT) ? 8u : 10u));
                        iter_arg_start = ad_dot + 3u;
                        iter_arg_end = iter_end - 1u;
                        iter_end = ad_dot;
                    }
                }
            }
            if (has_tuple_pat && !has_enumerate) {
                fe_set_err(st, ERR_TYPE_MISMATCH, for_tok);
                break;
            }
            // Strip outer parens on `(a..b).enumerate()` so the range parser handles it directly
            if (iter_mode == 0u && iter_end >= iter_start + 2u &&
                tokens[iter_start].kind == TOK_LPAREN && tokens[iter_end - 1u].kind == TOK_RPAREN) {
                uint inner_d = 0u;
                bool has_range_op = false;
                bool closes_early = false;
                for (uint q = iter_start + 1u; q + 1u < iter_end; q++) {
                    uint qk = tokens[q].kind;
                    if (qk == TOK_LPAREN || qk == TOK_LBRACKET) inner_d++;
                    else if (qk == TOK_RPAREN || qk == TOK_RBRACKET) {
                        if (inner_d == 0u) { closes_early = true; break; }
                        inner_d--;
                    } else if (inner_d == 0u && (qk == TOK_DOT_DOT || qk == TOK_DOT_DOT_EQ)) {
                        has_range_op = true;
                    }
                }
                if (!closes_early && has_range_op) {
                    iter_start++;
                    iter_end--;
                }
            }

            uint saved_for_end = st.end_tok;
            st.pos = iter_start;
            st.end_tok = iter_end;
            FeVal start_v = fe_parse_expr(st, true);
            st.end_tok = saved_for_end;
            if (st.error_code != ERR_NONE) break;

            if (st.pos == iter_end && iter_lbrace < st.end_tok && tokens[iter_lbrace].kind == TOK_LBRACE) {
                st.pos = iter_lbrace;
                // Collection iteration: `[T; N]`, `&[T; N]`, `&mut [T; N]`, `&[T]`, `&mut [T]`,
                // `Vec<T>`, `&Vec<T>`, `&mut Vec<T>`, plus `.iter()` / `.iter_mut()` / `.bytes()`
                TypeDesc col_ty = start_v.ty;
                bool is_fat = false;
                bool by_ref = false;
                bool ref_mut = false;
                bool vec_stride8 = false;
                uint static_len = 0u;
                TypeDesc elem_ty = fe_ty_unknown();

                if (iter_mode == 3u || iter_mode == 4u || iter_mode == 5u || iter_mode == 9u || iter_mode == 10u) {
                    // `.bytes()`, `.lines()`, `.split_whitespace()`, `.chars()`, `.split(pat)` on `&str`, `String`, `&String`
                    TypeDesc d = (col_ty.kind == FE_TY_REF) ? fe_ty_deref(col_ty) : col_ty;
                    if (d.kind == FE_TY_STR || fe_is_string_struct(st, col_ty)) {
                        is_fat = true;
                        by_ref = false;
                        ref_mut = false;
                        elem_ty = (iter_mode == 3u) ? fe_ty_u8() : ((iter_mode == 9u) ? fe_ty_char() : fe_ty_str());
                    } else {
                        fe_set_err(st, ERR_TYPE_MISMATCH, for_tok);
                        break;
                    }
                } else if (col_ty.kind == FE_TY_ARRAY) {
                    is_fat = false;
                    by_ref = (iter_mode == 1u || iter_mode == 2u) ? !ref_pat : false;
                    ref_mut = (iter_mode == 2u || iter_mode == 8u);
                    if (iter_mode == 8u && start_v.is_mut == 0 && start_v.is_fresh == 0) {
                        fe_set_err(st, ERR_IMMUTABLE_ASSIGN, for_tok);
                        break;
                    }
                    static_len = col_ty.len;
                    elem_ty = fe_ty_elem(col_ty);
                } else if (col_ty.kind == FE_TY_REF && fe_ty_deref(col_ty).kind == FE_TY_ARRAY) {
                    TypeDesc aty = fe_ty_deref(col_ty);
                    is_fat = false;
                    by_ref = !ref_pat;
                    ref_mut = (iter_mode == 1u) ? false : ((iter_mode == 2u || iter_mode == 8u) ? true : fe_ty_is_mut_ref(col_ty));
                    if (iter_mode == 8u && !fe_ty_is_mut_ref(col_ty)) {
                        fe_set_err(st, ERR_IMMUTABLE_ASSIGN, for_tok);
                        break;
                    }
                    static_len = aty.len;
                    elem_ty = fe_ty_elem(aty);
                } else if (col_ty.kind == FE_TY_SLICE) {
                    is_fat = true;
                    by_ref = !ref_pat;
                    ref_mut = (iter_mode == 1u) ? false : ((iter_mode == 2u || iter_mode == 8u) ? true : fe_ty_is_mut_slice(col_ty));
                    if (iter_mode == 8u && !fe_ty_is_mut_slice(col_ty)) {
                        fe_set_err(st, ERR_IMMUTABLE_ASSIGN, for_tok);
                        break;
                    }
                    elem_ty = fe_ty_elem(col_ty);
                } else if (col_ty.kind == FE_TY_REF && fe_ty_deref(col_ty).kind == FE_TY_SLICE) {
                    TypeDesc sty = fe_ty_deref(col_ty);
                    is_fat = true;
                    by_ref = !ref_pat;
                    ref_mut = (iter_mode == 1u) ? false : ((iter_mode == 2u || iter_mode == 8u) ? true : fe_ty_is_mut_slice(sty));
                    if (iter_mode == 8u && !fe_ty_is_mut_slice(sty)) {
                        fe_set_err(st, ERR_IMMUTABLE_ASSIGN, for_tok);
                        break;
                    }
                    elem_ty = fe_ty_elem(sty);
                } else if (col_ty.kind == FE_TY_STRUCT && fe_vec_elem_ty(st, col_ty).kind != FE_TY_UNKNOWN) {
                    is_fat = true;
                    by_ref = (iter_mode == 1u || iter_mode == 2u) ? !ref_pat : false;
                    ref_mut = (iter_mode == 2u || iter_mode == 8u);
                    if (iter_mode == 8u && start_v.is_mut == 0 && start_v.is_fresh == 0) {
                        fe_set_err(st, ERR_IMMUTABLE_ASSIGN, for_tok);
                        break;
                    }
                    vec_stride8 = true;
                    elem_ty = fe_vec_elem_ty(st, col_ty);
                } else if (col_ty.kind == FE_TY_REF && fe_ty_deref(col_ty).kind == FE_TY_STRUCT &&
                           fe_vec_elem_ty(st, fe_ty_deref(col_ty)).kind != FE_TY_UNKNOWN) {
                    is_fat = true;
                    by_ref = !ref_pat;
                    ref_mut = (iter_mode == 1u) ? false : ((iter_mode == 2u || iter_mode == 8u) ? true : fe_ty_is_mut_ref(col_ty));
                    if (iter_mode == 8u && !fe_ty_is_mut_ref(col_ty)) {
                        fe_set_err(st, ERR_IMMUTABLE_ASSIGN, for_tok);
                        break;
                    }
                    vec_stride8 = true;
                    elem_ty = fe_vec_elem_ty(st, fe_ty_deref(col_ty));
                } else {
                    fe_set_err(st, ERR_TYPE_MISMATCH, for_tok);
                    break;
                }
                if (iter_mode >= 6u && iter_mode <= 8u && vec_stride8 && elem_ty.kind == FE_TY_U8) {
                    fe_set_err(st, ERR_TYPE_MISMATCH, for_tok);
                    break;
                }
                if (is_rev && iter_mode >= 4u && iter_mode != 9u) {
                    fe_set_err(st, ERR_TYPE_MISMATCH, for_tok);
                    break;
                }

                st.pos++; // consume `{`
                if (st.local_count + 7u >= FE_MAX_LOCALS || ctrl_top >= FE_MAX_CTRL_STACK) {
                    fe_set_err(st, ERR_STACK_OVERFLOW, for_tok);
                    break;
                }
                uchar saved_locals = uchar(st.local_count);

                uint li_ptr = st.local_count++;
                uchar r_ptr = uchar(li_ptr);
                uint li_len = st.local_count++;
                uchar r_len = uchar(li_len);
                uint li_idx = st.local_count++;
                uchar r_idx = uchar(li_idx);
                st.local_hash[li_ptr] = 0u; st.local_reg[li_ptr] = r_ptr; st.local_mut[li_ptr] = 0; st.local_in_mem[li_ptr] = 0; st.local_tv[li_ptr] = 0xFF;
                st.local_hash[li_len] = 0u; st.local_reg[li_len] = r_len; st.local_mut[li_len] = 0; st.local_in_mem[li_len] = 0; st.local_tv[li_len] = 0xFF;
                bool separate_ecnt = (has_enumerate && (is_rev || iter_mode == 4u || iter_mode == 5u || iter_mode == 7u || iter_mode == 8u || iter_mode == 9u || iter_mode == 10u));
                bool enum_copy_idx = (has_enumerate && idx_hash != 0u && (idx_mut != 0 || fe_is_addr_taken(st, idx_hash)));
                st.local_hash[li_idx] = (has_enumerate && !separate_ecnt && idx_hash != 0u && !enum_copy_idx) ? idx_hash : 0u;
                st.local_reg[li_idx] = r_idx;
                st.local_mut[li_idx] = 0;
                st.local_in_mem[li_idx] = 0;
                st.local_tv[li_idx] = (has_enumerate && !separate_ecnt && idx_hash != 0u && !enum_copy_idx) ? fe_uf_new(st, fe_ty_make(FE_TY_U64, 0u, 0u, 0u)) : 0xFF;

                // Load len BEFORE ptr so `r_ptr == start_v.reg` never clobbers the fat pointer!
                if (is_fat) {
                    fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(start_v.reg), 0u, 8));
                    fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(start_v.reg), 0u, 0));
                } else {
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, int(static_len)));
                    if (start_v.reg != r_ptr) {
                        fe_emit(st, encode_insn(OP_MOV, uint(r_ptr), uint(start_v.reg), 0u, 0));
                    }
                }
                if (is_rev) {
                    fe_emit(st, encode_insn(OP_MOV, uint(r_idx), uint(r_len), 0u, 0));
                } else {
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_idx), 0u, 0u, 0));
                }

                uchar r_step = 0xFF;
                if ((iter_mode >= 6u && iter_mode <= 8u) || iter_mode == 10u) {
                    uint li_step = st.local_count++;
                    r_step = uchar(li_step);
                    st.local_hash[li_step] = 0u; st.local_reg[li_step] = r_step; st.local_mut[li_step] = 0; st.local_in_mem[li_step] = 0; st.local_tv[li_step] = 0xFF;
                    if (st.local_count > st.max_regs) st.max_regs = st.local_count;
                    st.temp_top = st.local_count;
                    uint body_pos_save = st.pos;
                    uint end_tok_save = st.end_tok;
                    st.pos = iter_arg_start;
                    st.end_tok = iter_arg_end;
                    FeVal kv = fe_parse_expr(st, true);
                    st.pos = body_pos_save;
                    st.end_tok = end_tok_save;
                    if (st.error_code != ERR_NONE) break;
                    if (iter_mode == 10u) {
                        TypeDesc kvd = (kv.ty.kind == FE_TY_REF) ? fe_ty_deref(kv.ty) : kv.ty;
                        if (fe_ty_is_int(kv.ty)) {
                            uchar r_hdr = fe_emit_char_to_str_hdr(st, kv.reg);
                            fe_emit(st, encode_insn(OP_MOV, uint(r_step), uint(r_hdr), 0u, 0));
                        } else if (kvd.kind == FE_TY_STR || fe_is_string_struct(st, kv.ty)) {
                            fe_emit(st, encode_insn(OP_MOV, uint(r_step), uint(kv.reg), 0u, 0));
                        } else {
                            fe_set_err(st, ERR_TYPE_MISMATCH, iter_arg_start);
                            break;
                        }
                    } else {
                        if (!fe_ty_is_int(kv.ty)) {
                            fe_set_err(st, ERR_TYPE_MISMATCH, iter_arg_start);
                            break;
                        }
                        fe_emit(st, encode_insn(OP_MOV, uint(r_step), uint(kv.reg), 0u, 0));
                        // Rust panics on zero window/chunk size (`size == 0`)
                        fe_emit(st, encode_insn(OP_JNZ, uint(r_step), 0u, 0u, 2));
                        fe_emit(st, encode_insn(OP_TRAP, 0u, 0u, 0u, TRAP_BOUNDS));
                        if (iter_mode == 6u) {
                            // windows(k): limit = if len >= k { len - k + 1 } else { 0 }
                            uchar r_has = fe_alloc_temp(st);
                            uchar r_cnt = fe_alloc_temp(st);
                            uchar r_z = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_UGE, uint(r_has), uint(r_len), uint(r_step), 0));
                            fe_emit(st, encode_insn(OP_SUB, uint(r_cnt), uint(r_len), uint(r_step), 0));
                            fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_cnt), uint(r_cnt), 0u, 1));
                            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
                            fe_emit(st, encode_insn(OP_SELECT, uint(r_len), uint(r_cnt), uint(r_z), int(r_has)));
                        }
                    }
                    st.temp_top = st.local_count;
                }

                uchar r_ecnt = r_idx;
                if (separate_ecnt) {
                    uint li_ec = st.local_count++;
                    r_ecnt = uchar(li_ec);
                    st.local_hash[li_ec] = (idx_hash != 0u && !enum_copy_idx) ? idx_hash : 0u;
                    st.local_reg[li_ec] = r_ecnt;
                    st.local_mut[li_ec] = 0;
                    st.local_in_mem[li_ec] = 0;
                    st.local_tv[li_ec] = (idx_hash != 0u && !enum_copy_idx) ? fe_uf_new(st, fe_ty_make(FE_TY_U64, 0u, 0u, 0u)) : 0xFF;
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_ecnt), 0u, 0u, 0));
                }

                uchar r_enum_idx = 0xFF;
                bool spill_enum_idx = false;
                if (enum_copy_idx) {
                    uint li_ei = st.local_count++;
                    r_enum_idx = uchar(li_ei);
                    spill_enum_idx = fe_is_addr_taken(st, idx_hash);
                    st.local_hash[li_ei] = idx_hash;
                    st.local_reg[li_ei] = r_enum_idx;
                    st.local_mut[li_ei] = idx_mut;
                    st.local_in_mem[li_ei] = spill_enum_idx ? 1 : 0;
                    st.local_tv[li_ei] = fe_uf_new(st, fe_ty_make(FE_TY_U64, 0u, 0u, 0u));
                    if (spill_enum_idx) {
                        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_enum_idx), 0u, 0u, 8));
                    }
                }

                uint li_var = st.local_count++;
                uchar r_var = uchar(li_var);
                TypeDesc var_ty = (iter_mode == 4u || iter_mode == 5u || iter_mode == 10u)
                    ? fe_ty_str()
                    : ((iter_mode == 9u)
                        ? fe_ty_make(FE_TY_U32, 0u, 0u, 0u)
                        : ((iter_mode >= 6u && iter_mode <= 8u)
                            ? fe_ty_make_slice(elem_ty, iter_mode == 8u)
                            : (by_ref ? fe_ty_make_ref(elem_ty, ref_mut) : elem_ty)));
                uint esz = (iter_mode >= 6u && iter_mode <= 8u)
                    ? (vec_stride8 ? 8u : fe_elem_stride(elem_ty, structs, enums))
                    : ((iter_mode >= 4u) ? 1u : (vec_stride8 ? 8u : fe_elem_stride(elem_ty, structs, enums)));
                bool spill_scalar = ((iter_mode < 4u || iter_mode == 9u) && !by_ref && !fe_ty_is_aggregate(elem_ty) && vhash != 0u && fe_is_addr_taken(st, vhash));
                bool copy_agg = (iter_mode < 4u && !by_ref && !vec_stride8 && fe_ty_is_aggregate(elem_ty) && vhash != 0u);
                st.local_hash[li_var] = vhash;
                st.local_reg[li_var] = r_var;
                st.local_mut[li_var] = vmut;
                st.local_in_mem[li_var] = spill_scalar ? 1 : 0;
                st.local_tv[li_var] = fe_uf_new(st, var_ty);
                if (st.local_count > st.max_regs) st.max_regs = st.local_count;
                st.temp_top = st.local_count;

                // Hoist any per-loop-var stack slot BEFORE the loop header (zero stack growth per iter!).
                if (iter_mode == 4u || iter_mode == 5u || (iter_mode >= 6u && iter_mode <= 8u) || iter_mode == 10u) {
                    fe_emit(st, encode_insn(OP_ALLOCA, uint(r_var), 0u, 0u, 16));
                } else if (copy_agg) {
                    fe_emit(st, encode_insn(OP_ALLOCA, uint(r_var), 0u, 0u, int(esz)));
                } else if (spill_scalar) {
                    fe_emit(st, encode_insn(OP_ALLOCA, uint(r_var), 0u, 0u, 8));
                }

                uint loop_cond_pc = st.pc;
                uint exit_jmp = 0u;
                if (iter_mode == 4u) {
                    exit_jmp = fe_emit_str_lines_step(st, r_ptr, r_len, r_idx, r_var);
                    st.temp_top = st.local_count;
                } else if (iter_mode == 5u) {
                    exit_jmp = fe_emit_str_ws_step(st, r_ptr, r_len, r_idx, r_var);
                    st.temp_top = st.local_count;
                } else if (iter_mode == 9u) {
                    exit_jmp = is_rev
                        ? fe_emit_str_chars_rev_step(st, r_ptr, r_idx, r_var, spill_scalar)
                        : fe_emit_str_chars_step(st, r_ptr, r_len, r_idx, r_var, spill_scalar);
                    st.temp_top = st.local_count;
                } else if (iter_mode == 10u) {
                    exit_jmp = fe_emit_str_split_step(st, r_ptr, r_len, r_idx, r_step, r_var);
                    st.temp_top = st.local_count;
                } else if (is_rev) {
                    exit_jmp = st.pc;
                    fe_emit(st, encode_insn(OP_JZ, uint(r_idx), 0u, 0u, 0));
                    st.temp_top = st.local_count;
                } else {
                    uchar r_cmp = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_idx), uint(r_len), 0));
                    exit_jmp = st.pc;
                    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
                    st.temp_top = st.local_count;
                }

                if (enum_copy_idx) {
                    if (spill_enum_idx) {
                        fe_emit(st, encode_insn(OP_STORE64, uint(r_enum_idx), uint(r_ecnt), 0u, 0));
                    } else {
                        fe_emit(st, encode_insn(OP_MOV, uint(r_enum_idx), uint(r_ecnt), 0u, 0));
                    }
                }

                if (iter_mode >= 6u && iter_mode <= 8u && vhash != 0u) {
                    uchar r_sp = fe_alloc_temp(st);
                    if (esz == 1u) {
                        fe_emit(st, encode_insn(OP_ADD, uint(r_sp), uint(r_ptr), uint(r_idx), 0));
                    } else {
                        uchar r_sz = fe_alloc_temp(st);
                        uchar r_off = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
                        fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(r_idx), uint(r_sz), 0));
                        fe_emit(st, encode_insn(OP_ADD, uint(r_sp), uint(r_ptr), uint(r_off), 0));
                    }
                    fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_sp), 0u, 0));
                    if (iter_mode == 6u) {
                        fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_step), 0u, 8));
                    } else {
                        uchar r_rem = fe_alloc_temp(st);
                        uchar r_lt = fe_alloc_temp(st);
                        uchar r_clen = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_SUB, uint(r_rem), uint(r_len), uint(r_idx), 0));
                        fe_emit(st, encode_insn(OP_ULT, uint(r_lt), uint(r_rem), uint(r_step), 0));
                        fe_emit(st, encode_insn(OP_SELECT, uint(r_clen), uint(r_rem), uint(r_step), int(r_lt)));
                        fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_clen), 0u, 8));
                    }
                    st.temp_top = st.local_count;
                } else if (iter_mode < 4u && vhash != 0u) {
                    uchar r_eidx = r_idx;
                    if (is_rev) {
                        r_eidx = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_eidx), uint(r_idx), 0u, -1));
                    }
                    if (by_ref) {
                        if (esz == 1u) {
                            fe_emit(st, encode_insn(OP_ADD, uint(r_var), uint(r_ptr), uint(r_eidx), 0));
                        } else {
                            uchar r_sz = fe_alloc_temp(st);
                            uchar r_off = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
                            fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(r_eidx), uint(r_sz), 0));
                            fe_emit(st, encode_insn(OP_ADD, uint(r_var), uint(r_ptr), uint(r_off), 0));
                        }
                    } else if (copy_agg) {
                        uchar r_sz = fe_alloc_temp(st);
                        uchar r_off = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
                        fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(r_eidx), uint(r_sz), 0));
                        fe_emit(st, encode_insn(OP_ADD, uint(r_off), uint(r_ptr), uint(r_off), 0));
                        fe_emit_memcpy_qwords(st, r_var, 0u, r_off, 0u, esz);
                    } else if (!vec_stride8 && elem_ty.kind == FE_TY_U8) {
                        uchar r_p = fe_alloc_temp(st);
                        uchar r_v = spill_scalar ? fe_alloc_temp(st) : r_var;
                        fe_emit(st, encode_insn(OP_ADD, uint(r_p), uint(r_ptr), uint(r_eidx), 0));
                        fe_emit(st, encode_insn(OP_LOAD8, uint(r_v), uint(r_p), 0u, 0));
                        if (spill_scalar) fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_v), 0u, 0));
                    } else {
                        uchar r_v = spill_scalar ? fe_alloc_temp(st) : r_var;
                        fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(r_v), uint(r_ptr), uint(r_eidx), 0));
                        if (spill_scalar) fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_v), 0u, 0));
                    }
                    st.temp_top = st.local_count;
                }

                FeCtrlFrame ff;
                ff.kind = FE_CTRL_FOR;
                ff.saved_locals = saved_locals;
                ff.is_tail = 0;
                ff.target_reg = 0xFF;
                ff.target_tv = 0xFF;
                ff.expect_semi = 0;
                if (iter_mode == 4u || iter_mode == 5u || iter_mode == 9u || iter_mode == 10u) {
                    ff.aux_reg = has_enumerate ? r_ecnt : 0xFF;
                    ff.aux_reg2 = 0xFF;
                    ff.slot_reg = 0xFF;
                    ff.flags = 0;
                } else if (iter_mode == 7u || iter_mode == 8u) {
                    ff.aux_reg = r_idx;
                    ff.aux_reg2 = r_step;
                    ff.slot_reg = has_enumerate ? r_ecnt : 0xFF;
                    ff.flags = has_enumerate ? (8 | 16) : 8;
                } else if (is_rev) {
                    ff.aux_reg = r_idx;
                    ff.aux_reg2 = 0xFF;
                    ff.slot_reg = has_enumerate ? r_ecnt : 0xFF;
                    ff.flags = has_enumerate ? (32 | 16) : 32;
                } else {
                    ff.aux_reg = r_idx;
                    ff.aux_reg2 = r_len;
                    ff.slot_reg = 0xFF;
                    ff.flags = 0;
                }
                ff.loop_start_pc = loop_cond_pc;
                ff.false_jmp_pc = exit_jmp;
                ff.aux_u32 = 0u;
                ff.aux_u32_2 = 0u;
                ff.covered_mask = pending_loop_lbl;
                ctrl_stack[ctrl_top++] = ff;
                continue;
            }

            bool inclusive = false;
            if (st.pos < iter_end && tokens[st.pos].kind == TOK_DOT_DOT) {
                inclusive = false;
                st.pos++;
            } else if (st.pos < iter_end && tokens[st.pos].kind == TOK_DOT_DOT_EQ) {
                inclusive = true;
                st.pos++;
            } else {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                break;
            }

            if (st.local_count + 5u >= FE_MAX_LOCALS || ctrl_top >= FE_MAX_CTRL_STACK) {
                fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
                break;
            }
            uchar saved_locals = uchar(st.local_count);

            // Bind loop counter BEFORE evaluating end_expr so start_v register isn't clobbered!
            uint li_var = st.local_count++;
            uchar r_var = uchar(li_var);
            TypeDesc iter_ty = fe_ty_is_int(start_v.ty) ? start_v.ty : fe_ty_i64();
            st.local_hash[li_var] = vhash;
            st.local_reg[li_var] = r_var;
            st.local_mut[li_var] = vmut;
            st.local_in_mem[li_var] = 0;
            st.local_tv[li_var] = fe_uf_new(st, iter_ty);
            if (start_v.reg != r_var) {
                fe_emit(st, encode_insn(OP_MOV, uint(r_var), uint(start_v.reg), 0u, 0));
            }
            uchar r_start_save = 0xFF;
            if ((has_enumerate && idx_hash != 0u) || is_rev) {
                uint li_st = st.local_count++;
                r_start_save = uchar(li_st);
                st.local_hash[li_st] = 0u; st.local_reg[li_st] = r_start_save; st.local_mut[li_st] = 0; st.local_in_mem[li_st] = 0; st.local_tv[li_st] = 0xFF;
                fe_emit(st, encode_insn(OP_MOV, uint(r_start_save), uint(r_var), 0u, 0));
            }
            st.temp_top = st.local_count;

            st.end_tok = iter_end;
            FeVal end_v = fe_parse_expr(st, true);
            st.end_tok = saved_for_end;
            if (st.error_code != ERR_NONE) break;
            st.pos = iter_lbrace;
            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            st.pos++; // consume `{`

            uint li_end = st.local_count++;
            uchar r_end = uchar(li_end);
            st.local_hash[li_end] = 0u;
            st.local_reg[li_end] = r_end;
            st.local_mut[li_end] = 0;
            st.local_in_mem[li_end] = 0;
            st.local_tv[li_end] = 0xFF;
            if (end_v.reg != r_end) {
                fe_emit(st, encode_insn(OP_MOV, uint(r_end), uint(end_v.reg), 0u, 0));
            }
            uchar r_enum_rng = 0xFF;
            if (has_enumerate && idx_hash != 0u) {
                uint li_er = st.local_count++;
                r_enum_rng = uchar(li_er);
                st.local_hash[li_er] = idx_hash;
                st.local_reg[li_er] = r_enum_rng;
                st.local_mut[li_er] = idx_mut;
                st.local_in_mem[li_er] = 0;
                st.local_tv[li_er] = fe_uf_new(st, fe_ty_make(FE_TY_U64, 0u, 0u, 0u));
            }
            if (st.local_count > st.max_regs) st.max_regs = st.local_count;
            st.temp_top = st.local_count;

            bool is_u_range = (fe_ty_is_unsigned(iter_ty) && !fe_ty_is_untyped_int(iter_ty)) ||
                              (fe_ty_is_unsigned(end_v.ty) && !fe_ty_is_untyped_int(end_v.ty));
            uint cmp_op = inclusive ? (is_u_range ? OP_ULE : OP_LE) : (is_u_range ? OP_ULT : OP_LT);
            uint loop_cond_pc = st.pc;
            uint exit_jmp = 0u;
            if (is_rev) {
                // Overflow-proof countdown `r_end` (= remaining iterations), `r_var = r_start_save + (r_end - 1)`
                uchar r_has = fe_alloc_temp(st);
                uchar r_cnt = fe_alloc_temp(st);
                uchar r_z = fe_alloc_temp(st);
                fe_emit(st, encode_insn(cmp_op, uint(r_has), uint(r_start_save), uint(r_end), 0));
                fe_emit(st, encode_insn(OP_SUB, uint(r_cnt), uint(r_end), uint(r_start_save), 0));
                if (inclusive) {
                    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_cnt), uint(r_cnt), 0u, 1));
                }
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
                fe_emit(st, encode_insn(OP_SELECT, uint(r_end), uint(r_cnt), uint(r_z), int(r_has)));
                if (has_enumerate && idx_hash != 0u) {
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_enum_rng), 0u, 0u, 0));
                }
                st.temp_top = st.local_count;
                loop_cond_pc = st.pc;
                exit_jmp = st.pc;
                fe_emit(st, encode_insn(OP_JZ, uint(r_end), 0u, 0u, 0));
                uchar r_d = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_d), uint(r_end), 0u, -1));
                fe_emit(st, encode_insn(OP_ADD, uint(r_var), uint(r_start_save), uint(r_d), 0));
                st.temp_top = st.local_count;
            } else {
                uchar r_cmp = fe_alloc_temp(st);
                fe_emit(st, encode_insn(cmp_op, uint(r_cmp), uint(r_var), uint(r_end), 0));
                exit_jmp = st.pc;
                fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
                if (has_enumerate && idx_hash != 0u) {
                    fe_emit(st, encode_insn(OP_SUB, uint(r_enum_rng), uint(r_var), uint(r_start_save), 0));
                }
                st.temp_top = st.local_count;
            }

            FeCtrlFrame ff;
            ff.kind = FE_CTRL_FOR;
            ff.saved_locals = saved_locals;
            ff.is_tail = 0;
            ff.target_reg = 0xFF;
            ff.target_tv = 0xFF;
            ff.expect_semi = 0;
            if (is_rev) {
                ff.aux_reg = r_end;
                ff.aux_reg2 = 0xFF;
                ff.slot_reg = (has_enumerate && idx_hash != 0u) ? r_enum_rng : 0xFF;
                ff.flags = (has_enumerate && idx_hash != 0u) ? (32 | 16) : 32;
            } else {
                ff.aux_reg = r_var;
                ff.aux_reg2 = r_end;
                ff.slot_reg = 0xFF;
                ff.flags = 0;
            }
            ff.loop_start_pc = loop_cond_pc;
            ff.false_jmp_pc = exit_jmp;
            ff.aux_u32 = 0u;
            ff.aux_u32_2 = 0u;
            ff.covered_mask = pending_loop_lbl;
            ctrl_stack[ctrl_top++] = ff;
            continue;
        }

        // --- `break ['lbl] [expr];` / `continue ['lbl];` (strictly forward-striding search!) ---
        if (k == TOK_KW_BREAK || k == TOK_KW_CONTINUE) {
            uint btok = st.pos;
            st.pos++; // consume `break` / `continue`
            uint want_lbl = 0u;
            if (st.pos + 1u < st.end_tok && tokens[st.pos].kind == TOK_APOSTROPHE && tokens[st.pos + 1u].kind == TOK_IDENT) {
                want_lbl = tokens[st.pos + 1u].data;
                st.pos += 2u;
            }
            int loop_idx = -1;
            for (uint ci = 0u; ci < ctrl_top; ci++) {
                uint ck = ctrl_stack[ci].kind;
                if (ck == FE_CTRL_WHILE || ck == FE_CTRL_LOOP || ck == FE_CTRL_FOR) {
                    if (want_lbl == 0u || ctrl_stack[ci].covered_mask == want_lbl) {
                        loop_idx = int(ci);
                    }
                }
            }
            if (loop_idx < 0) {
                fe_set_err(st, ERR_BREAK_OUTSIDE_LOOP, btok);
                break;
            }
            if (k == TOK_KW_BREAK) {
                bool emitted_ret = false;
                if (st.pos < st.end_tok && tokens[st.pos].kind != TOK_SEMI &&
                    tokens[st.pos].kind != TOK_RBRACE && tokens[st.pos].kind != TOK_COMMA) {
                    FeVal bv = fe_parse_expr(st, false);
                    if (st.error_code != ERR_NONE) break;
                    FeCtrlFrame lf = ctrl_stack[loop_idx];
                    if (lf.target_reg != 0xFF) {
                        if (lf.target_tv != 0xFF) {
                            fe_uf_unify_desc(st, lf.target_tv, bv.ty, btok);
                            if (st.error_code != ERR_NONE) break;
                            bv = fe_coerce_to_slice(st, fe_uf_resolve(st, lf.target_tv), bv, st.temp_top);
                        }
                        if (fe_ty_is_aggregate(bv.ty) && bv.is_fresh == 0) {
                            uint sz = fe_type_byte_size(bv.ty, structs, enums);
                            uchar tmp = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_ALLOCA, uint(tmp), 0u, 0u, int(sz)));
                            fe_emit_memcpy_qwords(st, tmp, 0u, bv.reg, 0u, sz);
                            fe_emit(st, encode_insn(OP_MOV, uint(lf.target_reg), uint(tmp), 0u, 0));
                        } else if (bv.reg != lf.target_reg) {
                            fe_emit(st, encode_insn(OP_MOV, uint(lf.target_reg), uint(bv.reg), 0u, 0));
                        }
                    } else if (lf.is_tail != 0) {
                        fe_emit_return(st, bv, btok);
                        emitted_ret = true;
                    }
                }
                if (!emitted_ret) {
                    if (break_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, btok); break; }
                    FePatchItem bp;
                    bp.ctrl_idx = uint(loop_idx);
                    bp.jmp_pc = st.pc;
                    break_patches[break_top++] = bp;
                    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
                }
            } else {
                if (ctrl_stack[loop_idx].kind == FE_CTRL_FOR) {
                    if (cont_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, btok); break; }
                    FePatchItem cp;
                    cp.ctrl_idx = uint(loop_idx);
                    cp.jmp_pc = st.pc;
                    cont_patches[cont_top++] = cp;
                    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
                } else {
                    int rel = int(ctrl_stack[loop_idx].loop_start_pc) - int(st.pc);
                    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, rel));
                }
            }
            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) st.pos++;
            continue;
        }

        // --- Bare nested block `{ ... }` (supports tail-value blocks like `dbg!(x)` or `vec![...]`) ---
        if (k == TOK_LBRACE) {
            // Check whether this block is the tail expression of its enclosing frame (next token after `}` is `}`).
            uint bq = st.pos + 1u;
            uint bd = 1u;
            while (bq < st.end_tok && bd > 0u) {
                uint bqk = tokens[bq].kind;
                if (bqk == TOK_LBRACE) bd++;
                else if (bqk == TOK_RBRACE) bd--;
                bq++;
            }
            bool is_tail_blk = (bd == 0u && bq < st.end_tok && tokens[bq].kind == TOK_RBRACE);
            FeCtrlFrame parent_f = ctrl_stack[ctrl_top - 1u];
            st.pos++;
            if (ctrl_top >= FE_MAX_CTRL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
            FeCtrlFrame bf;
            bf.kind = FE_CTRL_BLOCK;
            bf.saved_locals = uchar(st.local_count);
            bf.is_tail = is_tail_blk ? parent_f.is_tail : 0;
            bf.target_reg = is_tail_blk ? parent_f.target_reg : 0xFF;
            bf.target_tv = is_tail_blk ? parent_f.target_tv : 0xFF;
            bf.expect_semi = 0;
            bf.aux_reg = 0; bf.aux_reg2 = 0xFF; bf.slot_reg = 0xFF; bf.flags = 0;
            bf.loop_start_pc = 0u; bf.false_jmp_pc = 0u;
            bf.aux_u32 = 0u; bf.aux_u32_2 = 0u; bf.covered_mask = 0u;
            ctrl_stack[ctrl_top++] = bf;
            continue;
        }

        // --- General Assignment Statement: `lhs (= | += | -= | ...) rhs;` ---
        // Supports: `x = v`, `*r = v`, `p.x = v`, `r.tl.y += v`, `arr[i] = v`, `pts[i].x = v`, `(*r).x = v`
        uint alu_op = 0u;
        uint assign_pos = fe_find_stmt_assign(st, alu_op);
        if (assign_pos != 0xFFFFFFFFu) {
            uint lhs_tok = st.pos;
            bool is_deref_root = false;
            if (tokens[st.pos].kind == TOK_STAR) {
                is_deref_root = true;
                st.pos++;
            } else if (tokens[st.pos].kind == TOK_LPAREN && st.pos + 3u < assign_pos &&
                       tokens[st.pos + 1u].kind == TOK_STAR && tokens[st.pos + 3u].kind == TOK_RPAREN) {
                is_deref_root = true;
                st.pos += 2u; // consume `(*`
            }

            if (st.pos >= assign_pos || (tokens[st.pos].kind != TOK_IDENT && !fe_is_self_val(tokens[st.pos]))) {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            uint root_hash = fe_is_self_val(tokens[st.pos]) ? FE_HASH_SELF : tokens[st.pos].data;
            int li = fe_find_local(st, root_hash);
            if (li < 0) { fe_set_err(st, ERR_UNKNOWN_VAR, st.pos); break; }
            st.pos++;
            if (st.pos < assign_pos && tokens[st.pos].kind == TOK_RPAREN) st.pos++;

            TypeDesc cur_ty = fe_uf_resolve(st, st.local_tv[li]);
            uchar cur_reg = st.local_reg[li];
            bool cur_mut = (st.local_mut[li] != 0);

            if (is_deref_root) {
                if (cur_ty.kind != FE_TY_REF) { fe_set_err(st, ERR_TYPE_MISMATCH, lhs_tok); break; }
                if (!fe_ty_is_mut_ref(cur_ty)) { fe_set_err(st, ERR_IMMUTABLE_ASSIGN, lhs_tok); break; }
                if (st.local_in_mem[li] != 0) {
                    uchar tmp = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(cur_reg), 0u, 0));
                    cur_reg = tmp;
                }
                cur_ty = fe_ty_deref(cur_ty);
                cur_mut = true;
            }

            // Simple direct local variable assignment (`x = rhs` or `x += rhs`)
            if (st.pos == assign_pos && !is_deref_root) {
                if (!cur_mut) { fe_set_err(st, ERR_IMMUTABLE_ASSIGN, lhs_tok); break; }
                st.pos = assign_pos + 1u;
                if (alu_op == 0u && !fe_ty_is_aggregate(cur_ty) && st.local_in_mem[li] == 0 &&
                    fe_try_enter_block_closure(st, ctrl_stack, ctrl_top, cur_reg, st.local_tv[li], 0, 1, 0xFF, 0)) {
                    continue;
                }
                // Control-flow reassignment: `x = if ...`, `x = match ...`, `x = ['lbl:] loop ...`, `x = { ... };`
                if (alu_op == 0u && (st.local_in_mem[li] == 0 || !fe_ty_is_aggregate(cur_ty)) && st.pos < st.end_tok) {
                    uint rk = tokens[st.pos].kind;
                    bool is_lbl_loop = (st.pos + 3u < st.end_tok &&
                        rk == TOK_APOSTROPHE && tokens[st.pos + 1u].kind == TOK_IDENT &&
                        tokens[st.pos + 2u].kind == TOK_COLON && tokens[st.pos + 3u].kind == TOK_KW_LOOP);
                    bool enter_blk = false;
                    if (rk == TOK_LBRACE) {
                        uint bq = st.pos + 1u;
                        uint bd = 1u;
                        while (bq < st.end_tok && bd > 0u) {
                            uint bk = tokens[bq].kind;
                            if (bk == TOK_LBRACE) bd++;
                            else if (bk == TOK_RBRACE) bd--;
                            bq++;
                        }
                        enter_blk = (bd == 0u && (bq >= st.end_tok || tokens[bq].kind == TOK_SEMI || tokens[bq].kind == TOK_RBRACE));
                    }
                    bool enter_if = false;
                    if (rk == TOK_KW_IF) {
                        // Enter full FE_CTRL_IF when the whole `if ... else ...` ends cleanly at `;` or `}`
                        uint q = st.pos + 1u;
                        bool ok_if = true;
                        for (uint chain = 0u; chain < 32u && ok_if; chain++) {
                            uint pd = 0u;
                            while (q < st.end_tok) {
                                uint qk = tokens[q].kind;
                                if (qk == TOK_LPAREN || qk == TOK_LBRACKET) pd++;
                                else if (qk == TOK_RPAREN || qk == TOK_RBRACKET) { if (pd > 0u) pd--; }
                                else if (qk == TOK_LBRACE && pd == 0u) break;
                                q++;
                            }
                            if (q >= st.end_tok || tokens[q].kind != TOK_LBRACE) { ok_if = false; break; }
                            q++;
                            uint bd = 1u;
                            while (q < st.end_tok && bd > 0u) {
                                uint qk = tokens[q].kind;
                                if (qk == TOK_LBRACE) bd++;
                                else if (qk == TOK_RBRACE) bd--;
                                q++;
                            }
                            if (bd != 0u) { ok_if = false; break; }
                            if (q < st.end_tok && tokens[q].kind == TOK_KW_ELSE) {
                                q++;
                                if (q < st.end_tok && tokens[q].kind == TOK_KW_IF) {
                                    q++;
                                    continue;
                                }
                                if (q >= st.end_tok || tokens[q].kind != TOK_LBRACE) { ok_if = false; break; }
                                q++;
                                bd = 1u;
                                while (q < st.end_tok && bd > 0u) {
                                    uint qk = tokens[q].kind;
                                    if (qk == TOK_LBRACE) bd++;
                                    else if (qk == TOK_RBRACE) bd--;
                                    q++;
                                }
                                if (bd != 0u) ok_if = false;
                            }
                            break;
                        }
                        enter_if = ok_if && (q >= st.end_tok || tokens[q].kind == TOK_SEMI || tokens[q].kind == TOK_RBRACE);
                    }

                    if (enter_if || rk == TOK_KW_MATCH || rk == TOK_KW_LOOP || is_lbl_loop || enter_blk) {
                        if (st.local_count + 3u >= FE_MAX_LOCALS || ctrl_top >= FE_MAX_CTRL_STACK) {
                            fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
                            break;
                        }
                        uchar saved_lc = uchar(st.local_count);
                        uchar target_r = cur_reg;
                        uchar slot_r = 0xFF;
                        uchar cflags = 0;
                        if (st.local_in_mem[li] != 0) {
                            uint ti = st.local_count++;
                            st.local_hash[ti] = 0u; st.local_reg[ti] = uchar(ti);
                            st.local_mut[ti] = 0; st.local_in_mem[ti] = 0; st.local_tv[ti] = 0xFF;
                            target_r = uchar(ti); slot_r = cur_reg; cflags = 2;
                        }
                        if (st.local_count > st.max_regs) st.max_regs = st.local_count;
                        st.temp_top = st.local_count;

                        if (enter_if) {
                            uint if_tok = st.pos;
                            st.pos++; // consume `if`
                            uint false_jmp = fe_parse_cond_or_let(st, if_tok);
                            if (st.error_code != ERR_NONE) break;
                            FeCtrlFrame cf;
                            cf.kind = FE_CTRL_IF;
                            cf.saved_locals = saved_lc;
                            cf.is_tail = 0;
                            cf.target_reg = target_r;
                            cf.target_tv = st.local_tv[li];
                            cf.expect_semi = 1;
                            cf.aux_reg = 0; cf.aux_reg2 = 0xFF; cf.slot_reg = slot_r; cf.flags = cflags;
                            cf.loop_start_pc = 0u; cf.false_jmp_pc = false_jmp;
                            cf.aux_u32 = 0u; cf.aux_u32_2 = 0u; cf.covered_mask = 0u;
                            ctrl_stack[ctrl_top++] = cf;
                            continue;
                        } else if (rk == TOK_KW_MATCH) {
                            st.pos++; // consume `match`
                            FeVal scrut = fe_parse_expr(st, true);
                            if (st.error_code != ERR_NONE) break;
                            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                                fe_set_err(st, ERR_SYNTAX, st.pos);
                                break;
                            }
                            st.pos++; // consume `{`
                            TypeDesc scrut_ty = scrut.ty;
                            uchar scrut_val_reg = scrut.reg;
                            if (scrut_ty.kind == FE_TY_REF) {
                                TypeDesc inner = fe_ty_deref(scrut_ty);
                                if (!fe_ty_is_aggregate(inner)) {
                                    uchar tmp = fe_alloc_temp(st);
                                    fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(scrut_val_reg), 0u, 0));
                                    scrut_val_reg = tmp;
                                }
                                scrut_ty = inner;
                            }
                            uint si = st.local_count++;
                            uchar r_scrut = uchar(si);
                            st.local_hash[si] = 0u; st.local_reg[si] = r_scrut;
                            st.local_mut[si] = 0; st.local_in_mem[si] = 0; st.local_tv[si] = fe_uf_new(st, scrut_ty);
                            if (scrut_val_reg != r_scrut) {
                                fe_emit(st, encode_insn(OP_MOV, uint(r_scrut), uint(scrut_val_reg), 0u, 0));
                            }
                            uchar r_tag = r_scrut;
                            if (scrut_ty.kind == FE_TY_ENUM) {
                                uint ti = st.local_count++;
                                r_tag = uchar(ti);
                                st.local_hash[ti] = 0u; st.local_reg[ti] = r_tag;
                                st.local_mut[ti] = 0; st.local_in_mem[ti] = 0; st.local_tv[ti] = 0xFF;
                                fe_emit(st, encode_insn(OP_LOAD64, uint(r_tag), uint(r_scrut), 0u, 0));
                            }
                            if (st.local_count > st.max_regs) st.max_regs = st.local_count;
                            st.temp_top = st.local_count;
                            FeCtrlFrame mf;
                            mf.kind = FE_CTRL_MATCH;
                            mf.saved_locals = saved_lc;
                            mf.is_tail = 0;
                            mf.target_reg = target_r;
                            mf.target_tv = st.local_tv[li];
                            mf.expect_semi = 1;
                            mf.aux_reg = r_scrut;
                            mf.aux_reg2 = r_tag;
                            mf.slot_reg = slot_r;
                            mf.flags = cflags;
                            mf.loop_start_pc = 0u;
                            mf.false_jmp_pc = 0xFFFFFFFFu;
                            mf.aux_u32 = scrut_ty.kind;
                            mf.aux_u32_2 = scrut_ty.id;
                            mf.covered_mask = 0u;
                            ctrl_stack[ctrl_top++] = mf;
                            continue;
                        } else if (rk == TOK_KW_LOOP || is_lbl_loop) {
                            uint loop_lbl = 0u;
                            if (is_lbl_loop) {
                                loop_lbl = tokens[st.pos + 1u].data;
                                st.pos += 3u;
                            }
                            st.pos++; // consume `loop`
                            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                                fe_set_err(st, ERR_SYNTAX, st.pos);
                                break;
                            }
                            st.pos++; // consume `{`
                            FeCtrlFrame lf;
                            lf.kind = FE_CTRL_LOOP;
                            lf.saved_locals = saved_lc;
                            lf.is_tail = 0;
                            lf.target_reg = target_r;
                            lf.target_tv = st.local_tv[li];
                            lf.expect_semi = 1;
                            lf.aux_reg = 0; lf.aux_reg2 = 0xFF; lf.slot_reg = slot_r; lf.flags = cflags;
                            lf.loop_start_pc = st.pc; lf.false_jmp_pc = 0u;
                            lf.aux_u32 = 0u; lf.aux_u32_2 = 0u; lf.covered_mask = loop_lbl;
                            ctrl_stack[ctrl_top++] = lf;
                            continue;
                        } else {
                            // `x = { ... };`
                            st.pos++; // consume `{`
                            FeCtrlFrame bf;
                            bf.kind = FE_CTRL_BLOCK;
                            bf.saved_locals = saved_lc;
                            bf.is_tail = 0;
                            bf.target_reg = target_r;
                            bf.target_tv = st.local_tv[li];
                            bf.expect_semi = 1;
                            bf.aux_reg = 0; bf.aux_reg2 = 0xFF; bf.slot_reg = slot_r; bf.flags = cflags;
                            bf.loop_start_pc = 0u; bf.false_jmp_pc = 0u;
                            bf.aux_u32 = 0u; bf.aux_u32_2 = 0u; bf.covered_mask = 0u;
                            ctrl_stack[ctrl_top++] = bf;
                            continue;
                        }
                    }
                }
                FeVal rhs = fe_parse_expr(st, false);
                if (st.error_code != ERR_NONE) break;

                if (alu_op == OP_SHL || alu_op == OP_SHR) {
                    if ((!fe_ty_is_int(cur_ty) && cur_ty.kind != FE_TY_UNKNOWN) ||
                        (!fe_ty_is_int(rhs.ty) && rhs.ty.kind != FE_TY_UNKNOWN)) {
                        fe_set_err(st, ERR_TYPE_MISMATCH, lhs_tok);
                        break;
                    }
                } else {
                    fe_uf_unify_desc(st, st.local_tv[li], rhs.ty, lhs_tok);
                    if (st.error_code != ERR_NONE) break;
                }
                TypeDesc final_ty = fe_uf_resolve(st, st.local_tv[li]);
                rhs = fe_coerce_to_slice(st, final_ty, rhs, st.temp_top);
                uint eff_alu = (alu_op != 0u) ? fe_typed_bin_op(alu_op, final_ty) : 0u;

                if (fe_ty_is_aggregate(final_ty)) {
                    if (eff_alu != 0u) { fe_set_err(st, ERR_TYPE_MISMATCH, assign_pos); break; }
                    uint sz = fe_type_byte_size(final_ty, structs, enums);
                    uchar dst_p = cur_reg;
                    if (st.local_in_mem[li] != 0) {
                        uchar tmp_p = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_LOAD64, uint(tmp_p), uint(cur_reg), 0u, 0));
                        dst_p = tmp_p;
                    }
                    fe_emit_memcpy_qwords(st, dst_p, 0u, rhs.reg, 0u, sz);
                } else if (st.local_in_mem[li] != 0) {
                    if (eff_alu == 0u) {
                        fe_emit(st, encode_insn(OP_STORE64, uint(cur_reg), uint(rhs.reg), 0u, 0));
                    } else {
                        uchar old_v = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_LOAD64, uint(old_v), uint(cur_reg), 0u, 0));
                        fe_emit(st, encode_insn(eff_alu, uint(old_v), uint(old_v), uint(rhs.reg), 0));
                        fe_emit_int_narrow(st, old_v, final_ty);
                        fe_emit(st, encode_insn(OP_STORE64, uint(cur_reg), uint(old_v), 0u, 0));
                    }
                } else {
                    if (eff_alu == 0u) {
                        if (rhs.reg != cur_reg) fe_emit(st, encode_insn(OP_MOV, uint(cur_reg), uint(rhs.reg), 0u, 0));
                    } else {
                        fe_emit(st, encode_insn(eff_alu, uint(cur_reg), uint(cur_reg), uint(rhs.reg), 0));
                        fe_emit_int_narrow(st, cur_reg, final_ty);
                    }
                }
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) st.pos++;
                continue;
            }

            // Memory-targeted LHS: `*r = rhs`, `p.x = rhs`, `t.0 = rhs`, `arr[i] = rhs`, `s[i] = rhs`, `pts[i].x = rhs`
            uchar addr_reg = cur_reg;
            if (!is_deref_root && st.local_in_mem[li] != 0 && (fe_ty_is_aggregate(cur_ty) || cur_ty.kind == FE_TY_REF)) {
                uchar tmp_p = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD64, uint(tmp_p), uint(cur_reg), 0u, 0));
                addr_reg = tmp_p;
            }
            uint  pending_off = 0u;
            bool  use_idx_store = false;
            bool  use_byte_store = (is_deref_root && cur_ty.kind == FE_TY_U8);
            uchar idx_reg = 0;

            while (st.pos < assign_pos && st.error_code == ERR_NONE) {
                uint pk = tokens[st.pos].kind;
                if (pk == TOK_DOT) {
                    st.pos++; // consume `.`
                    if (cur_ty.kind == FE_TY_REF) {
                        if (!fe_ty_is_mut_ref(cur_ty)) { fe_set_err(st, ERR_IMMUTABLE_ASSIGN, st.pos); break; }
                        cur_ty = fe_ty_deref(cur_ty);
                        cur_mut = true;
                    }
                    if (!cur_mut) { fe_set_err(st, ERR_IMMUTABLE_ASSIGN, lhs_tok); break; }
                    if (st.pos < assign_pos && tokens[st.pos].kind == TOK_INT && cur_ty.kind == FE_TY_TUPLE) {
                        uint tidx = tokens[st.pos].data;
                        if (tidx >= cur_ty.len) { fe_set_err(st, ERR_UNKNOWN_FIELD, st.pos); break; }
                        pending_off += fe_tuple_elem_offset(cur_ty, tidx, structs, enums);
                        cur_ty = fe_tuple_elem_ty(cur_ty, tidx);
                        st.pos++;
                        continue;
                    }
                    if (st.pos < assign_pos && tokens[st.pos].kind == TOK_INT && cur_ty.kind == FE_TY_STRUCT) {
                        uint tidx = tokens[st.pos].data;
                        StructDef sdef = structs[cur_ty.id];
                        if (tidx >= sdef.field_count) { fe_set_err(st, ERR_UNKNOWN_FIELD, st.pos); break; }
                        FieldDef fd = fields[sdef.field_start + tidx];
                        pending_off += fd.byte_offset;
                        cur_ty = fd.ty;
                        st.pos++;
                        continue;
                    }
                    if (st.pos >= assign_pos || tokens[st.pos].kind != TOK_IDENT) {
                        fe_set_err(st, ERR_SYNTAX, st.pos);
                        break;
                    }
                    if (cur_ty.kind != FE_TY_STRUCT) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break; }
                    int fi = fe_find_field(st, cur_ty.id, tokens[st.pos].data);
                    if (fi < 0) { fe_set_err(st, ERR_UNKNOWN_FIELD, st.pos); break; }
                    FieldDef fd = fields[structs[cur_ty.id].field_start + uint(fi)];
                    pending_off += fd.byte_offset;
                    cur_ty = fd.ty;
                    st.pos++;
                } else if (pk == TOK_LBRACKET) {
                    st.pos++; // consume `[`
                    if (cur_ty.kind == FE_TY_REF) {
                        if (!fe_ty_is_mut_ref(cur_ty)) { fe_set_err(st, ERR_IMMUTABLE_ASSIGN, st.pos); break; }
                        cur_ty = fe_ty_deref(cur_ty);
                        cur_mut = true;
                    }
                    bool is_slice_lhs = (cur_ty.kind == FE_TY_SLICE);
                    TypeDesc vec_elem_lhs = (cur_ty.kind == FE_TY_STRUCT) ? fe_vec_elem_ty(st, cur_ty) : fe_ty_unknown();
                    bool is_vec_lhs = (vec_elem_lhs.kind != FE_TY_UNKNOWN);
                    if (is_slice_lhs) {
                        if (!fe_ty_is_mut_slice(cur_ty)) { fe_set_err(st, ERR_IMMUTABLE_ASSIGN, lhs_tok); break; }
                        cur_mut = true;
                    } else if (is_vec_lhs) {
                        if (!cur_mut) { fe_set_err(st, ERR_IMMUTABLE_ASSIGN, lhs_tok); break; }
                    } else {
                        if (!cur_mut) { fe_set_err(st, ERR_IMMUTABLE_ASSIGN, lhs_tok); break; }
                        if (cur_ty.kind != FE_TY_ARRAY) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break; }
                    }

                    // Flush any accumulated struct/tuple offset before indexing!
                    if (pending_off != 0u) {
                        uchar next_addr = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_ADD_IMM, uint(next_addr), uint(addr_reg), 0u, int(pending_off)));
                        addr_reg = next_addr;
                        pending_off = 0u;
                    }

                    // Protect `addr_reg` while evaluating index expression!
                    if (uint(addr_reg) >= st.temp_top) st.temp_top = uint(addr_reg) + 1u;
                    FeVal iv = fe_parse_expr(st, false);
                    if (st.error_code != ERR_NONE) break;
                    if (st.pos >= assign_pos || tokens[st.pos].kind != TOK_RBRACKET) {
                        fe_set_err(st, ERR_SYNTAX, st.pos);
                        break;
                    }
                    st.pos++; // consume `]`
                    if (!fe_ty_is_int(iv.ty) && iv.ty.kind != FE_TY_UNKNOWN) {
                        fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                        break;
                    }

                    st.temp_top = max(st.temp_top, max(uint(addr_reg) + 1u, uint(iv.reg) + 1u));
                    uchar data_ptr = addr_reg;
                    if (is_slice_lhs || is_vec_lhs) {
                        uchar r_ptr = fe_alloc_temp(st);
                        uchar r_len = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(addr_reg), 0u, 0));
                        fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(addr_reg), 0u, 8));
                        fe_emit_bounds_check_reg(st, iv.reg, r_len);
                        data_ptr = r_ptr;
                    } else {
                        fe_emit_bounds_check(st, iv.reg, cur_ty.len);
                    }

                    TypeDesc elem_ty = is_vec_lhs ? vec_elem_lhs : fe_ty_elem(cur_ty);
                    uint esz = is_vec_lhs ? 8u : fe_elem_stride(elem_ty, structs, enums);

                    if (!is_vec_lhs && elem_ty.kind == FE_TY_U8 && st.pos == assign_pos) {
                        uchar next_addr = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_ADD, uint(next_addr), uint(data_ptr), uint(iv.reg), 0));
                        addr_reg = next_addr;
                        use_byte_store = true;
                        cur_ty = elem_ty;
                        st.temp_top = uint(addr_reg) + 1u;
                    } else if (st.pos == assign_pos && !fe_ty_is_aggregate(elem_ty)) {
                        // Fast path: final step is 8B scalar array/slice element -> `OP_STORE_IDX64`!
                        uchar protected_idx = fe_alloc_temp(st);
                        if (iv.reg != protected_idx) {
                            fe_emit(st, encode_insn(OP_MOV, uint(protected_idx), uint(iv.reg), 0u, 0));
                        }
                        addr_reg = data_ptr;
                        idx_reg = protected_idx;
                        use_idx_store = true;
                        cur_ty = elem_ty;
                    } else {
                        uchar next_addr = fe_alloc_temp(st);
                        if (esz == 1u) {
                            fe_emit(st, encode_insn(OP_ADD, uint(next_addr), uint(data_ptr), uint(iv.reg), 0));
                        } else {
                            uchar r_sz = fe_alloc_temp(st);
                            uchar r_off = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
                            fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(iv.reg), uint(r_sz), 0));
                            fe_emit(st, encode_insn(OP_ADD, uint(next_addr), uint(data_ptr), uint(r_off), 0));
                        }
                        addr_reg = next_addr;
                        cur_ty = elem_ty;
                        st.temp_top = uint(addr_reg) + 1u;
                    }
                } else {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
            }
            if (st.error_code != ERR_NONE) break;
            if (!cur_mut) { fe_set_err(st, ERR_IMMUTABLE_ASSIGN, lhs_tok); break; }

            // Protect `addr_reg` (and `idx_reg`) from being overwritten while evaluating RHS!
            uint rhs_floor = st.local_count;
            if (uint(addr_reg) >= rhs_floor) rhs_floor = uint(addr_reg) + 1u;
            if (use_idx_store && uint(idx_reg) >= rhs_floor) rhs_floor = uint(idx_reg) + 1u;
            st.temp_top = rhs_floor;

            st.pos = assign_pos + 1u; // consume assignment operator
            FeVal rhs = fe_parse_expr(st, false);
            if (st.error_code != ERR_NONE) break;

            TypeDesc merged = cur_ty;
            if (alu_op == OP_SHL || alu_op == OP_SHR) {
                if ((!fe_ty_is_int(cur_ty) && cur_ty.kind != FE_TY_UNKNOWN) ||
                    (!fe_ty_is_int(rhs.ty) && rhs.ty.kind != FE_TY_UNKNOWN)) {
                    fe_set_err(st, ERR_TYPE_MISMATCH, assign_pos);
                    break;
                }
            } else if (!fe_check_assignable(cur_ty, rhs.ty, merged)) {
                fe_set_err(st, fe_is_mut_mismatch(cur_ty, rhs.ty) ? ERR_IMMUTABLE_ASSIGN : ERR_TYPE_MISMATCH, assign_pos);
                break;
            }
            rhs = fe_coerce_to_slice(st, cur_ty, rhs, max(st.temp_top, rhs_floor));
            uint eff_alu = (alu_op != 0u) ? fe_typed_bin_op(alu_op, cur_ty) : 0u;

            if (use_byte_store) {
                if (eff_alu == 0u) {
                    fe_emit(st, encode_insn(OP_STORE8, uint(addr_reg), uint(rhs.reg), 0u, int(pending_off)));
                } else {
                    uchar old_v = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD8, uint(old_v), uint(addr_reg), 0u, int(pending_off)));
                    fe_emit(st, encode_insn(eff_alu, uint(old_v), uint(old_v), uint(rhs.reg), 0));
                    fe_emit_int_narrow(st, old_v, cur_ty);
                    fe_emit(st, encode_insn(OP_STORE8, uint(addr_reg), uint(old_v), 0u, int(pending_off)));
                }
            } else if (use_idx_store) {
                if (eff_alu == 0u) {
                    fe_emit(st, encode_insn(OP_STORE_IDX64, uint(addr_reg), uint(idx_reg), uint(rhs.reg), 0));
                } else {
                    uchar old_v = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(old_v), uint(addr_reg), uint(idx_reg), 0));
                    fe_emit(st, encode_insn(eff_alu, uint(old_v), uint(old_v), uint(rhs.reg), 0));
                    fe_emit_int_narrow(st, old_v, cur_ty);
                    fe_emit(st, encode_insn(OP_STORE_IDX64, uint(addr_reg), uint(idx_reg), uint(old_v), 0));
                }
            } else if (fe_ty_is_aggregate(cur_ty)) {
                if (eff_alu != 0u) { fe_set_err(st, ERR_TYPE_MISMATCH, assign_pos); break; }
                uint sz = fe_type_byte_size(cur_ty, structs, enums);
                fe_emit_memcpy_qwords(st, addr_reg, pending_off, rhs.reg, 0u, sz);
            } else {
                if (eff_alu == 0u) {
                    fe_emit(st, encode_insn(OP_STORE64, uint(addr_reg), uint(rhs.reg), 0u, int(pending_off)));
                } else {
                    uchar old_v = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD64, uint(old_v), uint(addr_reg), 0u, int(pending_off)));
                    fe_emit(st, encode_insn(eff_alu, uint(old_v), uint(old_v), uint(rhs.reg), 0));
                    fe_emit_int_narrow(st, old_v, cur_ty);
                    fe_emit(st, encode_insn(OP_STORE64, uint(addr_reg), uint(old_v), 0u, int(pending_off)));
                }
            }

            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) st.pos++;
            continue;
        }

        // --- Block-body closure call statement / tail expression (`cl(args...);` or `cl(args...)`) ---
        {
            FeCtrlFrame cur_f = ctrl_stack[ctrl_top - 1u];
            // Check whether call is followed by `;` (statement -> no tail) or `}` (tail -> forward frame target!)
            if (st.pos + 1u < st.end_tok && tokens[st.pos].kind == TOK_IDENT &&
                tokens[st.pos + 1u].kind == TOK_LPAREN &&
                fe_find_closure(st, tokens[st.pos].data) >= 0 &&
                st.closures[fe_find_closure(st, tokens[st.pos].data)].is_block != 0u) {
                uint sp = st.pos + 2u;
                uint sd = 1u;
                while (sp < st.end_tok && sd > 0u) {
                    uint spk = tokens[sp].kind;
                    if (spk == TOK_LPAREN || spk == TOK_LBRACKET || spk == TOK_LBRACE) sd++;
                    else if (spk == TOK_RPAREN || spk == TOK_RBRACKET || spk == TOK_RBRACE) sd--;
                    sp++;
                }
                bool is_stmt_semi = (sp < st.end_tok && tokens[sp].kind == TOK_SEMI);
                uchar cl_tgt = is_stmt_semi ? 0xFF : cur_f.target_reg;
                uchar cl_tv  = is_stmt_semi ? 0xFF : cur_f.target_tv;
                uchar cl_tl  = is_stmt_semi ? 0 : cur_f.is_tail;
                if (fe_try_enter_block_closure(st, ctrl_stack, ctrl_top, cl_tgt, cl_tv, cl_tl, is_stmt_semi ? 1 : 0, 0xFF, 0)) {
                    continue;
                }
            }
        }

        // --- Expression statement (`expr;`) or tail expression (`expr` right before `}`) ---
        uint expr_tok = st.pos;
        FeVal ev = fe_parse_expr(st, false);
        if (st.error_code != ERR_NONE) break;

        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) {
            st.pos++;
        } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_RBRACE) {
            FeCtrlFrame frame = ctrl_stack[ctrl_top - 1u];
            if (frame.target_reg != 0xFF) {
                if (frame.target_tv != 0xFF) {
                    fe_uf_unify_desc(st, frame.target_tv, ev.ty, expr_tok);
                    if (st.error_code != ERR_NONE) break;
                    ev = fe_coerce_to_slice(st, fe_uf_resolve(st, frame.target_tv), ev, st.temp_top);
                }
                if (fe_ty_is_aggregate(ev.ty) && ev.is_fresh == 0) {
                    uint sz = fe_type_byte_size(ev.ty, structs, enums);
                    uchar tmp = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_ALLOCA, uint(tmp), 0u, 0u, int(sz)));
                    fe_emit_memcpy_qwords(st, tmp, 0u, ev.reg, 0u, sz);
                    fe_emit(st, encode_insn(OP_MOV, uint(frame.target_reg), uint(tmp), 0u, 0));
                } else if (ev.reg != frame.target_reg) {
                    fe_emit(st, encode_insn(OP_MOV, uint(frame.target_reg), uint(ev.reg), 0u, 0));
                }
            } else if (frame.is_tail != 0) {
                fe_emit_return(st, ev, expr_tok);
            }
        } else {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            break;
        }
    }

    FnCompileResult res;
    res.code_len = (st.error_code == ERR_NONE) ? st.pc : 0u;
    res.max_regs = st.max_regs;
    res.error_code = st.error_code;
    res.error_tok = st.error_tok;
    results[fid] = res;
}

// ============================================================================
// Stage C: Parallel Pack & Relocate (1 GPU thread per final instruction)
// ============================================================================

kernel void fe_extract_code_lens(
    device const FnCompileResult* results   [[buffer(0)]],
    device uint*                  code_lens [[buffer(1)]],
    constant uint&                num_fns   [[buffer(2)]],
    uint fid [[thread_position_in_grid]]
) {
    if (fid >= num_fns) return;
    code_lens[fid] = results[fid].code_len;
}

kernel void fe_pack_and_relocate(
    device const uint*  fn_code_offsets [[buffer(0)]],
    device const uint*  scratch_offsets [[buffer(1)]],
    device const ulong* scratch_code    [[buffer(2)]],
    device ulong*       final_code      [[buffer(3)]],
    constant uint&      num_fns         [[buffer(4)]],
    constant uint&      total_insns     [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total_insns) return;

    uint lo = 0u;
    uint hi = num_fns;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (fn_code_offsets[mid] <= gid) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    uint f = lo - 1u;
    uint local_pc = gid - fn_code_offsets[f];
    ulong insn = scratch_code[scratch_offsets[f] + local_pc];

    if ((insn & 0xFFUL) == OP_CALL) {
        uint callee_id = uint(insn >> 32);
        uint callee_pc = fn_code_offsets[callee_id];
        insn = (insn & 0xFFFFFFFFUL) | (ulong(callee_pc) << 32);
    }

    final_code[gid] = insn;
}
