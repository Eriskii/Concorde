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
constant uint FE_HASH_CHUNKS_EXACT          = 0x58ae5b97u;
constant uint FE_HASH_CHUNKS_EXACT_MUT      = 0x862ca3eeu;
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
constant uint FE_HASH_EQ_IGNORE_ASCII_CASE  = 0xb49dbadbu;
constant uint FE_HASH_REPLACEMENT_CHARACTER = 0x226439e7u;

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
constant uint FE_HASH_BI_VEC_STRIDE = 0x8bd47df3u;
constant uint FE_HASH_BI_VEC_LOAD   = 0xdc2c715eu;
constant uint FE_HASH_BI_VEC_STORE  = 0xe9cb40afu;
constant uint FE_HASH_BI_ENUM_AS_REF = 0x443edb7fu;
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
constant uint FE_HASH_ERIS_STR_EQ_ICASE    = 0x07d1da63u;
constant uint FE_HASH_UPPER_MIN     = 0x0e45f4b7u;
constant uint FE_HASH_UPPER_MAX     = 0x1c599279u;
constant uint FE_HASH_UPPER_BITS    = 0x4e9646b9u;
constant uint FE_HASH_INFINITY      = 0x870b68b9u;
constant uint FE_HASH_NEG_INFINITY  = 0x2d63e6fau;
constant uint FE_HASH_MIN_POSITIVE  = 0x94fb92abu;
constant uint FE_HASH_EPSILON       = 0x8fcce5fdu;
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
constant uint FE_BI_VEC_STRIDE          = 51u;
constant uint FE_BI_VEC_LOAD            = 52u;
constant uint FE_BI_VEC_STORE           = 53u;
constant uint FE_BI_ENUM_AS_REF         = 54u;
constant uint FE_BI_SEQ_ROTATE_LEFT     = 55u;
constant uint FE_BI_SEQ_ROTATE_RIGHT    = 56u;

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

