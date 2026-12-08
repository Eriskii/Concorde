#include <metal_stdlib>
using namespace metal;

constant uint LEX_CHUNK_SIZE = 256;
constant uint SCAN_TG_SIZE = 256;
constant uint SCAN_U32_BLOCK_ITEMS = 1024;

// --- Token Kinds (mirrors src/bytecode.rs 1:1) ---
constant uint TOK_EOF        = 0;
constant uint TOK_IDENT      = 1;
constant uint TOK_INT        = 2;
constant uint TOK_STRING     = 3;
constant uint TOK_CHAR       = 4;
constant uint TOK_FLOAT      = 5;
constant uint TOK_INT_U64    = 6;
constant uint TOK_INT_U32    = 7;
constant uint TOK_INT_U8     = 8;
constant uint TOK_INT_I32    = 9;

constant uint TOK_KW_FN       = 10;
constant uint TOK_KW_LET      = 11;
constant uint TOK_KW_MUT      = 12;
constant uint TOK_KW_IF       = 13;
constant uint TOK_KW_ELSE     = 14;
constant uint TOK_KW_WHILE    = 15;
constant uint TOK_KW_LOOP     = 16;
constant uint TOK_KW_BREAK    = 17;
constant uint TOK_KW_CONTINUE = 18;
constant uint TOK_KW_RETURN   = 19;
constant uint TOK_KW_TRUE     = 20;
constant uint TOK_KW_FALSE    = 21;
constant uint TOK_KW_PUB      = 22;

constant uint TOK_KW_STRUCT   = 23;
constant uint TOK_KW_ENUM     = 24;
constant uint TOK_KW_MATCH    = 25;
constant uint TOK_KW_IMPL     = 26;
constant uint TOK_KW_TRAIT    = 27;
constant uint TOK_KW_CONST    = 28;
constant uint TOK_KW_FOR      = 29;

constant uint TOK_LPAREN   = 30;
constant uint TOK_RPAREN   = 31;
constant uint TOK_LBRACE   = 32;
constant uint TOK_RBRACE   = 33;
constant uint TOK_LBRACKET = 34;
constant uint TOK_RBRACKET = 35;
constant uint TOK_COMMA    = 36;
constant uint TOK_SEMI     = 37;
constant uint TOK_COLON    = 38;
constant uint TOK_ARROW    = 39;

constant uint TOK_PLUS    = 40;
constant uint TOK_MINUS   = 41;
constant uint TOK_STAR    = 42;
constant uint TOK_SLASH   = 43;
constant uint TOK_PERCENT = 44;
constant uint TOK_AMP     = 45;
constant uint TOK_PIPE    = 46;
constant uint TOK_CARET   = 47;
constant uint TOK_BANG    = 48;
constant uint TOK_SHL     = 49;
constant uint TOK_SHR     = 50;

constant uint TOK_EQ_EQ     = 51;
constant uint TOK_BANG_EQ   = 52;
constant uint TOK_LT        = 53;
constant uint TOK_LE        = 54;
constant uint TOK_GT        = 55;
constant uint TOK_GE        = 56;
constant uint TOK_AMP_AMP   = 57;
constant uint TOK_PIPE_PIPE = 58;

constant uint TOK_EQ         = 60;
constant uint TOK_PLUS_EQ    = 61;
constant uint TOK_MINUS_EQ   = 62;
constant uint TOK_STAR_EQ    = 63;
constant uint TOK_SLASH_EQ   = 64;
constant uint TOK_PERCENT_EQ = 65;
constant uint TOK_AMP_EQ     = 66;
constant uint TOK_PIPE_EQ    = 67;
constant uint TOK_CARET_EQ   = 68;
constant uint TOK_SHL_EQ     = 69;
constant uint TOK_SHR_EQ     = 70;

constant uint TOK_KW_IN       = 71;
constant uint TOK_KW_AS       = 72;
constant uint TOK_KW_SELF_VAL = 73;
constant uint TOK_KW_SELF_TY  = 74;
constant uint TOK_KW_TYPE     = 75;
constant uint TOK_KW_MOD      = 76;
constant uint TOK_KW_USE      = 77;
constant uint TOK_KW_WHERE    = 78;
constant uint TOK_KW_REF      = 79;

constant uint TOK_DOT         = 80;
constant uint TOK_DOT_DOT     = 81;
constant uint TOK_DOT_DOT_EQ  = 82;
constant uint TOK_COLON_COLON = 83;
constant uint TOK_FAT_ARROW   = 84;
constant uint TOK_QUESTION    = 85;
constant uint TOK_AT          = 86;
constant uint TOK_HASH        = 87;
constant uint TOK_TILDE       = 88;
constant uint TOK_UNDERSCORE  = 89;
constant uint TOK_APOSTROPHE  = 90;

constant uint TOK_UNKNOWN = 255;

// --- Bytecode / Flat MIR Opcodes ---
constant uint OP_NOP         = 0;
constant uint OP_LOAD_IMM    = 1;
constant uint OP_LOAD_HI32   = 2;
constant uint OP_MOV         = 3;
constant uint OP_ADD         = 4;
constant uint OP_SUB         = 5;
constant uint OP_MUL         = 6;
constant uint OP_DIV         = 7;
constant uint OP_MOD         = 8;
constant uint OP_BIT_AND     = 9;
constant uint OP_BIT_OR      = 10;
constant uint OP_BIT_XOR     = 11;
constant uint OP_SHL         = 12;
constant uint OP_SHR         = 13;
constant uint OP_NEG         = 14;
constant uint OP_NOT         = 15;
constant uint OP_EQ          = 16;
constant uint OP_NE          = 17;
constant uint OP_LT          = 18;
constant uint OP_LE          = 19;
constant uint OP_GT          = 20;
constant uint OP_GE          = 21;
constant uint OP_JMP         = 22;
constant uint OP_JZ          = 23;
constant uint OP_JNZ         = 24;
constant uint OP_CALL        = 25;
constant uint OP_RET         = 26;
constant uint OP_RET_VOID    = 27;
constant uint OP_BOOL_NORM   = 28;
constant uint OP_ALLOCA      = 29;
constant uint OP_LOAD64      = 30;
constant uint OP_STORE64     = 31;
constant uint OP_LOAD_IDX64  = 32;
constant uint OP_STORE_IDX64 = 33;
constant uint OP_ADD_IMM     = 34;
constant uint OP_TRAP        = 35;
constant uint OP_BIT_NOT     = 36;
constant uint OP_EXTERN_CALL = 37;
constant uint OP_LOAD8       = 38;
constant uint OP_STORE8      = 39;
constant uint OP_RODATA_ADDR = 40;
constant uint OP_BOUNDS_CHK  = 41;
constant uint OP_CMP_JZ      = 42;

// Unsigned 64-bit integer opcodes (Milestone 6)
constant uint OP_UDIV        = 43;
constant uint OP_UMOD        = 44;
constant uint OP_LSHR        = 45;
constant uint OP_ULT         = 46;
constant uint OP_ULE         = 47;
constant uint OP_UGT         = 48;
constant uint OP_UGE         = 49;

// Native IEEE-754 f64 floating-point opcodes (Milestone 6)
constant uint OP_FADD        = 50;
constant uint OP_FSUB        = 51;
constant uint OP_FMUL        = 52;
constant uint OP_FDIV        = 53;
constant uint OP_FNEG        = 54;
constant uint OP_FSQRT       = 55;
constant uint OP_FABS        = 56;
constant uint OP_FEQ         = 57;
constant uint OP_FNE         = 58;
constant uint OP_FLT         = 59;
constant uint OP_FLE         = 60;
constant uint OP_FGT         = 61;
constant uint OP_FGE         = 62;
constant uint OP_I64_TO_F64  = 63;
constant uint OP_U64_TO_F64  = 64;
constant uint OP_F64_TO_I64  = 65;
constant uint OP_F64_TO_U64  = 66;

// Fast-path immediate shift/mask/rotate & byte-indexed load/store opcodes (Milestone 8)
constant uint OP_SHL_IMM     = 67;
constant uint OP_SHR_IMM     = 68;
constant uint OP_LSHR_IMM    = 69;
constant uint OP_AND_MASK    = 70;
constant uint OP_ROR_IMM     = 71;
constant uint OP_LOAD_IDX8   = 72;
constant uint OP_STORE_IDX8  = 73;
// Fused multiply-add / multiply-sub opcodes (Milestone 16)
constant uint OP_MADD        = 74;
constant uint OP_MSUB        = 75;
constant uint OP_FMADD       = 76;
// Native 1-insn IEEE-754 f64 rounding opcodes (Milestone 17)
constant uint OP_FFLOOR      = 77;
constant uint OP_FCEIL       = 78;
constant uint OP_FROUND      = 79;
constant uint OP_FTRUNC      = 80;
// Branchless conditional select (Milestone 18 -> ARM64 CSEL / FCSEL)
constant uint OP_SELECT      = 81;
// Native hardware bit-intrinsics (Milestone 20 -> ARM64 CLZ / RBIT+CLZ / REV / CNT+ADDV)
constant uint OP_CLZ         = 82;
constant uint OP_CTZ         = 83;
constant uint OP_BSWAP       = 84;
constant uint OP_POPCNT      = 85;
// Fused compare + branchless select (Milestone 21 -> ARM64 CMP/FCMP + CSEL/FCSEL)
constant uint OP_CMP_SELECT  = 86;
// Strength-reduced magic constant division/modulo & single-bit test-and-branch (Milestone 27)
constant uint OP_UDIV_IMM    = 87;
constant uint OP_UMOD_IMM    = 88;
constant uint OP_TBZ         = 89;
// Bit-clear & shifted-register add/sub fusion (Milestone 31 -> ARM64 BIC / ADD|SUB LSL #k)
constant uint OP_BIT_BIC     = 90;
constant uint OP_ADD_SHL     = 91;
constant uint OP_LDP64       = 92;
constant uint OP_STP64       = 93;
// Shifted-register XOR & conditional increment fusion (Milestone 35 -> ARM64 EOR <st> #k / CMP+CSINC)
constant uint OP_XOR_SHIFT   = 94;
constant uint OP_CINC        = 95;

// Condition codes for OP_CMP_JZ (`cond ^ 1u` is always the exact logical negation)
constant uint CMP_COND_EQ       = 0;
constant uint CMP_COND_NE       = 1;
constant uint CMP_COND_LT       = 2;
constant uint CMP_COND_GE       = 3;
constant uint CMP_COND_LE       = 4;
constant uint CMP_COND_GT       = 5;
constant uint CMP_FLAG_IMM8     = 8;
constant uint CMP_FLAG_UNSIGNED = 16;
constant uint CMP_FLAG_FLOAT    = 32;
constant uint CMP_FLAG_JNZ      = 64;
constant uint CMP_FLAG_IMM_SH12 = 128;

// --- Runtime Builtin IDs (imm32 for OP_EXTERN_CALL) ---
constant int BUILTIN_PRINT_I64 = 0;
constant int BUILTIN_WRITE_I64 = 1;
constant int BUILTIN_WRITE_STR = 2;
constant int BUILTIN_WRITE_NL  = 3;
constant int BUILTIN_ALLOC     = 4;
constant int BUILTIN_REALLOC   = 5;
constant int BUILTIN_DEALLOC   = 6;
constant int BUILTIN_EXIT      = 7;
constant int BUILTIN_WRITE_U64 = 8;

// --- Runtime Trap Codes ---
constant int TRAP_BOUNDS      = 1;
constant int TRAP_UNREACHABLE = 2;
constant int TRAP_DIV_ZERO    = 3;

// --- Error Codes ---
constant uint ERR_NONE               = 0;
constant uint ERR_SYNTAX             = 1;
constant uint ERR_UNKNOWN_VAR        = 2;
constant uint ERR_UNKNOWN_FN         = 3;
constant uint ERR_ARITY_MISMATCH     = 4;
constant uint ERR_STACK_OVERFLOW     = 5;
constant uint ERR_REG_OVERFLOW       = 6;
constant uint ERR_CODE_OVERFLOW      = 7;
constant uint ERR_BREAK_OUTSIDE_LOOP = 8;
constant uint ERR_IMMUTABLE_ASSIGN   = 9;
constant uint ERR_TYPE_MISMATCH      = 10;
constant uint ERR_UNKNOWN_TYPE       = 11;
constant uint ERR_UNKNOWN_FIELD      = 12;
constant uint ERR_UNKNOWN_VARIANT    = 13;
constant uint ERR_NON_EXHAUSTIVE     = 14;
constant uint ERR_GENERIC_ERROR      = 15;
constant uint ERR_USE_AFTER_MOVE     = 16;
constant uint ERR_BORROW_CONFLICT    = 17;
constant uint ERR_DANGLING_REF       = 18;
constant uint ERR_UNKNOWN_TRAIT      = 19;
constant uint ERR_MACRO_ERROR        = 20;

// --- 16-State Lexer DFA (packed as 16 x 4-bit nibbles in one ulong) ---
constant uint ST_NORM       = 0;
constant uint ST_NORM_SLASH = 1;
constant uint ST_LINE_CMT   = 2;
constant uint ST_STR        = 3;
constant uint ST_STR_ESC    = 4;
constant uint ST_B1         = 5;
constant uint ST_B1_SLASH   = 6;
constant uint ST_B1_STAR    = 7;
constant uint ST_B2         = 8;
constant uint ST_B2_SLASH   = 9;
constant uint ST_B2_STAR    = 10;
constant uint ST_B3         = 11;
constant uint ST_B3_SLASH   = 12;
constant uint ST_B3_STAR    = 13;

// Identity map: state s -> state s (nibble s holds value s)
constant ulong DFA_IDENTITY = 0xFEDCBA9876543210UL;

inline ulong compose_dfa16(ulong first, ulong second) {
    ulong out = 0UL;
    for (uint s = 0; s < 16; s++) {
        uint mid = uint((first >> (s * 4)) & 0xFUL);
        uint fin = uint((second >> (mid * 4)) & 0xFUL);
        out |= (ulong(fin) << (s * 4));
    }
    return out;
}

inline uint fnv1a_combine(uint h1, uint h2) {
    uint h = (h1 ^ 0x9e3779b9u) * 16777619u;
    h = (h ^ h2) * 16777619u;
    return (h == 0u) ? 1u : h;
}

struct Token {
    uint kind;
    uint offset;
    uint len;
    uint data;
};

struct FnHeader {
    uint start_tok;
    uint end_tok;
    uint body_tok;
    uint name_tok;
    uint name_hash;
    uint param_count;
    uint scratch_offset;
    uint scratch_cap;
};

struct SymEntry {
    uint hash;
    uint fn_id;
};

struct FnCompileResult {
    uint code_len;
    uint max_regs;
    uint error_code;
    uint error_tok;
};

inline ulong encode_insn(uint op, uint a, uint b, uint c, int imm32) {
    ulong lo = ulong(op & 0xFFu)
             | (ulong(a & 0xFFu) << 8)
             | (ulong(b & 0xFFu) << 16)
             | (ulong(c & 0xFFu) << 24);
    ulong hi = ulong(as_type<uint>(imm32)) << 32;
    return lo | hi;
}
