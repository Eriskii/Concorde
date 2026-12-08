//! Shared GPU/CPU data layouts for tokens, function headers, bytecode/MIR instructions, and errors.
//!
//! Every `#[repr(C)]` struct and constant here mirrors `src/shaders/common.metal` 1:1.

#![allow(dead_code)]

/// Default chunk size in bytes for the parallel DFA lexer.
pub const LEX_CHUNK_SIZE: usize = 256;

/// Threadgroup size used across prefix scans and compute passes.
pub const SCAN_TG_SIZE: usize = 256;

/// Elements processed per threadgroup in the vectorized `u32` exclusive scan (4 items/thread * 256).
pub const SCAN_U32_BLOCK_ITEMS: usize = 1024;

// --- Token kinds (must match shaders/common.metal) ---

pub const TOK_EOF: u32 = 0;
pub const TOK_IDENT: u32 = 1;
pub const TOK_INT: u32 = 2;
pub const TOK_STRING: u32 = 3;
pub const TOK_CHAR: u32 = 4;
pub const TOK_FLOAT: u32 = 5;
pub const TOK_INT_U64: u32 = 6;
pub const TOK_INT_U32: u32 = 7;
pub const TOK_INT_U8: u32 = 8;
pub const TOK_INT_I32: u32 = 9;

// Core keywords (Milestone 1)
pub const TOK_KW_FN: u32 = 10;
pub const TOK_KW_LET: u32 = 11;
pub const TOK_KW_MUT: u32 = 12;
pub const TOK_KW_IF: u32 = 13;
pub const TOK_KW_ELSE: u32 = 14;
pub const TOK_KW_WHILE: u32 = 15;
pub const TOK_KW_LOOP: u32 = 16;
pub const TOK_KW_BREAK: u32 = 17;
pub const TOK_KW_CONTINUE: u32 = 18;
pub const TOK_KW_RETURN: u32 = 19;
pub const TOK_KW_TRUE: u32 = 20;
pub const TOK_KW_FALSE: u32 = 21;
pub const TOK_KW_PUB: u32 = 22;

// Extended Rust keywords (Milestone 2+)
pub const TOK_KW_STRUCT: u32 = 23;
pub const TOK_KW_ENUM: u32 = 24;
pub const TOK_KW_MATCH: u32 = 25;
pub const TOK_KW_IMPL: u32 = 26;
pub const TOK_KW_TRAIT: u32 = 27;
pub const TOK_KW_CONST: u32 = 28;
pub const TOK_KW_FOR: u32 = 29;

// Delimiters & punctuation
pub const TOK_LPAREN: u32 = 30;
pub const TOK_RPAREN: u32 = 31;
pub const TOK_LBRACE: u32 = 32;
pub const TOK_RBRACE: u32 = 33;
pub const TOK_LBRACKET: u32 = 34;
pub const TOK_RBRACKET: u32 = 35;
pub const TOK_COMMA: u32 = 36;
pub const TOK_SEMI: u32 = 37;
pub const TOK_COLON: u32 = 38;
pub const TOK_ARROW: u32 = 39; // ->

// Arithmetic & bitwise operators
pub const TOK_PLUS: u32 = 40;
pub const TOK_MINUS: u32 = 41;
pub const TOK_STAR: u32 = 42;
pub const TOK_SLASH: u32 = 43;
pub const TOK_PERCENT: u32 = 44;
pub const TOK_AMP: u32 = 45;
pub const TOK_PIPE: u32 = 46;
pub const TOK_CARET: u32 = 47;
pub const TOK_BANG: u32 = 48;
pub const TOK_SHL: u32 = 49; // <<
pub const TOK_SHR: u32 = 50; // >>

// Comparison & logical operators
pub const TOK_EQ_EQ: u32 = 51; // ==
pub const TOK_BANG_EQ: u32 = 52; // !=
pub const TOK_LT: u32 = 53; // <
pub const TOK_LE: u32 = 54; // <=
pub const TOK_GT: u32 = 55; // >
pub const TOK_GE: u32 = 56; // >=
pub const TOK_AMP_AMP: u32 = 57; // &&
pub const TOK_PIPE_PIPE: u32 = 58; // ||

// Assignment operators
pub const TOK_EQ: u32 = 60; // =
pub const TOK_PLUS_EQ: u32 = 61; // +=
pub const TOK_MINUS_EQ: u32 = 62; // -=
pub const TOK_STAR_EQ: u32 = 63; // *=
pub const TOK_SLASH_EQ: u32 = 64; // /=
pub const TOK_PERCENT_EQ: u32 = 65; // %=
pub const TOK_AMP_EQ: u32 = 66; // &=
pub const TOK_PIPE_EQ: u32 = 67; // |=
pub const TOK_CARET_EQ: u32 = 68; // ^=
pub const TOK_SHL_EQ: u32 = 69; // <<=
pub const TOK_SHR_EQ: u32 = 70; // >>=

// More Rust keywords
pub const TOK_KW_IN: u32 = 71;
pub const TOK_KW_AS: u32 = 72;
pub const TOK_KW_SELF_VAL: u32 = 73; // self
pub const TOK_KW_SELF_TY: u32 = 74; // Self
pub const TOK_KW_TYPE: u32 = 75;
pub const TOK_KW_MOD: u32 = 76;
pub const TOK_KW_USE: u32 = 77;
pub const TOK_KW_WHERE: u32 = 78;
pub const TOK_KW_REF: u32 = 79;

// More Rust punctuation & operators
pub const TOK_DOT: u32 = 80; // .
pub const TOK_DOT_DOT: u32 = 81; // ..
pub const TOK_DOT_DOT_EQ: u32 = 82; // ..=
pub const TOK_COLON_COLON: u32 = 83; // ::
pub const TOK_FAT_ARROW: u32 = 84; // =>
pub const TOK_QUESTION: u32 = 85; // ?
pub const TOK_AT: u32 = 86; // @
pub const TOK_HASH: u32 = 87; // #
pub const TOK_TILDE: u32 = 88; // ~
pub const TOK_UNDERSCORE: u32 = 89; // _
pub const TOK_APOSTROPHE: u32 = 90; // ' (lifetime tick)

pub const TOK_UNKNOWN: u32 = 255;

// --- Bytecode / Flat MIR Opcodes (64-bit fixed-width instruction word) ---
// Layout of u64 instruction:
//   bits  0.. 8: op    (u8)
//   bits  8..16: a     (u8)  - dst reg / cond reg / ret reg / store base reg
//   bits 16..24: b     (u8)  - lhs reg / call arg_base / load base reg / store val reg
//   bits 24..32: c     (u8)  - rhs reg / call argc / idx reg
//   bits 32..64: imm32 (i32) - immediate, relative jump offset, byte offset, or call target PC

pub const OP_NOP: u8 = 0;
pub const OP_LOAD_IMM: u8 = 1; // r[a] = sign_extend(imm32)
pub const OP_LOAD_HI32: u8 = 2; // r[a] = (r[a] & 0xFFFF_FFFF) | ((imm32 as u64) << 32)
pub const OP_MOV: u8 = 3; // r[a] = r[b]
pub const OP_ADD: u8 = 4; // r[a] = r[b].wrapping_add(r[c])
pub const OP_SUB: u8 = 5;
pub const OP_MUL: u8 = 6;
pub const OP_DIV: u8 = 7;
pub const OP_MOD: u8 = 8;
pub const OP_BIT_AND: u8 = 9;
pub const OP_BIT_OR: u8 = 10;
pub const OP_BIT_XOR: u8 = 11;
pub const OP_SHL: u8 = 12;
pub const OP_SHR: u8 = 13;
pub const OP_NEG: u8 = 14; // r[a] = r[b].wrapping_neg()
pub const OP_NOT: u8 = 15; // r[a] = if r[b] == 0 { 1 } else { 0 } (logical not)
pub const OP_EQ: u8 = 16;
pub const OP_NE: u8 = 17;
pub const OP_LT: u8 = 18;
pub const OP_LE: u8 = 19;
pub const OP_GT: u8 = 20;
pub const OP_GE: u8 = 21;
pub const OP_JMP: u8 = 22; // pc = pc + imm32 (relative to current pc)
pub const OP_JZ: u8 = 23; // if r[a] == 0 { pc = pc + imm32 }
pub const OP_JNZ: u8 = 24; // if r[a] != 0 { pc = pc + imm32 }
pub const OP_CALL: u8 = 25; // r[a] = call(pc = imm32, args = r[b..b+c])
pub const OP_RET: u8 = 26; // return r[a]
pub const OP_RET_VOID: u8 = 27; // return 0
pub const OP_BOOL_NORM: u8 = 28; // r[a] = if r[b] != 0 { 1 } else { 0 }

// Memory, aggregates (structs/enums/arrays/slices), and references (Milestone 2+)
pub const OP_ALLOCA: u8 = 29; // r[a] = frame_alloc(imm32 bytes) -> base pointer
pub const OP_LOAD64: u8 = 30; // r[a] = *(i64*)(r[b] + imm32)
pub const OP_STORE64: u8 = 31; // *(i64*)(r[a] + imm32) = r[b]
pub const OP_LOAD_IDX64: u8 = 32; // r[a] = *(i64*)(r[b] + r[c] * 8)
pub const OP_STORE_IDX64: u8 = 33; // *(i64*)(r[a] + r[b] * 8) = r[c]
pub const OP_ADD_IMM: u8 = 34; // r[a] = r[b].wrapping_add(imm32 as i64)
pub const OP_TRAP: u8 = 35; // runtime panic/trap (imm32 = trap code)
pub const OP_BIT_NOT: u8 = 36; // r[a] = !r[b] (bitwise NOT)

// Runtime builtins, byte-level memory, and read-only string data (Milestone 3)
pub const OP_EXTERN_CALL: u8 = 37; // r[a] = builtin(id = imm32, args = r[b..b+c])
pub const OP_LOAD8: u8 = 38; // r[a] = zero_extend(*(u8*)(r[b] + imm32))
pub const OP_STORE8: u8 = 39; // *(u8*)(r[a] + imm32) = (r[b] as u8)
pub const OP_RODATA_ADDR: u8 = 40; // r[a] = rodata_base + imm32

// Fast-path fused MIR opcodes (Milestone 5)
pub const OP_BOUNDS_CHK: u8 = 41; // if (u64)r[a] >= (u64)(c!=0 ? imm32 : r[b]) { trap(TRAP_BOUNDS) }
pub const OP_CMP_JZ: u8 = 42; // rhs = (c&8)!=0 ? (b as i64) : r[b]; if !cmp(r[a], rhs, c&7, (c&16)!=0) { pc += imm32 }

// Unsigned 64-bit integer opcodes (Milestone 6)
pub const OP_UDIV: u8 = 43; // r[a] = (r[b] as u64 / r[c] as u64) as i64
pub const OP_UMOD: u8 = 44; // r[a] = (r[b] as u64 % r[c] as u64) as i64
pub const OP_LSHR: u8 = 45; // r[a] = ((r[b] as u64) >> ((r[c] as u32) & 63)) as i64
pub const OP_ULT: u8 = 46; // r[a] = if (r[b] as u64) <  (r[c] as u64) { 1 } else { 0 }
pub const OP_ULE: u8 = 47; // r[a] = if (r[b] as u64) <= (r[c] as u64) { 1 } else { 0 }
pub const OP_UGT: u8 = 48; // r[a] = if (r[b] as u64) >  (r[c] as u64) { 1 } else { 0 }
pub const OP_UGE: u8 = 49; // r[a] = if (r[b] as u64) >= (r[c] as u64) { 1 } else { 0 }

// Native IEEE-754 f64 floating-point opcodes (bits stored in the same 64-bit virtual registers, Milestone 6)
pub const OP_FADD: u8 = 50; // r[a] = f64(r[b]) + f64(r[c])
pub const OP_FSUB: u8 = 51; // r[a] = f64(r[b]) - f64(r[c])
pub const OP_FMUL: u8 = 52; // r[a] = f64(r[b]) * f64(r[c])
pub const OP_FDIV: u8 = 53; // r[a] = f64(r[b]) / f64(r[c])
pub const OP_FNEG: u8 = 54; // r[a] = -f64(r[b])
pub const OP_FSQRT: u8 = 55; // r[a] = sqrt(f64(r[b]))
pub const OP_FABS: u8 = 56; // r[a] = abs(f64(r[b]))
pub const OP_FEQ: u8 = 57; // r[a] = if f64(r[b]) == f64(r[c]) { 1 } else { 0 }
pub const OP_FNE: u8 = 58; // r[a] = if f64(r[b]) != f64(r[c]) { 1 } else { 0 }
pub const OP_FLT: u8 = 59; // r[a] = if f64(r[b]) <  f64(r[c]) { 1 } else { 0 }
pub const OP_FLE: u8 = 60; // r[a] = if f64(r[b]) <= f64(r[c]) { 1 } else { 0 }
pub const OP_FGT: u8 = 61; // r[a] = if f64(r[b]) >  f64(r[c]) { 1 } else { 0 }
pub const OP_FGE: u8 = 62; // r[a] = if f64(r[b]) >= f64(r[c]) { 1 } else { 0 }
pub const OP_I64_TO_F64: u8 = 63; // r[a] = (r[b] as f64).to_bits()
pub const OP_U64_TO_F64: u8 = 64; // r[a] = ((r[b] as u64) as f64).to_bits()
pub const OP_F64_TO_I64: u8 = 65; // r[a] = f64(r[b]) as i64 (truncating toward 0)
pub const OP_F64_TO_U64: u8 = 66; // r[a] = (f64(r[b]) as u64) as i64

// Fast-path immediate shift/mask/rotate & byte-indexed load/store opcodes (Milestone 8)
pub const OP_SHL_IMM: u8 = 67; // r[a] = r[b] << (imm32 & 63)
pub const OP_SHR_IMM: u8 = 68; // r[a] = (r[b] as i64) >> (imm32 & 63)
pub const OP_LSHR_IMM: u8 = 69; // r[a] = ((r[b] as u64) >> (imm32 & 63)) as i64
pub const OP_AND_MASK: u8 = 70; // r[a] = r[b] & ((1u64 << imm32) - 1) for imm32 in 1..=63
pub const OP_ROR_IMM: u8 = 71; // c==0: 64-bit ror(r[b], imm&63); c==1: 32-bit ror(r[b] as u32, imm&31) as u64
pub const OP_LOAD_IDX8: u8 = 72; // r[a] = zero_extend(*(u8*)(r[b] + r[c]))
pub const OP_STORE_IDX8: u8 = 73; // *(u8*)(r[a] + r[b]) = if imm32 != 0 { 0 } else { r[c] as u8 }
// Fused multiply-add / multiply-sub opcodes (Milestone 16)
pub const OP_MADD: u8 = 74; // r[a] = r[b].wrapping_mul(r[c]).wrapping_add(r[imm as u8])
pub const OP_MSUB: u8 = 75; // r[a] = r[imm as u8].wrapping_sub(r[b].wrapping_mul(r[c]))
pub const OP_FMADD: u8 = 76; // r[a] = f64(r[b]).mul_add(f64(r[c]), f64(r[imm as u8])) (1-cycle IEEE-754 FMA)
// Native 1-insn IEEE-754 f64 rounding opcodes (Milestone 17 -> ARM64 FRINTM/FRINTP/FRINTA/FRINTZ)
pub const OP_FFLOOR: u8 = 77; // r[a] = f64(r[b]).floor()
pub const OP_FCEIL: u8 = 78; // r[a] = f64(r[b]).ceil()
pub const OP_FROUND: u8 = 79; // r[a] = f64(r[b]).round() (ties away from zero, ARM64 FRINTA)
pub const OP_FTRUNC: u8 = 80; // r[a] = f64(r[b]).trunc()
// Branchless conditional select (Milestone 18 -> ARM64 CSEL / FCSEL)
pub const OP_SELECT: u8 = 81; // r[a] = if r[imm as u8] != 0 { r[b] } else { r[c] }
// Native hardware bit-intrinsics (Milestone 20 -> ARM64 CLZ / RBIT+CLZ / REV / CNT+ADDV)
pub const OP_CLZ: u8 = 82; // c==0: (r[b] as u64).leading_zeros(); c==1: (r[b] as u32).leading_zeros()
pub const OP_CTZ: u8 = 83; // c==0: (r[b] as u64).trailing_zeros(); c==1: (r[b] as u32).trailing_zeros()
pub const OP_BSWAP: u8 = 84; // c==0: (r[b] as u64).swap_bytes(); c==1: (r[b] as u32).swap_bytes() as u64
pub const OP_POPCNT: u8 = 85; // c==0: (r[b] as u64).count_ones(); c==1: (r[b] as u32).count_ones()
// Fused compare + branchless select (Milestone 21 -> ARM64 CMP/FCMP + CSEL/FCSEL in 2 insns!)
// imm packs: lhs = imm & 0xFF, rhs = (imm >> 8) & 0xFF, flags = (imm >> 16) & 0xFF (CMP_COND_* | CMP_FLAG_*)
pub const OP_CMP_SELECT: u8 = 86; // r[a] = if cmp(lhs, rhs, flags) { r[b] } else { r[c] }
// Strength-reduced magic constant division/modulo & single-bit test-and-branch (Milestone 27)
pub const OP_UDIV_IMM: u8 = 87; // r[a] = (r[b] as u64 / imm32 as u32 as u64) as i64 (0 <= r[b] < 2^63, 3 <= d < 2^31)
pub const OP_UMOD_IMM: u8 = 88; // r[a] = (r[b] as u64 % imm32 as u32 as u64) as i64 (0 <= r[b] < 2^63, 3 <= d < 2^31)
pub const OP_TBZ: u8 = 89; // bit = b & 63; if ((((r[a] as u64) >> bit) & 1) != 0) == (c != 0) { pc += imm32 }
// Bit-clear & shifted-register add/sub fusion (Milestone 31 -> ARM64 BIC / ADD|SUB LSL #k)
pub const OP_BIT_BIC: u8 = 90; // r[a] = r[b] & !r[c] (imm==1: 32-bit zero-extended)
pub const OP_ADD_SHL: u8 = 91; // sh = imm & 63; r[a] = if (imm & 0x100) != 0 { r[b] - (r[c] << sh) } else { r[b] + (r[c] << sh) }
// Adjacent 64-bit load/store pair fusion (Milestone 33 -> ARM64 LDP/STP Xt1, Xt2 | Dt1, Dt2)
pub const OP_LDP64: u8 = 92; // r[a] = *(i64*)(r[b] + imm32); r[c] = *(i64*)(r[b] + imm32 + 8) (a != c, a != b, 0<=imm<=504, 8B aligned)
pub const OP_STP64: u8 = 93; // *(i64*)(r[a] + imm32) = r[b]; *(i64*)(r[a] + imm32 + 8) = r[c] (0<=imm<=504, 8B aligned)
// Shifted-register XOR & conditional increment fusion (Milestone 35 -> ARM64 EOR <st> #k / CMP+CSINC)
pub const OP_XOR_SHIFT: u8 = 94; // imm = sh(0..5) | (st<<6: 0=LSL,1=LSR,2=ASR,3=ROR) | (is32<<8); r[a] = r[b] ^ shift(r[c])
pub const OP_CINC: u8 = 95; // r[a] = r[b] + (if imm != 0 { r[c] == 0 } else { r[c] != 0 })

// Condition codes for OP_CMP_JZ (ordered so `cond ^ 1` is always the exact logical negation!)
pub const CMP_COND_EQ: u8 = 0; // ==  (^1 -> NE)
pub const CMP_COND_NE: u8 = 1; // !=  (^1 -> EQ)
pub const CMP_COND_LT: u8 = 2; // <   (^1 -> GE)
pub const CMP_COND_GE: u8 = 3; // >=  (^1 -> LT)
pub const CMP_COND_LE: u8 = 4; // <=  (^1 -> GT)
pub const CMP_COND_GT: u8 = 5; // >   (^1 -> LE)
pub const CMP_FLAG_IMM8: u8 = 8; // bit 3: RHS is unsigned 8-bit immediate `b` instead of `r[b]`
pub const CMP_FLAG_UNSIGNED: u8 = 16; // bit 4: unsigned comparison (LO/HS/LS/HI instead of LT/GE/LE/GT)
pub const CMP_FLAG_FLOAT: u8 = 32; // bit 5: IEEE-754 f64 comparison (r[a] vs r[b])
pub const CMP_FLAG_JNZ: u8 = 64; // bit 6: jump when condition is TRUE (preserves IEEE-754 NaN exactness)
pub const CMP_FLAG_IMM_SH12: u8 = 128; // bit 7: with CMP_FLAG_IMM8, RHS immediate is `(b as i64) << 12` (e.g. 4096)

// --- Runtime Builtin IDs (imm32 for OP_EXTERN_CALL) ---
pub const BUILTIN_PRINT_I64: i32 = 0; // (val: i64) -> 0 (prints val + '\n')
pub const BUILTIN_WRITE_I64: i32 = 1; // (val: i64) -> 0 (prints val, no newline)
pub const BUILTIN_WRITE_STR: i32 = 2; // (ptr: i64, len: i64) -> bytes_written
pub const BUILTIN_WRITE_NL: i32 = 3; // () -> 0 (writes '\n')
pub const BUILTIN_ALLOC: i32 = 4; // (bytes: i64) -> zeroed heap ptr
pub const BUILTIN_REALLOC: i32 = 5; // (ptr: i64, old_bytes: i64, new_bytes: i64) -> new ptr
pub const BUILTIN_DEALLOC: i32 = 6; // (ptr: i64) -> 0
pub const BUILTIN_EXIT: i32 = 7; // (code: i64) -> !
pub const BUILTIN_WRITE_U64: i32 = 8; // (val: u64) -> 0 (prints unsigned decimal, no newline)

// --- Runtime Trap Codes ---
pub const TRAP_BOUNDS: i32 = 1;
pub const TRAP_UNREACHABLE: i32 = 2;
pub const TRAP_DIV_ZERO: i32 = 3;

// --- GPU Compile Error Codes ---
pub const ERR_NONE: u32 = 0;
pub const ERR_SYNTAX: u32 = 1;
pub const ERR_UNKNOWN_VAR: u32 = 2;
pub const ERR_UNKNOWN_FN: u32 = 3;
pub const ERR_ARITY_MISMATCH: u32 = 4;
pub const ERR_STACK_OVERFLOW: u32 = 5;
pub const ERR_REG_OVERFLOW: u32 = 6;
pub const ERR_CODE_OVERFLOW: u32 = 7;
pub const ERR_BREAK_OUTSIDE_LOOP: u32 = 8;
pub const ERR_IMMUTABLE_ASSIGN: u32 = 9;
pub const ERR_TYPE_MISMATCH: u32 = 10;
pub const ERR_UNKNOWN_TYPE: u32 = 11;
pub const ERR_UNKNOWN_FIELD: u32 = 12;
pub const ERR_UNKNOWN_VARIANT: u32 = 13;
pub const ERR_NON_EXHAUSTIVE: u32 = 14;
pub const ERR_GENERIC_ERROR: u32 = 15;
pub const ERR_USE_AFTER_MOVE: u32 = 16;
pub const ERR_BORROW_CONFLICT: u32 = 17;
pub const ERR_DANGLING_REF: u32 = 18;
pub const ERR_UNKNOWN_TRAIT: u32 = 19;
pub const ERR_MACRO_ERROR: u32 = 20;

/// Flat 16-byte GPU token structure.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Token {
    pub kind: u32,
    pub offset: u32,
    pub len: u32,
    /// For `TOK_IDENT`: FNV-1a 32-bit hash of the identifier bytes.
    /// For `TOK_INT`: low 32 bits of integer value (high 32 bits in `tok_hi32`).
    /// For `TOK_CHAR`: Unicode scalar value.
    pub data: u32,
}

/// Flat 32-byte GPU function metadata header.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FnHeader {
    pub start_tok: u32,
    pub end_tok: u32,
    pub body_tok: u32,
    pub name_tok: u32,
    pub name_hash: u32,
    pub param_count: u32,
    pub scratch_offset: u32,
    pub scratch_cap: u32,
}

/// Lock-free open-addressing GPU symbol table entry (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SymEntry {
    /// 0 means empty slot; non-zero is the FNV-1a hash (mapped 0 -> 1).
    pub hash: u32,
    pub fn_id: u32,
}

/// Per-function compilation result written by the GPU compile kernel (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FnCompileResult {
    pub code_len: u32,
    pub max_regs: u32,
    pub error_code: u32,
    pub error_tok: u32,
}

/// Compile-time layout assertions to guarantee exact parity with MSL structs.
const _: () = {
    assert!(std::mem::size_of::<Token>() == 16);
    assert!(std::mem::size_of::<FnHeader>() == 32);
    assert!(std::mem::size_of::<SymEntry>() == 8);
    assert!(std::mem::size_of::<FnCompileResult>() == 16);
};

/// FNV-1a 32-bit hash matching the Metal lexer identically (never returns 0 so 0 can be hash-table sentinel).
#[inline]
pub fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 2166136261;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(16777619);
    }
    if h == 0 { 1 } else { h }
}

/// Combine two FNV-1a hashes deterministically (e.g. `Type::method` or `Enum::Variant` or generic mangling).
#[inline]
pub fn fnv1a_combine(h1: u32, h2: u32) -> u32 {
    let mut h = h1 ^ 0x9e37_79b9;
    h = h.wrapping_mul(16777619) ^ h2;
    h = h.wrapping_mul(16777619);
    if h == 0 { 1 } else { h }
}

#[inline]
pub fn encode_insn(op: u8, a: u8, b: u8, c: u8, imm32: i32) -> u64 {
    let lo = (op as u64) | ((a as u64) << 8) | ((b as u64) << 16) | ((c as u64) << 24);
    let hi = (imm32 as u32 as u64) << 32;
    lo | hi
}

#[inline]
pub fn decode_insn(word: u64) -> (u8, u8, u8, u8, i32) {
    let op = (word & 0xFF) as u8;
    let a = ((word >> 8) & 0xFF) as u8;
    let b = ((word >> 16) & 0xFF) as u8;
    let c = ((word >> 24) & 0xFF) as u8;
    let imm = (word >> 32) as u32 as i32;
    (op, a, b, c, imm)
}

pub fn op_name(op: u8) -> &'static str {
    match op {
        OP_NOP => "NOP",
        OP_LOAD_IMM => "LOAD_IMM",
        OP_LOAD_HI32 => "LOAD_HI32",
        OP_MOV => "MOV",
        OP_ADD => "ADD",
        OP_SUB => "SUB",
        OP_MUL => "MUL",
        OP_DIV => "DIV",
        OP_MOD => "MOD",
        OP_BIT_AND => "BIT_AND",
        OP_BIT_OR => "BIT_OR",
        OP_BIT_XOR => "BIT_XOR",
        OP_SHL => "SHL",
        OP_SHR => "SHR",
        OP_NEG => "NEG",
        OP_NOT => "NOT",
        OP_EQ => "EQ",
        OP_NE => "NE",
        OP_LT => "LT",
        OP_LE => "LE",
        OP_GT => "GT",
        OP_GE => "GE",
        OP_JMP => "JMP",
        OP_JZ => "JZ",
        OP_JNZ => "JNZ",
        OP_CALL => "CALL",
        OP_RET => "RET",
        OP_RET_VOID => "RET_VOID",
        OP_BOOL_NORM => "BOOL_NORM",
        OP_ALLOCA => "ALLOCA",
        OP_LOAD64 => "LOAD64",
        OP_STORE64 => "STORE64",
        OP_LOAD_IDX64 => "LOAD_IDX64",
        OP_STORE_IDX64 => "STORE_IDX64",
        OP_ADD_IMM => "ADD_IMM",
        OP_TRAP => "TRAP",
        OP_BIT_NOT => "BIT_NOT",
        OP_EXTERN_CALL => "EXTERN_CALL",
        OP_LOAD8 => "LOAD8",
        OP_STORE8 => "STORE8",
        OP_RODATA_ADDR => "RODATA_ADDR",
        OP_BOUNDS_CHK => "BOUNDS_CHK",
        OP_CMP_JZ => "CMP_JZ",
        OP_UDIV => "UDIV",
        OP_UMOD => "UMOD",
        OP_LSHR => "LSHR",
        OP_ULT => "ULT",
        OP_ULE => "ULE",
        OP_UGT => "UGT",
        OP_UGE => "UGE",
        OP_FADD => "FADD",
        OP_FSUB => "FSUB",
        OP_FMUL => "FMUL",
        OP_FDIV => "FDIV",
        OP_FNEG => "FNEG",
        OP_FSQRT => "FSQRT",
        OP_FABS => "FABS",
        OP_FEQ => "FEQ",
        OP_FNE => "FNE",
        OP_FLT => "FLT",
        OP_FLE => "FLE",
        OP_FGT => "FGT",
        OP_FGE => "FGE",
        OP_I64_TO_F64 => "I64_TO_F64",
        OP_U64_TO_F64 => "U64_TO_F64",
        OP_F64_TO_I64 => "F64_TO_I64",
        OP_F64_TO_U64 => "F64_TO_U64",
        OP_SHL_IMM => "SHL_IMM",
        OP_SHR_IMM => "SHR_IMM",
        OP_LSHR_IMM => "LSHR_IMM",
        OP_AND_MASK => "AND_MASK",
        OP_ROR_IMM => "ROR_IMM",
        OP_LOAD_IDX8 => "LOAD_IDX8",
        OP_STORE_IDX8 => "STORE_IDX8",
        OP_MADD => "MADD",
        OP_MSUB => "MSUB",
        OP_FMADD => "FMADD",
        OP_FFLOOR => "FFLOOR",
        OP_FCEIL => "FCEIL",
        OP_FROUND => "FROUND",
        OP_FTRUNC => "FTRUNC",
        OP_SELECT => "SELECT",
        OP_CLZ => "CLZ",
        OP_CTZ => "CTZ",
        OP_BSWAP => "BSWAP",
        OP_POPCNT => "POPCNT",
        OP_CMP_SELECT => "CMP_SELECT",
        OP_UDIV_IMM => "UDIV_IMM",
        OP_UMOD_IMM => "UMOD_IMM",
        OP_TBZ => "TBZ",
        OP_BIT_BIC => "BIT_BIC",
        OP_ADD_SHL => "ADD_SHL",
        OP_LDP64 => "LDP64",
        OP_STP64 => "STP64",
        OP_XOR_SHIFT => "XOR_SHIFT",
        OP_CINC => "CINC",
        _ => "UNKNOWN_OP",
    }
}

pub fn error_name(code: u32) -> &'static str {
    match code {
        ERR_NONE => "ok",
        ERR_SYNTAX => "syntax error",
        ERR_UNKNOWN_VAR => "unknown local variable",
        ERR_UNKNOWN_FN => "unknown function",
        ERR_ARITY_MISMATCH => "function argument count mismatch",
        ERR_STACK_OVERFLOW => "parser/control stack overflow",
        ERR_REG_OVERFLOW => "virtual register overflow (>254 regs in function)",
        ERR_CODE_OVERFLOW => "function scratch bytecode buffer overflow",
        ERR_BREAK_OUTSIDE_LOOP => "break/continue outside loop",
        ERR_IMMUTABLE_ASSIGN => "cannot assign to immutable variable",
        ERR_TYPE_MISMATCH => "type mismatch",
        ERR_UNKNOWN_TYPE => "unknown type",
        ERR_UNKNOWN_FIELD => "unknown struct field",
        ERR_UNKNOWN_VARIANT => "unknown enum variant",
        ERR_NON_EXHAUSTIVE => "non-exhaustive match",
        ERR_GENERIC_ERROR => "generic instantiation error",
        ERR_USE_AFTER_MOVE => "use of moved value",
        ERR_BORROW_CONFLICT => "cannot borrow due to conflicting active borrow",
        ERR_DANGLING_REF => "cannot return reference to local variable",
        ERR_UNKNOWN_TRAIT => "unknown trait",
        ERR_MACRO_ERROR => "macro expansion error",
        _ => "unknown compile error",
    }
}
