//! Shared GPU/CPU data layouts for tokens, function headers, bytecode instructions, and errors.
//!
//! Every `#[repr(C)]` struct and constant here mirrors the Metal shaders 1:1.

#![allow(dead_code)]

/// Chunk size in bytes for the parallel DFA lexer.
pub const LEX_CHUNK_SIZE: usize = 256;

/// Threadgroup size used across prefix scans and compute passes.
pub const SCAN_TG_SIZE: usize = 256;

/// Elements processed per threadgroup in the vectorized `u32` exclusive scan (4 items/thread * 256).
pub const SCAN_U32_BLOCK_ITEMS: usize = 1024;

// --- Token kinds (must match shaders/lexer.metal and shaders/compiler.metal) ---

pub const TOK_EOF: u32 = 0;
pub const TOK_IDENT: u32 = 1;
pub const TOK_INT: u32 = 2;
pub const TOK_STRING: u32 = 3;

// Keywords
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

pub const TOK_UNKNOWN: u32 = 255;

// --- Bytecode Opcodes (64-bit fixed-width instruction word) ---
// Layout of u64 instruction:
//   bits  0.. 8: op    (u8)
//   bits  8..16: a     (u8)  - dst reg / cond reg / ret reg
//   bits 16..24: b     (u8)  - lhs reg / call arg_base
//   bits 24..32: c     (u8)  - rhs reg / call argc
//   bits 32..64: imm32 (i32) - immediate, relative jump offset, or call target (fn_id -> relocated PC)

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
pub const OP_JMP: u8 = 22; // pc = pc + imm32 (relative to next instruction or current pc? current pc!)
pub const OP_JZ: u8 = 23; // if r[a] == 0 { pc = pc + imm32 }
pub const OP_JNZ: u8 = 24; // if r[a] != 0 { pc = pc + imm32 }
pub const OP_CALL: u8 = 25; // r[a] = call(pc = imm32, args = r[b..b+c])
pub const OP_RET: u8 = 26; // return r[a]
pub const OP_RET_VOID: u8 = 27; // return 0
pub const OP_BOOL_NORM: u8 = 28; // r[a] = if r[b] != 0 { 1 } else { 0 }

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

/// Flat 16-byte GPU token structure.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Token {
    pub kind: u32,
    pub offset: u32,
    pub len: u32,
    /// For `TOK_IDENT`: FNV-1a 32-bit hash of the identifier bytes.
    /// For `TOK_INT`: low 32 bits of integer value (high 32 bits in `tok_extra`).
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

/// Per-function compilation result written by the GPU `compile_functions` kernel (16 bytes).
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
        _ => "unknown compile error",
    }
}
